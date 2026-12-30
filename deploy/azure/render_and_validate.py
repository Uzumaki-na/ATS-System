"""Offline renderer, validator, and dry-run planner for Azure Container Apps v2.0.0.

Strictly offline: never invokes Azure CLI, never accesses Key Vault or networks,
never reads secrets, and fails closed on insecure specs or missing human approvals.

Exit codes:
  0 - Validation / render / plan succeeded.
  2 - Malformed arguments, JSON, or YAML.
  3 - Missing required file (config or approval record for canary/promote).
  4 - Schema, security, policy, or approval gate failure.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import yaml

EXIT_OK = 0
EXIT_MALFORMED = 2
EXIT_MISSING = 3
EXIT_POLICY = 4

STAGES = ("staging", "canary", "promote", "rollback")
APPROVAL_REQUIRED_STAGES = frozenset({"canary", "promote"})
APPROVAL_CONFIRMATION_TOKEN = "APPROVE_TRAFFIC_SHIFT"

LEGACY_ENV_FORBIDDEN = frozenset({
    "HF_TOKEN",
    "CHECKPOINT_REPO_CROSS",
    "CHECKPOINT_REPO_CATEGORY",
    "ALLOW_RANDOM_FALLBACK",
})

REQUIRED_MOUNT_PATHS = {
    "data": "/mnt/triadrank-data",
    "checkpoints": "/app/checkpoints",
    "hf_cache": "/opt/hf-cache",
}

FORBIDDEN_MOUNT_TARGETS = frozenset({
    "/",
    "/app",
    "/app/data",
    "/app/data/skill_db.json",
})

_ARM_ENV_RE = re.compile(
    r"^/subscriptions/[0-9a-fA-F-]{36}/resourceGroups/[A-Za-z0-9._()\-]+/"
    r"providers/Microsoft\.App/managedEnvironments/[A-Za-z0-9-]+$"
)
_ARM_UAMI_RE = re.compile(
    r"^/subscriptions/[0-9a-fA-F-]{36}/resourceGroups/[A-Za-z0-9._()\-]+/"
    r"providers/Microsoft\.ManagedIdentity/userAssignedIdentities/[A-Za-z0-9._-]+$"
)
_DNS_LABEL_RE = re.compile(r"^[a-z0-9]([-a-z0-9]{0,30}[a-z0-9])?$")
_REV_SUFFIX_RE = re.compile(r"^[a-z0-9]([-a-z0-9]{0,29}[a-z0-9])?$")
_SECRET_NAME_RE = re.compile(r"^[a-z0-9]([-a-z0-9]{0,251}[a-z0-9])?$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_IMAGE_DIGEST_RE = re.compile(
    r"^(?P<server>[a-z0-9][a-z0-9.-]*\.[a-z]{2,}(?::[0-9]+)?)/"
    r"(?P<repo>[a-z0-9]+(?:[._-][a-z0-9]+)*(?:/[a-z0-9]+(?:[._-][a-z0-9]+)*)*)"
    r"@sha256:(?P<digest>[0-9a-f]{64})$"
)
_BOT_PATTERNS = (
    "[bot]",
    "github-actions",
    "dependabot",
    "renovate",
    "automation",
    "service-account",
    "noreply",
)
_FILE_EXT_RE = re.compile(r"\.(json|pt|pth|ckpt|safetensors|bin|onnx|yaml|yml|csv|txt)$", re.IGNORECASE)
_KV_SECRET_URL_RE = re.compile(
    r"^https://[a-zA-Z0-9-]+\.vault\.azure\.net/secrets/[a-zA-Z0-9-]+(?:/[0-9a-fA-F]{32})?$"
)


class SpecError(Exception):
    """Structured error carrying a CLI exit code."""

    def __init__(self, message: str, exit_code: int = EXIT_POLICY) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def _load_json(path: Path, *, label: str) -> Dict[str, Any]:
    if not path.is_file():
        raise SpecError(f"Missing {label} file: {path}", EXIT_MISSING)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SpecError(f"Malformed JSON in {label} ({path}): {exc}", EXIT_MALFORMED) from exc
    if not isinstance(data, dict):
        raise SpecError(f"{label} must be a JSON object: {path}", EXIT_MALFORMED)
    return data


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise SpecError(f"Missing YAML spec file: {path}", EXIT_MISSING)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SpecError(f"Malformed YAML ({path}): {exc}", EXIT_MALFORMED) from exc
    if not isinstance(data, dict):
        raise SpecError(f"YAML spec must be a mapping: {path}", EXIT_MALFORMED)
    return data


def _validate_https_cors_origin(origin: str) -> Optional[str]:
    if not isinstance(origin, str) or not origin or origin != origin.strip():
        return f"Invalid CORS origin entry: {origin!r}"
    if origin == "*" or "*" in origin:
        return f"Wildcard CORS origin is forbidden in production: {origin!r}"
    if origin.endswith("/"):
        return f"CORS origin must not have a trailing slash: {origin!r}"
    parsed = urlparse(origin)
    if parsed.scheme != "https":
        return f"CORS origin must use https:// in production: {origin!r}"
    if not parsed.hostname or parsed.username or parsed.password:
        return f"CORS origin must have a valid hostname and no credentials: {origin!r}"
    if parsed.path or parsed.params or parsed.query or parsed.fragment:
        return f"CORS origin must not include path, query, or fragment: {origin!r}"
    host = parsed.hostname.lower()
    if host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".local"):
        return f"Localhost CORS origin is forbidden in production: {origin!r}"
    return None


def _parse_utc_timestamp(raw: Any, field_name: str) -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise SpecError(f"Approval field '{field_name}' must be a non-empty ISO-8601 UTC timestamp.")
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise SpecError(f"Approval field '{field_name}' is not a valid ISO-8601 timestamp: {raw!r}") from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise SpecError(f"Approval field '{field_name}' must be timezone-aware (UTC).")
    return dt.astimezone(timezone.utc)


def _is_human_approver(approver: str) -> bool:
    cleaned = approver.strip()
    if not cleaned or len(cleaned) < 3 or any(ch in cleaned for ch in ("\r", "\n")):
        return False
    low = cleaned.lower()
    if low == "bot" or any(tok in low for tok in _BOT_PATTERNS):
        return False
    return True


def _validate_subpath(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SpecError(f"storage.{label} must be a non-empty relative directory path.")
    sub = value.strip()
    if sub.startswith("/") or sub.endswith("/") or "\\" in sub or ":" in sub:
        raise SpecError(f"storage.{label} must be a clean relative POSIX directory path (got {sub!r}).")
    parts = sub.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise SpecError(f"storage.{label} must not contain empty or traversal segments (got {sub!r}).")
    if _FILE_EXT_RE.search(parts[-1]):
        raise SpecError(
            f"storage.{label} must point to a directory, not a single file ({sub!r}). "
            "Use a read-only directory mount and startup symlink for skill_db.json."
        )
    return sub


def _build_startup_script(expected_version: str) -> Tuple[List[str], List[str]]:
    """Build fail-closed startup command/args that avoid shadowing /app/data source."""
    # Single-line Python SHA-256 check using stdlib only; never logs secret values or file contents.
    py_verify = (
        "import hashlib, os, pathlib, sys; "
        "exp = os.environ.get('EXPECTED_SKILL_DB_SHA256', '').strip().lower(); "
        "assert len(exp) == 64 and all(c in '0123456789abcdef' for c in exp), 'Invalid EXPECTED_SKILL_DB_SHA256 format'; "
        "p = pathlib.Path('/mnt/triadrank-data/skill_db.json'); "
        "assert p.is_file(), 'Missing mounted /mnt/triadrank-data/skill_db.json'; "
        "h = hashlib.sha256(); "
        "f = p.open('rb'); "
        "[h.update(chunk) for chunk in iter(lambda: f.read(1048576), b'')]; "
        "f.close(); "
        "act = h.hexdigest(); "
        "assert act == exp, f'skill_db.json SHA-256 mismatch (actual_prefix={act[:8]})'; "
        "ver = pathlib.Path('/app/VERSION').read_text(encoding='utf-8').strip(); "
        f"assert ver == {expected_version!r}, f'VERSION mismatch: {{ver!r}}'; "
        "print('Verified mounted skill_db.json digest and VERSION')"
    )
    script = (
        'test "$(id -u)" != "0"\n'
        'test -n "${TRIADRANK_API_KEY:-}"\n'
        'test -n "${EXPECTED_SKILL_DB_SHA256:-}"\n'
        'test -n "${TRIADRANK_CORS_ORIGINS:-}"\n'
        'test -f /mnt/triadrank-data/skill_db.json\n'
        'test -f /app/checkpoints/cross_encoder/best_model.pt\n'
        'test -f /app/checkpoints/category_encoder/best_model.pt\n'
        'test -d /opt/hf-cache\n'
        f'python -c "{py_verify}"\n'
        'ln -sfn /mnt/triadrank-data/skill_db.json /app/data/skill_db.json\n'
        'test -r /app/data/skill_db.json\n'
        'python -c "import data.loaders, pathlib; assert pathlib.Path(\'/app/data/skill_db.json\').is_file()"\n'
        'exec uvicorn api.main:app --host "${API_HOST:-0.0.0.0}" --port "${API_PORT:-8000}" --workers 1'
    )
    return ["sh", "-eu", "-c"], [script]


def validate_release_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate operator release config and return normalized values."""
    errors: List[str] = []

    def _req_str(key: str) -> str:
        val = cfg.get(key)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"Config '{key}' must be a non-empty string.")
            return ""
        return val.strip()

    app_name = _req_str("app_name")
    if app_name and not _DNS_LABEL_RE.match(app_name):
        errors.append(f"Invalid app_name: {app_name!r}")

    resource_group = _req_str("resource_group")
    location = _req_str("location")
    managed_env_id = _req_str("managed_environment_id")
    if managed_env_id and not _ARM_ENV_RE.match(managed_env_id):
        errors.append("managed_environment_id must be a full Azure Container Apps managedEnvironments ARM ID.")

    uami_raw = cfg.get("user_assigned_identity_id")
    if uami_raw is None or (isinstance(uami_raw, str) and not uami_raw.strip()):
        identity_ref = "system"
        identity_block: Dict[str, Any] = {"type": "SystemAssigned"}
    elif isinstance(uami_raw, str) and _ARM_UAMI_RE.match(uami_raw.strip()):
        identity_ref = uami_raw.strip()
        identity_block = {
            "type": "UserAssigned",
            "userAssignedIdentities": {identity_ref: {}},
        }
    else:
        errors.append("user_assigned_identity_id must be null/empty (SystemAssigned) or a valid UAMI ARM ID.")
        identity_ref = "system"
        identity_block = {"type": "SystemAssigned"}

    baseline_revision = _req_str("baseline_revision")
    if app_name and baseline_revision and not baseline_revision.startswith(f"{app_name}--"):
        errors.append(f"baseline_revision must start with '{app_name}--' (got {baseline_revision!r}).")

    rev_suffix = _req_str("candidate_revision_suffix")
    if rev_suffix and not _REV_SUFFIX_RE.match(rev_suffix):
        errors.append(f"candidate_revision_suffix must match {_REV_SUFFIX_RE.pattern!r} (got {rev_suffix!r}).")
    candidate_revision = f"{app_name}--{rev_suffix}" if app_name and rev_suffix else ""
    if candidate_revision and candidate_revision == baseline_revision:
        errors.append("candidate_revision must differ from baseline_revision.")

    expected_version = _req_str("expected_version")
    if expected_version and not re.match(r"^\d+\.\d+\.\d+$", expected_version):
        errors.append(f"expected_version must be strict semver X.Y.Z (got {expected_version!r}).")

    candidate_image = _req_str("candidate_image")
    image_server = ""
    if candidate_image:
        if "kamida777/ats_system" in candidate_image.lower():
            errors.append("candidate_image must not reference legacy kamida777/ats_system repository.")
        if ":latest" in candidate_image.lower():
            errors.append("candidate_image must never use mutable ':latest' tag.")
        m = _IMAGE_DIGEST_RE.match(candidate_image)
        if not m:
            errors.append(
                "candidate_image must be a private registry image pinned by immutable @sha256:<64-hex> digest."
            )
        else:
            image_server = m.group("server")

    # Registry auth (no plaintext password allowed)
    reg = cfg.get("registry")
    registry_entries: List[Dict[str, Any]] = []
    secret_entries: List[Dict[str, Any]] = []
    seen_secret_names: set[str] = set()

    def _add_kv_secret(entry: Any, label: str) -> str:
        if not isinstance(entry, dict):
            errors.append(f"{label} must be an object with 'name' and 'key_vault_url'.")
            return ""
        if "value" in entry:
            errors.append(f"{label} must NOT contain plaintext 'value'; use Key Vault reference only.")
            return ""
        sname = str(entry.get("name", "")).strip()
        kv_url = str(entry.get("key_vault_url", "")).strip()
        if not _SECRET_NAME_RE.match(sname):
            errors.append(f"{label}.name is invalid: {sname!r}")
        if not _KV_SECRET_URL_RE.match(kv_url):
            errors.append(
                f"{label}.key_vault_url must be https://<vault>.vault.azure.net/secrets/<name>(/<version>) (got {kv_url!r})."
            )
        if sname in seen_secret_names:
            errors.append(f"Duplicate secret name: {sname!r}")
        seen_secret_names.add(sname)
        secret_entries.append({
            "name": sname,
            "keyVaultUrl": kv_url,
            "identity": identity_ref,
        })
        return sname

    secrets_cfg = cfg.get("secrets")
    if not isinstance(secrets_cfg, dict):
        errors.append("Config 'secrets' must be an object.")
        api_key_secret_name = ""
        skill_db_sha_secret_name = ""
    else:
        api_key_secret_name = _add_kv_secret(secrets_cfg.get("triadrank_api_key"), "secrets.triadrank_api_key")
        skill_db_sha_secret_name = _add_kv_secret(
            secrets_cfg.get("expected_skill_db_sha256"),
            "secrets.expected_skill_db_sha256",
        )

    if not isinstance(reg, dict):
        errors.append("Config 'registry' must be an object.")
    else:
        reg_server = str(reg.get("server", "")).strip()
        auth_mode = str(reg.get("auth_mode", "")).strip()
        if not reg_server:
            errors.append("registry.server must be non-empty.")
        elif image_server and reg_server != image_server:
            errors.append(f"registry.server ({reg_server!r}) must match candidate_image host ({image_server!r}).")
        if "password" in reg:
            errors.append("registry must NOT contain plaintext 'password'.")
        if auth_mode == "managed_identity":
            registry_entries.append({"server": reg_server, "identity": identity_ref})
        elif auth_mode == "password_secret_ref":
            username = str(reg.get("username", "")).strip()
            if not username:
                errors.append("registry.username is required when auth_mode='password_secret_ref'.")
            pw_secret = _add_kv_secret(reg.get("password_secret"), "registry.password_secret")
            registry_entries.append({
                "server": reg_server,
                "username": username,
                "passwordSecretRef": pw_secret,
            })
        else:
            errors.append("registry.auth_mode must be 'managed_identity' or 'password_secret_ref'.")

    # Azure Files storage config
    st = cfg.get("storage")
    if not isinstance(st, dict):
        errors.append("Config 'storage' must be an object.")
        volume_name = ""
        storage_name = ""
        data_sub = checkpoints_sub = hf_sub = ""
        hf_hub_cache = ""
        mount_options = ""
    else:
        volume_name = str(st.get("volume_name", "")).strip()
        storage_name = str(st.get("environment_storage_name", "")).strip()
        if not _DNS_LABEL_RE.match(volume_name):
            errors.append(f"storage.volume_name is invalid: {volume_name!r}")
        if not _DNS_LABEL_RE.match(storage_name):
            errors.append(f"storage.environment_storage_name is invalid: {storage_name!r}")
        try:
            data_sub = _validate_subpath(st.get("data_subpath", "data"), "data_subpath")
            checkpoints_sub = _validate_subpath(st.get("checkpoints_subpath", "checkpoints"), "checkpoints_subpath")
            hf_sub = _validate_subpath(st.get("hf_cache_subpath", "hf-cache"), "hf_cache_subpath")
        except SpecError as exc:
            errors.append(str(exc))
            data_sub = checkpoints_sub = hf_sub = ""
        hf_hub_cache = str(st.get("hf_hub_cache_container", "/opt/hf-cache/hub")).strip()
        if hf_hub_cache not in ("/opt/hf-cache/hub", "/opt/hf-cache"):
            errors.append("storage.hf_hub_cache_container must be '/opt/hf-cache/hub' or '/opt/hf-cache'.")
        mount_options = str(st.get("mount_options", "ro,nobrl,dir_mode=0555,file_mode=0444")).strip()
        opts = {o.strip() for o in mount_options.split(",") if o.strip()}
        if "ro" not in opts:
            errors.append("storage.mount_options must include 'ro' for read-only enforcement.")
        if "rw" in opts:
            errors.append("storage.mount_options must NOT include 'rw'.")

    # CORS origins
    cors_raw = cfg.get("cors_origins")
    cors_origins: List[str] = []
    if not isinstance(cors_raw, list) or not cors_raw:
        errors.append("cors_origins must be a non-empty list of explicit HTTPS Vercel origins.")
    else:
        for item in cors_raw:
            err = _validate_https_cors_origin(item)
            if err:
                errors.append(err)
            else:
                cors_origins.append(item.strip())

    # Resources & scale (2CPU, 4Gi, min1/max1)
    res_cfg = cfg.get("resources") or {}
    cpu = res_cfg.get("cpu", 2.0)
    memory = res_cfg.get("memory", "4Gi")
    min_rep = res_cfg.get("min_replicas", 1)
    max_rep = res_cfg.get("max_replicas", 1)
    if cpu != 2.0 and cpu != 2:
        errors.append(f"resources.cpu must be 2.0 to match capacity baseline (got {cpu!r}).")
    if memory != "4Gi":
        errors.append(f"resources.memory must be '4Gi' to match capacity baseline (got {memory!r}).")
    if min_rep != 1 or max_rep != 1:
        errors.append(f"resources min_replicas/max_replicas must both be 1 (got {min_rep!r}/{max_rep!r}).")

    api_port = cfg.get("api_port", 8000)
    if not isinstance(api_port, int) or isinstance(api_port, bool) or api_port != 8000:
        errors.append(f"api_port must be integer 8000 (got {api_port!r}).")

    canary_weight = cfg.get("canary_weight", 10)
    if not isinstance(canary_weight, int) or isinstance(canary_weight, bool) or not (1 <= canary_weight <= 99):
        errors.append(f"canary_weight must be an integer between 1 and 99 (got {canary_weight!r}).")

    staging_label = str(cfg.get("staging_label", "staging")).strip()
    if not re.match(r"^[a-z][a-z0-9-]{0,19}$", staging_label):
        errors.append(f"staging_label is invalid: {staging_label!r}")

    max_age_hours = cfg.get("max_approval_age_hours", 24)
    if isinstance(max_age_hours, bool) or not isinstance(max_age_hours, (int, float)) or not (0 < max_age_hours <= 168):
        errors.append(f"max_approval_age_hours must be > 0 and <= 168 (got {max_age_hours!r}).")

    if errors:
        raise SpecError("; ".join(errors), EXIT_POLICY)

    return {
        "app_name": app_name,
        "resource_group": resource_group,
        "location": location,
        "managed_environment_id": managed_env_id,
        "identity_ref": identity_ref,
        "identity_block": identity_block,
        "baseline_revision": baseline_revision,
        "candidate_revision_suffix": rev_suffix,
        "candidate_revision": candidate_revision,
        "candidate_image": candidate_image,
        "expected_version": expected_version,
        "registry_entries": registry_entries,
        "secret_entries": secret_entries,
        "api_key_secret_name": api_key_secret_name,
        "skill_db_sha_secret_name": skill_db_sha_secret_name,
        "volume_name": volume_name,
        "storage_name": storage_name,
        "data_subpath": data_sub,
        "checkpoints_subpath": checkpoints_sub,
        "hf_cache_subpath": hf_sub,
        "hf_hub_cache_container": hf_hub_cache,
        "mount_options": mount_options,
        "cors_origins": cors_origins,
        "cpu": 2.0,
        "memory": "4Gi",
        "min_replicas": 1,
        "max_replicas": 1,
        "api_port": 8000,
        "canary_weight": canary_weight,
        "staging_label": staging_label,
        "max_approval_age_hours": float(max_age_hours),
    }


def validate_approval_record(
    approval: Dict[str, Any],
    *,
    stage: str,
    candidate_revision: str,
    candidate_image: str,
    expected_version: str,
    max_age_hours: float = 24.0,
    now_utc: Optional[datetime] = None,
) -> List[str]:
    """Fail-closed validation of explicit protected human approval before traffic shift."""
    errors: List[str] = []
    if approval.get("environment") != "production":
        errors.append("Approval 'environment' must equal 'production'.")
    if approval.get("target_stage") != stage:
        errors.append(f"Approval 'target_stage' ({approval.get('target_stage')!r}) must equal {stage!r}.")
    if approval.get("candidate_revision") != candidate_revision:
        errors.append(
            f"Approval 'candidate_revision' ({approval.get('candidate_revision')!r}) "
            f"must equal {candidate_revision!r}."
        )
    if approval.get("image_digest") != candidate_image:
        errors.append("Approval 'image_digest' must exactly match candidate_image.")
    if approval.get("expected_version") != expected_version:
        errors.append(
            f"Approval 'expected_version' ({approval.get('expected_version')!r}) "
            f"must equal {expected_version!r}."
        )
    sdb_sha = approval.get("skill_db_sha256")
    if not isinstance(sdb_sha, str) or not _SHA256_RE.match(sdb_sha.strip()):
        errors.append("Approval 'skill_db_sha256' must be a 64-char hex SHA-256 digest.")
    if approval.get("staging_smoke_passed") is not True:
        errors.append("Approval 'staging_smoke_passed' must be strictly true.")
    approver = approval.get("approved_by")
    if not isinstance(approver, str) or not _is_human_approver(approver):
        errors.append(f"Approval 'approved_by' must be a non-bot human identity (got {approver!r}).")
    gate_ref = approval.get("protected_gate_ref")
    if not isinstance(gate_ref, str) or not gate_ref.strip() or any(c in gate_ref for c in ("\r", "\n")):
        errors.append("Approval 'protected_gate_ref' must be a non-empty ticket or environment approval reference.")
    if approval.get("confirmation") != APPROVAL_CONFIRMATION_TOKEN:
        errors.append(f"Approval 'confirmation' must equal {APPROVAL_CONFIRMATION_TOKEN!r}.")

    try:
        approved_dt = _parse_utc_timestamp(approval.get("approved_at_utc"), "approved_at_utc")
        ref_now = datetime.now(timezone.utc) if now_utc is None else now_utc.astimezone(timezone.utc)
        if approved_dt > ref_now + timedelta(minutes=5):
            errors.append("Approval 'approved_at_utc' is in the future.")
        elif (ref_now - approved_dt) > timedelta(hours=max_age_hours):
            errors.append(f"Approval 'approved_at_utc' is stale (older than {max_age_hours:g}h).")
    except SpecError as exc:
        errors.append(str(exc))

    return errors


def _build_traffic(stage: str, baseline_rev: str, candidate_rev: str, canary_weight: int) -> List[Dict[str, Any]]:
    if stage == "staging":
        # Keep 100% traffic on baseline revision while candidate revision is created
        # (avoids referencing a not-yet-created revision in traffic during PUT).
        return [{"revisionName": baseline_rev, "weight": 100}]
    if stage == "canary":
        return [
            {"revisionName": baseline_rev, "weight": 100 - canary_weight},
            {"revisionName": candidate_rev, "weight": canary_weight},
        ]
    if stage == "promote":
        return [
            {"revisionName": candidate_rev, "weight": 100},
            {"revisionName": baseline_rev, "weight": 0},
        ]
    if stage == "rollback":
        return [
            {"revisionName": baseline_rev, "weight": 100},
            {"revisionName": candidate_rev, "weight": 0},
        ]
    raise SpecError(f"Unsupported stage: {stage!r}", EXIT_MALFORMED)


def render_spec(
    cfg: Dict[str, Any],
    *,
    stage: str,
    approval: Optional[Dict[str, Any]] = None,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Render an Azure Container Apps YAML-compatible dict for the requested stage."""
    if stage not in STAGES:
        raise SpecError(f"Unsupported stage: {stage!r}. Expected one of {STAGES}.", EXIT_MALFORMED)

    norm = validate_release_config(cfg)

    if stage in APPROVAL_REQUIRED_STAGES:
        if approval is None:
            raise SpecError(
                f"Stage '{stage}' requires an explicit --approval-file from a protected human gate.",
                EXIT_MISSING,
            )
        app_errors = validate_approval_record(
            approval,
            stage=stage,
            candidate_revision=norm["candidate_revision"],
            candidate_image=norm["candidate_image"],
            expected_version=norm["expected_version"],
            max_age_hours=norm["max_approval_age_hours"],
            now_utc=now_utc,
        )
        if app_errors:
            raise SpecError("Approval gate rejected: " + "; ".join(app_errors), EXIT_POLICY)

    command, args = _build_startup_script(norm["expected_version"])

    # Startup window: 10 + 20 * 10 = 210s (all values within official ContainerAppProbe limits).
    probes = [
        {
            "type": "Startup",
            "httpGet": {"path": "/health", "port": 8000, "scheme": "HTTP"},
            "initialDelaySeconds": 10,
            "periodSeconds": 20,
            "timeoutSeconds": 10,
            "failureThreshold": 10,
            "successThreshold": 1,
        },
        {
            "type": "Readiness",
            "httpGet": {"path": "/health", "port": 8000, "scheme": "HTTP"},
            "initialDelaySeconds": 1,
            "periodSeconds": 10,
            "timeoutSeconds": 5,
            "failureThreshold": 3,
            "successThreshold": 1,
        },
        {
            "type": "Liveness",
            "httpGet": {"path": "/capabilities", "port": 8000, "scheme": "HTTP"},
            "initialDelaySeconds": 5,
            "periodSeconds": 30,
            "timeoutSeconds": 10,
            "failureThreshold": 3,
            "successThreshold": 1,
        },
    ]

    env = [
        {"name": "API_HOST", "value": "0.0.0.0"},
        {"name": "API_PORT", "value": "8000"},
        {"name": "TRIADRANK_ENV", "value": "production"},
        {"name": "TRIADRANK_API_KEY", "secretRef": norm["api_key_secret_name"]},
        {"name": "EXPECTED_SKILL_DB_SHA256", "secretRef": norm["skill_db_sha_secret_name"]},
        {"name": "TRIADRANK_CORS_ORIGINS", "value": ",".join(norm["cors_origins"])},
        {"name": "MODEL_DEVICE", "value": "cpu"},
        {"name": "UVICORN_WORKERS", "value": "1"},
        {"name": "HF_HOME", "value": "/opt/hf-cache"},
        {"name": "HF_HUB_CACHE", "value": norm["hf_hub_cache_container"]},
        {"name": "HF_HUB_OFFLINE", "value": "1"},
        {"name": "TRANSFORMERS_OFFLINE", "value": "1"},
        {"name": "MODEL_REGISTRY_PATH", "value": "docs/phase4/model_registry.json"},
        {"name": "OTEL_EXPORTER_MODE", "value": "none"},
    ]

    spec: Dict[str, Any] = {
        "name": norm["app_name"],
        "location": norm["location"],
        "identity": norm["identity_block"],
        "properties": {
            "managedEnvironmentId": norm["managed_environment_id"],
            "configuration": {
                "activeRevisionsMode": "Multiple",
                "ingress": {
                    "external": True,
                    "targetPort": 8000,
                    "transport": "Auto",
                    "allowInsecure": False,
                    "traffic": _build_traffic(
                        stage,
                        norm["baseline_revision"],
                        norm["candidate_revision"],
                        norm["canary_weight"],
                    ),
                },
                "registries": norm["registry_entries"],
                "secrets": norm["secret_entries"],
            },
            "template": {
                "revisionSuffix": norm["candidate_revision_suffix"],
                "scale": {
                    "minReplicas": norm["min_replicas"],
                    "maxReplicas": norm["max_replicas"],
                },
                "volumes": [
                    {
                        "name": norm["volume_name"],
                        "storageType": "AzureFile",
                        "storageName": norm["storage_name"],
                        "mountOptions": norm["mount_options"],
                    }
                ],
                "containers": [
                    {
                        "name": norm["app_name"],
                        "image": norm["candidate_image"],
                        "command": command,
                        "args": args,
                        "resources": {
                            "cpu": norm["cpu"],
                            "memory": norm["memory"],
                        },
                        "env": env,
                        "volumeMounts": [
                            {
                                "volumeName": norm["volume_name"],
                                "mountPath": REQUIRED_MOUNT_PATHS["data"],
                                "subPath": norm["data_subpath"],
                            },
                            {
                                "volumeName": norm["volume_name"],
                                "mountPath": REQUIRED_MOUNT_PATHS["checkpoints"],
                                "subPath": norm["checkpoints_subpath"],
                            },
                            {
                                "volumeName": norm["volume_name"],
                                "mountPath": REQUIRED_MOUNT_PATHS["hf_cache"],
                                "subPath": norm["hf_cache_subpath"],
                            },
                        ],
                        "probes": probes,
                    }
                ],
            },
        },
    }

    report = validate_rendered_spec(
        spec,
        stage=stage,
        baseline_revision=norm["baseline_revision"],
        expected_version=norm["expected_version"],
        approval=approval,
        max_approval_age_hours=norm["max_approval_age_hours"],
        now_utc=now_utc,
    )
    if not report["ok"]:
        raise SpecError("Rendered spec failed internal validation: " + "; ".join(report["errors"]), EXIT_POLICY)

    return spec


def _validate_probe(probe: Any, seen_types: set[str], errors: List[str]) -> None:
    if not isinstance(probe, dict):
        errors.append("Each probe entry must be an object.")
        return
    ptype = probe.get("type")
    if ptype not in ("Startup", "Readiness", "Liveness"):
        errors.append(f"Invalid probe type: {ptype!r}")
        return
    if ptype in seen_types:
        errors.append(f"Duplicate probe type: {ptype!r}")
    seen_types.add(ptype)

    http_get = probe.get("httpGet")
    if not isinstance(http_get, dict):
        errors.append(f"{ptype} probe must configure httpGet.")
    else:
        expected_path = "/capabilities" if ptype == "Liveness" else "/health"
        if http_get.get("path") != expected_path:
            errors.append(f"{ptype} probe path must be {expected_path!r} (got {http_get.get('path')!r}).")
        if http_get.get("port") != 8000:
            errors.append(f"{ptype} probe port must be 8000 (got {http_get.get('port')!r}).")

    def _check_int_range(field: str, lo: int, hi: int) -> Optional[int]:
        val = probe.get(field)
        if not isinstance(val, int) or isinstance(val, bool) or not (lo <= val <= hi):
            errors.append(f"{ptype} probe {field} must be int in [{lo}, {hi}] (got {val!r}).")
            return None
        return val

    _check_int_range("initialDelaySeconds", 1, 60)
    _check_int_range("periodSeconds", 1, 240)
    _check_int_range("timeoutSeconds", 1, 240)
    _check_int_range("failureThreshold", 1, 10)
    succ = _check_int_range("successThreshold", 1, 10)
    if ptype in ("Startup", "Liveness") and succ is not None and succ != 1:
        errors.append(f"{ptype} probe successThreshold must be 1.")


def validate_rendered_spec(
    spec: Dict[str, Any],
    *,
    stage: str,
    baseline_revision: str,
    expected_version: str = "2.0.0",
    approval: Optional[Dict[str, Any]] = None,
    max_approval_age_hours: float = 24.0,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Offline schema, security, mount-safety, traffic, and approval validation."""
    errors: List[str] = []
    exit_code = EXIT_OK

    def _err(msg: str, code: int = EXIT_POLICY) -> None:
        nonlocal exit_code
        errors.append(msg)
        if exit_code == EXIT_OK or code < exit_code:
            exit_code = code

    if stage not in STAGES:
        _err(f"Unsupported stage: {stage!r}", EXIT_MALFORMED)
        return {"ok": False, "stage": stage, "exit_code": exit_code, "errors": errors}

    app_name = spec.get("name")
    if not isinstance(app_name, str) or not _DNS_LABEL_RE.match(app_name):
        _err(f"Top-level 'name' is invalid: {app_name!r}")

    props = spec.get("properties")
    if not isinstance(props, dict):
        _err("Missing 'properties' mapping.")
        return {"ok": False, "stage": stage, "exit_code": exit_code, "errors": errors}

    env_id = props.get("managedEnvironmentId", "")
    if not isinstance(env_id, str) or not _ARM_ENV_RE.match(env_id):
        _err("properties.managedEnvironmentId must be a valid managedEnvironments ARM ID.")

    conf = props.get("configuration") or {}
    if conf.get("activeRevisionsMode") != "Multiple":
        _err("properties.configuration.activeRevisionsMode must be 'Multiple' for safe staging/rollback.")

    # Identity & secrets (no plaintext values)
    identity = spec.get("identity") or {}
    id_type = identity.get("type")
    allowed_secret_identities: set[str] = set()
    if id_type == "SystemAssigned":
        allowed_secret_identities.add("system")
    elif id_type == "UserAssigned":
        uamis = identity.get("userAssignedIdentities") or {}
        if not isinstance(uamis, dict) or not uamis:
            _err("UserAssigned identity must specify userAssignedIdentities.")
        else:
            for k in uamis:
                if not _ARM_UAMI_RE.match(str(k)):
                    _err(f"Invalid UAMI ARM ID: {k!r}")
                allowed_secret_identities.add(str(k))
    else:
        _err(f"identity.type must be 'SystemAssigned' or 'UserAssigned' (got {id_type!r}).")

    declared_secrets: set[str] = set()
    for sec in conf.get("secrets") or []:
        if not isinstance(sec, dict):
            _err("Each secret entry must be an object.")
            continue
        sname = sec.get("name", "")
        if "value" in sec:
            _err(f"Secret {sname!r} must NOT contain plaintext 'value'; use keyVaultUrl reference.")
        if not _KV_SECRET_URL_RE.match(str(sec.get("keyVaultUrl", ""))):
            _err(f"Secret {sname!r} must specify a valid Key Vault HTTPS keyVaultUrl.")
        if sec.get("identity") not in allowed_secret_identities:
            _err(f"Secret {sname!r} identity must match the Container App managed identity.")
        if sname in declared_secrets:
            _err(f"Duplicate secret name: {sname!r}")
        declared_secrets.add(sname)

    # Registries (no plaintext password)
    registries = conf.get("registries") or []
    if not isinstance(registries, list) or not registries:
        _err("properties.configuration.registries must configure private registry auth.")
    else:
        for reg in registries:
            if not isinstance(reg, dict):
                _err("Registry entry must be an object.")
                continue
            if "password" in reg:
                _err("Registry entry must NOT contain plaintext 'password'.")
            has_id = reg.get("identity") in allowed_secret_identities
            pw_ref = reg.get("passwordSecretRef")
            has_pw_ref = isinstance(pw_ref, str) and pw_ref in declared_secrets
            if not (has_id or has_pw_ref):
                _err("Registry must use managed identity or a passwordSecretRef pointing to a declared secret.")

    # Template, scale, volumes, container
    tpl = props.get("template") or {}
    rev_suffix = tpl.get("revisionSuffix", "")
    if not isinstance(rev_suffix, str) or not _REV_SUFFIX_RE.match(rev_suffix):
        _err(f"template.revisionSuffix is invalid: {rev_suffix!r}")
    candidate_revision = f"{app_name}--{rev_suffix}" if app_name and rev_suffix else ""
    if candidate_revision and candidate_revision == baseline_revision:
        _err("Candidate revision must differ from baseline_revision.")

    scale = tpl.get("scale") or {}
    if scale.get("minReplicas") != 1 or scale.get("maxReplicas") != 1:
        _err("template.scale must set minReplicas=1 and maxReplicas=1.")

    # Volumes
    volumes = tpl.get("volumes") or []
    azure_file_volumes: set[str] = set()
    if not isinstance(volumes, list) or not volumes:
        _err("template.volumes must define at least one read-only AzureFile volume.")
    else:
        for vol in volumes:
            if not isinstance(vol, dict):
                _err("Volume entry must be an object.")
                continue
            vname = vol.get("name", "")
            if vol.get("storageType") != "AzureFile":
                _err(f"Volume {vname!r} storageType must be 'AzureFile'.")
            if not vol.get("storageName"):
                _err(f"Volume {vname!r} must specify environment storageName.")
            mopts = {o.strip() for o in str(vol.get("mountOptions", "")).split(",") if o.strip()}
            if "ro" not in mopts or "rw" in mopts:
                _err(f"Volume {vname!r} mountOptions must include 'ro' and exclude 'rw'.")
            azure_file_volumes.add(vname)

    containers = tpl.get("containers") or []
    candidate_image = ""
    if not isinstance(containers, list) or len(containers) != 1:
        _err("template.containers must contain exactly 1 container.")
    else:
        c = containers[0]
        candidate_image = str(c.get("image", ""))
        if "kamida777/ats_system" in candidate_image.lower():
            _err("Container image must not use legacy kamida777/ats_system.")
        if ":latest" in candidate_image.lower():
            _err("Container image must not use ':latest'.")
        if not _IMAGE_DIGEST_RE.match(candidate_image):
            _err("Container image must be a private registry image pinned by @sha256:<64-hex>.")

        res = c.get("resources") or {}
        if res.get("cpu") not in (2, 2.0) or res.get("memory") != "4Gi":
            _err("Container resources must be cpu=2.0 and memory='4Gi'.")

        # Env checks
        env_map: Dict[str, Dict[str, Any]] = {}
        for item in c.get("env") or []:
            if not isinstance(item, dict) or not item.get("name"):
                _err("Each env entry must be an object with 'name'.")
                continue
            name = item["name"]
            if name in env_map:
                _err(f"Duplicate env var: {name!r}")
            env_map[name] = item

        for forbidden in sorted(LEGACY_ENV_FORBIDDEN):
            if forbidden in env_map:
                _err(f"Forbidden legacy/unsafe env var present: {forbidden}")

        expected_vals = {
            "TRIADRANK_ENV": "production",
            "MODEL_DEVICE": "cpu",
            "UVICORN_WORKERS": "1",
            "HF_HOME": "/opt/hf-cache",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "OTEL_EXPORTER_MODE": "none",
        }
        for key, want in expected_vals.items():
            entry = env_map.get(key)
            if not entry or entry.get("value") != want:
                _err(f"Env var {key} must have value {want!r}.")

        hub_entry = env_map.get("HF_HUB_CACHE")
        if not hub_entry or hub_entry.get("value") not in ("/opt/hf-cache/hub", "/opt/hf-cache"):
            _err("Env var HF_HUB_CACHE must be '/opt/hf-cache/hub' or '/opt/hf-cache'.")

        for sec_env in ("TRIADRANK_API_KEY", "EXPECTED_SKILL_DB_SHA256"):
            entry = env_map.get(sec_env)
            if not entry:
                _err(f"Missing required secret-backed env var: {sec_env}")
            elif "value" in entry:
                _err(f"Env var {sec_env} must use secretRef, never plaintext value.")
            elif entry.get("secretRef") not in declared_secrets:
                _err(f"Env var {sec_env} secretRef does not match any declared Key Vault secret.")

        cors_entry = env_map.get("TRIADRANK_CORS_ORIGINS")
        if not cors_entry or not isinstance(cors_entry.get("value"), str) or not cors_entry["value"].strip():
            _err("Missing required explicit TRIADRANK_CORS_ORIGINS env var.")
        else:
            origins = [o.strip() for o in cors_entry["value"].split(",") if o.strip()]
            if not origins:
                _err("TRIADRANK_CORS_ORIGINS must contain at least one explicit HTTPS origin.")
            for origin in origins:
                oerr = _validate_https_cors_origin(origin)
                if oerr:
                    _err(oerr)

        # Volume mount checks (no /app/data shadowing, no invalid readOnly key, no single-file subPath)
        seen_mounts: Dict[str, str] = {}
        for vm in c.get("volumeMounts") or []:
            if not isinstance(vm, dict):
                _err("Each volumeMount entry must be an object.")
                continue
            if "readOnly" in vm:
                _err(
                    "volumeMounts must NOT set 'readOnly' (unsupported in Microsoft.App/containerApps "
                    "VolumeMount schema; enforce read-only via storage accessMode ReadOnly + volume mountOptions 'ro')."
                )
            vname = vm.get("volumeName", "")
            mpath = str(vm.get("mountPath", "")).rstrip("/") or "/"
            sub = vm.get("subPath", "")
            if vname not in azure_file_volumes:
                _err(f"volumeMount references unknown/non-AzureFile volume: {vname!r}")
            if mpath in FORBIDDEN_MOUNT_TARGETS:
                _err(f"volumeMount at {mpath!r} would shadow container source under /app/data or /app.")
            if not sub or not isinstance(sub, str):
                _err(f"volumeMount for {mpath!r} must specify a directory subPath.")
            else:
                try:
                    _validate_subpath(sub, f"volumeMount({mpath}).subPath")
                except SpecError as exc:
                    _err(str(exc))
            if mpath in seen_mounts:
                _err(f"Duplicate volumeMount mountPath: {mpath!r}")
            seen_mounts[mpath] = vname

        for req_path in REQUIRED_MOUNT_PATHS.values():
            if req_path not in seen_mounts:
                _err(f"Missing required read-only mountPath: {req_path}")

        # Startup wrapper check
        cmd = c.get("command") or []
        args = c.get("args") or []
        joined = "\n".join(str(x) for x in args)
        if cmd != ["sh", "-eu", "-c"] or not args:
            _err("Container must use fail-closed startup wrapper command=['sh', '-eu', '-c'].")
        for token in (
            "/mnt/triadrank-data/skill_db.json",
            "/app/data/skill_db.json",
            "EXPECTED_SKILL_DB_SHA256",
            "ln -sfn",
            "data.loaders",
            "--workers 1",
        ):
            if token not in joined:
                _err(f"Startup wrapper missing required safeguard token: {token!r}")

        # Probes
        seen_probes: set[str] = set()
        for probe in c.get("probes") or []:
            _validate_probe(probe, seen_probes, errors)
        if seen_probes != {"Startup", "Readiness", "Liveness"}:
            _err(f"Container must define exactly Startup, Readiness, and Liveness probes (got {sorted(seen_probes)}).")

    # Ingress & traffic checks
    ingress = conf.get("ingress") or {}
    if ingress.get("external") is not True or ingress.get("targetPort") != 8000:
        _err("ingress must set external=true and targetPort=8000.")
    if ingress.get("allowInsecure") is True:
        _err("ingress.allowInsecure must be false (HTTPS only).")

    traffic = ingress.get("traffic")
    if not isinstance(traffic, list) or not traffic:
        _err("ingress.traffic must be a non-empty list.")
    else:
        weights: Dict[str, int] = {}
        total = 0
        for entry in traffic:
            if not isinstance(entry, dict):
                _err("Traffic rule must be an object.")
                continue
            if entry.get("latestRevision") is True:
                _err("Traffic rules must never use latestRevision=true; pin explicit revisionName.")
            rname = entry.get("revisionName")
            w = entry.get("weight")
            if not isinstance(rname, str) or not rname:
                _err("Traffic rule must specify explicit revisionName.")
                continue
            if not isinstance(w, int) or isinstance(w, bool) or not (0 <= w <= 100):
                _err(f"Traffic weight for {rname!r} must be an int in [0, 100] (got {w!r}).")
                continue
            if rname in weights:
                _err(f"Duplicate traffic rule for revision {rname!r}.")
            weights[rname] = w
            total += w

        if total != 100:
            _err(f"Traffic weights must sum to 100 (got {total}).")

        b_w = weights.get(baseline_revision, 0)
        c_w = weights.get(candidate_revision, 0)
        if stage == "staging":
            if b_w != 100 or c_w != 0:
                _err("staging traffic must route 100% to baseline_revision and 0% to candidate.")
        elif stage == "canary":
            if not (1 <= c_w <= 99) or (b_w + c_w != 100):
                _err("canary traffic must split 1..99% to candidate and remainder to baseline_revision.")
        elif stage == "promote":
            if c_w != 100 or b_w != 0:
                _err("promote traffic must route 100% to candidate and 0% to baseline_revision.")
        elif stage == "rollback":
            if b_w != 100 or c_w != 0:
                _err("rollback traffic must route 100% to baseline_revision and 0% to candidate.")

    # Approval gate for traffic shifts
    if stage in APPROVAL_REQUIRED_STAGES:
        if approval is None:
            _err(f"Stage '{stage}' requires an explicit approval record file.", EXIT_MISSING)
        else:
            for aerr in validate_approval_record(
                approval,
                stage=stage,
                candidate_revision=candidate_revision,
                candidate_image=candidate_image,
                expected_version=expected_version,
                max_age_hours=max_approval_age_hours,
                now_utc=now_utc,
            ):
                _err(f"Approval gate rejected: {aerr}", EXIT_POLICY)

    if errors and exit_code == EXIT_OK:
        exit_code = EXIT_POLICY

    return {
        "ok": len(errors) == 0,
        "stage": stage,
        "candidate_revision": candidate_revision,
        "baseline_revision": baseline_revision,
        "exit_code": exit_code,
        "errors": errors,
    }


def build_command_plan(cfg: Dict[str, Any]) -> str:
    """Return concrete operator commands (read-only text; never executed)."""
    n = validate_release_config(cfg)
    rg = n["resource_group"]
    app = n["app_name"]
    base = n["baseline_revision"]
    cand = n["candidate_revision"]
    label = n["staging_label"]
    w = n["canary_weight"]
    return "\n".join([
        "# Dry-run command plan ONLY — nothing was executed against Azure.",
        "# Prerequisites: ACR/private image pushed by digest, Azure Files share populated,",
        "# Key Vault secrets created, and managed identity RBAC assigned (see docs/phase5/azure.md).",
        "",
        "# 1. Snapshot current production state & pin 100% traffic to baseline in Multiple mode",
        f"az containerapp show --name {app} --resource-group {rg} > triadrank-pre-release.json",
        f"az containerapp revision set-mode --name {app} --resource-group {rg} --mode multiple",
        f"az containerapp ingress traffic set --name {app} --resource-group {rg} --revision-weight {base}=100",
        "",
        "# 2. Render & validate isolated staging revision spec (0% prod traffic)",
        "python deploy/azure/render_and_validate.py render --config deploy/azure/release_config.json --stage staging --output staging.yaml",
        f"python deploy/azure/render_and_validate.py validate --spec staging.yaml --stage staging --baseline-revision {base}",
        f"az containerapp update --name {app} --resource-group {rg} --yaml staging.yaml",
        f"az containerapp revision label add --name {app} --resource-group {rg} --revision {cand} --label {label}",
        "",
        "# 3. Verify staging label FQDN before requesting protected human approval",
        f"STAGING_FQDN=$(az containerapp show --name {app} --resource-group {rg} --query \"properties.configuration.ingress.traffic[?label=='{label}'].fqdn | [0]\" -o tsv)",
        'curl -sfS "https://${STAGING_FQDN}/health"',
        'curl -sfS "https://${STAGING_FQDN}/capabilities"',
        "",
        f"# 4. After protected human approval record (canary_approval.json): shift {w}% canary traffic",
        "python deploy/azure/render_and_validate.py render --config deploy/azure/release_config.json --stage canary --approval-file canary_approval.json --output canary.yaml",
        f"python deploy/azure/render_and_validate.py validate --spec canary.yaml --stage canary --baseline-revision {base} --approval-file canary_approval.json",
        f"az containerapp ingress traffic set --name {app} --resource-group {rg} --revision-weight {base}={100 - w} {cand}={w}",
        "",
        "# 5. After canary bake + separate protected human approval (promote_approval.json): shift 100% traffic",
        "python deploy/azure/render_and_validate.py render --config deploy/azure/release_config.json --stage promote --approval-file promote_approval.json --output promote.yaml",
        f"python deploy/azure/render_and_validate.py validate --spec promote.yaml --stage promote --baseline-revision {base} --approval-file promote_approval.json",
        f"az containerapp ingress traffic set --name {app} --resource-group {rg} --revision-weight {cand}=100 {base}=0",
        "",
        "# Instant rollback (keeps Multiple mode; no candidate approval gate required)",
        "python deploy/azure/render_and_validate.py render --config deploy/azure/release_config.json --stage rollback --output rollback.yaml",
        f"az containerapp ingress traffic set --name {app} --resource-group {rg} --revision-weight {base}=100 {cand}=0",
        "",
    ])


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Offline Azure Container Apps v2.0.0 renderer and validator.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_render = sub.add_parser("render", help="Render a validated stage YAML spec (offline).")
    p_render.add_argument("--config", type=Path, required=True)
    p_render.add_argument("--stage", choices=STAGES, required=True)
    p_render.add_argument("--approval-file", type=Path, default=None)
    p_render.add_argument("--output", type=Path, default=None)

    p_val = sub.add_parser("validate", help="Validate an existing rendered YAML spec (offline).")
    p_val.add_argument("--spec", type=Path, required=True)
    p_val.add_argument("--stage", choices=STAGES, required=True)
    p_val.add_argument("--baseline-revision", type=str, required=True)
    p_val.add_argument("--expected-version", type=str, default="2.0.0")
    p_val.add_argument("--approval-file", type=Path, default=None)
    p_val.add_argument("--max-approval-age-hours", type=float, default=24.0)

    p_plan = sub.add_parser("plan", help="Print dry-run operator Azure CLI checklist (never executes).")
    p_plan.add_argument("--config", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "render":
            cfg = _load_json(args.config, label="config")
            approval = _load_json(args.approval_file, label="approval") if args.approval_file else None
            spec = render_spec(cfg, stage=args.stage, approval=approval)
            rendered = yaml.safe_dump(spec, sort_keys=False, default_flow_style=False)
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_bytes(rendered.encode("utf-8"))
            else:
                sys.stdout.write(rendered)
            return EXIT_OK

        if args.cmd == "validate":
            spec = _load_yaml(args.spec)
            approval = _load_json(args.approval_file, label="approval") if args.approval_file else None
            report = validate_rendered_spec(
                spec,
                stage=args.stage,
                baseline_revision=args.baseline_revision,
                expected_version=args.expected_version,
                approval=approval,
                max_approval_age_hours=args.max_approval_age_hours,
            )
            print(json.dumps(report, indent=2))
            return int(report["exit_code"])

        if args.cmd == "plan":
            cfg = _load_json(args.config, label="config")
            sys.stdout.write(build_command_plan(cfg))
            return EXIT_OK

        raise SpecError(f"Unknown command: {args.cmd!r}", EXIT_MALFORMED)
    except SpecError as exc:
        print(json.dumps({"ok": False, "exit_code": exc.exit_code, "error": str(exc)}, indent=2), file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
