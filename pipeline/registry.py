"""Versioned local model registry with artifact/config fingerprints & integrity checks.

Local unregistered development setups continue to work: this module is purely
opt-in at runtime and never blocks dev startup when no manifest is configured.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

REGISTRY_SCHEMA_VERSION = "1.0.0"
VALID_ROLES = ("cross_encoder", "category_encoder", "extractor")
VALID_EVIDENCE_TYPES = ("synthetic", "measured", "human")
VALID_APPROVAL_STATUSES = ("unreviewed", "pending_human_review", "rejected", "approved_human")
VALID_SHA256_MODES = ("raw", "lf_normalized")
_SYNTHETIC_MARKERS = ("synthetic", "authored", "mock", "dummy", "fake")
_NON_HUMAN_APPROVER_MARKERS = ("synthetic", "authored", "mock", "dummy", "fake", "bot", "automated", "auto-approve", "github-actions", "ci-bot")
_MAX_FUTURE_SKEW_DAYS = 1.0 / 24.0  # 1 hour


def _default_app_version() -> str:
    version_file = Path(__file__).resolve().parent.parent / "VERSION"
    try:
        val = version_file.read_text(encoding="utf-8").strip()
        if val:
            return val
    except OSError:
        pass
    return "2.0.0"


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is not allowed: {token}")


def _is_strict_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _is_hex_string(value: Any, length: int) -> bool:
    if not isinstance(value, str) or len(value) != length:
        return False
    return all(ch in "0123456789abcdef" for ch in value)


def _is_safe_relative_posix(raw: Any) -> bool:
    if not isinstance(raw, str) or not raw.strip() or raw != raw.strip():
        return False
    if raw.startswith(("/", "\\")) or ":" in raw.split("/", 1)[0]:
        return False
    parts = raw.replace("\\", "/").split("/")
    return ".." not in parts


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_sha256_lf_normalized(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 of a text/JSON file with CRLF normalized to LF.

    Handles ``\\r\\n`` sequences split across chunk boundaries so digests match
    identically across Windows CRLF and Linux/Git LF checkouts. Never use for
    binary model weights or PDFs.
    """
    digest = hashlib.sha256()
    pending_cr = False
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            if pending_cr:
                chunk = b"\r" + chunk
                pending_cr = False
            if chunk.endswith(b"\r"):
                pending_cr = True
                chunk = chunk[:-1]
            digest.update(chunk.replace(b"\r\n", b"\n"))
    if pending_cr:
        digest.update(b"\r")
    return digest.hexdigest()


def normalize_rel_posix(raw: str) -> str:
    """Normalize a relative POSIX path, collapsing '.', and duplicate slashes."""
    import posixpath

    cleaned = str(raw or "").replace("\\", "/").strip()
    if not cleaned:
        return ""
    norm = posixpath.normpath(cleaned)
    return "" if norm == "." else norm


def compute_partial_sha256_16(path: Path, sample_bytes: int = 2 * 1024 * 1024) -> str:
    """Match Phase 2 partial fingerprint format (first 2 MiB + last 2 MiB if > 4 MiB + size)."""
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        digest.update(fh.read(sample_bytes))
        if size > sample_bytes * 2:
            fh.seek(size - sample_bytes)
            digest.update(fh.read(sample_bytes))
    digest.update(str(size).encode("utf-8"))
    return digest.hexdigest()[:16]


def build_config_fingerprint(cfg: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Build deterministic config snapshot & SHA-256 fingerprint for scoring/models."""
    inf = cfg.get("inference", {}) or {}
    models = cfg.get("models", {}) or {}
    snapshot = {
        "scoring_mode": inf.get("scoring", {}).get("mode", "weighted"),
        "scoring_weights": inf.get("scoring", {}).get("weights", {}),
        "retrieval_k": inf.get("retrieval_k"),
        "top_k": inf.get("top_k"),
        "batch_size": inf.get("batch_size"),
        "category_mismatch_penalty": cfg.get("penalties", {}).get("category_mismatch"),
        "num_categories": len((cfg.get("categories") or {}).get("id_to_name", {})),
        "tier3": {
            "use_skill_overlap": inf.get("tier3", {}).get("use_skill_overlap"),
            "skill_weight": inf.get("tier3", {}).get("skill_weight"),
            "keyword_weight": inf.get("tier3", {}).get("keyword_weight"),
            "skill_extractor_mode": inf.get("tier3", {}).get("skill_extractor_mode"),
            "use_gliner": inf.get("tier3", {}).get("use_gliner"),
        },
        "models": {
            "cross_encoder": {
                "pretrained_model": models.get("cross_encoder", {}).get("pretrained_model"),
                "max_seq_length": models.get("cross_encoder", {}).get("max_seq_length"),
                "num_classes": models.get("cross_encoder", {}).get("num_classes"),
                "save_path": models.get("cross_encoder", {}).get("save_path"),
            },
            "category_encoder": {
                "pretrained_model": models.get("category_encoder", {}).get("pretrained_model"),
                "max_seq_length": models.get("category_encoder", {}).get("max_seq_length"),
                "num_classes": models.get("category_encoder", {}).get("num_classes"),
                "save_path": models.get("category_encoder", {}).get("save_path"),
            },
            "extractor": {
                "spacy_model": models.get("extractor", {}).get("spacy_model"),
            },
        },
    }
    encoded = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), snapshot


def _parse_iso_utc(raw: Any) -> Optional[datetime]:
    if not isinstance(raw, str) or not raw.strip() or raw != raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        return None
    return dt.astimezone(timezone.utc)


def _python_minor() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def _torch_major_minor() -> str:
    try:
        import torch

        parts = torch.__version__.split("+")[0].split(".")
        return ".".join(parts[:2])
    except Exception:
        return "unknown"


def _transformers_version() -> str:
    try:
        import transformers

        return transformers.__version__
    except Exception:
        return "unknown"


def create_registry_manifest(
    project_root: Path,
    cfg: Dict[str, Any],
    *,
    version: Optional[str] = None,
    quality_evidence: Optional[List[Dict[str, Any]]] = None,
    include_full_sha256: bool = True,
) -> Dict[str, Any]:
    """Generate a reproducible local model registry manifest from actual disk artifacts."""
    resolved_version = version if version is not None else _default_app_version()
    cfg_fp, cfg_snapshot = build_config_fingerprint(cfg)
    now_iso = datetime.now(timezone.utc).isoformat()
    py_minor = _python_minor()
    torch_mm = _torch_major_minor()
    tf_ver = _transformers_version()

    models_entries: List[Dict[str, Any]] = []
    for role in ("cross_encoder", "category_encoder"):
        rel = cfg["models"][role]["save_path"]
        p = (project_root / rel).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint for '{role}' not found at {rel}")
        stat = p.stat()
        entry: Dict[str, Any] = {
            "model_id": f"triadrank-{role}",
            "role": role,
            "version": resolved_version,
            "artifact_path": str(Path(rel).as_posix()),
            "size_bytes": int(stat.st_size),
            "partial_sha256_16": compute_partial_sha256_16(p),
            "sha256": compute_sha256(p) if include_full_sha256 else None,
            "mtime_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            "pretrained_model": cfg["models"][role].get("pretrained_model"),
            "max_seq_length": cfg["models"][role].get("max_seq_length"),
            "num_classes": cfg["models"][role].get("num_classes"),
        }
        models_entries.append(entry)

    # Extractor skill database artifact fingerprint (data/skill_db.json)
    skill_db_rel = "data/skill_db.json"
    skill_db_path = (project_root / skill_db_rel).resolve()
    if skill_db_path.is_file():
        sdb_stat = skill_db_path.stat()
        models_entries.append({
            "model_id": "triadrank-extractor-skill-trie",
            "role": "extractor",
            "version": resolved_version,
            "artifact_path": skill_db_rel,
            "size_bytes": int(sdb_stat.st_size),
            "partial_sha256_16": compute_partial_sha256_16(skill_db_path),
            "sha256": compute_sha256(skill_db_path) if include_full_sha256 else None,
            "mtime_utc": datetime.fromtimestamp(sdb_stat.st_mtime, tz=timezone.utc).isoformat(),
            "spacy_model": cfg["models"]["extractor"].get("spacy_model"),
            "skill_extractor_mode": cfg.get("inference", {}).get("tier3", {}).get("skill_extractor_mode"),
        })

    return {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "registry_id": f"triadrank-local-{resolved_version}",
        "generated_at_utc": now_iso,
        "api_version": resolved_version,
        "config_fingerprint_sha256": cfg_fp,
        "config_snapshot": cfg_snapshot,
        "compatibility": {
            "python_minor": py_minor,
            "torch_major_minor": torch_mm,
            "transformers_version": tf_ver,
            "label_space_count": cfg_snapshot["num_categories"],
            "device_tested": "cpu",
        },
        "models": models_entries,
        "quality_evidence": list(quality_evidence or []),
        "approval_status": "pending_human_review",
        "approval_note": "No human release approval recorded. Automated gates do not substitute for human review.",
        "contains_private_data": False,
    }


def validate_registry_manifest(
    manifest: Any,
    project_root: Path,
    cfg: Optional[Dict[str, Any]] = None,
    *,
    verify_full_sha256: bool = True,
    max_age_days: Optional[float] = 90.0,
    now_utc: Optional[datetime] = None,
    check_runtime_compat: bool = True,
    require_human_approval: bool = False,
) -> Dict[str, Any]:
    """Validate registry schema, integrity, fingerprints, freshness, and compatibility.

    Returns a structured report with ``ok``, ``failure_category`` (None | malformed |
    missing | integrity | stale), ``errors``, ``warnings``, and ``evidence_summary``.
    """
    errors: List[str] = []
    warnings: List[str] = []
    failure_category: Optional[str] = None

    def _fail(cat: str, msg: str) -> None:
        nonlocal failure_category
        errors.append(msg)
        # Keep highest-specificity/first failure category deterministic
        priority = {"malformed": 1, "missing": 2, "integrity": 3, "stale": 4}
        if failure_category is None or priority.get(cat, 9) < priority.get(failure_category, 9):
            failure_category = cat

    if not isinstance(manifest, dict):
        return {
            "ok": False,
            "failure_category": "malformed",
            "errors": ["Registry manifest must be a JSON object."],
            "warnings": [],
            "evidence_summary": {"synthetic": 0, "measured": 0, "human": 0},
            "models_by_role": {},
        }

    if max_age_days is not None and (not _is_finite_number(max_age_days) or float(max_age_days) <= 0.0):
        _fail("malformed", f"Invalid max_age_days: {max_age_days!r} (must be finite and > 0).")

    if "contains_private_data" in manifest:
        cpd = manifest.get("contains_private_data")
        if not _is_strict_bool(cpd):
            _fail("malformed", "Registry 'contains_private_data' must be a strict boolean.")
        elif cpd is True:
            _fail("integrity", "Registry manifest claims contains_private_data=true.")

    schema_ver = manifest.get("schema_version")
    if schema_ver != REGISTRY_SCHEMA_VERSION:
        _fail("malformed", f"Unsupported registry schema_version: {schema_ver!r} (expected {REGISTRY_SCHEMA_VERSION!r}).")

    models = manifest.get("models")
    if not isinstance(models, list) or not models:
        _fail("malformed", "Registry 'models' must be a non-empty list.")
        models = []

    ref_now = now_utc or datetime.now(timezone.utc)
    gen_dt = _parse_iso_utc(manifest.get("generated_at_utc"))
    if gen_dt is None:
        _fail("malformed", "Missing or invalid timezone-aware 'generated_at_utc' timestamp.")
    elif max_age_days is not None and _is_finite_number(max_age_days) and float(max_age_days) > 0.0:
        age_days = (ref_now - gen_dt).total_seconds() / 86400.0
        if age_days < -_MAX_FUTURE_SKEW_DAYS:
            _fail("malformed", f"Registry timestamp is in the future ({age_days:.2f} days).")
        elif age_days > float(max_age_days):
            _fail("stale", f"Registry manifest is stale ({age_days:.1f} days > max {float(max_age_days):.1f} days).")

    seen_roles = set()
    models_by_role: Dict[str, Dict[str, Any]] = {}
    for idx, entry in enumerate(models):
        if not isinstance(entry, dict):
            _fail("malformed", f"Model entry [{idx}] must be an object.")
            continue
        role = entry.get("role")
        if role not in VALID_ROLES:
            _fail("malformed", f"Model entry [{idx}] has invalid role {role!r}.")
            continue
        if role in seen_roles:
            _fail("malformed", f"Duplicate model entry for role {role!r}.")
        seen_roles.add(role)

        model_id = entry.get("model_id")
        if not isinstance(model_id, str) or not model_id.strip():
            _fail("malformed", f"Model '{role}' missing non-empty 'model_id'.")
        version = entry.get("version")
        if not isinstance(version, str) or not version.strip():
            _fail("malformed", f"Model '{role}' missing non-empty 'version'.")

        if "mtime_utc" in entry and entry.get("mtime_utc") is not None:
            mtime_dt = _parse_iso_utc(entry.get("mtime_utc"))
            if mtime_dt is None:
                _fail("malformed", f"Model '{role}' has invalid 'mtime_utc' timestamp.")
            elif (ref_now - mtime_dt).total_seconds() / 86400.0 < -_MAX_FUTURE_SKEW_DAYS:
                _fail("malformed", f"Model '{role}' mtime_utc is in the future.")

        rel = entry.get("artifact_path")
        if not isinstance(rel, str) or not rel.strip():
            _fail("malformed", f"Model '{role}' missing 'artifact_path'.")
            continue
        if Path(rel).is_absolute():
            _fail("integrity", f"Model '{role}' artifact_path must be relative: {rel!r}.")
            continue
        # Prevent path traversal outside project_root
        art_path = (project_root / rel).resolve()
        try:
            art_path.relative_to(project_root.resolve())
        except ValueError:
            _fail("integrity", f"Model '{role}' artifact_path escapes project root: {rel!r}.")
            continue

        if not art_path.is_file():
            _fail("missing", f"Model '{role}' artifact missing: {rel}")
            continue

        actual_size = art_path.stat().st_size
        expected_size = entry.get("size_bytes")
        if not _is_strict_int(expected_size) or expected_size < 0 or expected_size != actual_size:
            _fail(
                "integrity",
                f"Model '{role}' size mismatch: expected {expected_size!r}, actual {actual_size}.",
            )
            continue

        expected_partial = entry.get("partial_sha256_16")
        if not _is_hex_string(expected_partial, 16):
            _fail("malformed", f"Model '{role}' missing valid 16-char lowercase hex 'partial_sha256_16'.")
            continue
        actual_partial = compute_partial_sha256_16(art_path)
        if actual_partial != expected_partial:
            _fail(
                "integrity",
                f"Model '{role}' partial_sha256_16 mismatch: expected {expected_partial}, actual {actual_partial}.",
            )

        expected_sha = entry.get("sha256")
        actual_sha: Optional[str] = None
        if verify_full_sha256:
            if not _is_hex_string(expected_sha, 64):
                _fail("integrity", f"Model '{role}' missing valid 64-char lowercase hex 'sha256' digest.")
            else:
                actual_sha = compute_sha256(art_path)
                if actual_sha != expected_sha:
                    _fail("integrity", f"Model '{role}' SHA-256 mismatch.")
        elif expected_sha is not None and not _is_hex_string(expected_sha, 64):
            _fail("malformed", f"Model '{role}' has malformed 'sha256' digest.")

        # Model metadata consistency against config when present
        if cfg is not None:
            models_cfg = cfg.get("models") or {}
            if role in ("cross_encoder", "category_encoder"):
                role_cfg = models_cfg.get(role) or {}
                cfg_save = role_cfg.get("save_path")
                if isinstance(cfg_save, str) and Path(rel).as_posix() != Path(cfg_save).as_posix():
                    _fail(
                        "integrity",
                        f"Model '{role}' artifact_path mismatch: registry={rel!r}, config={cfg_save!r}.",
                    )
                if "pretrained_model" in entry and entry.get("pretrained_model") != role_cfg.get("pretrained_model"):
                    _fail(
                        "integrity",
                        f"Model '{role}' pretrained_model mismatch against config.",
                    )
                if "max_seq_length" in entry:
                    if not _is_strict_int(entry.get("max_seq_length")) or entry.get("max_seq_length") != role_cfg.get("max_seq_length"):
                        _fail("integrity", f"Model '{role}' max_seq_length mismatch against config.")
                if "num_classes" in entry:
                    if not _is_strict_int(entry.get("num_classes")) or entry.get("num_classes") != role_cfg.get("num_classes"):
                        _fail("integrity", f"Model '{role}' num_classes mismatch against config.")
            elif role == "extractor":
                ext_cfg = models_cfg.get("extractor") or {}
                if "spacy_model" in entry and entry.get("spacy_model") != ext_cfg.get("spacy_model"):
                    _fail("integrity", "Model 'extractor' spacy_model mismatch against config.")
                if "skill_extractor_mode" in entry:
                    cfg_mode = ((cfg.get("inference") or {}).get("tier3") or {}).get("skill_extractor_mode")
                    if entry.get("skill_extractor_mode") != cfg_mode:
                        _fail("integrity", "Model 'extractor' skill_extractor_mode mismatch against config.")

        models_by_role[role] = {
            "model_id": model_id,
            "version": version,
            "artifact_path": Path(rel).as_posix(),
            "size_bytes": actual_size,
            "partial_sha256_16": actual_partial,
            "sha256": actual_sha if actual_sha is not None else expected_sha,
        }

    for req_role in ("cross_encoder", "category_encoder"):
        if req_role not in seen_roles:
            _fail("missing", f"Required model role '{req_role}' absent from registry.")

    # Config fingerprint & snapshot check
    if cfg is not None:
        actual_cfg_fp, actual_cfg_snap = build_config_fingerprint(cfg)
        expected_cfg_fp = manifest.get("config_fingerprint_sha256")
        if not _is_hex_string(expected_cfg_fp, 64):
            _fail("malformed", "Registry missing valid 64-char hex 'config_fingerprint_sha256'.")
        elif expected_cfg_fp != actual_cfg_fp:
            _fail(
                "integrity",
                f"Config fingerprint drift: registry={expected_cfg_fp[:12]} actual={actual_cfg_fp[:12]}.",
            )
        if "config_snapshot" in manifest:
            reg_snap = manifest.get("config_snapshot")
            if not isinstance(reg_snap, dict):
                _fail("malformed", "Registry 'config_snapshot' must be a JSON object.")
            elif reg_snap != actual_cfg_snap:
                _fail("integrity", "Registry 'config_snapshot' does not match active config.")
        compat = manifest.get("compatibility")
        if not isinstance(compat, dict):
            _fail("malformed", "Registry 'compatibility' must be a JSON object.")
        else:
            label_count = compat.get("label_space_count")
            if not _is_strict_int(label_count) or label_count != actual_cfg_snap["num_categories"]:
                _fail(
                    "integrity",
                    f"Label space count mismatch: registry={label_count!r} config={actual_cfg_snap['num_categories']}.",
                )

    # Runtime compatibility checks (minor/major warnings or mismatches)
    if check_runtime_compat:
        compat = manifest.get("compatibility") if isinstance(manifest.get("compatibility"), dict) else {}
        if compat.get("python_minor") and compat["python_minor"] != _python_minor():
            warnings.append(
                f"Python minor version differs (registry={compat['python_minor']}, runtime={_python_minor()})."
            )
        if compat.get("torch_major_minor") and compat["torch_major_minor"] != _torch_major_minor():
            warnings.append(
                f"PyTorch version differs (registry={compat['torch_major_minor']}, runtime={_torch_major_minor()})."
            )

    # Evidence provenance validation & honesty check
    evidence_summary = {"synthetic": 0, "measured": 0, "human": 0}
    quality_evidence = manifest.get("quality_evidence")
    if quality_evidence is None:
        quality_evidence = []
    if not isinstance(quality_evidence, list):
        _fail("malformed", "'quality_evidence' must be a list.")
    else:
        bounded_unit_metrics = ("ndcg_at_5", "recall_at_5", "pairwise_accuracy", "hard_negative_topk_rate")
        nonneg_metrics = ("total_mean_ms", "total_p95_ms")
        for idx, ev in enumerate(quality_evidence):
            if not isinstance(ev, dict):
                _fail("malformed", f"quality_evidence[{idx}] must be an object.")
                continue
            ev_id = ev.get("evidence_id")
            if not isinstance(ev_id, str) or not ev_id.strip():
                _fail("malformed", f"quality_evidence[{idx}] missing non-empty 'evidence_id'.")
                continue
            ev_type = ev.get("evidence_type")
            if ev_type not in VALID_EVIDENCE_TYPES:
                _fail("malformed", f"quality_evidence[{idx}] invalid evidence_type {ev_type!r}.")
                continue
            if "is_human_judgment" not in ev or not _is_strict_bool(ev.get("is_human_judgment")):
                _fail("malformed", f"quality_evidence[{idx}] 'is_human_judgment' must be a strict boolean.")
                continue
            is_human = ev["is_human_judgment"]
            if ev_type == "human" and is_human is not True:
                _fail("integrity", f"quality_evidence[{idx}] claims 'human' without is_human_judgment=true.")
                continue
            if ev_type in ("synthetic", "measured") and is_human is True:
                _fail("integrity", f"quality_evidence[{idx}] contradicts itself: {ev_type!r} with is_human_judgment=true.")
                continue

            if "source_artifact" in ev and ev.get("source_artifact") is not None:
                if not _is_safe_relative_posix(ev.get("source_artifact")):
                    _fail("integrity", f"quality_evidence[{idx}] has unsafe 'source_artifact'.")
                    continue
            if "source_sha256" in ev and ev.get("source_sha256") is not None:
                if not _is_hex_string(ev.get("source_sha256"), 64):
                    _fail("malformed", f"quality_evidence[{idx}] has invalid 'source_sha256'.")
                    continue
            src_sha_mode = ev.get("source_sha256_mode")
            if "source_sha256_mode" in ev and src_sha_mode is not None:
                if src_sha_mode not in VALID_SHA256_MODES:
                    _fail(
                        "malformed",
                        f"quality_evidence[{idx}] has invalid 'source_sha256_mode': {src_sha_mode!r}.",
                    )
                    continue
            if (ev.get("source_artifact") is not None) != (ev.get("source_sha256") is not None):
                _fail(
                    "malformed",
                    f"quality_evidence[{idx}] must specify both 'source_artifact' and 'source_sha256' together.",
                )
                continue
            if require_human_approval and ev_type == "human" and not ev.get("source_sha256"):
                _fail(
                    "integrity",
                    f"quality_evidence[{idx}] human evidence must be digest-bound with 'source_artifact' and 'source_sha256'.",
                )
                continue

            src_art_val = ev.get("source_artifact")
            src_sha_val = ev.get("source_sha256")
            if src_art_val is not None and src_sha_val is not None:
                src_path = (project_root / normalize_rel_posix(src_art_val)).resolve()
                try:
                    src_path.relative_to(project_root.resolve())
                except ValueError:
                    _fail("integrity", f"quality_evidence[{idx}] source_artifact escapes project root.")
                    continue
                must_verify_src = (require_human_approval and ev_type == "human") or (
                    verify_full_sha256 and src_path.is_file()
                )
                if require_human_approval and ev_type == "human" and not src_path.is_file():
                    _fail(
                        "missing",
                        f"quality_evidence[{idx}] human source_artifact missing: {normalize_rel_posix(src_art_val)}",
                    )
                    continue
                if must_verify_src:
                    effective_mode = src_sha_mode if src_sha_mode is not None else "raw"
                    actual_src_sha = (
                        compute_sha256_lf_normalized(src_path)
                        if effective_mode == "lf_normalized"
                        else compute_sha256(src_path)
                    )
                    if actual_src_sha != src_sha_val:
                        _fail(
                            "integrity",
                            f"quality_evidence[{idx}] source_sha256 mismatch for {normalize_rel_posix(src_art_val)} (mode={effective_mode}).",
                        )
                        continue

            if "generated_at_utc" in ev and ev.get("generated_at_utc") is not None:
                ev_dt = _parse_iso_utc(ev.get("generated_at_utc"))
                if ev_dt is None:
                    _fail("malformed", f"quality_evidence[{idx}] has invalid 'generated_at_utc' timestamp.")
                    continue
                if max_age_days is not None and _is_finite_number(max_age_days) and float(max_age_days) > 0.0:
                    ev_age = (ref_now - ev_dt).total_seconds() / 86400.0
                    if ev_age < -_MAX_FUTURE_SKEW_DAYS:
                        _fail("malformed", f"quality_evidence[{idx}] timestamp is in the future ({ev_age:.2f} days).")
                        continue
                    if ev_age > float(max_age_days):
                        _fail("stale", f"quality_evidence[{idx}] is stale ({ev_age:.1f}d > max {float(max_age_days):.1f}d).")
                        continue

            if ev_type == "human":
                haystack = " ".join([
                    str(ev_id),
                    str(ev.get("source_artifact") or ""),
                    str(ev.get("note") or ""),
                ]).casefold()
                if any(marker in haystack for marker in _SYNTHETIC_MARKERS):
                    _fail(
                        "integrity",
                        f"quality_evidence[{idx}] claims 'human' but metadata references synthetic/non-human source.",
                    )
                    continue

            summary_metrics = ev.get("summary_metrics")
            if summary_metrics is not None:
                if not isinstance(summary_metrics, dict):
                    _fail("malformed", f"quality_evidence[{idx}].summary_metrics must be an object.")
                    continue
                bad_metric = False
                for m_key, m_val in summary_metrics.items():
                    if m_val is None or isinstance(m_val, str):
                        continue
                    if isinstance(m_val, bool):
                        continue
                    if not _is_finite_number(m_val):
                        _fail("malformed", f"quality_evidence[{idx}].summary_metrics.{m_key} is non-finite.")
                        bad_metric = True
                        break
                    if m_key in bounded_unit_metrics and not (0.0 <= float(m_val) <= 1.0):
                        _fail("malformed", f"quality_evidence[{idx}].summary_metrics.{m_key}={m_val} outside [0, 1].")
                        bad_metric = True
                        break
                    if m_key in nonneg_metrics and float(m_val) < 0.0:
                        _fail("malformed", f"quality_evidence[{idx}].summary_metrics.{m_key}={m_val} < 0.")
                        bad_metric = True
                        break
                    if m_key == "n_queries" and (not _is_strict_int(m_val) or m_val < 1):
                        _fail("malformed", f"quality_evidence[{idx}].summary_metrics.n_queries={m_val!r} must be int >= 1.")
                        bad_metric = True
                        break
                if bad_metric:
                    continue

            evidence_summary[ev_type] += 1

    approval = manifest.get("approval_status", "unreviewed")
    if approval not in VALID_APPROVAL_STATUSES:
        _fail("malformed", f"Invalid approval_status {approval!r}.")
    if approval == "approved_human":
        if evidence_summary["human"] == 0:
            _fail("integrity", "Registry claims approval_status='approved_human' without any valid human quality evidence.")
        approval_note = str(manifest.get("approval_note") or "").casefold()
        if "no human release approval" in approval_note or "does not grant human release approval" in approval_note:
            _fail("integrity", "Registry approval_status='approved_human' contradicts approval_note.")
        approved_by = manifest.get("approved_by")
        if approved_by is not None:
            if not isinstance(approved_by, str) or not approved_by.strip():
                _fail("malformed", "Registry 'approved_by' must be a non-empty string when present.")
            elif any(marker in approved_by.casefold() for marker in _NON_HUMAN_APPROVER_MARKERS):
                _fail("integrity", f"Registry 'approved_by' ({approved_by!r}) indicates automated/non-human approval.")
        elif require_human_approval:
            _fail("integrity", "Strict human approval requires non-empty 'approved_by' reviewer identity.")
        approved_at = manifest.get("approved_at_utc")
        if approved_at is not None:
            app_dt = _parse_iso_utc(approved_at)
            if app_dt is None:
                _fail("malformed", "Registry 'approved_at_utc' must be a valid timezone-aware ISO-8601 UTC timestamp.")
            else:
                app_age = (ref_now - app_dt).total_seconds() / 86400.0
                if app_age < -_MAX_FUTURE_SKEW_DAYS:
                    _fail("malformed", f"Registry 'approved_at_utc' is in the future ({app_age:.2f} days).")
                elif max_age_days is not None and _is_finite_number(max_age_days) and float(max_age_days) > 0.0 and app_age > float(max_age_days):
                    _fail("stale", f"Registry human approval is stale ({app_age:.1f}d > max {float(max_age_days):.1f}d).")
        elif require_human_approval:
            _fail("integrity", "Strict human approval requires timezone-aware 'approved_at_utc'.")
    elif require_human_approval:
        _fail("integrity", f"Strict human approval required, but approval_status={approval!r}.")

    if evidence_summary["human"] == 0:
        warnings.append("No human quality judgments registered (automated/synthetic evidence only).")

    return {
        "ok": len(errors) == 0,
        "failure_category": failure_category,
        "errors": errors,
        "warnings": warnings,
        "evidence_summary": evidence_summary,
        "approval_status": approval,
        "models_checked": len(models),
        "models_by_role": models_by_role,
    }


def load_registry_summary(path: Path) -> Optional[Dict[str, Any]]:
    """Read-only compact summary for runtime diagnostics (no raw text/paths leakage)."""
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
        if not isinstance(raw, dict):
            return None
        return {
            "registry_id": raw.get("registry_id"),
            "schema_version": raw.get("schema_version"),
            "generated_at_utc": raw.get("generated_at_utc"),
            "config_fingerprint_short": str(raw.get("config_fingerprint_sha256") or "")[:16],
            "approval_status": raw.get("approval_status", "unreviewed"),
            "model_fingerprints": [
                {
                    "role": m.get("role"),
                    "version": m.get("version"),
                    "partial_sha256_16": m.get("partial_sha256_16"),
                    "size_bytes": m.get("size_bytes"),
                }
                for m in (raw.get("models") or [])
                if isinstance(m, dict)
            ],
        }
    except Exception:
        return None
