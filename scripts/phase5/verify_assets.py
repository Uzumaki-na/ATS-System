"""Fail-closed asset & auth verifier for TriadRank ATS packaging and releases.

Exit codes:
  0 - All required checks passed.
  2 - Malformed arguments or invalid JSON.
  3 - Missing required private asset (skill_db.json, checkpoint, registry).
  4 - Digest / integrity / registry validation mismatch.
  5 - Authentication misconfiguration (TRIADRANK_ENV=production without TRIADRANK_API_KEY).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config
from pipeline.registry import (
    compute_sha256,
    compute_sha256_lf_normalized,
    validate_registry_manifest,
)

EXIT_OK = 0
EXIT_MALFORMED = 2
EXIT_MISSING = 3
EXIT_INTEGRITY = 4
EXIT_AUTH_MISCONFIG = 5


def _is_sha256_hex(value: Optional[str]) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(ch in "0123456789abcdef" for ch in value.lower())


def verify_assets(
    *,
    mode: str = "production",
    project_root: Path = PROJECT_ROOT,
    skill_db_path: Optional[Path] = None,
    expected_skill_db_sha256: Optional[str] = None,
    skill_db_sha256_mode: str = "raw",
    registry_path: Optional[Path] = None,
    require_human_approval: bool = False,
    check_auth_env: bool = False,
    environ: Optional[Dict[str, str]] = None,
    cfg: Optional[Dict[str, Any]] = config,
) -> Dict[str, Any]:
    env = dict(os.environ if environ is None else environ)
    errors: List[str] = []
    checks: List[Dict[str, Any]] = []
    exit_code = EXIT_OK

    def _fail(name: str, code: int, detail: str) -> None:
        nonlocal exit_code
        checks.append({"check": name, "ok": False, "exit_code": code, "detail": detail})
        errors.append(detail)
        if exit_code == EXIT_OK or code < exit_code:
            exit_code = code

    def _pass(name: str, detail: str) -> None:
        checks.append({"check": name, "ok": True, "exit_code": EXIT_OK, "detail": detail})

    if mode not in ("synthetic-smoke", "production"):
        _fail("mode", EXIT_MALFORMED, f"Invalid mode: {mode!r} (expected 'synthetic-smoke' or 'production').")
        return {"ok": False, "mode": mode, "exit_code": exit_code, "checks": checks, "errors": errors}

    # Check VERSION file integrity
    version_file = project_root / "VERSION"
    if not version_file.is_file():
        _fail("version_file", EXIT_MISSING, f"Missing VERSION file: {version_file}")
    else:
        ver_str = version_file.read_text(encoding="utf-8").strip()
        if not ver_str or " " in ver_str:
            _fail("version_file", EXIT_MALFORMED, f"Malformed VERSION value: {ver_str!r}")
        else:
            _pass("version_file", f"VERSION={ver_str}")

    if check_auth_env:
        tr_env = env.get("TRIADRANK_ENV", "").strip().lower()
        api_key = env.get("TRIADRANK_API_KEY", "").strip()
        if tr_env in ("production", "prod") and not api_key:
            _fail(
                "auth_env",
                EXIT_AUTH_MISCONFIG,
                "TRIADRANK_ENV=production requires non-empty TRIADRANK_API_KEY.",
            )
        else:
            _pass(
                "auth_env",
                "Auth env valid (production key configured)."
                if api_key
                else "Dev/non-production mode; Bearer auth optional.",
            )

    if mode == "synthetic-smoke":
        # Verify synthetic-smoke builds do NOT accidentally bake private weights/dictionary.
        default_sdb = project_root / "data" / "skill_db.json"
        if default_sdb.is_file():
            _fail(
                "no_private_assets_in_smoke",
                EXIT_INTEGRITY,
                "Refusing synthetic-smoke pass: private data/skill_db.json is present in smoke root.",
            )
        else:
            _pass("no_private_assets_in_smoke", "No private data/skill_db.json present.")
        return {
            "ok": exit_code == EXIT_OK,
            "mode": mode,
            "exit_code": exit_code,
            "production_ready": False,
            "checks": checks,
            "errors": errors,
        }

    # Production mode: fail closed on missing or unverified private assets.
    sdb = skill_db_path if skill_db_path is not None else (project_root / "data" / "skill_db.json")
    if not sdb.is_file():
        _fail("skill_db", EXIT_MISSING, f"Missing private skill database: {sdb}")
    elif not expected_skill_db_sha256:
        _fail(
            "skill_db",
            EXIT_MALFORMED,
            "Production asset verification requires explicit --expected-skill-db-sha256.",
        )
    elif not _is_sha256_hex(expected_skill_db_sha256):
        _fail("skill_db", EXIT_MALFORMED, "Invalid --expected-skill-db-sha256 (must be 64-char hex).")
    elif skill_db_sha256_mode not in ("raw", "lf_normalized"):
        _fail("skill_db", EXIT_MALFORMED, f"Invalid skill_db_sha256_mode: {skill_db_sha256_mode!r}.")
    else:
        actual_sdb_sha = (
            compute_sha256_lf_normalized(sdb)
            if skill_db_sha256_mode == "lf_normalized"
            else compute_sha256(sdb)
        )
        if actual_sdb_sha != expected_skill_db_sha256.lower():
            _fail(
                "skill_db",
                EXIT_INTEGRITY,
                f"skill_db SHA-256 mismatch (mode={skill_db_sha256_mode}).",
            )
        else:
            _pass("skill_db", f"Verified skill_db digest (mode={skill_db_sha256_mode}).")

    # Model registry & checkpoint verification
    reg_p = registry_path if registry_path is not None else (project_root / "docs" / "phase4" / "model_registry.json")
    if not reg_p.is_file():
        _fail("model_registry", EXIT_MISSING, f"Missing model registry manifest: {reg_p}")
    else:
        try:
            reg_raw = json.loads(reg_p.read_text(encoding="utf-8"))
        except Exception as exc:
            _fail("model_registry", EXIT_MALFORMED, f"Malformed registry JSON: {exc}")
        else:
            rep = validate_registry_manifest(
                reg_raw,
                project_root,
                cfg=cfg,
                verify_full_sha256=True,
                require_human_approval=require_human_approval,
            )
            if not rep["ok"]:
                cat_map = {
                    "malformed": EXIT_MALFORMED,
                    "missing": EXIT_MISSING,
                    "integrity": EXIT_INTEGRITY,
                    "stale": EXIT_INTEGRITY,
                }
                code = cat_map.get(rep.get("failure_category") or "", EXIT_INTEGRITY)
                _fail("model_registry", code, "; ".join(rep.get("errors") or ["Registry validation failed."]))
            else:
                _pass("model_registry", "Verified model registry, checkpoints, and config fingerprint.")

    return {
        "ok": exit_code == EXIT_OK,
        "mode": mode,
        "exit_code": exit_code,
        "production_ready": (exit_code == EXIT_OK) and require_human_approval,
        "checks": checks,
        "errors": errors,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fail-closed TriadRank ATS asset verifier.")
    parser.add_argument("--mode", choices=("synthetic-smoke", "production"), default="production")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--skill-db", type=Path, default=None)
    parser.add_argument(
        "--expected-skill-db-sha256",
        type=str,
        default=os.environ.get("EXPECTED_SKILL_DB_SHA256") or None,
    )
    parser.add_argument("--skill-db-sha256-mode", choices=("raw", "lf_normalized"), default="raw")
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path(os.environ.get("MODEL_REGISTRY_PATH")) if os.environ.get("MODEL_REGISTRY_PATH") else None,
    )
    parser.add_argument("--require-human-approval", action="store_true")
    parser.add_argument("--check-auth-env", action="store_true")
    parser.add_argument("--no-config-check", action="store_true")
    args = parser.parse_args(argv)

    result = verify_assets(
        mode=args.mode,
        project_root=args.project_root,
        skill_db_path=args.skill_db,
        expected_skill_db_sha256=args.expected_skill_db_sha256,
        skill_db_sha256_mode=args.skill_db_sha256_mode,
        registry_path=args.registry,
        require_human_approval=args.require_human_approval,
        check_auth_env=args.check_auth_env,
        cfg=None if args.no_config_check else config,
    )
    print(json.dumps(result, indent=2))
    return int(result["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
