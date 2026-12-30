"""Protected-runner asset staging, dispatch validation, and JUnit gate helpers.

Keeps trusted release validation logic in testable Python so
``.github/workflows/release.yml`` never relies on unsafe template interpolation,
unverified out-of-band assets, or silent pytest skips.

Subcommands:
  validate-dispatch    Validate workflow_dispatch event, trusted ref, confirm flag,
                       require_human_approval, and strict semver vs root VERSION.
  validate-hf-cache    Verify preprovisioned offline HuggingFace cache outside checkout
                       contains required base tokenizer snapshots (no downloads).
  stage                Safely copy required read-only preprovisioned assets from a
                       trusted directory outside the checkout into expected relative
                       paths, verify skill_db and model_registry digests before use,
                       and write a cleanup manifest. Never logs secret values.
  cleanup              Remove only the staged files and newly created empty directories
                       recorded in the staging manifest (never touches source assets).
  check-junit-no-skips Strictly verify pytest JUnit XML executed tests with zero skips,
                       zero failures, and zero errors.

Exit codes:
  0 - All checks passed.
  2 - Malformed arguments, invalid dispatch/ref/version, or bad XML/JSON.
  3 - Missing required asset, cache directory, or manifest.
  4 - Integrity/digest mismatch, symlink/traversal violation, or skipped/failed tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.registry import (
    compute_partial_sha256_16,
    compute_sha256,
    normalize_rel_posix,
)

EXIT_OK = 0
EXIT_MALFORMED = 2
EXIT_MISSING = 3
EXIT_INTEGRITY = 4

REQUIRED_STAGED_FILES: Tuple[str, ...] = (
    "data/skill_db.json",
    "checkpoints/cross_encoder/best_model.pt",
    "checkpoints/category_encoder/best_model.pt",
    "checkpoints/category_encoder/training_summary.json",
    "datasets/category_resumes/Resume.csv",
    "datasets/score dataset/split_clean/test.csv",
)

REQUIRED_HF_MODELS: Tuple[str, ...] = (
    "bert-base-uncased",
    "distilbert-base-uncased",
)

TRUSTED_BRANCH_REFS: Tuple[str, ...] = (
    "refs/heads/master",
    "refs/heads/main",
)

SEMVER_RE = re.compile(
    r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)


def _is_sha256_hex(value: Optional[str]) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(ch in "0123456789abcdef" for ch in value.lower())


def _paths_disjoint(path_a: Path, path_b: Path) -> bool:
    ra = path_a.resolve()
    rb = path_b.resolve()
    return not ra.is_relative_to(rb) and not rb.is_relative_to(ra)


def _ensure_writable_and_unlink(path: Path) -> None:
    try:
        mode = path.lstat().st_mode
        if not stat.S_ISLNK(mode):
            os.chmod(path, mode | stat.S_IWUSR)
    except OSError:
        pass
    path.unlink(missing_ok=True)


def _cleanup_entries(
    project_root: Path,
    staged_files: Sequence[str],
    created_dirs: Sequence[str],
) -> Tuple[int, int, List[str]]:
    root_resolved = project_root.resolve()
    removed_files = 0
    removed_dirs = 0
    errors: List[str] = []

    for rel in staged_files:
        norm = normalize_rel_posix(rel)
        if not norm or norm.startswith("/") or ".." in norm.split("/"):
            errors.append(f"Refusing unsafe staged file path in manifest: {rel!r}")
            continue
        candidate = project_root / norm
        try:
            if candidate.is_symlink():
                errors.append(f"Refusing to remove symlink during cleanup: {norm}")
                continue
            if not candidate.exists():
                continue
            resolved = candidate.resolve()
            if not resolved.is_relative_to(root_resolved):
                errors.append(f"Refusing path outside project root during cleanup: {norm}")
                continue
            if not candidate.is_file():
                errors.append(f"Refusing to remove non-file during cleanup: {norm}")
                continue
            _ensure_writable_and_unlink(candidate)
            removed_files += 1
        except OSError as exc:
            errors.append(f"Failed to remove staged file {norm}: {exc}")

    # Remove newly created directories deepest-first only when empty.
    unique_dirs = sorted(
        {normalize_rel_posix(d) for d in created_dirs if normalize_rel_posix(d)},
        key=lambda item: item.count("/"),
        reverse=True,
    )
    for rel_dir in unique_dirs:
        if rel_dir.startswith("/") or ".." in rel_dir.split("/"):
            errors.append(f"Refusing unsafe directory path in manifest: {rel_dir!r}")
            continue
        dpath = project_root / rel_dir
        try:
            if dpath.is_symlink() or not dpath.exists() or not dpath.is_dir():
                continue
            if not dpath.resolve().is_relative_to(root_resolved):
                errors.append(f"Refusing directory outside project root during cleanup: {rel_dir}")
                continue
            if not any(dpath.iterdir()):
                dpath.rmdir()
                removed_dirs += 1
        except OSError as exc:
            errors.append(f"Failed to remove empty directory {rel_dir}: {exc}")

    return removed_files, removed_dirs, errors


def validate_dispatch(
    *,
    project_root: Path,
    event_name: str,
    git_ref: str,
    release_version: str,
    confirm_release: str,
    require_human_approval: str,
) -> Dict[str, Any]:
    errors: List[str] = []

    if event_name != "workflow_dispatch":
        errors.append(f"Trusted release gate only allows workflow_dispatch (got {event_name!r}).")

    if confirm_release != "YES":
        errors.append("confirm_release must be exact 'YES'.")

    if require_human_approval not in ("true", "false"):
        errors.append(
            f"require_human_approval must be 'true' or 'false' (got {require_human_approval!r})."
        )

    if not SEMVER_RE.fullmatch(release_version):
        errors.append(f"release_version must be strict semver (got {release_version!r}).")

    version_file = project_root / "VERSION"
    actual_version: Optional[str] = None
    if not version_file.is_file():
        return {
            "ok": False,
            "exit_code": EXIT_MISSING,
            "errors": [f"Missing VERSION file: {version_file}"],
        }

    raw_ver = version_file.read_text(encoding="utf-8")
    stripped_ver = raw_ver.rstrip("\r\n")
    if not stripped_ver or not SEMVER_RE.fullmatch(stripped_ver) or "\n" in stripped_ver or "\r" in stripped_ver:
        errors.append(f"Root VERSION file is not strict semver: {stripped_ver!r}.")
    else:
        actual_version = stripped_ver
        if SEMVER_RE.fullmatch(release_version) and release_version != actual_version:
            errors.append(
                f"VERSION ({actual_version}) does not match requested release_version ({release_version})."
            )

    trusted_refs = set(TRUSTED_BRANCH_REFS)
    if actual_version is not None:
        trusted_refs.add(f"refs/tags/v{actual_version}")
    if git_ref not in trusted_refs:
        errors.append(
            f"Untrusted git ref {git_ref!r}; allowed refs are {sorted(trusted_refs)}."
        )

    return {
        "ok": len(errors) == 0,
        "exit_code": EXIT_OK if not errors else EXIT_MALFORMED,
        "release_version": actual_version if not errors else None,
        "git_ref": git_ref,
        "errors": errors,
    }


def validate_hf_cache(
    *,
    hf_cache_dir: Path,
    project_root: Path,
    required_models: Sequence[str] = REQUIRED_HF_MODELS,
) -> Dict[str, Any]:
    if not hf_cache_dir.is_absolute():
        return {
            "ok": False,
            "exit_code": EXIT_MALFORMED,
            "errors": ["hf_cache_dir must be an absolute path outside the checkout."],
        }
    if hf_cache_dir.is_symlink():
        return {
            "ok": False,
            "exit_code": EXIT_INTEGRITY,
            "errors": ["Refusing symlinked hf_cache_dir."],
        }
    if not hf_cache_dir.is_dir():
        return {
            "ok": False,
            "exit_code": EXIT_MISSING,
            "errors": [f"Missing preprovisioned HF cache directory: {hf_cache_dir}"],
        }
    if not _paths_disjoint(hf_cache_dir, project_root):
        return {
            "ok": False,
            "exit_code": EXIT_INTEGRITY,
            "errors": ["HF cache directory must be strictly outside the checkout workspace."],
        }

    # Standard HF_HOME keeps repos under <HF_HOME>/hub/models--*; HF_HUB_CACHE keeps them directly.
    hub_root = hf_cache_dir / "hub"
    if hub_root.is_dir() and not hub_root.is_symlink():
        search_root = hub_root
        layout = "hub"
    else:
        search_root = hf_cache_dir
        layout = "flat"

    root_resolved = hf_cache_dir.resolve()
    missing_models: List[str] = []
    verified_models: List[str] = []
    for model_id in required_models:
        repo_dir_name = "models--" + model_id.replace("/", "--")
        repo_dir = search_root / repo_dir_name
        if repo_dir.is_symlink():
            return {
                "ok": False,
                "exit_code": EXIT_INTEGRITY,
                "errors": [f"Refusing symlinked HF cache repo directory for {model_id!r}."],
            }
        snap_dir = repo_dir / "snapshots"
        if not snap_dir.is_dir() or snap_dir.is_symlink():
            missing_models.append(model_id)
            continue
        if not snap_dir.resolve().is_relative_to(root_resolved):
            return {
                "ok": False,
                "exit_code": EXIT_INTEGRITY,
                "errors": [f"HF cache snapshot path escapes cache root for {model_id!r}."],
            }
        has_snapshot = False
        for child in snap_dir.iterdir():
            if child.is_dir() and not child.is_symlink() and any(child.iterdir()):
                has_snapshot = True
                break
        if has_snapshot:
            verified_models.append(model_id)
        else:
            missing_models.append(model_id)

    if missing_models:
        return {
            "ok": False,
            "exit_code": EXIT_MISSING,
            "layout": layout,
            "verified_models": verified_models,
            "errors": [
                f"Preprovisioned HF cache is missing offline snapshot(s): {', '.join(missing_models)}."
            ],
        }

    return {
        "ok": True,
        "exit_code": EXIT_OK,
        "layout": layout,
        "verified_models": verified_models,
        "errors": [],
    }


def _verify_registry_staged_models(
    registry_path: Path,
    project_root: Path,
) -> Tuple[bool, int, List[str]]:
    if not registry_path.is_file():
        return False, EXIT_MISSING, [f"Missing model registry manifest: {registry_path}"]
    try:
        reg_raw = json.loads(registry_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, EXIT_MALFORMED, [f"Malformed model registry JSON: {exc}"]
    if not isinstance(reg_raw, dict) or not isinstance(reg_raw.get("models"), list) or not reg_raw["models"]:
        return False, EXIT_MALFORMED, ["Model registry must be a JSON object with a non-empty 'models' list."]

    root_resolved = project_root.resolve()
    errors: List[str] = []
    for idx, entry in enumerate(reg_raw["models"]):
        if not isinstance(entry, dict):
            errors.append(f"Registry models[{idx}] must be an object.")
            continue
        role = entry.get("role") or f"entry[{idx}]"
        rel = entry.get("artifact_path")
        if not isinstance(rel, str) or not rel.strip():
            errors.append(f"Registry model {role!r} missing artifact_path.")
            continue
        norm = normalize_rel_posix(rel)
        if not norm or norm.startswith("/") or ".." in norm.split("/"):
            errors.append(f"Registry model {role!r} has unsafe artifact_path.")
            continue
        art_path = project_root / norm
        if art_path.is_symlink():
            errors.append(f"Staged artifact for {role!r} must not be a symlink.")
            continue
        if not art_path.is_file():
            errors.append(f"Missing staged artifact for {role!r}: {norm}")
            continue
        if not art_path.resolve().is_relative_to(root_resolved):
            errors.append(f"Staged artifact for {role!r} escapes project root.")
            continue

        expected_size = entry.get("size_bytes")
        actual_size = art_path.stat().st_size
        if not isinstance(expected_size, int) or isinstance(expected_size, bool) or expected_size != actual_size:
            errors.append(f"Staged artifact {role!r} size mismatch.")
            continue

        expected_partial = entry.get("partial_sha256_16")
        if not isinstance(expected_partial, str) or len(expected_partial) != 16:
            errors.append(f"Registry model {role!r} missing valid partial_sha256_16.")
            continue
        if compute_partial_sha256_16(art_path) != expected_partial:
            errors.append(f"Staged artifact {role!r} partial_sha256_16 mismatch.")
            continue

        expected_sha = entry.get("sha256")
        if not _is_sha256_hex(expected_sha):
            errors.append(f"Registry model {role!r} missing valid 64-hex sha256.")
            continue
        if compute_sha256(art_path) != expected_sha.lower():
            errors.append(f"Staged artifact {role!r} SHA-256 mismatch.")

    return (len(errors) == 0), (EXIT_OK if not errors else EXIT_INTEGRITY), errors


def stage_assets(
    *,
    assets_dir: Path,
    project_root: Path,
    manifest_out: Path,
    expected_skill_db_sha256: Optional[str],
    registry_path: Path,
    hf_cache_dir: Optional[Path] = None,
    required_files: Sequence[str] = REQUIRED_STAGED_FILES,
    required_hf_models: Sequence[str] = REQUIRED_HF_MODELS,
) -> Dict[str, Any]:
    if not assets_dir.is_absolute():
        return {
            "ok": False,
            "exit_code": EXIT_MALFORMED,
            "errors": ["assets_dir must be an absolute path outside the checkout."],
        }
    if assets_dir.is_symlink():
        return {
            "ok": False,
            "exit_code": EXIT_INTEGRITY,
            "errors": ["Refusing symlinked assets_dir."],
        }
    if not assets_dir.is_dir():
        return {
            "ok": False,
            "exit_code": EXIT_MISSING,
            "errors": [f"Missing preprovisioned assets directory: {assets_dir}"],
        }
    if not _paths_disjoint(assets_dir, project_root):
        return {
            "ok": False,
            "exit_code": EXIT_INTEGRITY,
            "errors": ["assets_dir must be strictly outside the checkout workspace."],
        }

    if not expected_skill_db_sha256:
        return {
            "ok": False,
            "exit_code": EXIT_MALFORMED,
            "errors": ["Missing EXPECTED_SKILL_DB_SHA256 for digest verification."],
        }
    if not _is_sha256_hex(expected_skill_db_sha256):
        return {
            "ok": False,
            "exit_code": EXIT_MALFORMED,
            "errors": ["Invalid EXPECTED_SKILL_DB_SHA256 (must be 64-char hex)."],
        }

    resolved_hf_cache = hf_cache_dir if hf_cache_dir is not None else (assets_dir / "hf-cache")
    hf_rep = validate_hf_cache(
        hf_cache_dir=resolved_hf_cache,
        project_root=project_root,
        required_models=required_hf_models,
    )
    if not hf_rep["ok"]:
        return hf_rep

    assets_resolved = assets_dir.resolve()
    root_resolved = project_root.resolve()

    # Ensure mounted checkpoints directory contains no symlinks that could escape assets_dir.
    ckpt_dir = assets_dir / "checkpoints"
    if ckpt_dir.exists():
        if ckpt_dir.is_symlink() or not ckpt_dir.is_dir():
            return {
                "ok": False,
                "exit_code": EXIT_INTEGRITY,
                "errors": ["Preprovisioned checkpoints path must be a real directory (not a symlink)."],
            }
        for walk_root, dir_names, file_names in os.walk(ckpt_dir, followlinks=False):
            wr = Path(walk_root)
            for entry_name in list(dir_names) + list(file_names):
                entry = wr / entry_name
                if entry.is_symlink():
                    return {
                        "ok": False,
                        "exit_code": EXIT_INTEGRITY,
                        "errors": [f"Refusing symlink inside preprovisioned checkpoints directory: {entry.relative_to(assets_dir).as_posix()}"],
                    }

    # Validate every source and destination before copying a single byte.
    plan: List[Tuple[str, Path, Path]] = []
    for rel in required_files:
        norm = normalize_rel_posix(rel)
        if not norm or norm.startswith("/") or ".." in norm.split("/"):
            return {
                "ok": False,
                "exit_code": EXIT_MALFORMED,
                "errors": [f"Unsafe required asset path: {rel!r}"],
            }
        src = assets_dir / norm
        if src.is_symlink():
            return {
                "ok": False,
                "exit_code": EXIT_INTEGRITY,
                "errors": [f"Refusing symlinked source asset: {norm}"],
            }
        if not src.exists():
            return {
                "ok": False,
                "exit_code": EXIT_MISSING,
                "errors": [f"Missing required preprovisioned asset: {norm}"],
            }
        if not src.is_file():
            return {
                "ok": False,
                "exit_code": EXIT_INTEGRITY,
                "errors": [f"Required preprovisioned asset is not a regular file: {norm}"],
            }
        if not src.resolve().is_relative_to(assets_resolved):
            return {
                "ok": False,
                "exit_code": EXIT_INTEGRITY,
                "errors": [f"Source asset escapes assets_dir: {norm}"],
            }

        dest = project_root / norm
        if dest.is_symlink():
            return {
                "ok": False,
                "exit_code": EXIT_INTEGRITY,
                "errors": [f"Refusing to overwrite symlinked destination path: {norm}"],
            }
        if not dest.resolve().is_relative_to(root_resolved):
            return {
                "ok": False,
                "exit_code": EXIT_INTEGRITY,
                "errors": [f"Destination asset escapes project_root: {norm}"],
            }
        plan.append((norm, src, dest))

    staged_files: List[str] = []
    created_dirs: List[str] = []
    try:
        for norm, src, dest in plan:
            # Track newly created parent directories so cleanup removes only what we created.
            missing_parents: List[Path] = []
            cur = dest.parent
            while cur != project_root and not cur.exists():
                missing_parents.append(cur)
                cur = cur.parent
            for parent in reversed(missing_parents):
                parent.mkdir(exist_ok=False)
                created_dirs.append(parent.relative_to(project_root).as_posix())

            # Copy atomically via temp file in destination parent, then lock read-only.
            fd, tmp_name = tempfile.mkstemp(prefix=".triadrank-stage-", dir=str(dest.parent))
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as dst_fh, src.open("rb") as src_fh:
                    shutil.copyfileobj(src_fh, dst_fh, length=1024 * 1024)
                os.chmod(tmp_path, 0o444)
                if dest.exists():
                    _ensure_writable_and_unlink(dest)
                os.replace(tmp_path, dest)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
            staged_files.append(norm)

        # Verify skill_db.json SHA-256 BEFORE use (never print expected secret digest).
        staged_sdb = project_root / "data" / "skill_db.json"
        if staged_sdb.is_file():
            actual_sdb_sha = compute_sha256(staged_sdb)
            if actual_sdb_sha != expected_skill_db_sha256.lower():
                _cleanup_entries(project_root, staged_files, created_dirs)
                return {
                    "ok": False,
                    "exit_code": EXIT_INTEGRITY,
                    "errors": ["Staged data/skill_db.json SHA-256 mismatch."],
                }

        # Verify model registry entries against staged files BEFORE use.
        reg_ok, reg_code, reg_errors = _verify_registry_staged_models(registry_path, project_root)
        if not reg_ok:
            _cleanup_entries(project_root, staged_files, created_dirs)
            return {
                "ok": False,
                "exit_code": reg_code,
                "errors": reg_errors,
            }

        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest_doc = {
            "schema_version": "1.0.0",
            "project_root": str(root_resolved),
            "staged_files": staged_files,
            "created_dirs": created_dirs,
            "hf_cache_layout": hf_rep["layout"],
        }
        fd, m_tmp_name = tempfile.mkstemp(prefix=".triadrank-manifest-", dir=str(manifest_out.parent))
        m_tmp_path = Path(m_tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                json.dump(manifest_doc, fh, indent=2)
                fh.write("\n")
            os.chmod(m_tmp_path, 0o600)
            os.replace(m_tmp_path, manifest_out)
        except Exception:
            m_tmp_path.unlink(missing_ok=True)
            raise

        return {
            "ok": True,
            "exit_code": EXIT_OK,
            "staged_count": len(staged_files),
            "staged_files": staged_files,
            "hf_cache_layout": hf_rep["layout"],
            "hf_verified_models": hf_rep["verified_models"],
            "errors": [],
        }
    except Exception as exc:
        _cleanup_entries(project_root, staged_files, created_dirs)
        return {
            "ok": False,
            "exit_code": EXIT_INTEGRITY,
            "errors": [f"Failed while staging release assets: {exc}"],
        }


def cleanup_assets(
    *,
    project_root: Path,
    manifest_path: Path,
    remove_manifest: bool = True,
) -> Dict[str, Any]:
    if not manifest_path.is_file():
        return {
            "ok": True,
            "exit_code": EXIT_OK,
            "removed_files": 0,
            "removed_dirs": 0,
            "note": "No staging manifest present; nothing to clean.",
            "errors": [],
        }
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "ok": False,
            "exit_code": EXIT_MALFORMED,
            "errors": [f"Malformed staging manifest: {exc}"],
        }
    if not isinstance(manifest, dict):
        return {
            "ok": False,
            "exit_code": EXIT_MALFORMED,
            "errors": ["Staging manifest must be a JSON object."],
        }
    staged_files = manifest.get("staged_files")
    created_dirs = manifest.get("created_dirs") or []
    if not isinstance(staged_files, list) or not isinstance(created_dirs, list):
        return {
            "ok": False,
            "exit_code": EXIT_MALFORMED,
            "errors": ["Staging manifest must contain list fields 'staged_files' and 'created_dirs'."],
        }

    removed_files, removed_dirs, errors = _cleanup_entries(
        project_root,
        [str(x) for x in staged_files],
        [str(x) for x in created_dirs],
    )
    if remove_manifest and not errors:
        try:
            _ensure_writable_and_unlink(manifest_path)
        except OSError as exc:
            errors.append(f"Failed to remove staging manifest: {exc}")

    return {
        "ok": len(errors) == 0,
        "exit_code": EXIT_OK if not errors else EXIT_INTEGRITY,
        "removed_files": removed_files,
        "removed_dirs": removed_dirs,
        "errors": errors,
    }


def _parse_nonneg_int_attr(raw: Optional[str]) -> Optional[int]:
    if raw is None:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    return val if val >= 0 else None


def check_junit_no_skips(
    *,
    junit_xml_path: Path,
    min_passed: int = 1,
) -> Dict[str, Any]:
    if min_passed < 1:
        return {
            "ok": False,
            "exit_code": EXIT_MALFORMED,
            "errors": [f"min_passed must be >= 1 (got {min_passed})."],
        }
    if not junit_xml_path.is_file():
        return {
            "ok": False,
            "exit_code": EXIT_MISSING,
            "errors": [f"Missing JUnit XML report: {junit_xml_path}"],
        }

    try:
        raw_text = junit_xml_path.read_text(encoding="utf-8")
    except OSError as exc:
        return {
            "ok": False,
            "exit_code": EXIT_MALFORMED,
            "errors": [f"Unable to read JUnit XML report: {exc}"],
        }
    upper_head = raw_text[:4096].upper()
    if "<!DOCTYPE" in upper_head or "<!ENTITY" in upper_head:
        return {
            "ok": False,
            "exit_code": EXIT_MALFORMED,
            "errors": ["Refusing JUnit XML containing DOCTYPE/ENTITY declarations."],
        }
    try:
        root = ET.fromstring(raw_text)
    except ET.ParseError as exc:
        return {
            "ok": False,
            "exit_code": EXIT_MALFORMED,
            "errors": [f"Malformed JUnit XML: {exc}"],
        }

    if root.tag == "testsuite":
        suites = [root]
    elif root.tag == "testsuites":
        suites = list(root.findall("testsuite"))
    else:
        return {
            "ok": False,
            "exit_code": EXIT_MALFORMED,
            "errors": [f"Unexpected JUnit XML root tag: {root.tag!r}"],
        }

    if not suites:
        return {
            "ok": False,
            "exit_code": EXIT_INTEGRITY,
            "errors": ["JUnit XML contains zero testsuites."],
        }

    total = 0
    skipped = 0
    failures = 0
    errors_cnt = 0
    skipped_cases: List[str] = []
    failed_cases: List[str] = []
    attr_mismatch: List[str] = []

    for suite in suites:
        cases = list(suite.iter("testcase"))
        s_total = len(cases)
        s_skip = 0
        s_fail = 0
        s_err = 0
        for tc in cases:
            tc_name = f"{tc.attrib.get('classname', '')}::{tc.attrib.get('name', '')}".strip(":")
            has_skip = tc.find("skipped") is not None
            has_fail = tc.find("failure") is not None
            has_err = tc.find("error") is not None
            if has_skip:
                s_skip += 1
                skip_node = tc.find("skipped")
                reason = (skip_node.attrib.get("message") or "").strip() if skip_node is not None else ""
                skipped_cases.append(f"{tc_name} ({reason})" if reason else tc_name)
            if has_fail:
                s_fail += 1
                failed_cases.append(tc_name)
            if has_err:
                s_err += 1
                failed_cases.append(tc_name)

        for attr, actual in (("tests", s_total), ("skipped", s_skip), ("failures", s_fail), ("errors", s_err)):
            parsed = _parse_nonneg_int_attr(suite.attrib.get(attr))
            if parsed is not None and parsed != actual:
                attr_mismatch.append(f"suite {attr}={parsed} != counted {actual}")

        total += s_total
        skipped += s_skip
        failures += s_fail
        errors_cnt += s_err

    passed = total - skipped - failures - errors_cnt
    gate_errors: List[str] = []
    gate_errors.extend(attr_mismatch)
    if total == 0:
        gate_errors.append("Zero model tests were executed.")
    if skipped > 0:
        gate_errors.append(f"Model test suite had {skipped} skipped test(s); skips are forbidden.")
    if failures > 0 or errors_cnt > 0:
        gate_errors.append(f"Model test suite had {failures} failure(s) and {errors_cnt} error(s).")
    if passed < min_passed:
        gate_errors.append(f"Model test suite passed {passed} < required min_passed={min_passed}.")

    return {
        "ok": len(gate_errors) == 0,
        "exit_code": EXIT_OK if not gate_errors else EXIT_INTEGRITY,
        "total": total,
        "passed": passed,
        "skipped": skipped,
        "failures": failures,
        "errors_count": errors_cnt,
        "skipped_cases": skipped_cases[:20],
        "failed_cases": failed_cases[:20],
        "errors": gate_errors,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="TriadRank ATS Phase 5 release asset & gate helper.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_disp = sub.add_parser("validate-dispatch", help="Validate workflow_dispatch inputs, ref, and VERSION.")
    p_disp.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    p_disp.add_argument("--event-name", default=os.environ.get("GITHUB_EVENT_NAME", ""))
    p_disp.add_argument("--git-ref", default=os.environ.get("GITHUB_REF_CHECK", os.environ.get("GITHUB_REF", "")))
    p_disp.add_argument("--release-version", default=os.environ.get("INPUT_RELEASE_VERSION", ""))
    p_disp.add_argument("--confirm-release", default=os.environ.get("INPUT_CONFIRM_RELEASE", ""))
    p_disp.add_argument("--require-human-approval", default=os.environ.get("INPUT_REQUIRE_HUMAN_APPROVAL", ""))

    p_hf = sub.add_parser("validate-hf-cache", help="Verify offline HuggingFace cache outside checkout.")
    p_hf.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    p_hf.add_argument("--hf-cache-dir", type=Path, required=True)

    p_stage = sub.add_parser("stage", help="Safely stage and digest-verify read-only preprovisioned assets.")
    p_stage.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    p_stage.add_argument("--assets-dir", type=Path, required=True)
    p_stage.add_argument("--hf-cache-dir", type=Path, default=None)
    p_stage.add_argument("--manifest-out", type=Path, required=True)
    p_stage.add_argument(
        "--registry",
        type=Path,
        default=Path(os.environ.get("MODEL_REGISTRY_PATH")) if os.environ.get("MODEL_REGISTRY_PATH") else (PROJECT_ROOT / "docs" / "phase4" / "model_registry.json"),
    )
    p_stage.add_argument(
        "--expected-skill-db-sha256",
        type=str,
        default=os.environ.get("EXPECTED_SKILL_DB_SHA256") or None,
    )

    p_clean = sub.add_parser("cleanup", help="Remove staged assets recorded in staging manifest.")
    p_clean.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    p_clean.add_argument("--manifest", type=Path, required=True)
    p_clean.add_argument("--keep-manifest", action="store_true")

    p_junit = sub.add_parser("check-junit-no-skips", help="Fail if pytest JUnit XML contains any skip/error/failure.")
    p_junit.add_argument("--junit-xml", type=Path, required=True)
    p_junit.add_argument("--min-passed", type=int, default=1)

    args = parser.parse_args(argv)
    if args.command == "validate-dispatch":
        result = validate_dispatch(
            project_root=args.project_root,
            event_name=args.event_name,
            git_ref=args.git_ref,
            release_version=args.release_version,
            confirm_release=args.confirm_release,
            require_human_approval=args.require_human_approval,
        )
    elif args.command == "validate-hf-cache":
        result = validate_hf_cache(
            hf_cache_dir=args.hf_cache_dir,
            project_root=args.project_root,
        )
    elif args.command == "stage":
        result = stage_assets(
            assets_dir=args.assets_dir,
            project_root=args.project_root,
            manifest_out=args.manifest_out,
            expected_skill_db_sha256=args.expected_skill_db_sha256,
            registry_path=args.registry,
            hf_cache_dir=args.hf_cache_dir,
        )
    elif args.command == "cleanup":
        result = cleanup_assets(
            project_root=args.project_root,
            manifest_path=args.manifest,
            remove_manifest=not args.keep_manifest,
        )
    elif args.command == "check-junit-no-skips":
        result = check_junit_no_skips(
            junit_xml_path=args.junit_xml,
            min_passed=args.min_passed,
        )
    else:
        return EXIT_MALFORMED

    print(json.dumps(result, indent=2))
    return int(result["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
