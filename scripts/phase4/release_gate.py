"""Fail-closed release gate CLI for TriadRank ATS.

Validates:
  1. Model registry schema, checkpoint SHA-256/size/partial fingerprints, config drift, staleness.
  2. Evaluation artifact (Phase 2 quality metrics) strict booleans, source/provenance consistency,
     checkpoint & scoring policy match against registry/config, bounded finite metrics, staleness.
  3. Benchmark/profile artifact integrity, environment/workload/model identity match vs baseline,
     PDF + ranking parity digests, finite latency regression bounds, staleness on both profile & baseline.
  4. Optional load-test summary strict counts, nonempty successes, bounded overload/error rates,
     concurrent /health availability & probe count, staleness.
  5. Input provenance binding (SHA-256 + size of every input file used).

Exit codes:
  0 - All release gate checks passed.
  2 - Malformed input JSON, non-finite values, invalid schema, or bad CLI arguments/thresholds.
  3 - Missing required file or model checkpoint.
  4 - Integrity, fingerprint, parity, provenance, or config/environment/workload mismatch.
  5 - Stale artifact exceeding max-age threshold.
  6 - Quality or performance/load regression / threshold failure.
  7 - Human quality evidence required (--require-human-evidence) but missing/unverified.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config
from pipeline.registry import VALID_SHA256_MODES, validate_registry_manifest
from scripts.phase4.common import (
    file_provenance,
    is_finite_number,
    is_hex_string,
    is_strict_bool,
    is_strict_int,
    load_json_strict,
    normalize_rel_posix,
    parse_iso_utc_strict,
    relative_posix_or_name,
    utc_now_iso,
    write_json_atomic,
)

EXIT_OK = 0
EXIT_MALFORMED = 2
EXIT_MISSING = 3
EXIT_INTEGRITY = 4
EXIT_STALE = 5
EXIT_REGRESSION = 6
EXIT_MISSING_HUMAN_EVIDENCE = 7

_MAX_FUTURE_SKEW_DAYS = 1.0 / 24.0  # 1 hour
_SYNTHETIC_MARKERS = ("synthetic", "authored", "mock", "dummy", "fake")
_ENV_MATCH_KEYS = (
    "python_version",
    "platform",
    "processor",
    "cpu_count_logical",
    "torch_version",
    "torch_num_threads",
    "cuda_available",
    "transformers_version",
    "spacy_version",
)
_ENV_VAR_MATCH_KEYS = (
    "MODEL_DEVICE",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
)
_PIPELINE_WORKLOAD_KEYS = (
    "benchmark_id",
    "benchmark_sha256",
    "benchmark_is_human_judgment",
    "queries_profiled",
    "candidates_per_query",
    "top_k",
    "warmup",
    "repetitions",
    "torch_num_threads",
    "scoring_mode",
    "gliner_status",
)
_PDF_WORKLOAD_KEYS = (
    "extraction_method",
    "warmup",
    "repetitions",
)


def _load_json(path: Path, label: str) -> Tuple[Optional[Dict[str, Any]], Optional[Tuple[int, str]]]:
    if not path.is_file():
        return None, (EXIT_MISSING, f"Missing {label}: {path}")
    try:
        raw = load_json_strict(path)
    except Exception as exc:
        return None, (EXIT_MALFORMED, f"Malformed {label} JSON ({path}): {exc}")
    if not isinstance(raw, dict):
        return None, (EXIT_MALFORMED, f"Malformed {label}: root must be a JSON object.")
    return raw, None


def _check_freshness(
    raw: Dict[str, Any],
    ts_path: Tuple[str, ...],
    max_age_days: float,
    label: str,
    now_utc: datetime,
) -> Optional[Tuple[int, str]]:
    node: Any = raw
    for key in ts_path:
        if not isinstance(node, dict):
            return EXIT_MALFORMED, f"Malformed {label}: missing timestamp field {'.'.join(ts_path)}."
        node = node.get(key)
    dt = parse_iso_utc_strict(node)
    if dt is None:
        return EXIT_MALFORMED, f"Malformed {label}: invalid timezone-aware timestamp {node!r}."
    age_days = (now_utc - dt).total_seconds() / 86400.0
    if age_days < -_MAX_FUTURE_SKEW_DAYS:
        return EXIT_MALFORMED, f"Malformed {label}: timestamp is in the future ({age_days:.2f} days)."
    if age_days > max_age_days:
        return EXIT_STALE, f"Stale {label}: age {age_days:.1f}d exceeds max {max_age_days:.1f}d."
    return None


def _check_no_private_flag(raw: Dict[str, Any], label: str) -> Optional[Tuple[int, str]]:
    if "contains_private_data" in raw:
        val = raw.get("contains_private_data")
        if not is_strict_bool(val):
            return EXIT_MALFORMED, f"Malformed {label}: 'contains_private_data' must be a strict boolean."
        if val is True:
            return EXIT_INTEGRITY, f"{label} reports contains_private_data=true."
    return None


def _norm_path(raw: Any) -> str:
    return str(raw or "").replace("\\", "/").strip()


def _compare_checkpoints_map(
    label_a: str,
    map_a: Any,
    label_b: str,
    map_b: Dict[str, Dict[str, Any]],
) -> List[str]:
    errors: List[str] = []
    if not isinstance(map_a, dict):
        return [f"Malformed {label_a}: checkpoints must be a JSON object."]
    for role in ("cross_encoder", "category_encoder"):
        if role not in map_b:
            continue
        rec_b = map_b[role]
        rec_a = map_a.get(role)
        if not isinstance(rec_a, dict):
            errors.append(f"{label_a} missing checkpoint provenance for '{role}'.")
            continue
        if "exists" in rec_a and (not is_strict_bool(rec_a["exists"]) or rec_a["exists"] is not True):
            errors.append(f"{label_a} checkpoint '{role}' has exists={rec_a['exists']!r}.")
            continue
        sz_a = rec_a.get("size_bytes")
        sz_b = rec_b.get("size_bytes")
        if not is_strict_int(sz_a) or sz_a != sz_b:
            errors.append(f"{label_a} checkpoint '{role}' size_bytes={sz_a!r} != {label_b}={sz_b!r}.")
        fp_a = rec_a.get("partial_sha256_16")
        fp_b = rec_b.get("partial_sha256_16")
        if not is_hex_string(fp_a, 16) or fp_a != fp_b:
            errors.append(f"{label_a} checkpoint '{role}' partial_sha256_16={fp_a!r} != {label_b}={fp_b!r}.")
        path_a = _norm_path(rec_a.get("path") or rec_a.get("artifact_path"))
        path_b = _norm_path(rec_b.get("artifact_path") or rec_b.get("path"))
        if path_a and path_b and path_a != path_b:
            errors.append(f"{label_a} checkpoint '{role}' path={path_a!r} != {label_b}={path_b!r}.")
    return errors


def _validate_eval_policy_and_checkpoints(
    prov: Dict[str, Any],
    reg_models_by_role: Dict[str, Dict[str, Any]],
    cfg: Optional[Dict[str, Any]],
) -> List[str]:
    errors: List[str] = []
    if reg_models_by_role:
        ckpts = prov.get("checkpoints")
        if ckpts is not None:
            errors.extend(_compare_checkpoints_map("evaluation", ckpts, "registry", reg_models_by_role))
        else:
            errors.append("Evaluation provenance missing 'checkpoints' map to verify against registry.")

    if cfg is not None:
        inf = cfg.get("inference") or {}
        scoring = inf.get("scoring") or {}
        tier3 = inf.get("tier3") or {}
        models = cfg.get("models") or {}
        snap = prov.get("config_snapshot")
        if not isinstance(snap, dict):
            errors.append("Evaluation provenance missing 'config_snapshot' to verify scoring policy.")
        else:
            if snap.get("scoring_mode") != scoring.get("mode", "weighted"):
                errors.append(
                    f"Evaluation scoring_mode={snap.get('scoring_mode')!r} != config={scoring.get('mode', 'weighted')!r}."
                )
            exp_weights = scoring.get("weights") or {}
            act_weights = snap.get("scoring_weights")
            if not isinstance(act_weights, dict) or set(act_weights.keys()) != set(exp_weights.keys()):
                errors.append("Evaluation scoring_weights keys mismatch active config.")
            else:
                for k, exp_v in exp_weights.items():
                    act_v = act_weights.get(k)
                    if not is_finite_number(act_v) or not math.isclose(float(act_v), float(exp_v), abs_tol=1e-9):
                        errors.append(f"Evaluation scoring_weights.{k}={act_v!r} != config={exp_v!r}.")
            if "retrieval_k" in snap and snap.get("retrieval_k") != inf.get("retrieval_k"):
                errors.append(f"Evaluation retrieval_k={snap.get('retrieval_k')!r} != config={inf.get('retrieval_k')!r}.")
            if "default_top_k" in snap and snap.get("default_top_k") != inf.get("top_k"):
                errors.append(f"Evaluation default_top_k={snap.get('default_top_k')!r} != config={inf.get('top_k')!r}.")
            if "batch_size" in snap and snap.get("batch_size") != inf.get("batch_size"):
                errors.append(f"Evaluation batch_size={snap.get('batch_size')!r} != config={inf.get('batch_size')!r}.")
            ev_t3 = snap.get("tier3")
            if isinstance(ev_t3, dict):
                t3_pairs = (
                    ("use_skill_overlap", "use_skill_overlap"),
                    ("skill_weight", "skill_weight"),
                    ("keyword_weight", "keyword_weight"),
                    ("skill_extractor_mode", "skill_extractor_mode"),
                    ("use_gliner_configured", "use_gliner"),
                )
                for ev_k, cfg_k in t3_pairs:
                    if ev_k in ev_t3 and ev_t3.get(ev_k) != tier3.get(cfg_k):
                        errors.append(f"Evaluation tier3.{ev_k}={ev_t3.get(ev_k)!r} != config={tier3.get(cfg_k)!r}.")
            if "category_max_seq_length" in snap:
                if snap.get("category_max_seq_length") != (models.get("category_encoder") or {}).get("max_seq_length"):
                    errors.append("Evaluation category_max_seq_length mismatches active config.")
            if "cross_max_seq_length" in snap:
                if snap.get("cross_max_seq_length") != (models.get("cross_encoder") or {}).get("max_seq_length"):
                    errors.append("Evaluation cross_max_seq_length mismatches active config.")

        runtime = prov.get("runtime")
        if isinstance(runtime, dict):
            if "models_trained" in runtime:
                mt = runtime.get("models_trained")
                if not is_strict_bool(mt) or mt is not True:
                    errors.append(f"Evaluation runtime.models_trained={mt!r} (expected strict true).")
            if "effective_scoring_mode" in runtime and runtime.get("effective_scoring_mode") != scoring.get("mode", "weighted"):
                errors.append("Evaluation runtime.effective_scoring_mode mismatches active config.")
            if "num_categories" in runtime:
                expected_cats = len(((cfg.get("categories") or {}).get("id_to_name") or {}))
                if not is_strict_int(runtime.get("num_categories")) or runtime.get("num_categories") != expected_cats:
                    errors.append(
                        f"Evaluation runtime.num_categories={runtime.get('num_categories')!r} != config={expected_cats}."
                    )
    return errors


def _validate_summary_block(block: Any, label: str) -> Tuple[Optional[Dict[str, int]], List[str]]:
    errors: List[str] = []
    if not isinstance(block, dict):
        return None, [f"Malformed {label}: expected JSON object."]
    count_keys = ("total_requests", "success_count", "overload_count", "timeout_count", "error_count")
    counts: Dict[str, int] = {}
    for k in count_keys:
        v = block.get(k)
        if not is_strict_int(v) or v < 0:
            errors.append(f"Malformed {label}.{k}: expected non-negative strict integer, got {v!r}.")
        else:
            counts[k] = v
    if len(counts) == len(count_keys):
        subtotal = (
            counts["success_count"]
            + counts["overload_count"]
            + counts["timeout_count"]
            + counts["error_count"]
        )
        if subtotal != counts["total_requests"]:
            errors.append(
                f"Malformed {label}: outcome counts sum to {subtotal} != total_requests={counts['total_requests']}."
            )

    if "status_codes" in block:
        sc = block.get("status_codes")
        if not isinstance(sc, dict):
            errors.append(f"Malformed {label}.status_codes: expected JSON object.")
        else:
            sc_sum = 0
            for code_key, code_cnt in sc.items():
                if not isinstance(code_key, str) or not is_strict_int(code_cnt) or code_cnt < 0:
                    errors.append(f"Malformed {label}.status_codes[{code_key!r}]={code_cnt!r}.")
                    break
                sc_sum += code_cnt
            else:
                if "total_requests" in counts and sc_sum != counts["total_requests"]:
                    errors.append(
                        f"Malformed {label}.status_codes sum {sc_sum} != total_requests={counts['total_requests']}."
                    )

    for lat_key in ("latency_ms", "success_latency_ms"):
        if lat_key in block and block.get(lat_key) is not None:
            lat = block.get(lat_key)
            if not isinstance(lat, dict):
                errors.append(f"Malformed {label}.{lat_key}: expected JSON object.")
            else:
                if "n" in lat and (not is_strict_int(lat["n"]) or lat["n"] < 0):
                    errors.append(f"Malformed {label}.{lat_key}.n: expected non-negative int.")
                for stat_k in ("total_ms", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "min_ms", "max_ms"):
                    if stat_k in lat and (not is_finite_number(lat[stat_k]) or float(lat[stat_k]) < 0.0):
                        errors.append(f"Malformed {label}.{lat_key}.{stat_k}: expected finite number >= 0.")

    return (counts if len(counts) == len(count_keys) else None), errors


def evaluate_release_gate(
    *,
    registry_path: Path,
    eval_path: Path,
    profile_path: Path,
    baseline_path: Optional[Path] = None,
    load_test_path: Optional[Path] = None,
    project_root: Path = PROJECT_ROOT,
    cfg: Optional[Dict[str, Any]] = config,
    max_age_days: float = 90.0,
    min_ndcg_at_5: float = 0.70,
    min_pairwise_acc: float = 0.65,
    max_hard_neg_topk_rate: float = 0.50,
    max_latency_regression_pct: float = 15.0,
    max_error_rate: float = 0.01,
    max_overload_rate: float = 0.25,
    min_health_availability_pct: float = 99.0,
    min_health_probes: int = 1,
    require_full_sha256: bool = True,
    require_human_evidence: bool = False,
    require_human_approval: bool = False,
    require_parity_match: bool = True,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    ref_now = now_utc or datetime.now(timezone.utc)
    checks: List[Dict[str, Any]] = []
    worst_code = EXIT_OK

    def _record(name: str, ok: bool, exit_code: int, detail: str, metrics: Optional[Dict[str, Any]] = None) -> None:
        nonlocal worst_code
        checks.append({
            "check": name,
            "ok": ok,
            "exit_code": EXIT_OK if ok else exit_code,
            "detail": detail,
            **({"metrics": metrics} if metrics else {}),
        })
        if not ok:
            if worst_code == EXIT_OK or exit_code < worst_code:
                worst_code = exit_code

    thresholds_snapshot = {
        "max_age_days": max_age_days,
        "min_ndcg_at_5": min_ndcg_at_5,
        "min_pairwise_acc": min_pairwise_acc,
        "max_hard_neg_topk_rate": max_hard_neg_topk_rate,
        "max_latency_regression_pct": max_latency_regression_pct,
        "max_error_rate": max_error_rate,
        "max_overload_rate": max_overload_rate,
        "min_health_availability_pct": min_health_availability_pct,
        "min_health_probes": min_health_probes,
    }

    # 0. Validate gate thresholds strictly before trusting any result
    bad_thresholds: List[str] = []
    if not is_finite_number(max_age_days) or float(max_age_days) <= 0.0:
        bad_thresholds.append(f"max_age_days={max_age_days!r} (must be finite > 0)")
    for t_name, t_val in (
        ("min_ndcg_at_5", min_ndcg_at_5),
        ("min_pairwise_acc", min_pairwise_acc),
        ("max_hard_neg_topk_rate", max_hard_neg_topk_rate),
        ("max_error_rate", max_error_rate),
        ("max_overload_rate", max_overload_rate),
    ):
        if not is_finite_number(t_val) or not (0.0 <= float(t_val) <= 1.0):
            bad_thresholds.append(f"{t_name}={t_val!r} (must be finite in [0, 1])")
    if not is_finite_number(max_latency_regression_pct) or float(max_latency_regression_pct) < 0.0:
        bad_thresholds.append(f"max_latency_regression_pct={max_latency_regression_pct!r} (must be finite >= 0)")
    if not is_finite_number(min_health_availability_pct) or not (0.0 <= float(min_health_availability_pct) <= 100.0):
        bad_thresholds.append(f"min_health_availability_pct={min_health_availability_pct!r} (must be finite in [0, 100])")
    if not is_strict_int(min_health_probes) or min_health_probes < 1:
        bad_thresholds.append(f"min_health_probes={min_health_probes!r} (must be strict int >= 1)")
    for b_name, b_val in (
        ("require_full_sha256", require_full_sha256),
        ("require_human_evidence", require_human_evidence),
        ("require_human_approval", require_human_approval),
        ("require_parity_match", require_parity_match),
    ):
        if not is_strict_bool(b_val):
            bad_thresholds.append(f"{b_name}={b_val!r} (must be strict bool)")

    if bad_thresholds:
        _record("threshold_validation", False, EXIT_MALFORMED, "Invalid gate threshold(s): " + "; ".join(bad_thresholds))
        return {
            "schema_version": "1.0.0",
            "checked_at_utc": utc_now_iso(),
            "passed": False,
            "exit_code": EXIT_MALFORMED,
            "evidence_status": "invalid_thresholds",
            "approval_note": "Automated gate result only; does not grant human release approval.",
            "inputs": {},
            "thresholds": {k: (v if not isinstance(v, float) or math.isfinite(v) else str(v)) for k, v in thresholds_snapshot.items()},
            "checks": checks,
        }

    # Collect SHA-256 provenance of all supplied inputs that exist on disk
    inputs_provenance: Dict[str, Dict[str, Any]] = {}
    for inp_key, inp_path in (
        ("registry", registry_path),
        ("eval_results", eval_path),
        ("profile", profile_path),
        ("baseline", baseline_path),
        ("load_test", load_test_path),
    ):
        if inp_path is not None and inp_path.is_file():
            inputs_provenance[inp_key] = file_provenance(inp_path, project_root)

    # 1. Registry check
    reg_models_by_role: Dict[str, Dict[str, Any]] = {}
    reg_approval_status: Optional[str] = None
    reg_evidence_summary: Dict[str, int] = {"synthetic": 0, "measured": 0, "human": 0}
    reg_raw, err = _load_json(registry_path, "model registry")
    if err is not None:
        _record("model_registry", False, err[0], err[1])
    else:
        assert reg_raw is not None
        reg_report = validate_registry_manifest(
            reg_raw,
            project_root,
            cfg=cfg,
            verify_full_sha256=require_full_sha256,
            max_age_days=max_age_days,
            now_utc=ref_now,
            require_human_approval=require_human_approval,
        )
        reg_models_by_role = reg_report.get("models_by_role") or {}
        reg_approval_status = reg_report.get("approval_status")
        reg_evidence_summary = reg_report.get("evidence_summary") or reg_evidence_summary
        cat_map = {
            "malformed": EXIT_MALFORMED,
            "missing": EXIT_MISSING,
            "integrity": EXIT_INTEGRITY,
            "stale": EXIT_STALE,
        }
        code = cat_map.get(reg_report["failure_category"] or "", EXIT_INTEGRITY)
        _record(
            "model_registry",
            reg_report["ok"],
            code,
            "Validated registry artifacts, hashes, and config fingerprint."
            if reg_report["ok"]
            else "; ".join(reg_report["errors"]),
            {
                "approval_status": reg_approval_status,
                "evidence_summary": reg_evidence_summary,
                "warnings": reg_report.get("warnings"),
            },
        )

        # Verify source_sha256 binding in registry quality_evidence against supplied inputs.
        # Respects source_sha256_mode ("raw" | "lf_normalized") so Windows CRLF and Linux LF
        # checkouts produce identical verification results. Also fails closed when an alternate
        # eval/profile path is supplied that does not match any bound registry evidence artifact.
        def _digest_for_mode(prov_entry: Dict[str, Any], mode: Optional[str]) -> Optional[str]:
            effective = "raw" if mode is None else mode
            if effective == "lf_normalized":
                return prov_entry.get("sha256_lf") or prov_entry.get("sha256")
            if effective == "raw":
                return prov_entry.get("sha256")
            return None

        src_sha_errors: List[str] = []
        src_sha_code = EXIT_INTEGRITY
        eval_rel = normalize_rel_posix(relative_posix_or_name(eval_path, project_root))
        prof_rel = normalize_rel_posix(relative_posix_or_name(profile_path, project_root))
        eval_is_inside_root = False
        prof_is_inside_root = False
        try:
            eval_path.resolve().relative_to(project_root.resolve())
            eval_is_inside_root = True
        except ValueError:
            pass
        try:
            profile_path.resolve().relative_to(project_root.resolve())
            prof_is_inside_root = True
        except ValueError:
            pass

        bound_eval_entries: List[Tuple[int, str, str, Optional[str]]] = []
        bound_profile_entries: List[Tuple[int, str, str, Optional[str]]] = []
        eval_matched = False
        profile_matched = False
        human_eval_bound_matched = False

        for idx, ev_item in enumerate(reg_raw.get("quality_evidence") or []):
            if not isinstance(ev_item, dict):
                continue
            src_art = ev_item.get("source_artifact")
            src_sha = ev_item.get("source_sha256")
            src_mode = ev_item.get("source_sha256_mode")
            ev_type = ev_item.get("evidence_type")
            if not src_art or not src_sha:
                continue
            if src_mode is not None and src_mode not in VALID_SHA256_MODES:
                src_sha_errors.append(
                    f"registry quality_evidence[{idx}] has invalid source_sha256_mode={src_mode!r}."
                )
                src_sha_code = EXIT_MALFORMED
                continue
            src_norm = normalize_rel_posix(src_art)
            if ev_type in ("synthetic", "human"):
                bound_eval_entries.append((idx, src_norm, src_sha, src_mode))
            elif ev_type == "measured" or str(ev_item.get("evidence_id") or "") == "phase4-cpu-profile":
                bound_profile_entries.append((idx, src_norm, src_sha, src_mode))

            if eval_is_inside_root and src_norm == eval_rel and "eval_results" in inputs_provenance:
                eval_matched = True
                expected_eval_sha = _digest_for_mode(inputs_provenance["eval_results"], src_mode)
                if src_sha != expected_eval_sha:
                    src_sha_errors.append(
                        f"registry quality_evidence[{idx}] source_sha256 does not match supplied eval_results "
                        f"(mode={src_mode or 'raw'})."
                    )
                elif ev_type == "human" and ev_item.get("is_human_judgment") is True:
                    human_eval_bound_matched = True

            if prof_is_inside_root and src_norm == prof_rel and "profile" in inputs_provenance:
                profile_matched = True
                expected_prof_sha = _digest_for_mode(inputs_provenance["profile"], src_mode)
                if src_sha != expected_prof_sha:
                    src_sha_errors.append(
                        f"registry quality_evidence[{idx}] source_sha256 does not match supplied profile "
                        f"(mode={src_mode or 'raw'})."
                    )

        if bound_eval_entries and "eval_results" in inputs_provenance and not eval_matched:
            bound_paths = ", ".join(p for _, p, _, _ in bound_eval_entries)
            src_sha_errors.append(
                f"supplied eval_results ({eval_rel!r}) does not match registry-bound evidence artifact(s) "
                f"[{bound_paths}]; alternate paths cannot bypass evidence binding."
            )
        if bound_profile_entries and "profile" in inputs_provenance and not profile_matched:
            bound_paths = ", ".join(p for _, p, _, _ in bound_profile_entries)
            src_sha_errors.append(
                f"supplied profile ({prof_rel!r}) does not match registry-bound profile artifact(s) "
                f"[{bound_paths}]; alternate paths cannot bypass evidence binding."
            )
        if require_human_approval and "eval_results" in inputs_provenance and not human_eval_bound_matched:
            src_sha_errors.append(
                "strict human approval requires supplied eval_results to match a digest-bound human evidence entry in the registry."
            )
        if src_sha_errors:
            _record("registry_evidence_binding", False, src_sha_code, "; ".join(src_sha_errors))

    # 2. Quality evaluation artifact check (Phase 2)
    eval_raw, err = _load_json(eval_path, "evaluation results")
    has_human_evidence = False
    eval_integrity_ok = False
    if err is not None:
        _record("quality_evaluation", False, err[0], err[1])
    else:
        assert eval_raw is not None
        eval_errors_here = False

        cpd_err = _check_no_private_flag(eval_raw, "evaluation results")
        if cpd_err is not None:
            _record("quality_privacy", False, cpd_err[0], cpd_err[1])
            eval_errors_here = True

        fresh_err = _check_freshness(eval_raw, ("provenance", "generated_at_utc"), max_age_days, "evaluation results", ref_now)
        if fresh_err is not None:
            _record("quality_freshness", False, fresh_err[0], fresh_err[1])
            eval_errors_here = True
        else:
            _record("quality_freshness", True, EXIT_OK, "Evaluation artifact is within max age.")

        prov = eval_raw.get("provenance")
        ranking = eval_raw.get("ranking")
        if not isinstance(prov, dict) or not isinstance(ranking, dict):
            _record("quality_provenance", False, EXIT_MALFORMED, "Malformed evaluation results: 'provenance' and 'ranking' must be JSON objects.")
            eval_errors_here = True
        else:
            prov_cpd_err = _check_no_private_flag(prov, "evaluation provenance")
            if prov_cpd_err is not None:
                _record("quality_privacy", False, prov_cpd_err[0], prov_cpd_err[1])
                eval_errors_here = True

            # Strict boolean & source consistency checks
            rank_is_human = ranking.get("is_human_judgment")
            prov_is_human = prov.get("benchmark_is_human_judgment")
            rank_source = ranking.get("source")
            prov_source = prov.get("benchmark_source")
            prov_ok = True
            prov_code = EXIT_INTEGRITY
            prov_msgs: List[str] = []

            if "is_human_judgment" not in ranking or not is_strict_bool(rank_is_human):
                prov_ok = False
                prov_code = EXIT_MALFORMED
                prov_msgs.append("ranking.is_human_judgment must be a strict boolean.")
            if "benchmark_is_human_judgment" in prov and not is_strict_bool(prov_is_human):
                prov_ok = False
                prov_code = EXIT_MALFORMED
                prov_msgs.append("provenance.benchmark_is_human_judgment must be a strict boolean.")
            if prov_ok and is_strict_bool(prov_is_human) and prov_is_human is not rank_is_human:
                prov_ok = False
                prov_code = EXIT_INTEGRITY
                prov_msgs.append(
                    f"Human judgment mismatch: ranking.is_human_judgment={rank_is_human} != provenance.benchmark_is_human_judgment={prov_is_human}."
                )

            if rank_source is not None and (not isinstance(rank_source, str) or not rank_source.strip()):
                prov_ok = False
                prov_code = EXIT_MALFORMED
                prov_msgs.append("ranking.source must be a non-empty string.")
            if prov_source is not None and (not isinstance(prov_source, str) or not prov_source.strip()):
                prov_ok = False
                prov_code = EXIT_MALFORMED
                prov_msgs.append("provenance.benchmark_source must be a non-empty string.")
            if isinstance(rank_source, str) and isinstance(prov_source, str) and rank_source.strip() and prov_source.strip():
                if rank_source.strip() != prov_source.strip():
                    prov_ok = False
                    prov_code = EXIT_INTEGRITY
                    prov_msgs.append(f"Source mismatch: ranking.source={rank_source!r} != provenance.benchmark_source={prov_source!r}.")

            if prov_ok and rank_is_human is True:
                if prov_is_human is not True:
                    prov_ok = False
                    prov_code = EXIT_INTEGRITY
                    prov_msgs.append("Human evidence claim requires provenance.benchmark_is_human_judgment=true (strict bool).")
                effective_source = str(rank_source or prov_source or "").strip()
                if not effective_source:
                    prov_ok = False
                    prov_code = EXIT_INTEGRITY
                    prov_msgs.append("Human evidence claim requires non-empty ranking/provenance source.")
                haystack = " ".join([
                    effective_source,
                    str(ranking.get("benchmark_id") or ""),
                    str(prov.get("benchmark_path") or ""),
                ]).casefold()
                if any(marker in haystack for marker in _SYNTHETIC_MARKERS):
                    prov_ok = False
                    prov_code = EXIT_INTEGRITY
                    prov_msgs.append("Evaluation claims human judgment but source/benchmark metadata references synthetic/non-human data.")

            if not prov_ok:
                _record("quality_provenance", False, prov_code, "; ".join(prov_msgs))
                eval_errors_here = True

            # Checkpoint & scoring policy alignment against registry and active config
            policy_errors = _validate_eval_policy_and_checkpoints(prov, reg_models_by_role, cfg)
            if policy_errors:
                _record("quality_policy_and_checkpoints", False, EXIT_INTEGRITY, "; ".join(policy_errors))
                eval_errors_here = True
            else:
                _record(
                    "quality_policy_and_checkpoints",
                    True,
                    EXIT_OK,
                    "Evaluation checkpoints and scoring policy match registered models and active config.",
                )

            # Quality metrics validation (strict finite & bounded)
            macro = ranking.get("macro_metrics")
            if not isinstance(macro, dict):
                _record("quality_thresholds", False, EXIT_MALFORMED, "Malformed evaluation results: missing ranking.macro_metrics.")
                eval_errors_here = True
            else:
                metric_errors: List[str] = []
                ndcg = macro.get("ndcg_at_5")
                pw = macro.get("pairwise_accuracy")
                hn = macro.get("hard_negative_topk_rate")
                rec = macro.get("recall_at_5")
                for m_name, m_val in (
                    ("ndcg_at_5", ndcg),
                    ("pairwise_accuracy", pw),
                    ("hard_negative_topk_rate", hn),
                ):
                    if not is_finite_number(m_val):
                        metric_errors.append(f"{m_name} must be a finite number (got {m_val!r})")
                    elif not (0.0 <= float(m_val) <= 1.0):
                        metric_errors.append(f"{m_name}={m_val} outside [0.0, 1.0]")
                if rec is not None:
                    if not is_finite_number(rec) or not (0.0 <= float(rec) <= 1.0):
                        metric_errors.append(f"recall_at_5={rec!r} must be finite in [0.0, 1.0]")
                if "n_queries" in macro and (not is_strict_int(macro["n_queries"]) or macro["n_queries"] < 1):
                    metric_errors.append(f"macro_metrics.n_queries={macro['n_queries']!r} must be strict int >= 1")
                bsum = ranking.get("benchmark_summary")
                if bsum is not None:
                    if not isinstance(bsum, dict):
                        metric_errors.append("ranking.benchmark_summary must be a JSON object")
                    elif "n_queries" in bsum and (not is_strict_int(bsum["n_queries"]) or bsum["n_queries"] < 1):
                        metric_errors.append(f"benchmark_summary.n_queries={bsum['n_queries']!r} must be strict int >= 1")

                if metric_errors:
                    _record("quality_thresholds", False, EXIT_MALFORMED, "Malformed quality metrics: " + "; ".join(metric_errors))
                    eval_errors_here = True
                else:
                    ndcg_f = float(ndcg)
                    pw_f = float(pw)
                    hn_f = float(hn)
                    q_errors = []
                    if ndcg_f < min_ndcg_at_5:
                        q_errors.append(f"ndcg_at_5={ndcg_f:.4f} < {min_ndcg_at_5:.4f}")
                    if pw_f < min_pairwise_acc:
                        q_errors.append(f"pairwise_accuracy={pw_f:.4f} < {min_pairwise_acc:.4f}")
                    if hn_f > max_hard_neg_topk_rate:
                        q_errors.append(f"hard_negative_topk_rate={hn_f:.4f} > {max_hard_neg_topk_rate:.4f}")
                    ev_label = "human" if (prov_ok and rank_is_human is True) else "synthetic"
                    _record(
                        "quality_thresholds",
                        len(q_errors) == 0,
                        EXIT_REGRESSION,
                        (
                            f"Passed quality thresholds (evidence={ev_label})."
                            if not q_errors
                            else "Quality threshold failure: " + ", ".join(q_errors)
                        ),
                        {
                            "evidence_type": ev_label,
                            "is_human_judgment": bool(prov_ok and rank_is_human is True),
                            "ndcg_at_5": ndcg_f,
                            "pairwise_accuracy": pw_f,
                            "hard_negative_topk_rate": hn_f,
                        },
                    )
                    if not eval_errors_here and len(q_errors) == 0:
                        eval_integrity_ok = True
                        if prov_ok and rank_is_human is True:
                            has_human_evidence = True

    if reg_approval_status == "approved_human" and not (has_human_evidence and reg_evidence_summary.get("human", 0) > 0):
        _record(
            "registry_approval_consistency",
            False,
            EXIT_INTEGRITY,
            "Registry claims approval_status='approved_human' without verified human evaluation and registry evidence.",
        )

    if (require_human_evidence or require_human_approval) and not has_human_evidence:
        _record(
            "human_evidence_policy",
            False,
            EXIT_MISSING_HUMAN_EVIDENCE,
            "Policy requires verified human-adjudicated quality evidence, but only synthetic/invalid/missing evidence is present.",
        )

    # 3. CPU profile & baseline regression/parity/identity check
    prof_raw, err = _load_json(profile_path, "performance profile")
    if err is not None:
        _record("performance_profile", False, err[0], err[1])
    else:
        assert prof_raw is not None
        cpd_err = _check_no_private_flag(prof_raw, "performance profile")
        if cpd_err is not None:
            _record("profile_privacy", False, cpd_err[0], cpd_err[1])

        fresh_err = _check_freshness(prof_raw, ("generated_at_utc",), max_age_days, "performance profile", ref_now)
        if fresh_err is not None:
            _record("profile_freshness", False, fresh_err[0], fresh_err[1])
        else:
            _record("profile_freshness", True, EXIT_OK, "Performance profile is within max age.")

        prof_pipe = prof_raw.get("pipeline")
        prof_pdf_obj = prof_raw.get("pdf")
        if not isinstance(prof_pipe, dict) or not isinstance(prof_pdf_obj, dict):
            _record("performance_profile", False, EXIT_MALFORMED, "Malformed profile: 'pipeline' and 'pdf' must be JSON objects.")
        else:
            prof_stages = prof_pipe.get("stages_ms") or {}
            prof_total = ((prof_stages.get("total_ms") or {}).get("mean_ms")) if isinstance(prof_stages, dict) else None
            prof_synth = prof_pdf_obj.get("synthetic") if isinstance(prof_pdf_obj.get("synthetic"), dict) else {}
            prof_pdf = ((prof_synth.get("batch_ms") or {}).get("mean_ms")) if isinstance(prof_synth.get("batch_ms"), dict) else None
            prof_real_obj = prof_pdf_obj.get("real_local_aggregate") if isinstance(prof_pdf_obj.get("real_local_aggregate"), dict) else None
            prof_real_pdf = ((prof_real_obj.get("batch_ms") or {}).get("mean_ms")) if (prof_real_obj and isinstance(prof_real_obj.get("batch_ms"), dict)) else None
            prof_parity = prof_pipe.get("parity_sha256")
            prof_pdf_synth_parity = prof_pdf_obj.get("synthetic_parity_sha256")
            prof_pdf_real_parity = prof_pdf_obj.get("real_parity_sha256")

            if (
                not is_finite_number(prof_total)
                or float(prof_total) <= 0.0
                or not is_finite_number(prof_pdf)
                or float(prof_pdf) <= 0.0
                or (prof_real_pdf is not None and (not is_finite_number(prof_real_pdf) or float(prof_real_pdf) <= 0.0))
            ):
                _record("performance_profile", False, EXIT_MALFORMED, "Malformed profile: missing or non-positive/non-finite pipeline/pdf mean_ms.")
            else:
                _record(
                    "performance_profile",
                    True,
                    EXIT_OK,
                    f"Measured CPU profile valid (pipeline mean={float(prof_total):.2f}ms, pdf batch mean={float(prof_pdf):.2f}ms).",
                    {"pipeline_mean_ms": float(prof_total), "pdf_batch_mean_ms": float(prof_pdf)},
                )

            # Check profile checkpoints against registry
            if reg_models_by_role and prof_pipe.get("checkpoints") is not None:
                p_ckpt_errors = _compare_checkpoints_map("profile", prof_pipe.get("checkpoints"), "registry", reg_models_by_role)
                if p_ckpt_errors:
                    _record("profile_checkpoints", False, EXIT_INTEGRITY, "; ".join(p_ckpt_errors))

            if baseline_path is not None:
                base_raw, b_err = _load_json(baseline_path, "baseline profile")
                if b_err is not None:
                    _record("baseline_comparison", False, b_err[0], b_err[1])
                else:
                    assert base_raw is not None
                    b_cpd = _check_no_private_flag(base_raw, "baseline profile")
                    if b_cpd is not None:
                        _record("baseline_privacy", False, b_cpd[0], b_cpd[1])

                    b_fresh = _check_freshness(base_raw, ("generated_at_utc",), max_age_days, "baseline profile", ref_now)
                    if b_fresh is not None:
                        _record("baseline_freshness", False, b_fresh[0], b_fresh[1])
                    else:
                        _record("baseline_freshness", True, EXIT_OK, "Baseline profile is within max age.")

                    base_pipe = base_raw.get("pipeline")
                    base_pdf_obj = base_raw.get("pdf")
                    if not isinstance(base_pipe, dict) or not isinstance(base_pdf_obj, dict):
                        _record("baseline_comparison", False, EXIT_MALFORMED, "Malformed baseline profile: 'pipeline' and 'pdf' must be JSON objects.")
                    else:
                        # Compare environment, workload, and model identities
                        id_errors: List[str] = []
                        prof_env = prof_raw.get("environment")
                        base_env = base_raw.get("environment")
                        if prof_env is not None or base_env is not None:
                            if not isinstance(prof_env, dict) or not isinstance(base_env, dict):
                                id_errors.append("Both baseline and profile must have object 'environment' metadata.")
                            else:
                                for k in _ENV_MATCH_KEYS:
                                    if k in base_env or k in prof_env:
                                        if base_env.get(k) != prof_env.get(k):
                                            id_errors.append(f"Environment mismatch on '{k}': baseline={base_env.get(k)!r} vs profile={prof_env.get(k)!r}.")
                                b_ev = base_env.get("env")
                                p_ev = prof_env.get("env")
                                if b_ev is not None or p_ev is not None:
                                    if not isinstance(b_ev, dict) or not isinstance(p_ev, dict):
                                        id_errors.append("Environment 'env' dict missing/malformed.")
                                    else:
                                        for k in _ENV_VAR_MATCH_KEYS:
                                            if b_ev.get(k) != p_ev.get(k):
                                                id_errors.append(f"Env var mismatch on '{k}': baseline={b_ev.get(k)!r} vs profile={p_ev.get(k)!r}.")

                        for k in _PIPELINE_WORKLOAD_KEYS:
                            if k in base_pipe or k in prof_pipe:
                                if base_pipe.get(k) != prof_pipe.get(k):
                                    id_errors.append(f"Pipeline workload mismatch on '{k}': baseline={base_pipe.get(k)!r} vs profile={prof_pipe.get(k)!r}.")

                        for k in _PDF_WORKLOAD_KEYS:
                            if k in base_pdf_obj or k in prof_pdf_obj:
                                if base_pdf_obj.get(k) != prof_pdf_obj.get(k):
                                    id_errors.append(f"PDF workload mismatch on '{k}': baseline={base_pdf_obj.get(k)!r} vs profile={prof_pdf_obj.get(k)!r}.")

                        base_synth = base_pdf_obj.get("synthetic") if isinstance(base_pdf_obj.get("synthetic"), dict) else {}
                        for k in ("docs_per_batch", "total_pages_per_batch"):
                            if k in base_synth or k in prof_synth:
                                if base_synth.get(k) != prof_synth.get(k):
                                    id_errors.append(f"PDF synthetic workload mismatch on '{k}': baseline={base_synth.get(k)!r} vs profile={prof_synth.get(k)!r}.")

                        base_real_obj = base_pdf_obj.get("real_local_aggregate") if isinstance(base_pdf_obj.get("real_local_aggregate"), dict) else None
                        if (base_real_obj is None) != (prof_real_obj is None):
                            id_errors.append("PDF real_local_aggregate present in only one of baseline/profile.")
                        elif base_real_obj is not None and prof_real_obj is not None:
                            for k in ("docs_per_batch", "total_pages_per_batch", "source_count"):
                                if base_real_obj.get(k) != prof_real_obj.get(k):
                                    id_errors.append(f"PDF real workload mismatch on '{k}': baseline={base_real_obj.get(k)!r} vs profile={prof_real_obj.get(k)!r}.")

                        if base_pipe.get("checkpoints") is not None or prof_pipe.get("checkpoints") is not None:
                            if not isinstance(base_pipe.get("checkpoints"), dict) or not isinstance(prof_pipe.get("checkpoints"), dict):
                                id_errors.append("Checkpoint metadata missing in baseline or profile.")
                            else:
                                id_errors.extend(_compare_checkpoints_map("profile", prof_pipe.get("checkpoints"), "baseline", base_pipe["checkpoints"]))
                                if reg_models_by_role:
                                    id_errors.extend(_compare_checkpoints_map("baseline", base_pipe.get("checkpoints"), "registry", reg_models_by_role))

                        if id_errors:
                            _record("baseline_identity_match", False, EXIT_INTEGRITY, "; ".join(id_errors))
                        else:
                            _record("baseline_identity_match", True, EXIT_OK, "Baseline and profile environment, workload, and model identities match.")

                        base_stages = base_pipe.get("stages_ms") or {}
                        base_total = ((base_stages.get("total_ms") or {}).get("mean_ms")) if isinstance(base_stages, dict) else None
                        base_pdf = ((base_synth.get("batch_ms") or {}).get("mean_ms")) if isinstance(base_synth.get("batch_ms"), dict) else None
                        base_real_pdf = ((base_real_obj.get("batch_ms") or {}).get("mean_ms")) if (base_real_obj and isinstance(base_real_obj.get("batch_ms"), dict)) else None
                        base_parity = base_pipe.get("parity_sha256")
                        base_pdf_synth_parity = base_pdf_obj.get("synthetic_parity_sha256")
                        base_pdf_real_parity = base_pdf_obj.get("real_parity_sha256")

                        if require_parity_match:
                            par_errors: List[str] = []
                            if not is_hex_string(prof_parity, 64) or not is_hex_string(base_parity, 64) or prof_parity != base_parity:
                                par_errors.append(
                                    f"pipeline parity mismatch: baseline={str(base_parity)[:16]} current={str(prof_parity)[:16]}"
                                )
                            if prof_pdf_synth_parity is not None or base_pdf_synth_parity is not None:
                                if (
                                    not is_hex_string(prof_pdf_synth_parity, 64)
                                    or not is_hex_string(base_pdf_synth_parity, 64)
                                    or prof_pdf_synth_parity != base_pdf_synth_parity
                                ):
                                    par_errors.append(
                                        f"pdf synthetic parity mismatch: baseline={str(base_pdf_synth_parity)[:16]} current={str(prof_pdf_synth_parity)[:16]}"
                                    )
                            if prof_pdf_real_parity is not None or base_pdf_real_parity is not None:
                                if (
                                    not is_hex_string(prof_pdf_real_parity, 64)
                                    or not is_hex_string(base_pdf_real_parity, 64)
                                    or prof_pdf_real_parity != base_pdf_real_parity
                                ):
                                    par_errors.append(
                                        f"pdf real parity mismatch: baseline={str(base_pdf_real_parity)[:16]} current={str(prof_pdf_real_parity)[:16]}"
                                    )
                            _record(
                                "parity_check",
                                len(par_errors) == 0,
                                EXIT_INTEGRITY,
                                "Exact ranking/evidence and PDF parity digests match baseline."
                                if not par_errors
                                else "; ".join(par_errors),
                            )

                        if (
                            not is_finite_number(base_total)
                            or float(base_total) <= 0.0
                            or not is_finite_number(base_pdf)
                            or float(base_pdf) <= 0.0
                            or (base_real_pdf is not None and (not is_finite_number(base_real_pdf) or float(base_real_pdf) <= 0.0))
                        ):
                            _record("latency_regression", False, EXIT_MALFORMED, "Malformed baseline profile: invalid mean_ms.")
                        elif is_finite_number(prof_total) and float(prof_total) > 0.0 and is_finite_number(prof_pdf) and float(prof_pdf) > 0.0:
                            pipe_delta_pct = ((float(prof_total) - float(base_total)) / float(base_total)) * 100.0
                            pdf_delta_pct = ((float(prof_pdf) - float(base_pdf)) / float(base_pdf)) * 100.0
                            reg_errors = []
                            metrics_out: Dict[str, Any] = {
                                "pipeline_delta_pct": round(pipe_delta_pct, 2),
                                "pdf_delta_pct": round(pdf_delta_pct, 2),
                                "max_allowed_regression_pct": max_latency_regression_pct,
                            }
                            if pipe_delta_pct > max_latency_regression_pct:
                                reg_errors.append(f"pipeline mean regressed +{pipe_delta_pct:.1f}% > +{max_latency_regression_pct:.1f}%")
                            if pdf_delta_pct > max_latency_regression_pct:
                                reg_errors.append(f"pdf batch mean regressed +{pdf_delta_pct:.1f}% > +{max_latency_regression_pct:.1f}%")
                            if prof_real_pdf is not None and base_real_pdf is not None:
                                real_delta_pct = ((float(prof_real_pdf) - float(base_real_pdf)) / float(base_real_pdf)) * 100.0
                                metrics_out["pdf_real_delta_pct"] = round(real_delta_pct, 2)
                                if real_delta_pct > max_latency_regression_pct:
                                    reg_errors.append(f"pdf real batch mean regressed +{real_delta_pct:.1f}% > +{max_latency_regression_pct:.1f}%")
                            _record(
                                "latency_regression",
                                len(reg_errors) == 0,
                                EXIT_REGRESSION,
                                (
                                    f"No latency regression (pipeline {pipe_delta_pct:+.1f}%, pdf {pdf_delta_pct:+.1f}%)."
                                    if not reg_errors
                                    else "; ".join(reg_errors)
                                ),
                                metrics_out,
                            )

    # 4. Optional load test gate
    if load_test_path is not None:
        lt_raw, lt_err = _load_json(load_test_path, "load test artifact")
        if lt_err is not None:
            _record("load_test_gate", False, lt_err[0], lt_err[1])
        else:
            assert lt_raw is not None
            lt_cpd = _check_no_private_flag(lt_raw, "load test artifact")
            if lt_cpd is not None:
                _record("load_test_privacy", False, lt_cpd[0], lt_cpd[1])

            lt_fresh = _check_freshness(lt_raw, ("generated_at_utc",), max_age_days, "load test artifact", ref_now)
            if lt_fresh is not None:
                _record("load_test_freshness", False, lt_fresh[0], lt_fresh[1])
            else:
                _record("load_test_freshness", True, EXIT_OK, "Load test artifact is within max age.")

            lt_malformed: List[str] = []
            if "scope" in lt_raw and lt_raw.get("scope") != "local_loopback_bounded":
                lt_malformed.append(f"unexpected load test scope={lt_raw.get('scope')!r}")
            if "target_host" in lt_raw and lt_raw.get("target_host") != "loopback":
                lt_malformed.append(f"unexpected load test target_host={lt_raw.get('target_host')!r}")

            warm_counts, warm_errs = _validate_summary_block(lt_raw.get("warm_summary"), "warm_summary")
            lt_malformed.extend(warm_errs)
            if "cold_summary" in lt_raw and lt_raw.get("cold_summary") is not None:
                _, cold_errs = _validate_summary_block(lt_raw.get("cold_summary"), "cold_summary")
                lt_malformed.extend(cold_errs)
            if "by_concurrency" in lt_raw and lt_raw.get("by_concurrency") is not None:
                bc = lt_raw.get("by_concurrency")
                if not isinstance(bc, list) or not bc:
                    lt_malformed.append("Malformed by_concurrency: expected non-empty list.")
                else:
                    for idx, row in enumerate(bc):
                        _, row_errs = _validate_summary_block(row, f"by_concurrency[{idx}]")
                        lt_malformed.extend(row_errs)
                        if isinstance(row, dict) and (not is_strict_int(row.get("concurrency")) or row.get("concurrency") < 1):
                            lt_malformed.append(f"Malformed by_concurrency[{idx}].concurrency: expected strict int >= 1.")

            health = lt_raw.get("health_during_load")
            health_ok_cnt: Optional[int] = None
            health_probe_cnt: Optional[int] = None
            health_avail_pct: Optional[float] = None
            if not isinstance(health, dict):
                lt_malformed.append("Malformed load test artifact: missing 'health_during_load' object.")
            else:
                pc = health.get("probe_count")
                oc = health.get("ok_count")
                ap = health.get("availability_pct")
                if not is_strict_int(pc) or pc < 1:
                    lt_malformed.append(f"Malformed health_during_load.probe_count={pc!r} (expected strict int >= 1).")
                elif not is_strict_int(oc) or oc < 0 or oc > pc:
                    lt_malformed.append(f"Malformed health_during_load.ok_count={oc!r} (expected int in [0, {pc}]).")
                elif not is_finite_number(ap) or not (0.0 <= float(ap) <= 100.0):
                    lt_malformed.append(f"Malformed health_during_load.availability_pct={ap!r} (expected finite in [0, 100]).")
                else:
                    computed_avail = (oc / pc) * 100.0
                    if abs(float(ap) - computed_avail) > 0.15:
                        lt_malformed.append(
                            f"Inconsistent health_during_load.availability_pct={ap} vs ok_count/probe_count={computed_avail:.2f}%."
                        )
                    else:
                        health_probe_cnt = pc
                        health_ok_cnt = oc
                        health_avail_pct = computed_avail
                if "latency_ms" in health and health.get("latency_ms") is not None:
                    hlat = health.get("latency_ms")
                    if not isinstance(hlat, dict):
                        lt_malformed.append("Malformed health_during_load.latency_ms: expected object.")
                    else:
                        for stat_k in ("total_ms", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "min_ms", "max_ms"):
                            if stat_k in hlat and (not is_finite_number(hlat[stat_k]) or float(hlat[stat_k]) < 0.0):
                                lt_malformed.append(f"Malformed health_during_load.latency_ms.{stat_k}.")

            if lt_malformed or warm_counts is None or health_probe_cnt is None or health_ok_cnt is None or health_avail_pct is None:
                _record(
                    "load_test_gate",
                    False,
                    EXIT_MALFORMED,
                    "Malformed load test artifact: " + "; ".join(lt_malformed or ["invalid warm_summary"]),
                )
            elif warm_counts["total_requests"] < 1:
                _record("load_test_gate", False, EXIT_MALFORMED, "Malformed load test artifact: warm_summary.total_requests must be >= 1.")
            else:
                total = warm_counts["total_requests"]
                success_cnt = warm_counts["success_count"]
                overload_cnt = warm_counts["overload_count"]
                errors_cnt = warm_counts["error_count"] + warm_counts["timeout_count"]
                err_rate = errors_cnt / total
                overload_rate = overload_cnt / total

                lt_failures: List[str] = []
                if success_cnt < 1:
                    lt_failures.append(f"success_count={success_cnt} < 1 (no successful requests)")
                if err_rate > max_error_rate:
                    lt_failures.append(f"error_rate={err_rate:.4f} > max_error_rate={max_error_rate:.4f}")
                if overload_rate > max_overload_rate:
                    lt_failures.append(f"overload_rate={overload_rate:.4f} > max_overload_rate={max_overload_rate:.4f}")
                if health_probe_cnt < min_health_probes:
                    lt_failures.append(f"health probe_count={health_probe_cnt} < min_health_probes={min_health_probes}")
                if health_avail_pct < min_health_availability_pct:
                    lt_failures.append(
                        f"health availability_pct={health_avail_pct:.2f}% < min={min_health_availability_pct:.2f}%"
                    )

                _record(
                    "load_test_gate",
                    len(lt_failures) == 0,
                    EXIT_REGRESSION,
                    (
                        f"Warm load test passed (n={total}, ok={success_cnt}, overload_rate={overload_rate:.4f}, "
                        f"error_rate={err_rate:.4f}, health={health_avail_pct:.2f}%)."
                        if not lt_failures
                        else "Load test gate failure: " + "; ".join(lt_failures)
                    ),
                    {
                        "total_requests": total,
                        "success_count": success_cnt,
                        "overload_count": overload_cnt,
                        "overload_rate": round(overload_rate, 4),
                        "max_overload_rate": max_overload_rate,
                        "error_and_timeout_count": errors_cnt,
                        "error_rate": round(err_rate, 4),
                        "max_error_rate": max_error_rate,
                        "health_probe_count": health_probe_cnt,
                        "health_ok_count": health_ok_cnt,
                        "health_availability_pct": round(health_avail_pct, 2),
                        "min_health_availability_pct": min_health_availability_pct,
                    },
                )

    if has_human_evidence and eval_integrity_ok and reg_evidence_summary.get("human", 0) > 0:
        evidence_status = "human_verified"
    elif has_human_evidence and eval_integrity_ok:
        evidence_status = "human_eval_unregistered"
    else:
        evidence_status = "synthetic_and_measured_only"

    return {
        "schema_version": "1.0.0",
        "checked_at_utc": utc_now_iso(),
        "passed": worst_code == EXIT_OK,
        "exit_code": worst_code,
        "evidence_status": evidence_status,
        "approval_note": "Automated gate result only; does not grant human release approval.",
        "inputs": inputs_provenance,
        "thresholds": thresholds_snapshot,
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fail-closed Phase 4 release gate for TriadRank ATS.")
    parser.add_argument("--registry", type=Path, default=PROJECT_ROOT / "docs/phase4/model_registry.json")
    parser.add_argument("--eval-results", type=Path, default=PROJECT_ROOT / "docs/phase2/results.json")
    parser.add_argument("--profile", type=Path, default=PROJECT_ROOT / "docs/phase4/after.json")
    parser.add_argument("--baseline", type=Path, default=PROJECT_ROOT / "docs/phase4/baseline.json")
    parser.add_argument("--load-test", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-age-days", type=float, default=90.0)
    parser.add_argument("--min-ndcg-at-5", type=float, default=0.70)
    parser.add_argument("--min-pairwise-acc", type=float, default=0.65)
    parser.add_argument("--max-hard-neg-topk-rate", type=float, default=0.50)
    parser.add_argument("--max-latency-regression-pct", type=float, default=15.0)
    parser.add_argument("--max-error-rate", type=float, default=0.01)
    parser.add_argument("--max-overload-rate", type=float, default=0.25)
    parser.add_argument("--min-health-availability-pct", type=float, default=99.0)
    parser.add_argument("--min-health-probes", type=int, default=1)
    parser.add_argument("--skip-full-sha256", action="store_true")
    parser.add_argument("--require-human-evidence", action="store_true")
    parser.add_argument("--require-human-approval", action="store_true")
    parser.add_argument("--allow-parity-change", action="store_true")
    args = parser.parse_args()

    result = evaluate_release_gate(
        registry_path=args.registry,
        eval_path=args.eval_results,
        profile_path=args.profile,
        baseline_path=args.baseline,
        load_test_path=args.load_test,
        max_age_days=args.max_age_days,
        min_ndcg_at_5=args.min_ndcg_at_5,
        min_pairwise_acc=args.min_pairwise_acc,
        max_hard_neg_topk_rate=args.max_hard_neg_topk_rate,
        max_latency_regression_pct=args.max_latency_regression_pct,
        max_error_rate=args.max_error_rate,
        max_overload_rate=args.max_overload_rate,
        min_health_availability_pct=args.min_health_availability_pct,
        min_health_probes=args.min_health_probes,
        require_full_sha256=not args.skip_full_sha256,
        require_human_evidence=args.require_human_evidence,
        require_human_approval=args.require_human_approval,
        require_parity_match=not args.allow_parity_change,
    )
    if args.out is not None:
        write_json_atomic(args.out, result)
    print(json.dumps(result, indent=2))
    return int(result["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
