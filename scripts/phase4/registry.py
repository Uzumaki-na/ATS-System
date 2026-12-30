"""CLI for building and validating the versioned local TriadRank model registry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config
from pipeline.registry import _default_app_version, create_registry_manifest, validate_registry_manifest
from scripts.phase4.common import (
    is_finite_number,
    is_strict_bool,
    load_json_strict,
    relative_posix_or_name,
    sha256_lf_normalized,
    write_json_atomic,
)


def _collect_default_evidence(phase2_path: Path, profile_path: Path) -> List[Dict[str, Any]]:
    evidence: List[Dict[str, Any]] = []
    if phase2_path.is_file():
        raw = load_json_strict(phase2_path)
        if not isinstance(raw, dict):
            raise ValueError(f"Phase 2 results root must be a JSON object: {phase2_path}")
        ranking = raw.get("ranking")
        prov = raw.get("provenance")
        if not isinstance(ranking, dict) or not isinstance(prov, dict):
            raise ValueError(f"Phase 2 results missing 'ranking' or 'provenance' object: {phase2_path}")
        macro = ranking.get("macro_metrics")
        if not isinstance(macro, dict):
            raise ValueError(f"Phase 2 results missing 'ranking.macro_metrics': {phase2_path}")
        is_human = ranking.get("is_human_judgment")
        if not is_strict_bool(is_human):
            raise ValueError(f"Phase 2 ranking.is_human_judgment must be a strict boolean: {phase2_path}")
        prov_is_human = prov.get("benchmark_is_human_judgment")
        if prov_is_human is not None:
            if not is_strict_bool(prov_is_human) or prov_is_human is not is_human:
                raise ValueError("Phase 2 provenance.benchmark_is_human_judgment disagrees with ranking.is_human_judgment")
        evidence.append({
            "evidence_id": str(ranking.get("benchmark_id") or "phase2-eval"),
            "evidence_type": "human" if is_human else "synthetic",
            "is_human_judgment": is_human,
            "source_artifact": relative_posix_or_name(phase2_path, PROJECT_ROOT),
            "source_sha256": sha256_lf_normalized(phase2_path),
            "source_sha256_mode": "lf_normalized",
            "generated_at_utc": prov.get("generated_at_utc"),
            "summary_metrics": {
                "n_queries": macro.get("n_queries"),
                "ndcg_at_5": macro.get("ndcg_at_5"),
                "recall_at_5": macro.get("recall_at_5"),
                "pairwise_accuracy": macro.get("pairwise_accuracy"),
                "hard_negative_topk_rate": macro.get("hard_negative_topk_rate"),
            },
            "note": "Synthetic authored benchmark; never treat as human adjudication." if not is_human else "",
        })
    if profile_path.is_file():
        raw = load_json_strict(profile_path)
        if not isinstance(raw, dict):
            raise ValueError(f"Profile results root must be a JSON object: {profile_path}")
        pipe = raw.get("pipeline") or {}
        stages = pipe.get("stages_ms") or {}
        evidence.append({
            "evidence_id": "phase4-cpu-profile",
            "evidence_type": "measured",
            "is_human_judgment": False,
            "source_artifact": relative_posix_or_name(profile_path, PROJECT_ROOT),
            "source_sha256": sha256_lf_normalized(profile_path),
            "source_sha256_mode": "lf_normalized",
            "generated_at_utc": raw.get("generated_at_utc"),
            "summary_metrics": {
                "device": (raw.get("environment") or {}).get("env", {}).get("MODEL_DEVICE") or "cpu",
                "threads": pipe.get("torch_num_threads"),
                "total_mean_ms": (stages.get("total_ms") or {}).get("mean_ms"),
                "total_p95_ms": (stages.get("total_ms") or {}).get("p95_ms"),
                "parity_sha256": pipe.get("parity_sha256"),
            },
            "note": "Measured local CPU latency profile on synthetic benchmark queries.",
        })
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or validate local TriadRank model registry.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Generate a registry manifest from local checkpoints.")
    p_build.add_argument("--out", type=Path, default=PROJECT_ROOT / "docs/phase4/model_registry.json")
    p_build.add_argument("--version", type=str, default=_default_app_version())
    p_build.add_argument("--phase2-results", type=Path, default=PROJECT_ROOT / "docs/phase2/results.json")
    p_build.add_argument("--profile-results", type=Path, default=PROJECT_ROOT / "docs/phase4/after.json")
    p_build.add_argument("--skip-full-sha256", action="store_true")

    p_val = sub.add_parser("validate", help="Validate an existing registry manifest.")
    p_val.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "docs/phase4/model_registry.json")
    p_val.add_argument("--max-age-days", type=float, default=90.0)
    p_val.add_argument("--skip-full-sha256", action="store_true")
    p_val.add_argument("--no-config-check", action="store_true")
    p_val.add_argument("--require-human-approval", action="store_true")

    args = parser.parse_args()

    if args.command == "build":
        try:
            evidence = _collect_default_evidence(args.phase2_results, args.profile_results)
            manifest = create_registry_manifest(
                PROJECT_ROOT,
                config,
                version=args.version,
                quality_evidence=evidence,
                include_full_sha256=not args.skip_full_sha256,
            )
            write_json_atomic(args.out, manifest)
            print(f"Wrote registry manifest to {args.out} ({len(manifest['models'])} artifacts)")
            return 0
        except FileNotFoundError as exc:
            print(f"ERROR (missing): {exc}", file=sys.stderr)
            return 3
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    if args.command == "validate":
        if not is_finite_number(args.max_age_days) or float(args.max_age_days) <= 0.0:
            print(f"FAIL (malformed): Invalid --max-age-days {args.max_age_days!r}", file=sys.stderr)
            return 2
        if not args.manifest.is_file():
            print(f"FAIL (missing): Registry manifest not found: {args.manifest}", file=sys.stderr)
            return 3
        try:
            raw = load_json_strict(args.manifest)
        except Exception as exc:
            print(f"FAIL (malformed): Could not parse {args.manifest}: {exc}", file=sys.stderr)
            return 2

        report = validate_registry_manifest(
            raw,
            PROJECT_ROOT,
            cfg=None if args.no_config_check else config,
            verify_full_sha256=not args.skip_full_sha256,
            max_age_days=args.max_age_days,
            require_human_approval=args.require_human_approval,
        )
        print(json.dumps(report, indent=2))
        if report["ok"]:
            return 0
        cat_to_code = {
            "malformed": 2,
            "missing": 3,
            "integrity": 4,
            "stale": 5,
        }
        return cat_to_code.get(report["failure_category"] or "", 4)

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
