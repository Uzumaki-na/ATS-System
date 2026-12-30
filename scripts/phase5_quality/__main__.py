"""CLI entry point for Phase 5 opt-in model quality audit: python -m scripts.phase5_quality."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase5_quality.evaluator import run_quality_audit
from scripts.phase5_quality.evaluator_v2 import run_quality_audit_v2


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError(f"Expected integer >= 1, got {value}")
    return value


def _cmd_evaluate(args: argparse.Namespace) -> int:
    for logger_name in ("pipeline.inference", "transformers", "huggingface_hub", "models"):
        logging.getLogger(logger_name).setLevel(logging.ERROR)
    results = run_quality_audit(
        benchmark_path=Path(args.benchmark),
        phase2_results_path=Path(args.phase2_results),
        out_json=Path(args.out_json),
        out_md=Path(args.out_md) if args.out_md else None,
        device=args.device,
        top_k=args.top_k,
        seed=args.seed,
    )
    print(json.dumps({
        "out_json": args.out_json,
        "out_md": args.out_md,
        "baseline_parity_verified": results["baseline_parity"]["verified"],
        "baseline_macro": results["ranking_variants"]["baseline"]["macro_metrics"],
        "candidate_v1_macro": results["ranking_variants"]["candidate_v1"]["macro_metrics"],
        "negation_probes": {
            "passed": results["negation_probes"]["exact_pass_count"],
            "total": results["negation_probes"]["n_probes"],
        },
        "promotion_approved": results["promotion_gates"]["promotion_approved"],
        "blocking_gates": results["promotion_gates"]["blocking_reasons"],
    }, indent=2))
    return 0


def _cmd_evaluate_v2(args: argparse.Namespace) -> int:
    for logger_name in ("pipeline.inference", "transformers", "huggingface_hub", "models"):
        logging.getLogger(logger_name).setLevel(logging.ERROR)
    results = run_quality_audit_v2(
        benchmark_path=Path(args.benchmark),
        phase2_results_path=Path(args.phase2_results),
        out_json=Path(args.out_json),
        out_md=Path(args.out_md) if args.out_md else None,
        device=args.device,
        top_k=args.top_k,
        seed=args.seed,
    )
    print(json.dumps({
        "out_json": args.out_json,
        "out_md": args.out_md,
        "baseline_parity_verified": results["baseline_parity"]["verified"],
        "benchmark_baseline_macro": results["benchmark_ranking_variants"]["baseline"]["macro_metrics"],
        "benchmark_v1_macro": results["benchmark_ranking_variants"]["candidate_v1"]["macro_metrics"],
        "benchmark_v2_macro": results["benchmark_ranking_variants"]["candidate_v2"]["macro_metrics"],
        "independent_baseline_macro": results["independent_ranking_variants"]["baseline"]["macro_metrics"],
        "independent_v2_macro": results["independent_ranking_variants"]["candidate_v2"]["macro_metrics"],
        "negation_v1_aug": {
            "ext_cov": results["negation_probes"]["v1_suite"]["v2_jd_augmented"]["extraction_coverage_rate"],
            "neg_exact": results["negation_probes"]["v1_suite"]["v2_jd_augmented"]["negation_exact_pass_count"],
            "n": results["negation_probes"]["v1_suite"]["v2_jd_augmented"]["n_probes"],
        },
        "negation_v2_aug": {
            "ext_cov": results["negation_probes"]["v2_suite"]["v2_jd_augmented"]["extraction_coverage_rate"],
            "neg_exact": results["negation_probes"]["v2_suite"]["v2_jd_augmented"]["negation_exact_pass_count"],
            "n": results["negation_probes"]["v2_suite"]["v2_jd_augmented"]["n_probes"],
        },
        "promotion_approved": results["promotion_gates"]["promotion_approved"],
        "blocking_gates": results["promotion_gates"]["blocking_reasons"],
    }, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.phase5_quality",
        description="TriadRank ATS Phase 5 opt-in quality audit & mitigation comparison suite.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_ev = sub.add_parser("evaluate", help="Compare baseline vs opt-in candidate mitigations offline.")
    p_ev.add_argument("--benchmark", default="benchmarks/phase2/synthetic_benchmark.json")
    p_ev.add_argument("--phase2-results", default="docs/phase2/results.json")
    p_ev.add_argument("--out-json", default="docs/phase5/quality_results.json")
    p_ev.add_argument("--out-md", default="docs/phase5/quality_report.md")
    p_ev.add_argument("--device", default="cpu")
    p_ev.add_argument("--top-k", type=_positive_int, default=5)
    p_ev.add_argument("--seed", type=int, default=42)
    p_ev.set_defaults(func=_cmd_evaluate)

    p_v2 = sub.add_parser("evaluate-v2", help="Compare baseline vs v1 vs opt-in v2 mitigations offline.")
    p_v2.add_argument("--benchmark", default="benchmarks/phase2/synthetic_benchmark.json")
    p_v2.add_argument("--phase2-results", default="docs/phase2/results.json")
    p_v2.add_argument("--out-json", default="docs/phase5/quality_v2_results.json")
    p_v2.add_argument("--out-md", default="docs/phase5/quality_v2_report.md")
    p_v2.add_argument("--device", default="cpu")
    p_v2.add_argument("--top-k", type=_positive_int, default=5)
    p_v2.add_argument("--seed", type=int, default=42)
    p_v2.set_defaults(func=_cmd_evaluate_v2)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
