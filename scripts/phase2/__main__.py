"""CLI entry point for TriadRank Phase 2: python -m scripts.phase2 <command>."""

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

from config import config
from scripts.phase2.benchmark import (
    convert_judgments_to_benchmark,
    export_blind_labeling_sheet,
    import_human_judgments,
    load_benchmark,
    validate_benchmark,
)
from scripts.phase2.runner import run_evaluation


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError(f"Expected a positive integer >= 1, got {value}")
    return value


def _nonnegative_int(raw: str) -> int:
    value = int(raw)
    if value < 0:
        raise argparse.ArgumentTypeError(f"Expected a nonnegative integer >= 0, got {value}")
    return value


def _cmd_validate(args: argparse.Namespace) -> int:
    allowed = set(config["categories"]["name_to_id"].keys())
    data = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    summary = validate_benchmark(data, allowed_categories=allowed)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_export_blind(args: argparse.Namespace) -> int:
    allowed = set(config["categories"]["name_to_id"].keys())
    bench = load_benchmark(args.benchmark, allowed_categories=allowed)
    summary = export_blind_labeling_sheet(bench, args.out_sheet, args.out_key, seed=args.seed)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_import_judgments(args: argparse.Namespace) -> int:
    imported = import_human_judgments(args.judgments, args.key)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(imported, indent=2), encoding="utf-8")
    summary = {k: v for k, v in imported.items() if k != "judgments"}
    summary["output_path"] = str(out)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_build_human_benchmark(args: argparse.Namespace) -> int:
    allowed = set(config["categories"]["name_to_id"].keys())
    summary = convert_judgments_to_benchmark(
        base_benchmark_path=args.base_benchmark,
        judgments_path=args.judgments,
        key_path=args.key,
        out_path=args.out,
        benchmark_id=args.benchmark_id,
        created_by=args.created_by,
        notes=args.notes,
        allowed_categories=allowed,
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    for logger_name in ("pipeline.inference", "transformers", "huggingface_hub", "models"):
        logging.getLogger(logger_name).setLevel(logging.ERROR)
    results = run_evaluation(
        benchmark_path=Path(args.benchmark),
        out_json=Path(args.out_json),
        out_md=Path(args.out_md) if args.out_md else None,
        device=args.device,
        explicit_top_k=args.top_k,
        max_cf_queries=args.max_cf_queries,
        max_ce_rows=args.max_ce_rows,
        seed=args.seed,
    )
    print(json.dumps({
        "out_json": args.out_json,
        "out_md": args.out_md,
        "macro_metrics": results["ranking"]["macro_metrics"],
        "decoupling_verified": results["ranking"]["top_k_decoupling_all_verified"],
        "category_ece_10bin": results["calibration"]["category_encoder"].get("calibration", {}).get("ece_10bin"),
        "cross_encoder_ece_10bin": results["calibration"]["cross_encoder"].get("calibration", {}).get("ece_10bin"),
    }, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.phase2",
        description="TriadRank ATS Phase 2 evaluation, blind labeling, and calibration suite.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate a Phase 2 benchmark JSON file.")
    p_val.add_argument("--benchmark", default="benchmarks/phase2/synthetic_benchmark.json")
    p_val.set_defaults(func=_cmd_validate)

    p_exp = sub.add_parser("export-blind", help="Export randomized blind labeling sheet + key.")
    p_exp.add_argument("--benchmark", default="benchmarks/phase2/synthetic_benchmark.json")
    p_exp.add_argument("--out-sheet", required=True)
    p_exp.add_argument("--out-key", required=True)
    p_exp.add_argument("--seed", type=int, default=2026)
    p_exp.set_defaults(func=_cmd_export_blind)

    p_imp = sub.add_parser("import-judgments", help="Validate and import blind human judgments CSV/JSONL (partial allowed for agreement).")
    p_imp.add_argument("--judgments", required=True)
    p_imp.add_argument("--key", required=True)
    p_imp.add_argument("--out", required=True)
    p_imp.set_defaults(func=_cmd_import_judgments)

    p_bhb = sub.add_parser(
        "build-human-benchmark",
        help="Convert a COMPLETE, unambiguous adjudicated judgment set into an evaluation-ready benchmark JSON.",
    )
    p_bhb.add_argument("--base-benchmark", required=True)
    p_bhb.add_argument("--judgments", required=True)
    p_bhb.add_argument("--key", required=True)
    p_bhb.add_argument("--out", required=True)
    p_bhb.add_argument("--benchmark-id", default=None)
    p_bhb.add_argument("--created-by", default="human_adjudicators")
    p_bhb.add_argument("--notes", default=None)
    p_bhb.set_defaults(func=_cmd_build_human_benchmark)

    p_ev = sub.add_parser("evaluate", help="Run real-checkpoint Phase 2 evaluation.")
    p_ev.add_argument("--benchmark", default="benchmarks/phase2/synthetic_benchmark.json")
    p_ev.add_argument("--out-json", default="docs/phase2/results.json")
    p_ev.add_argument("--out-md", default="docs/phase2/report.md")
    p_ev.add_argument("--device", default="cpu")
    p_ev.add_argument("--top-k", type=_positive_int, default=5)
    p_ev.add_argument("--max-cf-queries", type=_positive_int, default=3)
    p_ev.add_argument("--max-ce-rows", type=_nonnegative_int, default=360)
    p_ev.add_argument("--seed", type=int, default=42)
    p_ev.set_defaults(func=_cmd_evaluate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
