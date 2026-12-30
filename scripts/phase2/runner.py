"""Bounded real-checkpoint CPU evaluation runner for TriadRank Phase 2.

Executes the actual production TriadRankPipeline.rank_candidates path without
modifying any production module, config, weights, or existing reports.
Never writes raw private resume text into output artifacts.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import transformers

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config
from data.loaders import clean_resume_text
from pipeline.inference import TriadRankPipeline
from scripts.phase2.ablations import (
    aggregate_ablation_results,
    evaluate_ablations_for_query,
)
from scripts.phase2.benchmark import load_benchmark
from scripts.phase2.counterfactuals import (
    FAIRNESS_DISCLAIMER,
    PERTURBATIONS,
    build_perturbed_candidates,
    compare_paired_rankings,
    count_perturbation_changes,
)
from scripts.phase2.metrics import (
    brier_multiclass,
    ece_multiclass,
    latency_summary,
    ndcg_full_pool_at_k,
    nll_multiclass,
    pairwise_accuracy,
    per_class_metrics,
    recall_at_k,
)


def _file_fingerprint(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False}
    stat = path.stat()
    # Read first 2 MiB + last 2 MiB + size for fast bounded fingerprint (no full 440MB read on CPU)
    h = hashlib.sha256()
    chunk = 2 * 1024 * 1024
    with path.open("rb") as f:
        h.update(f.read(chunk))
        if stat.st_size > chunk * 2:
            f.seek(stat.st_size - chunk)
            h.update(f.read(chunk))
    h.update(str(stat.st_size).encode("utf-8"))
    return {
        "path": str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path),
        "exists": True,
        "size_bytes": stat.st_size,
        "partial_sha256_16": h.hexdigest()[:16],
        "mtime_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
    }


def _git_sha_readonly() -> Optional[str]:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else None
    except Exception:
        return None


def collect_provenance(
    device: str,
    seed: int,
    pipeline: Optional[TriadRankPipeline] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    m1_path = PROJECT_ROOT / config["models"]["cross_encoder"]["save_path"]
    m2_path = PROJECT_ROOT / config["models"]["category_encoder"]["save_path"]
    inf = config.get("inference", {})
    prov: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha_readonly(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "device": device,
        "seed": seed,
        "env": {
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
            "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
        "checkpoints": {
            "cross_encoder": _file_fingerprint(m1_path),
            "category_encoder": _file_fingerprint(m2_path),
        },
        "config_snapshot": {
            "scoring_mode": inf.get("scoring", {}).get("mode"),
            "scoring_weights": inf.get("scoring", {}).get("weights"),
            "retrieval_k": inf.get("retrieval_k"),
            "default_top_k": inf.get("top_k"),
            "batch_size": inf.get("batch_size"),
            "tier3": {
                "use_skill_overlap": inf.get("tier3", {}).get("use_skill_overlap"),
                "skill_weight": inf.get("tier3", {}).get("skill_weight"),
                "keyword_weight": inf.get("tier3", {}).get("keyword_weight"),
                "skill_extractor_mode": inf.get("tier3", {}).get("skill_extractor_mode"),
                "use_gliner_configured": inf.get("tier3", {}).get("use_gliner"),
            },
            "category_max_seq_length": config["models"]["category_encoder"].get("max_seq_length"),
            "cross_max_seq_length": config["models"]["cross_encoder"].get("max_seq_length"),
        },
    }
    if pipeline is not None:
        prov["runtime"] = {
            "models_trained": bool(getattr(pipeline, "_models_trained", False)),
            "effective_scoring_mode": pipeline.scoring_mode,
            "effective_retrieval_k": pipeline.retrieval_k,
            "effective_top_k": pipeline.top_k,
            "gliner_status": getattr(pipeline.extractor, "gliner_status", "unknown"),
            "num_categories": len(pipeline.id_to_name),
        }
    if extra:
        prov.update(extra)
    return prov


def _timed_rank_candidates(
    pipeline: TriadRankPipeline,
    job_description: str,
    job_category: str,
    candidates: List[Dict[str, Any]],
    top_k: int,
) -> Tuple[List[Any], Dict[str, float]]:
    """Run real pipeline.rank_candidates and record per-stage timings non-invasively."""
    timings: Dict[str, float] = {"tier3_ms": 0.0, "tier2_ms": 0.0, "tier1_ms": 0.0, "total_ms": 0.0}
    orig_t3 = pipeline._tier3_extraction
    orig_t2 = pipeline._tier2_category_check
    orig_t1 = pipeline._tier1_scoring

    def wrap_t3(*args, **kwargs):
        t0 = time.perf_counter()
        out = orig_t3(*args, **kwargs)
        timings["tier3_ms"] = (time.perf_counter() - t0) * 1000.0
        return out

    def wrap_t2(*args, **kwargs):
        t0 = time.perf_counter()
        out = orig_t2(*args, **kwargs)
        timings["tier2_ms"] = (time.perf_counter() - t0) * 1000.0
        return out

    def wrap_t1(*args, **kwargs):
        t0 = time.perf_counter()
        out = orig_t1(*args, **kwargs)
        timings["tier1_ms"] = (time.perf_counter() - t0) * 1000.0
        return out

    pipeline._tier3_extraction = wrap_t3
    pipeline._tier2_category_check = wrap_t2
    pipeline._tier1_scoring = wrap_t1
    try:
        t_all = time.perf_counter()
        results = pipeline.rank_candidates(
            job_description=job_description,
            job_category=job_category,
            candidates=candidates,
            top_k=top_k,
        )
        timings["total_ms"] = (time.perf_counter() - t_all) * 1000.0
    finally:
        pipeline._tier3_extraction = orig_t3
        pipeline._tier2_category_check = orig_t2
        pipeline._tier1_scoring = orig_t1
    return results, timings


def _result_to_record(result: Any) -> Dict[str, Any]:
    return {
        "candidate_id": result.candidate_id,
        "final_score": float(result.final_score),
        "raw_score": float(result.raw_score),
        "label": result.label,
        "category_predicted": result.category_predicted,
        "category_match": bool(result.category_match),
        "category_confidence": float(result.category_confidence),
        "penalty_factor": float((result.metadata or {}).get("penalty_factor", 1.0)),
        "skill_overlap": float(result.skill_overlap),
        "skill_coverage": float(result.features.skill_coverage) if result.features and result.features.skill_coverage is not None else None,
        "keyword_overlap": float(result.keyword_overlap),
        "features": result.features,
    }


def stratified_sample_indices(
    labels: Sequence[int] | np.ndarray,
    max_rows: int,
    seed: int = 42,
) -> np.ndarray:
    """Return sorted indices of exact size min(len(labels), max_rows) via Hamilton allocation.

    max_rows == 0 means full dataset (no subsampling). Negative values raise ValueError.
    """
    y = np.asarray(labels, dtype=int)
    if y.ndim != 1:
        raise ValueError(f"labels must be 1D, got shape {y.shape}")
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 0:
        raise ValueError(f"max_rows must be an integer >= 0 (0 means full), got {max_rows!r}")
    full_n = int(y.size)
    if max_rows == 0 or max_rows >= full_n:
        return np.arange(full_n, dtype=int)

    classes, raw_counts = np.unique(y, return_counts=True)
    counts: Dict[int, int] = {int(c): int(n) for c, n in zip(classes, raw_counts)}
    present = sorted(counts.keys())

    exact: Dict[int, float] = {c: max_rows * (counts[c] / full_n) for c in present}
    alloc: Dict[int, int] = {c: min(counts[c], int(math.floor(exact[c]))) for c in present}

    # Ensure every present class gets at least 1 row when budget permits.
    if max_rows >= len(present):
        for c in present:
            if alloc[c] == 0 and counts[c] > 0:
                alloc[c] = 1

    total_alloc = sum(alloc.values())
    while total_alloc < max_rows:
        candidates = [c for c in present if alloc[c] < counts[c]]
        candidates.sort(key=lambda c: (-(exact[c] - alloc[c]), -counts[c], c))
        pick = candidates[0]
        alloc[pick] += 1
        total_alloc += 1

    min_floor = 1 if max_rows >= len(present) else 0
    while total_alloc > max_rows:
        candidates = [c for c in present if alloc[c] > min_floor]
        candidates.sort(key=lambda c: (exact[c] - alloc[c], counts[c], c))
        drop = candidates[0]
        alloc[drop] -= 1
        total_alloc -= 1

    rng = np.random.default_rng(seed)
    indices: List[int] = []
    for c in present:
        take = alloc[c]
        if take <= 0:
            continue
        cls_idx = np.where(y == c)[0]
        chosen = rng.choice(cls_idx, size=take, replace=False)
        indices.extend(chosen.tolist())
    indices.sort()
    return np.asarray(indices, dtype=int)


def _validate_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer >= 1, got {value!r}")


def evaluate_ranking_and_ablations(
    pipeline: TriadRankPipeline,
    benchmark: Dict[str, Any],
    explicit_top_k: int = 5,
    k_ndcg: int = 5,
    k_recall: int = 5,
    min_relevant_grade: float = 2.0,
) -> Dict[str, Any]:
    """Run real TriadRankPipeline.rank_candidates across all benchmark queries."""
    _validate_positive_int("explicit_top_k", explicit_top_k)
    _validate_positive_int("k_ndcg", k_ndcg)
    _validate_positive_int("k_recall", k_recall)

    per_query: List[Dict[str, Any]] = []
    per_query_ablations: List[Dict[str, Any]] = []
    all_tier3_ms: List[float] = []
    all_tier2_ms: List[float] = []
    all_tier1_ms: List[float] = []
    all_total_ms: List[float] = []
    all_ms_per_cand: List[float] = []
    baseline_full_by_query: Dict[str, List[Dict[str, Any]]] = {}
    max_policy_agreement_err = 0.0
    decoupling_all_ok = True
    total_hard_negatives_in_pool = 0

    for q in benchmark["queries"]:
        qid = q["query_id"]
        jc = q["job_category"]
        jd = q["job_description"]
        candidates = [{"id": c["candidate_id"], "text": c["resume_text"]} for c in q["candidates"]]
        full_grades = {c["candidate_id"]: float(c["relevance_grade"]) for c in q["candidates"]}
        total_hard_negatives_in_pool += sum(
            1 for c in q["candidates"] if str(c.get("difficulty_tag", "")).startswith("hard_negative")
        )

        # 1. Full-limit scoring (untimed) for full ranking records, policy check, and ablations
        full_results = pipeline.rank_candidates(
            job_description=jd,
            job_category=jc,
            candidates=candidates,
            top_k=len(candidates),
        )
        # 2. Timed production explicit_top_k call (also verifies top_k decoupling prefix match)
        limited_results, timings = _timed_rank_candidates(
            pipeline, jd, jc, candidates, top_k=explicit_top_k
        )
        prefix_ok = (
            len(limited_results) == min(explicit_top_k, len(full_results))
            and [r.candidate_id for r in limited_results] == [r.candidate_id for r in full_results[:explicit_top_k]]
            and all(
                abs(a.final_score - b.final_score) < 1e-9
                for a, b in zip(limited_results, full_results[:explicit_top_k])
            )
        )
        decoupling_all_ok = decoupling_all_ok and prefix_ok

        records = [_result_to_record(r) for r in full_results]
        baseline_full_by_query[qid] = records

        # Check active ScoringPolicy exact agreement with pipeline output
        for rec in records:
            recomputed = pipeline.policy.explain(
                rec["features"], rec["penalty_factor"], rec["raw_score"], pipeline.scoring_mode
            ).total
            max_policy_agreement_err = max(max_policy_agreement_err, abs(recomputed - rec["final_score"]))

        ranked_ids_limited = [r.candidate_id for r in limited_results]
        full_scores = [r["final_score"] for r in records]
        full_order_grades = [full_grades[r["candidate_id"]] for r in records]
        rec_limited = recall_at_k(ranked_ids_limited, full_grades, k=k_recall, min_grade=min_relevant_grade)
        rec_full = recall_at_k([r["candidate_id"] for r in records], full_grades, k=len(candidates), min_grade=min_relevant_grade)
        pw = pairwise_accuracy(full_scores, full_order_grades)

        # Hard-negative diagnostics: did any grade-0 hard negative enter top-k?
        tag_by_id = {c["candidate_id"]: c["difficulty_tag"] for c in q["candidates"]}
        hn_in_topk = [
            {"candidate_id": cid, "difficulty_tag": tag_by_id[cid], "rank": rank_idx + 1}
            for rank_idx, cid in enumerate(ranked_ids_limited)
            if full_grades[cid] == 0.0
        ]

        # Ablation analysis on the exact same scored records via shared ScoringPolicy
        ablation = evaluate_ablations_for_query(
            scored_records=records,
            full_pool_grades=full_grades,
            base_policy=pipeline.policy,
            k_ndcg=k_ndcg,
            k_recall=k_recall,
            retrieval_k=pipeline.retrieval_k,
            min_relevant_grade=min_relevant_grade,
        )
        per_query_ablations.append(ablation)

        # Record timings
        all_tier3_ms.append(timings["tier3_ms"])
        all_tier2_ms.append(timings["tier2_ms"])
        all_tier1_ms.append(timings["tier1_ms"])
        all_total_ms.append(timings["total_ms"])
        all_ms_per_cand.append(timings["total_ms"] / max(len(candidates), 1))

        # Per-candidate aggregate (NO raw text)
        per_query.append({
            "query_id": qid,
            "job_category": jc,
            "subrole": q["subrole"],
            "pool_size": len(candidates),
            "configured_retrieval_k": pipeline.retrieval_k,
            "explicit_top_k": explicit_top_k,
            "returned_full_count": len(full_results),
            "returned_limited_count": len(limited_results),
            "top_k_decoupling_verified": prefix_ok,
            "retrieval_assumption": ablation["retrieval_assumption"],
            "metrics_at_k": {
                f"ndcg_at_{k_ndcg}": round(ndcg_full_pool_at_k(ranked_ids_limited, full_grades, k=k_ndcg), 6),
                f"recall_at_{k_recall}": round(rec_limited["recall"], 6) if rec_limited["recall"] is not None else None,
                "recall_hits": rec_limited["hits"],
                "recall_total_relevant": rec_limited["total_relevant"],
                "missing_from_retrieval_count": rec_full["missing_from_ranking_count"],
                "missing_from_returned_count": rec_limited["missing_from_ranking_count"],
                "full_pool_recall_returned": round(rec_full["recall"], 6) if rec_full["recall"] is not None else None,
                "pairwise_accuracy": round(pw["accuracy"], 6) if pw["accuracy"] is not None else None,
                "pairwise_ties": pw["ties"],
                "pairwise_total_pairs": pw["total_pairs"],
            },
            "hard_negatives_in_top_k": hn_in_topk,
            "latency_ms": {k: round(v, 3) for k, v in timings.items()},
            "ranking_summary": [
                {
                    "rank": idx + 1,
                    "candidate_id": r["candidate_id"],
                    "grade": int(full_grades[r["candidate_id"]]),
                    "difficulty_tag": tag_by_id[r["candidate_id"]],
                    "final_score": round(r["final_score"], 6),
                    "raw_score": round(r["raw_score"], 6),
                    "penalty_factor": round(r["penalty_factor"], 4),
                    "skill_overlap": round(r["skill_overlap"], 6),
                    "skill_coverage": round(r["skill_coverage"], 6) if r["skill_coverage"] is not None else None,
                    "keyword_overlap": round(r["keyword_overlap"], 6),
                    "category_predicted": r["category_predicted"],
                    "category_match": r["category_match"],
                    "label": r["label"],
                }
                for idx, r in enumerate(records)
            ],
        })

    def _macro(key: str) -> Optional[float]:
        vals = [q["metrics_at_k"][key] for q in per_query if q["metrics_at_k"].get(key) is not None]
        return round(float(np.mean(vals)), 6) if vals else None

    total_hn_in_topk = sum(len(q["hard_negatives_in_top_k"]) for q in per_query)
    total_topk_slots = sum(q["returned_limited_count"] for q in per_query)
    hn_tags: Dict[str, int] = {}
    for q in per_query:
        for hn in q["hard_negatives_in_top_k"]:
            t = hn["difficulty_tag"]
            hn_tags[t] = hn_tags.get(t, 0) + 1

    return {
        "benchmark_id": benchmark["benchmark_id"],
        "source": benchmark["source"],
        "is_human_judgment": benchmark["is_human_judgment"],
        "production_method": "TriadRankPipeline.rank_candidates",
        "configured_retrieval_k": pipeline.retrieval_k,
        "explicit_top_k": explicit_top_k,
        "latency_scope": f"production_rank_candidates_top_k_{explicit_top_k}",
        "active_scoring_mode": pipeline.scoring_mode,
        "top_k_decoupling_all_verified": decoupling_all_ok,
        "max_policy_agreement_abs_error": float(max_policy_agreement_err),
        "benchmark_summary": {
            "n_queries": len(per_query),
            "n_categories": len({q["job_category"] for q in per_query}),
            "total_pairs": sum(q["pool_size"] for q in per_query),
            "min_candidates_per_query": min((q["pool_size"] for q in per_query), default=0),
            "max_candidates_per_query": max((q["pool_size"] for q in per_query), default=0),
            "hard_negative_pool_count": total_hard_negatives_in_pool,
        },
        "macro_metrics": {
            "n_queries": len(per_query),
            f"ndcg_at_{k_ndcg}": _macro(f"ndcg_at_{k_ndcg}"),
            f"recall_at_{k_recall}": _macro(f"recall_at_{k_recall}"),
            "pairwise_accuracy": _macro("pairwise_accuracy"),
            "min_relevant_grade": min_relevant_grade,
            "hard_negative_topk_rate": round(total_hn_in_topk / max(total_topk_slots, 1), 6),
            "hard_negatives_in_top_k_count": total_hn_in_topk,
            "hard_negatives_in_top_k_by_tag": dict(sorted(hn_tags.items())),
        },
        "latency_ms": {
            "tier3": latency_summary(all_tier3_ms),
            "tier2": latency_summary(all_tier2_ms),
            "tier1": latency_summary(all_tier1_ms),
            "total": latency_summary(all_total_ms),
            "per_candidate_total": latency_summary(all_ms_per_cand),
        },
        "ablations_macro": aggregate_ablation_results(per_query_ablations),
        "ablation_retrieval_assumption": (
            per_query_ablations[0]["retrieval_assumption"] if per_query_ablations else None
        ),
        "per_query": per_query,
        "_baseline_records_by_query": baseline_full_by_query,
    }


def evaluate_counterfactuals(
    pipeline: TriadRankPipeline,
    benchmark: Dict[str, Any],
    baseline_records_by_query: Mapping[str, List[Dict[str, Any]]],
    max_queries: int = 3,
    top_k: int = 5,
    perturbation_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run paired irrelevant-change counterfactual tests through rank_candidates."""
    _validate_positive_int("max_queries", max_queries)
    _validate_positive_int("top_k", top_k)
    selected_queries = list(benchmark["queries"])[:max_queries]
    selected_perts = list(perturbation_names) if perturbation_names else list(PERTURBATIONS.keys())
    per_perturbation: Dict[str, Any] = {}

    for pname in selected_perts:
        query_diffs: List[Dict[str, Any]] = []
        t0 = time.perf_counter()
        for q in selected_queries:
            qid = q["query_id"]
            base_cands = [{"id": c["candidate_id"], "text": c["resume_text"]} for c in q["candidates"]]
            pert_cands = build_perturbed_candidates(base_cands, pname)
            changes = count_perturbation_changes(base_cands, pert_cands)
            pert_results = pipeline.rank_candidates(
                job_description=q["job_description"],
                job_category=q["job_category"],
                candidates=pert_cands,
                top_k=len(pert_cands),
            )
            pert_records = [_result_to_record(r) for r in pert_results]
            diff = compare_paired_rankings(
                baseline_records_by_query[qid],
                pert_records,
                top_k=top_k,
            )
            diff["query_id"] = qid
            diff["changed_count"] = changes["changed_count"]
            diff["unchanged_count"] = changes["unchanged_count"]
            query_diffs.append(diff)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        def _agg(field: str, agg: str = "mean") -> Optional[float]:
            vals = [float(d[field]) for d in query_diffs if d.get(field) is not None]
            if not vals:
                return None
            return round(float(np.max(vals) if agg == "max" else np.mean(vals)), 6)

        total_pairs_tested = sum(d["n_candidates"] for d in query_diffs)
        changed_total = sum(d["changed_count"] for d in query_diffs)
        unchanged_total = sum(d["unchanged_count"] for d in query_diffs)
        per_perturbation[pname] = {
            "n_queries": len(query_diffs),
            "total_pairs_tested": total_pairs_tested,
            "changed_count_total": changed_total,
            "unchanged_count_total": unchanged_total,
            "changed_rate": round(changed_total / total_pairs_tested, 6) if total_pairs_tested else 0.0,
            "elapsed_ms": round(elapsed_ms, 3),
            "score_delta_signed_mean": _agg("score_delta_signed_mean"),
            "score_delta_abs_mean": _agg("score_delta_abs_mean"),
            "score_delta_abs_max": _agg("score_delta_abs_max", "max"),
            "rank_shift_abs_mean": _agg("rank_shift_abs_mean"),
            "rank_shift_abs_max": int(max(d["rank_shift_abs_max"] for d in query_diffs)),
            "pct_rank_changed": _agg("pct_rank_changed"),
            "spearman_rho_mean": _agg("spearman_rho"),
            "kendall_tau_mean": _agg("kendall_tau"),
            "top_k_churn_rate": _agg("top_k_churn_rate"),
            "label_flip_count_total": int(sum(d["label_flip_count"] for d in query_diffs)),
            "label_flip_rate": _agg("label_flip_rate"),
            "category_flip_count_total": int(sum(d["category_flip_count"] for d in query_diffs)),
            "category_flip_rate": _agg("category_flip_rate"),
            "per_query": query_diffs,
        }

    return {
        "disclaimer": FAIRNESS_DISCLAIMER,
        "queries_tested": [q["query_id"] for q in selected_queries],
        "top_k": top_k,
        "perturbations": per_perturbation,
    }


def evaluate_category_calibration(
    pipeline: TriadRankPipeline,
    test_csv: Path,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Evaluate CategoryEncoder calibration & per-class/minority slices on held-out test.csv."""
    if not test_csv.exists():
        return {"available": False, "reason": f"Missing file: {test_csv}"}

    df = pd.read_csv(test_csv)
    required = {"Resume_str", "Category"}
    if not required.issubset(df.columns):
        return {"available": False, "reason": f"Missing columns in {test_csv}: {required - set(df.columns)}"}

    name_to_id = pipeline.name_to_id
    id_to_name = pipeline.id_to_name
    class_names = [id_to_name[i] for i in range(len(id_to_name))]
    max_len = int(config["models"]["category_encoder"].get("max_seq_length", 256))

    texts: List[str] = []
    targets: List[int] = []
    skipped = 0
    for _, row in df.iterrows():
        cat = str(row["Category"]).strip()
        if cat not in name_to_id:
            skipped += 1
            continue
        texts.append(clean_resume_text(str(row["Resume_str"] or "")))
        targets.append(int(name_to_id[cat]))

    if not targets:
        return {"available": False, "reason": "No valid labeled rows found"}

    t0 = time.perf_counter()
    probs_list: List[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start:start + batch_size]
        enc = pipeline._cat_tokenizer(
            batch_texts,
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            pred = pipeline.model2.predict(
                enc["input_ids"].to(pipeline.device),
                enc["attention_mask"].to(pipeline.device),
            )
        probs_list.append(pred["probabilities"].cpu().numpy())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    probs = np.vstack(probs_list).astype(float)
    y = np.asarray(targets, dtype=int)
    preds = probs.argmax(axis=1)

    ece_10 = ece_multiclass(probs, y, n_bins=10)
    ece_15 = ece_multiclass(probs, y, n_bins=15)
    brier = brier_multiclass(probs, y)
    nll = nll_multiclass(probs, y)
    cls = per_class_metrics(preds, y, class_names, low_support_threshold=10, very_low_support_threshold=5)

    low_classes = [r for r in cls["per_class"] if 0 < r["support"] < cls["low_support_threshold"]]
    low_desc = ", ".join(f"{r['class_name']} n={r['support']}" for r in sorted(low_classes, key=lambda x: (x["support"], x["class_name"]))[:5])
    cat_limitations = [
        (
            f"Held-out category test split (n={int(y.size)}) has {len(low_classes)} class(es) with "
            f"support < {cls['low_support_threshold']} ({low_desc}); per-class metrics carry wide variance."
            if low_classes
            else f"Held-out category test split evaluated on n={int(y.size)} rows."
        ),
        "Category probabilities are uncalibrated softmax outputs; temperature scaling was not applied at serving time in Phase 1.",
    ]

    return {
        "available": True,
        "dataset": str(test_csv.relative_to(PROJECT_ROOT)) if test_csv.is_relative_to(PROJECT_ROOT) else str(test_csv),
        "n_evaluated": int(y.size),
        "n_skipped_unknown_category": int(skipped),
        "probability_source": f"CategoryEncoder.predict()['probabilities'] ({len(class_names)}-class softmax)",
        "elapsed_ms": round(elapsed_ms, 3),
        "calibration": {
            "ece_10bin": round(ece_10["ece"], 6),
            "mce_10bin": round(ece_10["mce"], 6),
            "ece_15bin": round(ece_15["ece"], 6),
            "brier_multiclass_sum": round(brier, 6),
            "nll_log_loss": round(nll, 6),
            "avg_confidence": round(ece_10["avg_confidence"], 6),
            "accuracy": round(ece_10["accuracy"], 6),
            "bins_10": ece_10["bins"],
        },
        "classification": cls,
        "limitations": cat_limitations,
    }


def evaluate_cross_encoder_calibration(
    pipeline: TriadRankPipeline,
    test_csv: Path,
    max_rows: int = 360,
    batch_size: int = 16,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate CrossEncoder classification head probabilities vs integer labels (0/1/2).

    NEVER treats regression/ranking scores as probabilities.
    """
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 0:
        raise ValueError(f"max_rows must be an integer >= 0 (0 means full split), got {max_rows!r}")
    if not test_csv.exists():
        return {"available": False, "reason": f"Missing file: {test_csv}"}

    df = pd.read_csv(test_csv, usecols=["resume_text", "job_description", "label", "is_synthetic_neg"])
    df = df.dropna(subset=["resume_text", "job_description", "label"]).copy()
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1, 2])].reset_index(drop=True)
    full_n = len(df)
    full_counts = {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()}

    sampled = False
    if max_rows > 0 and full_n > max_rows:
        indices = stratified_sample_indices(
            df["label"].to_numpy(dtype=int),
            max_rows=max_rows,
            seed=seed,
        )
        df = df.iloc[indices].reset_index(drop=True)
        sampled = True

    resumes = [str(t) for t in df["resume_text"].tolist()]
    jds = [str(t) for t in df["job_description"].tolist()]
    targets = df["label"].to_numpy(dtype=int)
    max_len = int(config["models"]["cross_encoder"].get("max_seq_length", 384))
    class_names = ["Bad Fit", "Potential Fit", "Good Fit"]

    t0 = time.perf_counter()
    probs_list: List[np.ndarray] = []
    for start in range(0, len(resumes), batch_size):
        end = min(start + batch_size, len(resumes))
        # Batch one pair per JD via direct tokenizer call to keep exact production truncation/max_len
        pairs = list(zip(resumes[start:end], jds[start:end]))
        enc = pipeline._cross_tokenizer(
            pairs,
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(pipeline.device)
        attention_mask = enc["attention_mask"].to(pipeline.device)
        token_type_ids = enc.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(pipeline.device)
        with torch.no_grad():
            pred = pipeline.model1.predict(input_ids, attention_mask, token_type_ids=token_type_ids)
        probs_list.append(pred["probabilities"].cpu().numpy())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    probs = np.vstack(probs_list).astype(float)
    preds = probs.argmax(axis=1)
    ece_10 = ece_multiclass(probs, targets, n_bins=10)
    brier = brier_multiclass(probs, targets)
    nll = nll_multiclass(probs, targets)
    cls = per_class_metrics(preds, targets, class_names, low_support_threshold=30, very_low_support_threshold=10)
    syn_neg_frac = float(df["is_synthetic_neg"].astype(bool).mean()) if "is_synthetic_neg" in df.columns else None

    good_fit_n = int(full_counts.get("2", 0))
    good_fit_pct = (100.0 * good_fit_n / full_n) if full_n > 0 else 0.0
    ce_limitations = [
        (
            f"Bounded stratified sample evaluated ({int(targets.size):,} of {full_n:,} rows, requested --max-ce-rows {max_rows}); re-run with --max-ce-rows 0 for full-split calibration."
            if sampled
            else f"Full test split evaluated ({full_n:,} rows)."
        ),
        f"Class 2 ('Good Fit') accounts for {good_fit_n}/{full_n:,} ({good_fit_pct:.1f}%) of the full test split.",
        "Test labels combine dataset silver/weak labels with generated cross-category negatives; they are not human-adjudicated probabilities.",
        "Ranking scores (final_score, raw_score) are NOT treated as probabilities anywhere in this evaluation.",
    ]

    return {
        "available": True,
        "dataset": str(test_csv.relative_to(PROJECT_ROOT)) if test_csv.is_relative_to(PROJECT_ROOT) else str(test_csv),
        "full_test_rows": full_n,
        "full_test_label_counts": full_counts,
        "n_evaluated": int(targets.size),
        "max_rows_requested": int(max_rows),
        "stratified_sample": sampled,
        "seed": seed,
        "synthetic_negative_fraction_in_eval": round(syn_neg_frac, 4) if syn_neg_frac is not None else None,
        "probability_source": "MultiHeadCrossEncoder.predict()['probabilities'] (3-class softmax; regression/ranking scores excluded)",
        "elapsed_ms": round(elapsed_ms, 3),
        "calibration": {
            "ece_10bin": round(ece_10["ece"], 6),
            "mce_10bin": round(ece_10["mce"], 6),
            "brier_multiclass_sum": round(brier, 6),
            "nll_log_loss": round(nll, 6),
            "avg_confidence": round(ece_10["avg_confidence"], 6),
            "accuracy": round(ece_10["accuracy"], 6),
            "bins_10": ece_10["bins"],
        },
        "classification": cls,
        "limitations": ce_limitations,
    }


def _fmt_opt(value: Optional[float], spec: str = ".4f") -> str:
    return "N/A" if value is None else format(float(value), spec)


def render_markdown_report(results: Dict[str, Any]) -> str:
    """Render a concise, honest, reproducible Markdown technical report from actual results."""
    prov = results["provenance"]
    rank = results["ranking"]
    mm = rank["macro_metrics"]
    lat = rank["latency_ms"]
    k_ndcg = int(rank["explicit_top_k"])
    k_rec = int(rank["explicit_top_k"])
    bench_source = rank.get("source", prov.get("benchmark_source", "unknown"))
    bench_is_human = bool(rank.get("is_human_judgment", prov.get("benchmark_is_human_judgment", False)))

    bsum = rank.get("benchmark_summary") or {}
    per_q = rank.get("per_query", [])
    n_queries = int(bsum.get("n_queries", mm.get("n_queries", len(per_q))))
    n_cats = int(bsum.get("n_categories", len({q["job_category"] for q in per_q})))
    total_pairs = int(bsum.get("total_pairs", sum(q.get("pool_size", 0) for q in per_q)))
    min_c = int(bsum.get("min_candidates_per_query", min((q.get("pool_size", 0) for q in per_q), default=0)))
    max_c = int(bsum.get("max_candidates_per_query", max((q.get("pool_size", 0) for q in per_q), default=0)))
    hn_pool = int(bsum.get("hard_negative_pool_count", 0))
    cand_desc = f"{min_c} candidates/query" if min_c == max_c else f"{min_c}-{max_c} candidates/query"
    hn_desc = f"{hn_pool} hard-negative candidate(s)" if hn_pool > 0 else "hard-negative tag counts not recorded"

    if bench_source == "human_adjudicated" and bench_is_human:
        provenance_notice = (
            f"> **Provenance notice:** The within-category graded-relevance benchmark used below "
            f"(`{rank['benchmark_id']}`, {n_queries} queries, {total_pairs} pairs) is marked "
            f"**human-adjudicated** (`source: human_adjudicated`, `is_human_judgment: true`). "
            f"No raw private resume text is included in this report."
        )
    elif bench_source == "synthetic_authored" and not bench_is_human:
        provenance_notice = (
            f"> **Provenance notice:** The within-category graded-relevance benchmark used below "
            f"(`{rank['benchmark_id']}`, {n_queries} queries, {total_pairs} pairs) is **100% synthetic authored** "
            f"(`source: synthetic_authored`, `is_human_judgment: false`). "
            f"No human judgments or raw private resume text are included in this report."
        )
    else:
        provenance_notice = (
            f"> **Provenance notice:** Benchmark `{rank['benchmark_id']}` reports "
            f"`source: {bench_source}`, `is_human_judgment: {str(bench_is_human).lower()}` "
            f"({n_queries} queries, {total_pairs} pairs). Verify provenance before downstream use."
        )

    gliner_status = prov.get("runtime", {}).get("gliner_status", "unknown")
    latency_scope = rank.get("latency_scope", f"production_rank_candidates_top_k_{k_ndcg}")

    lines: List[str] = [
        "# TriadRank ATS — Phase 2 Evaluation Technical Report",
        "",
        provenance_notice,
        "",
        "## 1. Run Provenance & Environment",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Generated (UTC) | `{prov['generated_at_utc']}` |",
        f"| Git SHA (base HEAD) | `{prov.get('git_sha')}` |",
        f"| Benchmark source / human flag | `{bench_source}` / `{bench_is_human}` |",
        f"| Device / Threads | `{prov['device']}` / `{prov['torch_num_threads']}` threads |",
        f"| Python / Torch / Transformers | `{prov['python_version']}` / `{prov['torch_version']}` / `{prov['transformers_version']}` |",
        f"| Offline flags | `HF_HUB_OFFLINE={prov['env']['HF_HUB_OFFLINE']}`, `TRANSFORMERS_OFFLINE={prov['env']['TRANSFORMERS_OFFLINE']}` |",
        f"| Active scoring mode | `{rank['active_scoring_mode']}` |",
        f"| Configured `retrieval_k` / explicit `top_k` | `{rank['configured_retrieval_k']}` / `{rank['explicit_top_k']}` |",
        f"| `top_k` decoupling verified | `{rank['top_k_decoupling_all_verified']}` |",
        f"| Latency scope | `{latency_scope}` |",
        f"| Policy agreement max abs error | `{rank['max_policy_agreement_abs_error']:.2e}` |",
        f"| GLiNER runtime status | `{gliner_status}` |",
        f"| Cross-Encoder ckpt (`partial_sha256_16`) | `{prov['checkpoints']['cross_encoder'].get('partial_sha256_16')}` ({prov['checkpoints']['cross_encoder'].get('size_bytes')} bytes) |",
        f"| Category Encoder ckpt (`partial_sha256_16`) | `{prov['checkpoints']['category_encoder'].get('partial_sha256_16')}` ({prov['checkpoints']['category_encoder'].get('size_bytes')} bytes) |",
        "",
        "## 2. Within-Category Graded Ranking (`TriadRankPipeline.rank_candidates`)",
        "",
        f"Benchmark: `{rank['benchmark_id']}` (`{bench_source}`, {n_queries} queries across {n_cats} categories, {cand_desc} = {total_pairs} pairs, grades 0–3, {hn_desc}).",
        "",
        f"- **Macro NDCG@{k_ndcg} (full-pool IDCG):** `{_fmt_opt(mm.get(f'ndcg_at_{k_ndcg}'))}`",
        f"- **Macro Recall@{k_rec} (grade >= {mm['min_relevant_grade']:.0f}, full-pool denominator):** `{_fmt_opt(mm.get(f'recall_at_{k_rec}'))}`",
        f"- **Macro Pairwise Accuracy (ties = 0.5):** `{_fmt_opt(mm.get('pairwise_accuracy'))}`",
        f"- **Grade-0 hard negatives in top-{k_rec}:** `{mm['hard_negatives_in_top_k_count']}` (`{mm['hard_negative_topk_rate']:.2%}` of top-{k_rec} slots; breakdown: `{mm['hard_negatives_in_top_k_by_tag']}`)",
        "",
        f"| Query | Category | NDCG@{k_ndcg} | Recall@{k_rec} (hits/rel) | Pairwise Acc (ties) | Hard Negs in Top-{k_rec} | Total ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for q in per_q:
        m = q["metrics_at_k"]
        lines.append(
            f"| `{q['query_id']}` | `{q['job_category']}` | {_fmt_opt(m.get(f'ndcg_at_{k_ndcg}'))} | "
            f"{_fmt_opt(m.get(f'recall_at_{k_rec}'))} ({m['recall_hits']}/{m['recall_total_relevant']}) | "
            f"{_fmt_opt(m.get('pairwise_accuracy'))} ({m['pairwise_ties']}) | "
            f"{len(q['hard_negatives_in_top_k'])} | {_fmt_opt(q['latency_ms'].get('total_ms'), '.1f')} |"
        )

    lines.extend([
        "",
        f"### Latency Breakdown ({prov['device'].upper()}, ms per query, `{latency_scope}`)",
        "",
        "| Stage | Mean ms | Median ms | P95 ms | Max ms |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for stage in ("tier3", "tier2", "tier1", "total", "per_candidate_total"):
        s = lat[stage]
        lines.append(
            f"| `{stage}` | {_fmt_opt(s.get('mean_ms'), '.2f')} | {_fmt_opt(s.get('median_ms'), '.2f')} | "
            f"{_fmt_opt(s.get('p95_ms'), '.2f')} | {_fmt_opt(s.get('max_ms'), '.2f')} |"
        )

    lines.extend([
        "",
        "## 3. Shared `ScoringPolicy` Modes & Component Ablations",
        "",
        f"Retrieval assumption: `{rank['ablation_retrieval_assumption']}` (all variants scored on identical production features and model outputs; denominators always use the full query pool).",
        "",
        f"| Variant | Mode | NDCG@{k_ndcg} | Tie-Aware NDCG@{k_ndcg} | Pairwise Acc | Recall@{k_rec} |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for name, ab in rank["ablations_macro"].items():
        lines.append(
            f"| `{name}` | `{ab['mode']}` | {_fmt_opt(ab.get('ndcg_at_k'))} | {_fmt_opt(ab.get('ndcg_tie_aware_at_k'))} | "
            f"{_fmt_opt(ab.get('pairwise_accuracy'))} | {_fmt_opt(ab.get('recall_at_k'))} |"
        )

    cf = results["counterfactuals"]
    lines.extend([
        "",
        "## 4. Paired Counterfactual Sensitivity Tests",
        "",
        f"> {cf['disclaimer']}",
        "",
        f"Queries tested: `{', '.join(cf['queries_tested'])}` (`top_k={cf['top_k']}`).",
        "",
        f"| Perturbation | Changed / Unchanged | Mean |Δscore| | Max |Δscore| | Mean |Δrank| | Max |Δrank| | % Rank Changed | Top-{cf['top_k']} Churn | Label Flip Rate | Cat Flip Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pname, pdiff in cf["perturbations"].items():
        chg = pdiff.get("changed_count_total")
        unchg = pdiff.get("unchanged_count_total")
        chg_str = f"{chg} / {unchg}" if chg is not None and unchg is not None else "N/A"
        lines.append(
            f"| `{pname}` | {chg_str} | {_fmt_opt(pdiff.get('score_delta_abs_mean'), '.5f')} | {_fmt_opt(pdiff.get('score_delta_abs_max'), '.5f')} | "
            f"{_fmt_opt(pdiff.get('rank_shift_abs_mean'), '.3f')} | {pdiff['rank_shift_abs_max']} | "
            f"{_fmt_opt(pdiff.get('pct_rank_changed'), '.1%')} | {_fmt_opt(pdiff.get('top_k_churn_rate'), '.1%')} | "
            f"{_fmt_opt(pdiff.get('label_flip_rate'), '.1%')} | {_fmt_opt(pdiff.get('category_flip_rate'), '.1%')} |"
        )

    lines.extend([
        "",
        "## 5. Calibration & Minority-Slice Analysis (Class Probabilities Only)",
        "",
    ])

    cat_cal = results["calibration"]["category_encoder"]
    if cat_cal.get("available"):
        cc = cat_cal["calibration"]
        cl = cat_cal["classification"]
        low_s = cl["slices"]["low_support"]
        vlow_s = cl["slices"]["very_low_support"]
        cat_dataset = str(cat_cal.get("dataset", "unknown")).replace("\\", "/")
        num_cat_classes = len(cl.get("per_class", []))
        lines.extend([
            f"### CategoryEncoder (`{cat_dataset}`)",
            "",
            f"- Evaluated: `{cat_cal['n_evaluated']}` rows across {num_cat_classes} categories (`{cat_cal['probability_source']}`)",
            f"- Accuracy: `{_fmt_opt(cc.get('accuracy'))}` | Avg confidence: `{_fmt_opt(cc.get('avg_confidence'))}` | Macro F1: `{_fmt_opt(cl.get('macro_f1_present'))}` | Weighted F1: `{_fmt_opt(cl.get('weighted_f1'))}`",
            f"- ECE (10-bin): `{_fmt_opt(cc.get('ece_10bin'))}` | ECE (15-bin): `{_fmt_opt(cc.get('ece_15bin'))}` | MCE (10-bin): `{_fmt_opt(cc.get('mce_10bin'))}` | Multiclass Brier (sum): `{_fmt_opt(cc.get('brier_multiclass_sum'))}` | NLL: `{_fmt_opt(cc.get('nll_log_loss'))}`",
            f"- Low-support slice (`support < {cl['low_support_threshold']}`, {low_s['num_classes']} classes, {low_s['total_support']} rows): macro recall `{low_s['macro_recall']}`, macro F1 `{low_s['macro_f1']}` (`{', '.join(low_s['classes'])}`)",
            f"- Very-low-support slice (`support < {cl['very_low_support_threshold']}`, {vlow_s['num_classes']} classes, {vlow_s['total_support']} rows): macro recall `{vlow_s['macro_recall']}`, macro F1 `{vlow_s['macro_f1']}` (`{', '.join(vlow_s['classes'])}`)",
            "",
            "| Category | Support | Pred | Precision | Recall | F1 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in sorted(cl["per_class"], key=lambda r: (r["support"], r["class_name"])):
            lines.append(
                f"| `{row['class_name']}` | {row['support']} | {row['pred_count']} | "
                f"{row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} |"
            )
    else:
        lines.append(f"CategoryEncoder held-out test unavailable: {cat_cal.get('reason')}")

    ce_cal = results["calibration"]["cross_encoder"]
    lines.append("")
    if ce_cal.get("available"):
        cc = ce_cal["calibration"]
        cl = ce_cal["classification"]
        ce_dataset = str(ce_cal.get("dataset", "unknown")).replace("\\", "/")
        lines.extend([
            f"### CrossEncoder Classification Head (`{ce_dataset}`)",
            "",
            f"- Evaluated: `{ce_cal['n_evaluated']}` / `{ce_cal['full_test_rows']}` rows (stratified sample: `{ce_cal['stratified_sample']}`, synthetic negative fraction: `{ce_cal['synthetic_negative_fraction_in_eval']}`)",
            f"- Probability source: `{ce_cal['probability_source']}`",
            f"- Accuracy: `{_fmt_opt(cc.get('accuracy'))}` | Avg confidence: `{_fmt_opt(cc.get('avg_confidence'))}` | Macro F1: `{_fmt_opt(cl.get('macro_f1_present'))}` | Weighted F1: `{_fmt_opt(cl.get('weighted_f1'))}`",
            f"- ECE (10-bin): `{_fmt_opt(cc.get('ece_10bin'))}` | MCE (10-bin): `{_fmt_opt(cc.get('mce_10bin'))}` | Multiclass Brier (sum): `{_fmt_opt(cc.get('brier_multiclass_sum'))}` | NLL: `{_fmt_opt(cc.get('nll_log_loss'))}`",
            "",
            "| Class | Support | Pred | Precision | Recall | F1 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in cl["per_class"]:
            lines.append(
                f"| `{row['class_name']}` | {row['support']} | {row['pred_count']} | "
                f"{row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} |"
            )
    else:
        lines.append(f"CrossEncoder held-out test unavailable: {ce_cal.get('reason')}")

    caveats: List[str] = []
    if bench_source == "synthetic_authored" and not bench_is_human:
        caveats.append(
            f"**Synthetic benchmark only:** The {total_pairs}-pair graded benchmark (`{rank['benchmark_id']}`, "
            f"{n_queries} queries) tests fine-grained ranking behavior and hard-negative resistance, not real hiring outcomes. "
            "Human adjudication via the blind labeling workflow is required before making product decisions."
        )
    elif bench_source == "human_adjudicated" and bench_is_human:
        caveats.append(
            f"**Benchmark scope:** Evaluated {total_pairs} human-adjudicated pairs across {n_queries} queries "
            f"(`{rank['benchmark_id']}`). Generalize cautiously beyond the represented roles and categories."
        )
    else:
        caveats.append(
            f"**Benchmark provenance:** `{rank['benchmark_id']}` reported `source={bench_source}`, "
            f"`is_human_judgment={bench_is_human}` ({total_pairs} pairs, {n_queries} queries)."
        )
    caveats.append(
        "**No fairness claims:** Counterfactual tests check invariance to surface edits (names, explicit contact fields, "
        "formatting, punctuation) only; they do not evaluate demographic bias or fairness."
    )
    if gliner_status != "unknown":
        caveats.append(f"**GLiNER status:** Tier 3 reported `gliner_status={gliner_status}` during this run.")
    if cat_cal.get("available"):
        for lim in cat_cal.get("limitations", []):
            caveats.append(f"**CategoryEncoder:** {lim}")
    if ce_cal.get("available"):
        for lim in ce_cal.get("limitations", []):
            caveats.append(f"**CrossEncoder:** {lim}")
    caveats.append("**Phase 3 not started:** No model retraining, weight changes, or serving-path changes were performed.")

    bench_path_arg = str(prov.get("benchmark_path", "benchmarks/phase2/synthetic_benchmark.json")).replace("\\", "/")
    max_cf_arg = prov.get("max_cf_queries", len(cf.get("queries_tested", [])) or 3)
    max_ce_arg = prov.get("max_ce_rows", ce_cal.get("max_rows_requested", 360))
    device_arg = prov.get("device", "cpu")

    lines.extend(["", "## 6. Key Limitations & Caveats", ""])
    for item in caveats:
        lines.append(f"- {item}")

    lines.extend([
        "",
        "## 7. Reproduction Commands",
        "",
        "### PowerShell (Windows, Offline)",
        "",
        "```powershell",
        "$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; $env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'",
        "$py = \"$env:TEMP\\triadrank-phase1-py311\\Scripts\\python.exe\"",
        "& $py -m pytest (Get-ChildItem tests/backend/test_phase2*.py).FullName -v",
        f"& $py -m scripts.phase2 validate --benchmark {bench_path_arg}",
        f"& $py -m scripts.phase2 evaluate --benchmark {bench_path_arg} --out-json docs/phase2/results.json --out-md docs/phase2/report.md --device {device_arg} --top-k {k_ndcg} --max-cf-queries {max_cf_arg} --max-ce-rows {max_ce_arg}",
        "```",
        "",
        "### Portable Python (bash / zsh / macOS / Linux)",
        "",
        "```bash",
        "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4",
        "PY=python3  # or your virtualenv python executable",
        "\"$PY\" -m pytest tests/backend/test_phase2*.py -v",
        f"\"$PY\" -m scripts.phase2 validate --benchmark {bench_path_arg}",
        f"\"$PY\" -m scripts.phase2 evaluate --benchmark {bench_path_arg} --out-json docs/phase2/results.json --out-md docs/phase2/report.md --device {device_arg} --top-k {k_ndcg} --max-cf-queries {max_cf_arg} --max-ce-rows {max_ce_arg}",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_evaluation(
    benchmark_path: Path,
    out_json: Path,
    out_md: Optional[Path] = None,
    device: str = "cpu",
    explicit_top_k: int = 5,
    max_cf_queries: int = 3,
    max_ce_rows: int = 360,
    seed: int = 42,
    category_test_csv: Optional[Path] = None,
    cross_test_csv: Optional[Path] = None,
) -> Dict[str, Any]:
    _validate_positive_int("explicit_top_k", explicit_top_k)
    _validate_positive_int("max_cf_queries", max_cf_queries)
    if isinstance(max_ce_rows, bool) or not isinstance(max_ce_rows, int) or max_ce_rows < 0:
        raise ValueError(f"max_ce_rows must be an integer >= 0 (0 means full), got {max_ce_rows!r}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    allowed_cats = set(config["categories"]["name_to_id"].keys())
    benchmark = load_benchmark(benchmark_path, allowed_categories=allowed_cats)

    pipeline = TriadRankPipeline(
        model1_path=config["models"]["cross_encoder"]["save_path"],
        model2_path=config["models"]["category_encoder"]["save_path"],
        device=device,
        verbose=False,
    )

    ranking_res = evaluate_ranking_and_ablations(
        pipeline=pipeline,
        benchmark=benchmark,
        explicit_top_k=explicit_top_k,
        k_ndcg=explicit_top_k,
        k_recall=explicit_top_k,
    )
    baseline_records = ranking_res.pop("_baseline_records_by_query")

    cf_res = evaluate_counterfactuals(
        pipeline=pipeline,
        benchmark=benchmark,
        baseline_records_by_query=baseline_records,
        max_queries=max_cf_queries,
        top_k=explicit_top_k,
    )

    cat_csv = category_test_csv or (PROJECT_ROOT / "datasets/category_resumes/split_clean/test.csv")
    ce_csv = cross_test_csv or (PROJECT_ROOT / "datasets/score dataset/split_clean/test.csv")

    cat_cal = evaluate_category_calibration(pipeline, cat_csv)
    ce_cal = evaluate_cross_encoder_calibration(pipeline, ce_csv, max_rows=max_ce_rows, seed=seed)

    results = {
        "schema_version": "1.0.0",
        "phase": "phase2",
        "provenance": collect_provenance(
            device=device,
            seed=seed,
            pipeline=pipeline,
            extra={
                "benchmark_path": str(benchmark_path.relative_to(PROJECT_ROOT)) if benchmark_path.is_relative_to(PROJECT_ROOT) else str(benchmark_path),
                "benchmark_source": benchmark["source"],
                "benchmark_is_human_judgment": benchmark["is_human_judgment"],
                "explicit_top_k": explicit_top_k,
                "max_cf_queries": max_cf_queries,
                "max_ce_rows": max_ce_rows,
                "contains_private_data": False,
            },
        ),
        "ranking": ranking_res,
        "counterfactuals": cf_res,
        "calibration": {
            "category_encoder": cat_cal,
            "cross_encoder": ce_cal,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_markdown_report(results), encoding="utf-8")

    return results
