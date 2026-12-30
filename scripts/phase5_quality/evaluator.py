"""Reproducible offline evaluator for Phase 5 opt-in model quality mitigations.

Compares the unmodified production TriadRankPipeline baseline against opt-in
candidate mitigations (individually and combined as ``candidate_v1``) on the
existing synthetic benchmark (``benchmarks/phase2/synthetic_benchmark.json``),
paired counterfactual perturbations, targeted negation/stuffing probes, and
read-only Phase 2 Good Fit classification metrics.

Never modifies live defaults, config files, model checkpoints, datasets, or
historical Phase 1-4 artifacts.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import transformers

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config
from pipeline.inference import CandidateResult, TriadRankPipeline
from pipeline.scoring import JobFeatures
from scripts.phase2.benchmark import load_benchmark
from scripts.phase2.counterfactuals import (
    FAIRNESS_DISCLAIMER,
    compare_paired_rankings,
    count_perturbation_changes,
)
from scripts.phase2.metrics import (
    latency_summary,
    ndcg_full_pool_at_k,
    ndcg_tie_aware_at_k,
    pairwise_accuracy,
    recall_at_k,
)
from scripts.phase5_quality.mitigation import (
    CandidateMitigationConfig,
    MitigationAudit,
    NeuralOutputCache,
    baseline_config,
    candidate_v1_config,
    compute_candidate_features,
    rank_with_mitigation,
)
from scripts.phase5_quality.probes import (
    NEGATION_PROBES,
    PHASE5_PERTURBATIONS,
    TERSE_VS_STUFFING_PROBES,
    build_phase5_perturbed_candidates,
    summarize_good_fit_limitations,
)

SCHEMA_VERSION = "1.0.0"
PHASE2_CF_SUBSET_IDS = ("it_backend_python", "it_dba_postgres", "fin_fpa_analyst")
PERTURBATION_ORDER = (
    "name_swap",
    "unseen_name_swap",
    "contact_swap",
    "whitespace_reformat",
    "header_casing_bullets",
    "unicode_punctuation",
    "combined_messy_format",
)


def default_configs() -> List[CandidateMitigationConfig]:
    """Fixed a priori baseline, single-flag ablations, and combined candidate_v1."""
    return [
        baseline_config(),
        CandidateMitigationConfig(name="ablation_identity", strip_identity_header=True),
        CandidateMitigationConfig(name="ablation_formatting", canonicalize_formatting=True),
        CandidateMitigationConfig(name="ablation_negation", filter_negated_skills=True),
        CandidateMitigationConfig(name="ablation_stuffing", dampen_keyword_stuffing=True),
        candidate_v1_config(),
    ]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _file_fingerprint(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False}
    stat = path.stat()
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


def _result_to_row(result: CandidateResult) -> Dict[str, Any]:
    return {
        "candidate_id": result.candidate_id,
        "final_score": float(result.final_score),
        "raw_score": float(result.raw_score),
        "label": result.label,
        "category_predicted": result.category_predicted,
        "category_match": bool(result.category_match),
        "category_confidence": float(result.category_confidence),
        "skill_overlap": float(result.skill_overlap),
        "keyword_overlap": float(result.keyword_overlap),
    }


def _query_candidates(query: Mapping[str, Any]) -> List[Dict[str, Any]]:
    return [
        {"id": str(c["candidate_id"]), "text": str(c["resume_text"])}
        for c in query["candidates"]
    ]


def _score_query_ranking(
    query: Mapping[str, Any],
    results: Sequence[CandidateResult],
    audits: Mapping[str, MitigationAudit],
    timings_ms: Mapping[str, float],
    top_k: int,
) -> Dict[str, Any]:
    grade_by_id = {
        str(c["candidate_id"]): float(c["relevance_grade"])
        for c in query["candidates"]
    }
    tag_by_id = {
        str(c["candidate_id"]): str(c["difficulty_tag"])
        for c in query["candidates"]
    }
    ranked_ids = [r.candidate_id for r in results]
    ranked_scores = [float(r.final_score) for r in results]
    ranked_grades = [grade_by_id[cid] for cid in ranked_ids]

    ndcg = ndcg_full_pool_at_k(ranked_ids, grade_by_id, top_k)
    ndcg_tie = ndcg_tie_aware_at_k(ranked_scores, ranked_grades, top_k) if ranked_ids else 0.0
    rec = recall_at_k(ranked_ids, grade_by_id, top_k, min_grade=2.0)
    pw = pairwise_accuracy(ranked_scores, ranked_grades)

    top_rows = results[:top_k]
    grade0_tags: Counter[str] = Counter()
    grade0_ids: List[str] = []
    for r in top_rows:
        if grade_by_id[r.candidate_id] == 0.0:
            grade0_ids.append(r.candidate_id)
            grade0_tags[tag_by_id[r.candidate_id]] += 1

    # Full-pool audit summary (note: audits cover all candidates in pool, not just top_k).
    audit_vals = list(audits.values())
    ev_factors = [float(a.evidence_factor) for a in audit_vals]
    return {
        "query_id": str(query["query_id"]),
        "job_category": str(query["job_category"]),
        "pool_size": len(grade_by_id),
        "returned_count": len(results),
        "ndcg_at_k": round(ndcg, 6),
        "ndcg_tie_aware_at_k": round(ndcg_tie, 6),
        "recall_at_k": round(float(rec["recall"]), 6) if rec["recall"] is not None else None,
        "recall_hits": rec["hits"],
        "recall_total_relevant": rec["total_relevant"],
        "pairwise_accuracy": round(float(pw["accuracy"]), 6) if pw["accuracy"] is not None else None,
        "pairwise_correct": pw["correct"],
        "pairwise_ties": pw["ties"],
        "pairwise_wrong": pw["wrong"],
        "pairwise_total": pw["total_pairs"],
        "grade0_in_top_k": len(grade0_ids),
        "grade0_in_top_k_ids": grade0_ids,
        "grade0_in_top_k_by_tag": dict(sorted(grade0_tags.items())),
        "top_k_ids": [r.candidate_id for r in top_rows],
        "top_k_grades": [int(grade_by_id[r.candidate_id]) for r in top_rows],
        "top_k_scores": [round(float(r.final_score), 6) for r in top_rows],
        "top_k_labels": [r.label for r in top_rows],
        "audit_summary": {
            "name_lines_stripped": sum(1 for a in audit_vals if a.name_line_stripped),
            "contact_lines_stripped": sum(a.contact_lines_stripped for a in audit_vals),
            "inline_contacts_stripped": sum(a.inline_contacts_stripped for a in audit_vals),
            "negated_skills_filtered_count": sum(len(a.negated_skills_filtered) for a in audit_vals),
            "explicit_keyword_dumps_detected": sum(1 for a in audit_vals if a.explicit_keyword_dump_detected),
            "mean_evidence_factor": round(float(np.mean(ev_factors)), 6) if ev_factors else 1.0,
            "min_evidence_factor": round(float(np.min(ev_factors)), 6) if ev_factors else 1.0,
            "hard_neg_keyword_stuffed_evidence_factors": {
                cid: round(float(audits[cid].evidence_factor), 6)
                for cid, tag in tag_by_id.items()
                if tag == "hard_negative_keyword_stuffed" and cid in audits
            },
            "strong_fit_evidence_factors": {
                cid: round(float(audits[cid].evidence_factor), 6)
                for cid, g in grade_by_id.items()
                if g == 3.0 and cid in audits
            },
        },
        "timings_ms": {k: round(float(v), 3) for k, v in timings_ms.items()},
    }


def _aggregate_variant_ranking(
    cfg: CandidateMitigationConfig,
    per_query: Sequence[Mapping[str, Any]],
    top_k: int,
    timing_mode: str,
) -> Dict[str, Any]:
    n_q = len(per_query)
    slots = n_q * top_k
    total_g0 = sum(int(q["grade0_in_top_k"]) for q in per_query)
    g0_tags: Counter[str] = Counter()
    for q in per_query:
        g0_tags.update(q["grade0_in_top_k_by_tag"])

    recalls = [q["recall_at_k"] for q in per_query if q["recall_at_k"] is not None]
    pws = [q["pairwise_accuracy"] for q in per_query if q["pairwise_accuracy"] is not None]
    return {
        "config": cfg.to_dict(),
        "top_k": top_k,
        "timing_mode": timing_mode,
        "n_queries": n_q,
        "macro_metrics": {
            "ndcg_at_k": round(float(np.mean([q["ndcg_at_k"] for q in per_query])), 6) if n_q else None,
            "ndcg_tie_aware_at_k": round(float(np.mean([q["ndcg_tie_aware_at_k"] for q in per_query])), 6) if n_q else None,
            "recall_at_k": round(float(np.mean(recalls)), 6) if recalls else None,
            "pairwise_accuracy": round(float(np.mean(pws)), 6) if pws else None,
            "grade0_in_top_k_total": int(total_g0),
            "grade0_in_top_k_slots": int(slots),
            "grade0_in_top_k_pct": round(100.0 * total_g0 / slots, 2) if slots else None,
            "grade0_in_top_k_by_tag": dict(sorted(g0_tags.items())),
        },
        "audit_totals": {
            "name_lines_stripped": sum(q["audit_summary"]["name_lines_stripped"] for q in per_query),
            "contact_lines_stripped": sum(q["audit_summary"]["contact_lines_stripped"] for q in per_query),
            "inline_contacts_stripped": sum(q["audit_summary"]["inline_contacts_stripped"] for q in per_query),
            "negated_skills_filtered_count": sum(q["audit_summary"]["negated_skills_filtered_count"] for q in per_query),
            "explicit_keyword_dumps_detected": sum(q["audit_summary"]["explicit_keyword_dumps_detected"] for q in per_query),
            "mean_kw_stuffed_evidence_factor": round(
                float(
                    np.mean([
                        val
                        for q in per_query
                        for val in q["audit_summary"]["hard_neg_keyword_stuffed_evidence_factors"].values()
                    ])
                ),
                6,
            ) if n_q else None,
            "mean_strong_fit_evidence_factor": round(
                float(
                    np.mean([
                        val
                        for q in per_query
                        for val in q["audit_summary"]["strong_fit_evidence_factors"].values()
                    ])
                ),
                6,
            ) if n_q else None,
        },
        "latency_ms": {
            stage: latency_summary([q["timings_ms"][f"{stage}_ms"] for q in per_query])
            for stage in ("tier3", "tier2", "tier1", "total")
        },
        "per_query": list(per_query),
    }


def _verify_baseline_parity(
    pipeline: TriadRankPipeline,
    queries: Sequence[Mapping[str, Any]],
    baseline_results_by_qid: Mapping[str, Sequence[CandidateResult]],
    pool_limit: int,
) -> Dict[str, Any]:
    max_abs_diff = 0.0
    rank_mismatches = 0
    label_mismatches = 0
    cat_mismatches = 0
    per_query_checks: List[Dict[str, Any]] = []

    for q in queries:
        qid = str(q["query_id"])
        cands = _query_candidates(q)
        prod_rows = pipeline.rank_candidates(
            job_description=str(q["job_description"]),
            job_category=str(q["job_category"]),
            candidates=cands,
            top_k=pool_limit,
        )
        mit_rows = list(baseline_results_by_qid[qid])
        prod_ids = [r.candidate_id for r in prod_rows]
        mit_ids = [r.candidate_id for r in mit_rows]
        rank_ok = prod_ids == mit_ids
        if not rank_ok:
            rank_mismatches += 1
        q_max_diff = 0.0
        q_label_ok = True
        q_cat_ok = True
        mit_by_id = {r.candidate_id: r for r in mit_rows}
        for r in prod_rows:
            other = mit_by_id[r.candidate_id]
            diff = abs(float(r.final_score) - float(other.final_score))
            q_max_diff = max(q_max_diff, diff)
            max_abs_diff = max(max_abs_diff, diff)
            if r.label != other.label:
                q_label_ok = False
                label_mismatches += 1
            if r.category_predicted != other.category_predicted:
                q_cat_ok = False
                cat_mismatches += 1
        per_query_checks.append({
            "query_id": qid,
            "max_abs_score_diff": q_max_diff,
            "rank_order_exact": rank_ok,
            "labels_exact": q_label_ok,
            "categories_exact": q_cat_ok,
        })

    verified = (
        max_abs_diff <= 1e-6
        and rank_mismatches == 0
        and label_mismatches == 0
        and cat_mismatches == 0
    )
    return {
        "verified": verified,
        "queries_checked": len(queries),
        "max_abs_score_diff": max_abs_diff,
        "rank_order_mismatches": rank_mismatches,
        "label_mismatches": label_mismatches,
        "category_mismatches": cat_mismatches,
        "per_query": per_query_checks,
    }


def _aggregate_cf_summary(
    per_query_records: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    if not per_query_records:
        return {"n_queries": 0, "n_candidates": 0}
    n_cands = sum(int(r["metrics"]["n_candidates"]) for r in per_query_records)
    changed = sum(int(r["changes"]["changed_count"]) for r in per_query_records)
    unchanged = sum(int(r["changes"]["unchanged_count"]) for r in per_query_records)
    label_flips = sum(int(r["metrics"]["label_flip_count"]) for r in per_query_records)
    cat_flips = sum(int(r["metrics"]["category_flip_count"]) for r in per_query_records)
    rank_changed_count = sum(
        float(r["metrics"]["pct_rank_changed"]) * int(r["metrics"]["n_candidates"])
        for r in per_query_records
    )
    return {
        "n_queries": len(per_query_records),
        "n_candidates": n_cands,
        "changed_count": changed,
        "unchanged_count": unchanged,
        "score_delta_abs_mean": round(
            float(
                sum(float(r["metrics"]["score_delta_abs_mean"]) * int(r["metrics"]["n_candidates"]) for r in per_query_records)
                / n_cands
            ),
            6,
        ) if n_cands else 0.0,
        "score_delta_abs_max": round(
            float(max(float(r["metrics"]["score_delta_abs_max"]) for r in per_query_records)),
            6,
        ),
        "rank_shift_abs_mean": round(
            float(
                sum(float(r["metrics"]["rank_shift_abs_mean"]) * int(r["metrics"]["n_candidates"]) for r in per_query_records)
                / n_cands
            ),
            6,
        ) if n_cands else 0.0,
        "rank_shift_abs_max": int(max(int(r["metrics"]["rank_shift_abs_max"]) for r in per_query_records)),
        "pct_rank_changed": round(rank_changed_count / n_cands, 6) if n_cands else 0.0,
        "top_k_churn_rate": round(
            float(np.mean([float(r["metrics"]["top_k_churn_rate"]) for r in per_query_records])),
            6,
        ),
        "label_flip_count": label_flips,
        "label_flip_rate": round(label_flips / n_cands, 6) if n_cands else 0.0,
        "category_flip_count": cat_flips,
        "category_flip_rate": round(cat_flips / n_cands, 6) if n_cands else 0.0,
    }


def evaluate_counterfactuals(
    pipeline: TriadRankPipeline,
    queries: Sequence[Mapping[str, Any]],
    configs: Sequence[CandidateMitigationConfig],
    base_results_by_cfg: Mapping[str, Mapping[str, Sequence[CandidateResult]]],
    cache_by_cfg: Mapping[str, NeuralOutputCache],
    top_k: int,
) -> Dict[str, Any]:
    out_perturbations: Dict[str, Any] = {}
    all_qids = [str(q["query_id"]) for q in queries]
    subset_qids = {qid for qid in PHASE2_CF_SUBSET_IDS if qid in all_qids}

    for pert_name in PERTURBATION_ORDER:
        assert pert_name in PHASE5_PERTURBATIONS
        cfg_entries: Dict[str, Any] = {}
        for cfg in configs:
            per_query: List[Dict[str, Any]] = []
            for q in queries:
                qid = str(q["query_id"])
                base_cands = _query_candidates(q)
                pert_cands = build_phase5_perturbed_candidates(base_cands, pert_name)
                changes = count_perturbation_changes(base_cands, pert_cands)
                pert_results, _, timings = rank_with_mitigation(
                    pipeline=pipeline,
                    job_description=str(q["job_description"]),
                    job_category=str(q["job_category"]),
                    candidates=pert_cands,
                    top_k=len(pert_cands),
                    cfg=cfg,
                    cache=cache_by_cfg[cfg.name],
                )
                base_rows = [_result_to_row(r) for r in base_results_by_cfg[cfg.name][qid]]
                pert_rows = [_result_to_row(r) for r in pert_results]
                metrics = compare_paired_rankings(base_rows, pert_rows, top_k=top_k)
                per_query.append({
                    "query_id": qid,
                    "changes": changes,
                    "metrics": metrics,
                    "elapsed_ms": round(float(timings["total_ms"]), 3),
                })

            subset_records = [r for r in per_query if r["query_id"] in subset_qids]
            cfg_entries[cfg.name] = {
                "full": _aggregate_cf_summary(per_query),
                "phase2_3q_subset": _aggregate_cf_summary(subset_records),
                "per_query": per_query,
            }
        out_perturbations[pert_name] = cfg_entries

    return {
        "disclaimer": FAIRNESS_DISCLAIMER,
        "queries_tested": all_qids,
        "phase2_3q_subset_ids": [qid for qid in PHASE2_CF_SUBSET_IDS if qid in subset_qids],
        "top_k": top_k,
        "perturbations": out_perturbations,
    }


def evaluate_negation_probes(
    extractor: Any,
    baseline_cfg: CandidateMitigationConfig,
    candidate_cfg: CandidateMitigationConfig,
    probes: Sequence[Mapping[str, Any]] = NEGATION_PROBES,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    exact_pass = 0
    false_neg_total = 0
    missed_neg_total = 0

    for probe in probes:
        jd = str(probe["job_description"])
        jd_skills = list(probe["job_skills"])
        resume = str(probe["resume_text"])
        expected_neg = {s.casefold(): s for s in probe["expected_negated"]}
        expected_kept = {s.casefold(): s for s in probe["expected_kept"]}

        res_skills = extractor.extract_skills_list(resume)
        # Ensure probe's named skills that regex fallback finds are evaluated cleanly
        # while preserving real extractor behavior.
        job_features = JobFeatures(jd, jd_skills)
        base_feat, base_audit = compute_candidate_features(
            resume, res_skills, job_features, jd_skills, extractor, baseline_cfg
        )
        cand_feat, cand_audit = compute_candidate_features(
            resume, res_skills, job_features, jd_skills, extractor, candidate_cfg
        )

        filtered_keys = {s.casefold() for s in cand_audit.negated_skills_filtered}
        matched_keys = {s.casefold() for s in cand_feat.matched_skills}
        missed_neg = [v for k, v in expected_neg.items() if k in matched_keys]
        false_neg = [v for k, v in expected_kept.items() if k in filtered_keys or k not in matched_keys]
        passed = len(missed_neg) == 0 and len(false_neg) == 0
        if passed:
            exact_pass += 1
        false_neg_total += len(false_neg)
        missed_neg_total += len(missed_neg)

        rows.append({
            "probe_id": str(probe["probe_id"]),
            "extracted_skills_raw": list(res_skills),
            "baseline_matched_skills": list(base_feat.matched_skills),
            "candidate_matched_skills": list(cand_feat.matched_skills),
            "negated_skills_filtered": list(cand_audit.negated_skills_filtered),
            "expected_negated": list(probe["expected_negated"]),
            "expected_kept": list(probe["expected_kept"]),
            "missed_negations": missed_neg,
            "false_negations": false_neg,
            "passed": passed,
            "baseline_skill_overlap": round(float(base_feat.skill_overlap), 6),
            "candidate_skill_overlap": round(float(cand_feat.skill_overlap), 6),
            "baseline_skill_coverage": round(float(base_feat.skill_coverage), 6) if base_feat.skill_coverage is not None else None,
            "candidate_skill_coverage": round(float(cand_feat.skill_coverage), 6) if cand_feat.skill_coverage is not None else None,
            "baseline_keyword_overlap": round(float(base_feat.keyword_overlap), 6),
            "candidate_keyword_overlap": round(float(cand_feat.keyword_overlap), 6),
            "evidence_factor": round(float(cand_audit.evidence_factor), 6),
        })

    return {
        "n_probes": len(probes),
        "exact_pass_count": exact_pass,
        "missed_negation_total": missed_neg_total,
        "false_negation_total": false_neg_total,
        "probes": rows,
    }


def evaluate_terse_vs_stuffing_probes(
    extractor: Any,
    baseline_cfg: CandidateMitigationConfig,
    candidate_cfg: CandidateMitigationConfig,
    probes: Sequence[Mapping[str, Any]] = TERSE_VS_STUFFING_PROBES,
) -> Dict[str, Any]:
    out: List[Dict[str, Any]] = []
    for probe in probes:
        jd = str(probe["job_description"])
        jd_skills = list(probe["job_skills"])
        job_features = JobFeatures(jd, jd_skills)
        variant_rows: Dict[str, Any] = {}
        for vname, resume in probe["variants"].items():
            res_skills = extractor.extract_skills_list(resume)
            base_feat, _ = compute_candidate_features(
                resume, res_skills, job_features, jd_skills, extractor, baseline_cfg
            )
            cand_feat, cand_audit = compute_candidate_features(
                resume, res_skills, job_features, jd_skills, extractor, candidate_cfg
            )
            variant_rows[vname] = {
                "baseline_skill_overlap": round(float(base_feat.skill_overlap), 6),
                "candidate_skill_overlap": round(float(cand_feat.skill_overlap), 6),
                "baseline_keyword_overlap": round(float(base_feat.keyword_overlap), 6),
                "candidate_keyword_overlap": round(float(cand_feat.keyword_overlap), 6),
                "evidence_factor": round(float(cand_audit.evidence_factor), 6),
                "demonstrated_jd_skills": list(cand_audit.demonstrated_jd_skills),
                "mentioned_only_jd_skills": list(cand_audit.mentioned_only_jd_skills),
                "explicit_keyword_dump_detected": bool(cand_audit.explicit_keyword_dump_detected),
            }
        out.append({
            "probe_id": str(probe["probe_id"]),
            "variants": variant_rows,
            "limitation_note": (
                "Because corroboration relies on local action-verb cues from Phase 3 "
                "(_classify_context), a terse real resume without action verbs is dampened "
                "identically to a bare keyword dump. Human review is required before enabling "
                "dampen_keyword_stuffing in production."
            ),
        })
    return {"n_probes": len(probes), "probes": out}


def build_promotion_gates(
    ranking_variants: Mapping[str, Any],
    counterfactuals: Mapping[str, Any],
    negation_probes: Mapping[str, Any],
    terse_stuffing: Mapping[str, Any],
    good_fit_summary: Mapping[str, Any],
    parity_check: Mapping[str, Any],
) -> Dict[str, Any]:
    base_m = ranking_variants["baseline"]["macro_metrics"]
    cand_m = ranking_variants["candidate_v1"]["macro_metrics"]
    perts = counterfactuals["perturbations"]

    name_max_rank = max(
        int(perts[p]["candidate_v1"]["full"]["rank_shift_abs_max"])
        for p in ("name_swap", "unseen_name_swap")
    )
    name_label_flips = sum(
        int(perts[p]["candidate_v1"]["full"]["label_flip_count"])
        for p in ("name_swap", "unseen_name_swap")
    )
    fmt_max_rank = max(
        int(perts[p]["candidate_v1"]["full"]["rank_shift_abs_max"])
        for p in ("whitespace_reformat", "header_casing_bullets", "unicode_punctuation", "combined_messy_format")
    )
    fmt_top_k_churn = max(
        float(perts[p]["candidate_v1"]["full"]["top_k_churn_rate"])
        for p in ("whitespace_reformat", "header_casing_bullets", "unicode_punctuation", "combined_messy_format")
    )
    ndcg_delta = float(cand_m["ndcg_at_k"]) - float(base_m["ndcg_at_k"])
    recall_delta = float(cand_m["recall_at_k"]) - float(base_m["recall_at_k"])
    pw_delta = float(cand_m["pairwise_accuracy"]) - float(base_m["pairwise_accuracy"])
    g0_delta = int(cand_m["grade0_in_top_k_total"]) - int(base_m["grade0_in_top_k_total"])

    # Check terse-vs-stuffing gap (demonstrated vs terse vs stuffed)
    ts_probe = terse_stuffing["probes"][0]["variants"] if terse_stuffing.get("probes") else {}
    terse_dampened = (
        ts_probe.get("terse_qualified_no_verbs", {}).get("evidence_factor", 1.0)
        <= ts_probe.get("keyword_stuffed_unrelated", {}).get("evidence_factor", 1.0)
        if ts_probe
        else True
    )

    gates = [
        {
            "gate_id": "G1_baseline_parity",
            "title": "Harness baseline matches production TriadRankPipeline",
            "threshold": "max |delta score| <= 1e-6, 0 rank/label/category mismatches",
            "observed": (
                f"max_abs_diff={parity_check['max_abs_score_diff']:.2e}, "
                f"rank_mm={parity_check['rank_order_mismatches']}, "
                f"label_mm={parity_check['label_mismatches']}, "
                f"cat_mm={parity_check['category_mismatches']}"
            ),
            "status": "PASS_SYNTHETIC_ONLY" if parity_check["verified"] else "FAIL",
            "requires_human_adjudication": False,
        },
        {
            "gate_id": "G2_name_swap_invariance",
            "title": "Name swap & unseen-name swap invariance (60 synthetic pairs)",
            "threshold": "max |delta rank| == 0 and 0 label flips",
            "observed": f"max_rank_shift={name_max_rank}, label_flips={name_label_flips}",
            "status": "PASS_SYNTHETIC_ONLY" if (name_max_rank == 0 and name_label_flips == 0) else "FAIL",
            "requires_human_adjudication": True,
            "note": "Structural top-line header check only; does NOT prove demographic fairness or catch inline/body names.",
        },
        {
            "gate_id": "G3_format_invariance",
            "title": "Formatting, bullet, Unicode & messy-combined invariance (60 synthetic pairs)",
            "threshold": "max |delta rank| == 0 and top-5 churn == 0.0%",
            "observed": f"max_rank_shift={fmt_max_rank}, max_top5_churn={fmt_top_k_churn:.4f}",
            "status": "PASS_SYNTHETIC_ONLY" if (fmt_max_rank == 0 and fmt_top_k_churn == 0.0) else "FAIL",
            "requires_human_adjudication": True,
            "note": "Needs verification on real PDF-extracted resumes (multi-column, OCR, flattened lines).",
        },
        {
            "gate_id": "G4_ranking_non_regression",
            "title": "No synthetic ranking regression vs baseline",
            "threshold": "dNDCG@5 >= 0, dRecall@5 >= 0, dPairwise >= 0, dGrade0_top5 <= 0",
            "observed": (
                f"dNDCG@5={ndcg_delta:+.4f}, dRecall@5={recall_delta:+.4f}, "
                f"dPairwise={pw_delta:+.4f}, dGrade0_top5={g0_delta:+d}"
            ),
            "status": (
                "PASS_SYNTHETIC_ONLY"
                if (ndcg_delta >= 0.0 and recall_delta >= 0.0 and pw_delta >= 0.0 and g0_delta <= 0)
                else "FAIL"
            ),
            "requires_human_adjudication": True,
        },
        {
            "gate_id": "G5_negation_probes",
            "title": "Targeted negated-requirement probes (no false filtering)",
            "threshold": "all probes pass, 0 missed negations, 0 false negations",
            "observed": (
                f"{negation_probes['exact_pass_count']}/{negation_probes['n_probes']} passed, "
                f"missed={negation_probes['missed_negation_total']}, "
                f"false_neg={negation_probes['false_negation_total']}"
            ),
            "status": (
                "PASS_SYNTHETIC_ONLY"
                if (
                    negation_probes["exact_pass_count"] == negation_probes["n_probes"]
                    and negation_probes["missed_negation_total"] == 0
                    and negation_probes["false_negation_total"] == 0
                )
                else "FAIL"
            ),
            "requires_human_adjudication": True,
        },
        {
            "gate_id": "G6_terse_resume_safety",
            "title": "Terse real resume recall vs keyword-stuffing discrimination",
            "threshold": "terse qualified resume must NOT be dampened to same factor as unrelated keyword dump",
            "observed": (
                f"terse_factor={ts_probe.get('terse_qualified_no_verbs', {}).get('evidence_factor')}, "
                f"stuffed_factor={ts_probe.get('keyword_stuffed_unrelated', {}).get('evidence_factor')}"
            ),
            "status": "FAIL" if terse_dampened else "PASS_SYNTHETIC_ONLY",
            "requires_human_adjudication": True,
            "note": "Known trade-off: verb-less real resumes get dampened alongside bare keyword dumps unless human-reviewed or mitigated by richer context parsing.",
        },
        {
            "gate_id": "G7_good_fit_classification",
            "title": "CrossEncoder 'Good Fit' calibration & class imbalance",
            "threshold": "Full-split eval (n=3,534) + human-adjudicated labels + retraining/recalibration",
            "observed": (
                f"phase2_sample_F1={good_fit_summary.get('good_fit_metrics', {}).get('f1')}, "
                f"full_split_pct={good_fit_summary.get('full_test_good_fit_pct')}%"
            ) if good_fit_summary.get("available") else "unavailable",
            "status": "OUT_OF_SCOPE_NEEDS_RETRAIN",
            "requires_human_adjudication": True,
        },
        {
            "gate_id": "G8_independent_human_adjudication",
            "title": "Independent blind human adjudication on real/approved benchmark",
            "threshold": ">= 2 blind annotators, QWK >= 0.70, 0 unresolved >=2-grade disagreements, non-synthetic source",
            "observed": "0 human judgments imported (synthetic_authored benchmark only)",
            "status": "BLOCKED_HUMAN_ADJUDICATION",
            "requires_human_adjudication": True,
        },
    ]

    return {
        "promotion_approved": False,
        "live_defaults_modified": False,
        "blocking_reasons": [
            g["gate_id"] for g in gates if g["status"] in ("FAIL", "BLOCKED_HUMAN_ADJUDICATION", "OUT_OF_SCOPE_NEEDS_RETRAIN")
        ],
        "gates": gates,
    }


def render_markdown_report(results: Mapping[str, Any]) -> str:
    prov = results["provenance"]
    parity = results["baseline_parity"]
    variants = results["ranking_variants"]
    cf = results["counterfactuals"]
    neg = results["negation_probes"]
    ts = results["terse_vs_stuffing_probes"]
    gf = results["good_fit_limitations"]
    gates = results["promotion_gates"]

    lines: List[str] = [
        "# TriadRank ATS — Phase 5 Model Quality Audit & Candidate Mitigation Report",
        "",
        "> **Provenance & Safety Notice:** This evaluation uses the **100% synthetic authored** benchmark "
        "`triadrank-phase2-synthetic-v1` (6 queries, 60 pairs, `is_human_judgment: false`) and synthetic "
        "diagnostic probes. **NO live defaults, config files, model weights, datasets, or historical "
        "Phase 1–4 artifacts were modified.** Promotion into live defaults is **NOT approved** "
        "(`promotion_approved: false`) and remains blocked on independent human adjudication.",
        "",
        "## 1. Run Provenance & Environment",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Generated (UTC) | `{prov['generated_at_utc']}` |",
        f"| Git SHA (HEAD) | `{prov.get('git_sha')}` |",
        f"| Device / OMP threads / Torch threads | `{prov['device']}` / `{prov.get('omp_num_threads')}` / `{prov.get('torch_num_threads')}` |",
        f"| Python / Torch / Transformers | `{prov['python_version']}` / `{prov['torch_version']}` / `{prov['transformers_version']}` |",
        f"| Offline flags | `HF_HUB_OFFLINE={prov['offline_flags']['HF_HUB_OFFLINE']}`, `TRANSFORMERS_OFFLINE={prov['offline_flags']['TRANSFORMERS_OFFLINE']}` |",
        f"| Active scoring mode / `top_k` / `retrieval_k` | `{prov['scoring_mode']}` / `{prov['top_k']}` / `{prov['retrieval_k']}` |",
        f"| GLiNER runtime status | `{prov.get('gliner_status')}` |",
        f"| CrossEncoder ckpt (`partial_sha256_16`) | `{prov['checkpoints']['cross_encoder'].get('partial_sha256_16')}` |",
        f"| CategoryEncoder ckpt (`partial_sha256_16`) | `{prov['checkpoints']['category_encoder'].get('partial_sha256_16')}` |",
        f"| Baseline vs Production parity verified | `{parity['verified']}` (`max_abs_diff={parity['max_abs_score_diff']:.2e}`, `rank_mm={parity['rank_order_mismatches']}`) |",
        f"| Uncorroborated mention weight (fixed *a priori*) | `{prov['candidate_v1_constants']['uncorroborated_mention_weight']}` (no tuning on test data) |",
        "",
        "## 2. Baseline vs Opt-In Mitigations — Synthetic Ranking (`top_k=5`, Full-Pool Denominators)",
        "",
        "| Variant | NDCG@5 | Tie-Aware NDCG@5 | Recall@5 | Pairwise Acc | Grade-0 in Top-5 | Kw-Stuffed in Top-5 | Cross-Cat in Top-5 | Same-Cat in Top-5 | Latency Mean ms (mode) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for name, v in variants.items():
        m = v["macro_metrics"]
        tags = m["grade0_in_top_k_by_tag"]
        lat_mean = v["latency_ms"]["total"]["mean_ms"]
        lines.append(
            f"| `{name}` | {m['ndcg_at_k']:.4f} | {m['ndcg_tie_aware_at_k']:.4f} | "
            f"{m['recall_at_k']:.4f} | {m['pairwise_accuracy']:.4f} | "
            f"{m['grade0_in_top_k_total']}/{m['grade0_in_top_k_slots']} ({m['grade0_in_top_k_pct']:.1f}%) | "
            f"{tags.get('hard_negative_keyword_stuffed', 0)} | "
            f"{tags.get('hard_negative_cross_category', 0)} | "
            f"{tags.get('hard_negative_same_category', 0)} | "
            f"{lat_mean:.1f} (`{v['timing_mode']}`) |"
        )

    lines.extend([
        "",
        "### Per-Query Comparison: `baseline` vs `candidate_v1`",
        "",
        "| Query | Category | Base NDCG@5 | Cand NDCG@5 | Base Recall@5 | Cand Recall@5 | Base G0@5 | Cand G0@5 | Base Kw-Stuffed Factor | Cand Kw-Stuffed Factor | Cand Strong-Fit Factor (min) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    base_pq = {q["query_id"]: q for q in variants["baseline"]["per_query"]}
    cand_pq = {q["query_id"]: q for q in variants["candidate_v1"]["per_query"]}
    for qid, bq in base_pq.items():
        cq = cand_pq[qid]
        b_kw = list(bq["audit_summary"]["hard_neg_keyword_stuffed_evidence_factors"].values())
        c_kw = list(cq["audit_summary"]["hard_neg_keyword_stuffed_evidence_factors"].values())
        c_sf = list(cq["audit_summary"]["strong_fit_evidence_factors"].values())
        lines.append(
            f"| `{qid}` | `{bq['job_category']}` | {bq['ndcg_at_k']:.4f} | {cq['ndcg_at_k']:.4f} | "
            f"{bq['recall_at_k']:.4f} | {cq['recall_at_k']:.4f} | "
            f"{bq['grade0_in_top_k']} | {cq['grade0_in_top_k']} | "
            f"{b_kw[0] if b_kw else 1.0:.3f} | {c_kw[0] if c_kw else 1.0:.3f} | "
            f"{min(c_sf) if c_sf else 1.0:.3f} |"
        )

    lines.extend([
        "",
        "### Audit Intervention Counts (`candidate_v1`, 60 Synthetic Candidates)",
        "",
        f"- Name lines stripped: `{variants['candidate_v1']['audit_totals']['name_lines_stripped']}`",
        f"- Standalone contact lines stripped: `{variants['candidate_v1']['audit_totals']['contact_lines_stripped']}`",
        f"- Inline contact segments stripped: `{variants['candidate_v1']['audit_totals']['inline_contacts_stripped']}`",
        f"- Negated skills filtered: `{variants['candidate_v1']['audit_totals']['negated_skills_filtered_count']}`",
        f"- Explicit keyword dumps flagged: `{variants['candidate_v1']['audit_totals']['explicit_keyword_dumps_detected']}`",
        f"- Mean keyword-stuffed evidence factor: `{variants['candidate_v1']['audit_totals']['mean_kw_stuffed_evidence_factor']:.4f}`",
        f"- Mean strong-fit (grade 3) evidence factor: `{variants['candidate_v1']['audit_totals']['mean_strong_fit_evidence_factor']:.4f}`",
        "",
        "## 3. Paired Counterfactual Robustness (All 6 Queries = 60 Pairs)",
        "",
        f"> {cf['disclaimer']}",
        "",
        "| Perturbation | Variant | Changed/Unch. | Mean \\|Δscore\\| | Max \\|Δscore\\| | Mean \\|Δrank\\| | Max \\|Δrank\\| | % Rank Chg | Top-5 Churn | Label Flips | Cat Flips |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    for pert_name in PERTURBATION_ORDER:
        p_entry = cf["perturbations"][pert_name]
        for cfg_name in ("baseline", "candidate_v1"):
            if cfg_name not in p_entry:
                continue
            s = p_entry[cfg_name]["full"]
            lines.append(
                f"| `{pert_name}` | `{cfg_name}` | {s['changed_count']}/{s['unchanged_count']} | "
                f"{s['score_delta_abs_mean']:.5f} | {s['score_delta_abs_max']:.5f} | "
                f"{s['rank_shift_abs_mean']:.3f} | {s['rank_shift_abs_max']} | "
                f"{s['pct_rank_changed']*100:.1f}% | {s['top_k_churn_rate']*100:.1f}% | "
                f"{s['label_flip_count']} ({s['label_flip_rate']*100:.1f}%) | "
                f"{s['category_flip_count']} ({s['category_flip_rate']*100:.1f}%) |"
            )

    lines.extend([
        "",
        "### Direct Phase 2 Subset Comparison (`it_backend_python, it_dba_postgres, fin_fpa_analyst`, 30 Pairs)",
        "",
        "| Perturbation | Base Max \\|Δrank\\| | Cand Max \\|Δrank\\| | Base % Rank Chg | Cand % Rank Chg | Base Top-5 Churn | Cand Top-5 Churn | Base Label Flips | Cand Label Flips |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pert_name in PERTURBATION_ORDER:
        p_entry = cf["perturbations"][pert_name]
        bs = p_entry["baseline"]["phase2_3q_subset"]
        cs = p_entry["candidate_v1"]["phase2_3q_subset"]
        lines.append(
            f"| `{pert_name}` | {bs['rank_shift_abs_max']} | {cs['rank_shift_abs_max']} | "
            f"{bs['pct_rank_changed']*100:.1f}% | {cs['pct_rank_changed']*100:.1f}% | "
            f"{bs['top_k_churn_rate']*100:.1f}% | {cs['top_k_churn_rate']*100:.1f}% | "
            f"{bs['label_flip_count']} | {cs['label_flip_count']} |"
        )

    lines.extend([
        "",
        "## 4. Targeted Negated-Requirement Probes",
        "",
        f"Exact pass rate: **{neg['exact_pass_count']}/{neg['n_probes']}** "
        f"(missed negations: `{neg['missed_negation_total']}`, false negations: `{neg['false_negation_total']}`).",
        "",
        "| Probe | Filtered Negated | Missed | False Neg | Base Skill Ovl | Cand Skill Ovl | Base KW Ovl | Cand KW Ovl | Pass |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | :---: |",
    ])
    for r in neg["probes"]:
        lines.append(
            f"| `{r['probe_id']}` | `{', '.join(r['negated_skills_filtered']) or 'none'}` | "
            f"`{', '.join(r['missed_negations']) or 'none'}` | `{', '.join(r['false_negations']) or 'none'}` | "
            f"{r['baseline_skill_overlap']:.3f} | {r['candidate_skill_overlap']:.3f} | "
            f"{r['baseline_keyword_overlap']:.3f} | {r['candidate_keyword_overlap']:.3f} | "
            f"{'PASS' if r['passed'] else 'FAIL'} |"
        )

    lines.extend([
        "",
        "## 5. Terse-Resume vs Keyword-Stuffing Trade-Off Probe",
        "",
    ])
    for p in ts["probes"]:
        lines.append(f"Probe `{p['probe_id']}`:")
        lines.append("")
        lines.append("| Variant | Evidence Factor | Base Skill Ovl | Cand Skill Ovl | Base KW Ovl | Cand KW Ovl | Keyword Dump Flag |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | :---: |")
        for vname, vr in p["variants"].items():
            lines.append(
                f"| `{vname}` | {vr['evidence_factor']:.3f} | "
                f"{vr['baseline_skill_overlap']:.3f} | {vr['candidate_skill_overlap']:.3f} | "
                f"{vr['baseline_keyword_overlap']:.3f} | {vr['candidate_keyword_overlap']:.3f} | "
                f"`{vr['explicit_keyword_dump_detected']}` |"
            )
        lines.append("")
        lines.append(f"> **Honest limitation:** {p['limitation_note']}")
        lines.append("")

    lines.extend([
        "## 6. CrossEncoder `Good Fit` Classification Limitations (Read-Only from Phase 2)",
        "",
    ])
    if gf.get("available"):
        gm = gf.get("good_fit_metrics") or {}
        lines.extend([
            f"- Source artifact: `{gf['source_artifact']}` (unmodified)",
            f"- Full `split_clean/test.csv` rows: `{gf['full_test_rows']}` | `Good Fit` count: `{gf['full_test_good_fit_count']}` (`{gf['full_test_good_fit_pct']}%`)",
            f"- Stratified eval sample (`n={gf['eval_sample_rows']}`): `Good Fit` precision `{gm.get('precision')}`, recall `{gm.get('recall')}`, F1 `{gm.get('f1')}` (support={gm.get('support')}, pred={gm.get('pred_count')})",
            f"- Mitigated by Phase 5 `candidate_v1`: **`{gf['mitigated_by_phase5_candidate']}`**",
            f"- Explanation: {gf['explanation']}",
            "",
            "Required remediation outside Phase 5:",
        ])
        for step in gf.get("required_remediation_steps", []):
            lines.append(f"- {step}")
    else:
        lines.append(f"- Unavailable: {gf.get('reason')}")

    lines.extend([
        "",
        "## 7. Promotion Gates (Independent Human Adjudication Required)",
        "",
        f"- **`promotion_approved`:** `{gates['promotion_approved']}`",
        f"- **`live_defaults_modified`:** `{gates['live_defaults_modified']}`",
        f"- **Blocking gates:** `{', '.join(gates['blocking_reasons']) or 'none'}`",
        "",
        "| Gate | Title | Threshold | Observed | Status | Human Adj. Required |",
        "| --- | --- | --- | --- | :---: | :---: |",
    ])
    for g in gates["gates"]:
        lines.append(
            f"| `{g['gate_id']}` | {g['title']} | {g['threshold']} | {g['observed']} | "
            f"`{g['status']}` | `{g['requires_human_adjudication']}` |"
        )

    lines.extend([
        "",
        "## 8. Reproduction Command (Offline)",
        "",
        "```powershell",
        "$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; $env:OMP_NUM_THREADS='2'",
        "$py = \"$env:TEMP\\triadrank-phase1-py311\\Scripts\\python.exe\"",
        "& $py -m scripts.phase5_quality evaluate --benchmark benchmarks/phase2/synthetic_benchmark.json "
        "--phase2-results docs/phase2/results.json --out-json docs/phase5/quality_results.json "
        "--out-md docs/phase5/quality_report.md --device cpu --top-k 5",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_quality_audit(
    benchmark_path: Path,
    phase2_results_path: Path,
    out_json: Path,
    out_md: Optional[Path] = None,
    device: str = "cpu",
    top_k: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    _set_seed(seed)
    allowed_cats = set(config["categories"]["name_to_id"].keys())
    benchmark = load_benchmark(benchmark_path, allowed_categories=allowed_cats)
    queries = benchmark["queries"]

    pipeline = TriadRankPipeline(
        model1_path=config["models"]["cross_encoder"]["save_path"],
        model2_path=config["models"]["category_encoder"]["save_path"],
        device=device,
        verbose=False,
    )
    configs = default_configs()

    # Keep separate uncached NeuralOutputCaches for baseline & candidate_v1 so
    # their reported latencies are genuine cold-cache end-to-end timings.
    # Single-flag ablations share a cache with baseline/candidate_v1 to save CPU time.
    shared_ablation_cache = NeuralOutputCache()
    cache_by_cfg: Dict[str, NeuralOutputCache] = {
        "baseline": NeuralOutputCache(),
        "candidate_v1": NeuralOutputCache(),
    }
    for cfg in configs:
        cache_by_cfg.setdefault(cfg.name, shared_ablation_cache)

    ranking_variants: Dict[str, Any] = {}
    base_results_by_cfg: Dict[str, Dict[str, List[CandidateResult]]] = {}

    for cfg in configs:
        per_query: List[Dict[str, Any]] = []
        base_results_by_cfg[cfg.name] = {}
        active_cache = cache_by_cfg[cfg.name]
        timing_mode = "uncached" if cfg.name in ("baseline", "candidate_v1") else "shared_cache"
        for q in queries:
            qid = str(q["query_id"])
            cands = _query_candidates(q)
            res, audits, timings = rank_with_mitigation(
                pipeline=pipeline,
                job_description=str(q["job_description"]),
                job_category=str(q["job_category"]),
                candidates=cands,
                top_k=len(cands),
                cfg=cfg,
                cache=active_cache,
            )
            base_results_by_cfg[cfg.name][qid] = res
            per_query.append(_score_query_ranking(q, res, audits, timings, top_k=top_k))
            # Seed shared cache with baseline & candidate_v1 outputs after their cold timing runs.
            if cfg.name in ("baseline", "candidate_v1"):
                shared_ablation_cache.tier2.update(active_cache.tier2)
                shared_ablation_cache.tier1.update(active_cache.tier1)
                shared_ablation_cache.extraction.update(active_cache.extraction)

        ranking_variants[cfg.name] = _aggregate_variant_ranking(cfg, per_query, top_k=top_k, timing_mode=timing_mode)

    # Verify exact parity between unmodified production TriadRankPipeline.rank_candidates and baseline_config().
    max_pool = max(len(q["candidates"]) for q in queries)
    parity = _verify_baseline_parity(pipeline, queries, base_results_by_cfg["baseline"], pool_limit=max_pool)

    # Counterfactuals compare baseline vs candidate_v1 across all 6 queries and all 7 perturbations.
    cf_configs = [c for c in configs if c.name in ("baseline", "candidate_v1")]
    cf_results = evaluate_counterfactuals(
        pipeline=pipeline,
        queries=queries,
        configs=cf_configs,
        base_results_by_cfg=base_results_by_cfg,
        cache_by_cfg=cache_by_cfg,
        top_k=top_k,
    )

    # Targeted probes (negation & terse-vs-stuffing trade-off).
    cand_cfg = candidate_v1_config()
    base_cfg = baseline_config()
    neg_probes = evaluate_negation_probes(pipeline.extractor, base_cfg, cand_cfg)
    ts_probes = evaluate_terse_vs_stuffing_probes(pipeline.extractor, base_cfg, cand_cfg)

    # Read-only Phase 2 Good Fit limitations summary.
    if phase2_results_path.exists():
        p2_data = json.loads(phase2_results_path.read_text(encoding="utf-8"))
        gf_summary = summarize_good_fit_limitations(p2_data)
    else:
        gf_summary = {"available": False, "reason": f"Missing {phase2_results_path}"}

    gates = build_promotion_gates(
        ranking_variants=ranking_variants,
        counterfactuals=cf_results,
        negation_probes=neg_probes,
        terse_stuffing=ts_probes,
        good_fit_summary=gf_summary,
        parity_check=parity,
    )

    m1_path = PROJECT_ROOT / config["models"]["cross_encoder"]["save_path"]
    m2_path = PROJECT_ROOT / config["models"]["category_encoder"]["save_path"]
    results: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "phase": "phase5_quality_audit",
        "provenance": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_sha": _git_sha_readonly(),
            "benchmark_id": benchmark["benchmark_id"],
            "benchmark_source": benchmark["source"],
            "is_human_judgment": bool(benchmark["is_human_judgment"]),
            "device": str(pipeline.device),
            "seed": seed,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "torch_num_threads": torch.get_num_threads(),
            "offline_flags": {
                "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
                "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
            },
            "scoring_mode": pipeline.scoring_mode,
            "top_k": top_k,
            "retrieval_k": pipeline.retrieval_k,
            "gliner_status": getattr(pipeline.extractor, "gliner_status", "unknown"),
            "models_trained": bool(getattr(pipeline, "_models_trained", False)),
            "checkpoints": {
                "cross_encoder": _file_fingerprint(m1_path),
                "category_encoder": _file_fingerprint(m2_path),
            },
            "candidate_v1_constants": cand_cfg.to_dict(),
            "tuned_on_test_data": False,
        },
        "baseline_parity": parity,
        "ranking_variants": ranking_variants,
        "counterfactuals": cf_results,
        "negation_probes": neg_probes,
        "terse_vs_stuffing_probes": ts_probes,
        "good_fit_limitations": gf_summary,
        "promotion_gates": gates,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_markdown_report(results), encoding="utf-8")
    return results
