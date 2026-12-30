"""Reproducible offline evaluator for Phase 5 opt-in quality v2 comparison.

Compares ``baseline``, ``candidate_v1``, ``v2_context_only``,
``v2_extraction_only``, and ``candidate_v2`` using the trained offline
TriadRankPipeline models across:
  1. Phase 2 synthetic benchmark (6 queries, 60 pairs) with per-query deltas
  2. Independent v2 synthetic ranking suite (4 disjoint categories, 32 pairs)
  3. Paired counterfactual robustness (7 perturbations on all 6 benchmark queries)
  4. Negation probes (v1 + independent v2) separating extraction coverage
     misses from negation accuracy on extracted skills
  5. Terse-resume vs keyword-stuffing & edge-case probes (v1 + independent v2)
  6. Read-only Phase 2 Good Fit limitations and safety/promotion gates

Preserves all v1 reports/results and historical artifacts. Writes only to
``docs/phase5/quality_v2_results.json`` and ``docs/phase5/quality_v2_report.md``
(or caller-specified paths).
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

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
from scripts.phase5_quality.evaluator import (
    PERTURBATION_ORDER,
    _aggregate_cf_summary,
    _file_fingerprint,
    _git_sha_readonly,
    _query_candidates,
    _result_to_row,
    _set_seed,
    _verify_baseline_parity,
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
from scripts.phase5_quality.mitigation_v2 import (
    CandidateMitigationV2Config,
    MitigationV2Audit,
    augment_skills_with_jd_terms,
    candidate_v2_config,
    compute_candidate_features_v2,
    rank_with_mitigation_v2,
    v2_context_only_config,
    v2_extraction_only_config,
)
from scripts.phase5_quality.probes import (
    NEGATION_PROBES,
    PHASE5_PERTURBATIONS,
    TERSE_VS_STUFFING_PROBES,
    build_phase5_perturbed_candidates,
    summarize_good_fit_limitations,
)
from scripts.phase5_quality.probes_v2 import (
    V2_INDEPENDENT_QUERIES,
    V2_NEGATION_PROBES,
    V2_TERSE_VS_STUFFING_PROBES,
)

SCHEMA_VERSION = "2.0.0"

VariantCfg = Union[CandidateMitigationConfig, CandidateMitigationV2Config]


def _run_variant(
    pipeline: TriadRankPipeline,
    job_description: str,
    job_category: str,
    candidates: Sequence[Mapping[str, Any]],
    top_k: int,
    cfg: VariantCfg,
    cache: NeuralOutputCache,
) -> Tuple[List[CandidateResult], Dict[str, Any], Dict[str, float]]:
    if isinstance(cfg, CandidateMitigationV2Config):
        return rank_with_mitigation_v2(
            pipeline=pipeline,
            job_description=job_description,
            job_category=job_category,
            candidates=candidates,
            top_k=top_k,
            cfg=cfg,
            cache=cache,
        )
    return rank_with_mitigation(
        pipeline=pipeline,
        job_description=job_description,
        job_category=job_category,
        candidates=candidates,
        top_k=top_k,
        cfg=cfg,
        cache=cache,
    )


def _score_query_generic(
    query: Mapping[str, Any],
    results: Sequence[CandidateResult],
    audits: Mapping[str, Any],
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

    audit_vals = list(audits.values())
    ev_factors = [float(a.evidence_factor) for a in audit_vals]
    aug_res_count = sum(len(getattr(a, "augmented_resume_matches", [])) for a in audit_vals)
    aug_jd_count = max((len(getattr(a, "augmented_jd_skills", [])) for a in audit_vals), default=0)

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
            "augmented_jd_skills_count": aug_jd_count,
            "augmented_resume_matches_count": aug_res_count,
            "explicit_keyword_dumps_detected": sum(1 for a in audit_vals if a.explicit_keyword_dump_detected),
            "mean_evidence_factor": round(float(np.mean(ev_factors)), 6) if ev_factors else 1.0,
            "min_evidence_factor": round(float(np.min(ev_factors)), 6) if ev_factors else 1.0,
            "hard_neg_keyword_stuffed_evidence_factors": {
                cid: round(float(audits[cid].evidence_factor), 6)
                for cid, tag in tag_by_id.items()
                if tag == "hard_negative_keyword_stuffed" and cid in audits
            },
            "hard_neg_negated_evidence_factors": {
                cid: round(float(audits[cid].evidence_factor), 6)
                for cid, tag in tag_by_id.items()
                if tag == "hard_negative_negated" and cid in audits
            },
            "strong_fit_evidence_factors": {
                cid: round(float(audits[cid].evidence_factor), 6)
                for cid, g in grade_by_id.items()
                if g == 3.0 and cid in audits
            },
            "terse_strong_fit_evidence_factors": {
                cid: round(float(audits[cid].evidence_factor), 6)
                for cid, tag in tag_by_id.items()
                if tag == "strong_fit_terse_structured" and cid in audits
            },
        },
        "timings_ms": {k: round(float(v), 3) for k, v in timings_ms.items()},
    }


def _aggregate_variant_generic(
    cfg: VariantCfg,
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
    kw_vals = [val for q in per_query for val in q["audit_summary"]["hard_neg_keyword_stuffed_evidence_factors"].values()]
    sf_vals = [val for q in per_query for val in q["audit_summary"]["strong_fit_evidence_factors"].values()]
    terse_vals = [val for q in per_query for val in q["audit_summary"]["terse_strong_fit_evidence_factors"].values()]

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
            "negated_skills_filtered_count": sum(q["audit_summary"]["negated_skills_filtered_count"] for q in per_query),
            "augmented_jd_skills_total": sum(q["audit_summary"]["augmented_jd_skills_count"] for q in per_query),
            "augmented_resume_matches_total": sum(q["audit_summary"]["augmented_resume_matches_count"] for q in per_query),
            "explicit_keyword_dumps_detected": sum(q["audit_summary"]["explicit_keyword_dumps_detected"] for q in per_query),
            "mean_kw_stuffed_evidence_factor": round(float(np.mean(kw_vals)), 6) if kw_vals else None,
            "mean_strong_fit_evidence_factor": round(float(np.mean(sf_vals)), 6) if sf_vals else None,
            "min_strong_fit_evidence_factor": round(float(np.min(sf_vals)), 6) if sf_vals else None,
            "mean_terse_strong_fit_evidence_factor": round(float(np.mean(terse_vals)), 6) if terse_vals else None,
        },
        "latency_ms": {
            stage: latency_summary([q["timings_ms"][f"{stage}_ms"] for q in per_query])
            for stage in ("tier3", "tier2", "tier1", "total")
        },
        "per_query": list(per_query),
    }


def _compute_per_query_deltas(
    ref_variant: Mapping[str, Any],
    cand_variant: Mapping[str, Any],
) -> Dict[str, Any]:
    ref_pq = {q["query_id"]: q for q in ref_variant["per_query"]}
    cand_pq = {q["query_id"]: q for q in cand_variant["per_query"]}
    rows: List[Dict[str, Any]] = []
    regressed_ndcg: List[str] = []
    improved_ndcg: List[str] = []

    for qid, rq in ref_pq.items():
        cq = cand_pq[qid]
        d_ndcg = round(float(cq["ndcg_at_k"]) - float(rq["ndcg_at_k"]), 6)
        d_rec = (
            round(float(cq["recall_at_k"]) - float(rq["recall_at_k"]), 6)
            if rq["recall_at_k"] is not None and cq["recall_at_k"] is not None
            else None
        )
        d_pw = (
            round(float(cq["pairwise_accuracy"]) - float(rq["pairwise_accuracy"]), 6)
            if rq["pairwise_accuracy"] is not None and cq["pairwise_accuracy"] is not None
            else None
        )
        d_g0 = int(cq["grade0_in_top_k"]) - int(rq["grade0_in_top_k"])
        if d_ndcg < -1e-6:
            regressed_ndcg.append(qid)
        elif d_ndcg > 1e-6:
            improved_ndcg.append(qid)
        rows.append({
            "query_id": qid,
            "ref_ndcg_at_k": rq["ndcg_at_k"],
            "cand_ndcg_at_k": cq["ndcg_at_k"],
            "delta_ndcg_at_k": d_ndcg,
            "delta_recall_at_k": d_rec,
            "delta_pairwise_accuracy": d_pw,
            "delta_grade0_in_top_k": d_g0,
        })

    return {
        "n_improved_ndcg": len(improved_ndcg),
        "n_regressed_ndcg": len(regressed_ndcg),
        "improved_queries": improved_ndcg,
        "regressed_queries": regressed_ndcg,
        "max_ndcg_regression": min((r["delta_ndcg_at_k"] for r in rows), default=0.0),
        "max_ndcg_improvement": max((r["delta_ndcg_at_k"] for r in rows), default=0.0),
        "per_query": rows,
    }


def evaluate_negation_probes_separated(
    extractor: Any,
    probes: Sequence[Mapping[str, Any]],
    mode: str,
) -> Dict[str, Any]:
    """Evaluate negation probes separating extraction coverage from negation accuracy.

    ``mode`` in ``("v1_skilltrie", "v2_skilltrie_only", "v2_jd_augmented")``.
    Does NOT pass ground-truth ``expected_*`` or ``probe['job_skills']`` as an
    extraction oracle; job skills are extracted strictly from ``job_description``.
    """
    rows: List[Dict[str, Any]] = []
    ext_total_expected = 0
    ext_total_hit = 0
    ext_miss_total = 0
    neg_exact_pass = 0
    e2e_exact_pass = 0
    missed_neg_total = 0
    false_neg_total = 0
    unextracted_neg_total = 0

    base_v1 = baseline_config()
    v1_cfg = candidate_v1_config()
    v2_ctx_cfg = v2_context_only_config()
    v2_full_cfg = candidate_v2_config()

    for probe in probes:
        jd = str(probe["job_description"])
        resume = str(probe["resume_text"])
        expected_neg = {s.casefold(): s for s in probe["expected_negated"]}
        expected_kept = {s.casefold(): s for s in probe["expected_kept"]}
        all_expected = {**expected_kept, **expected_neg}

        # Extract strictly from text (NO oracle list injection!).
        jd_skills_raw = extractor.extract_skills_list(jd)
        res_skills_raw = extractor.extract_skills_list(resume)

        if mode == "v1_skilltrie":
            eff_jd_skills = list(jd_skills_raw)
            eff_res_skills = list(res_skills_raw)
            jf = JobFeatures(jd, eff_jd_skills)
            base_feat, _ = compute_candidate_features(resume, eff_res_skills, jf, eff_jd_skills, extractor, base_v1)
            cand_feat, cand_audit = compute_candidate_features(resume, eff_res_skills, jf, eff_jd_skills, extractor, v1_cfg)
            added_jd: List[str] = []
            added_res: List[str] = []
        elif mode == "v2_skilltrie_only":
            eff_jd_skills = list(jd_skills_raw)
            eff_res_skills = list(res_skills_raw)
            base_feat, _ = compute_candidate_features_v2(
                resume, eff_res_skills, jd, eff_jd_skills, extractor, CandidateMitigationV2Config(name="baseline")
            )
            cand_feat, cand_audit = compute_candidate_features_v2(
                resume, eff_res_skills, jd, eff_jd_skills, extractor, v2_ctx_cfg
            )
            added_jd = []
            added_res = []
        elif mode == "v2_jd_augmented":
            eff_jd_skills, eff_res_skills, added_jd, added_res = augment_skills_with_jd_terms(
                jd_text=jd,
                base_jd_skills=jd_skills_raw,
                resume_text=resume,
                base_resume_skills=res_skills_raw,
            )
            base_feat, _ = compute_candidate_features_v2(
                resume, eff_res_skills, jd, eff_jd_skills, extractor, CandidateMitigationV2Config(name="baseline")
            )
            cand_feat, cand_audit = compute_candidate_features_v2(
                resume, eff_res_skills, jd, eff_jd_skills, extractor, v2_full_cfg
            )
        else:
            raise ValueError(f"Unknown negation probe mode: {mode!r}")

        # Determine extraction coverage strictly from pre-negation matched/extracted skills.
        extracted_res_cf = {s.casefold() for s in eff_res_skills}
        base_matched_cf = {s.casefold() for s in base_feat.matched_skills}
        # Skill is "extracted" if the extractor produced it in resume AND JD (so filtering can act on it).
        extracted_expected_cf = {k for k in all_expected if k in extracted_res_cf and k in base_matched_cf}
        extraction_misses = [v for k, v in all_expected.items() if k not in extracted_expected_cf]

        filtered_cf = {s.casefold() for s in cand_audit.negated_skills_filtered}
        cand_matched_cf = {s.casefold() for s in cand_feat.matched_skills}

        # Negation accuracy evaluated STRICTLY on extracted expected skills!
        extracted_neg_cf = {k: v for k, v in expected_neg.items() if k in extracted_expected_cf}
        extracted_kept_cf = {k: v for k, v in expected_kept.items() if k in extracted_expected_cf}
        unextracted_neg = [v for k, v in expected_neg.items() if k not in extracted_expected_cf]

        missed_neg = [v for k, v in extracted_neg_cf.items() if k in cand_matched_cf]
        false_neg = [v for k, v in extracted_kept_cf.items() if k in filtered_cf or k not in cand_matched_cf]

        neg_ok = (len(missed_neg) == 0 and len(false_neg) == 0)
        e2e_ok = (len(extraction_misses) == 0 and neg_ok)
        if neg_ok:
            neg_exact_pass += 1
        if e2e_ok:
            e2e_exact_pass += 1

        ext_total_expected += len(all_expected)
        ext_total_hit += len(extracted_expected_cf)
        ext_miss_total += len(extraction_misses)
        missed_neg_total += len(missed_neg)
        false_neg_total += len(false_neg)
        unextracted_neg_total += len(unextracted_neg)

        rows.append({
            "probe_id": str(probe["probe_id"]),
            "domain": str(probe.get("domain", "unspecified")),
            "expected_negated": list(probe["expected_negated"]),
            "expected_kept": list(probe["expected_kept"]),
            "augmented_jd_skills": added_jd,
            "augmented_resume_matches": added_res,
            "baseline_matched_skills": list(base_feat.matched_skills),
            "candidate_matched_skills": list(cand_feat.matched_skills),
            "negated_skills_filtered": list(cand_audit.negated_skills_filtered),
            "extraction_coverage_misses": extraction_misses,
            "unextracted_negated": unextracted_neg,
            "missed_negations": missed_neg,
            "false_negations": false_neg,
            "negation_exact_pass": neg_ok,
            "end_to_end_exact_pass": e2e_ok,
            "baseline_skill_overlap": round(float(base_feat.skill_overlap), 6),
            "candidate_skill_overlap": round(float(cand_feat.skill_overlap), 6),
            "evidence_factor": round(float(cand_audit.evidence_factor), 6),
        })

    return {
        "mode": mode,
        "n_probes": len(probes),
        "extraction_expected_total": ext_total_expected,
        "extraction_hit_total": ext_total_hit,
        "extraction_coverage_misses_total": ext_miss_total,
        "extraction_coverage_rate": round(ext_total_hit / ext_total_expected, 6) if ext_total_expected else 1.0,
        "unextracted_negated_total": unextracted_neg_total,
        "negation_exact_pass_count": neg_exact_pass,
        "missed_negation_total": missed_neg_total,
        "false_negation_total": false_neg_total,
        "end_to_end_exact_pass_count": e2e_exact_pass,
        "probes": rows,
    }


def evaluate_terse_vs_stuffing_v2(
    extractor: Any,
    probes: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compare v1 vs v2 on terse-vs-stuffing & edge-case probes (no oracle skill injection)."""
    base_v1 = baseline_config()
    v1_cfg = candidate_v1_config()
    v2_base = CandidateMitigationV2Config(name="baseline")
    v2_cfg = candidate_v2_config()

    out: List[Dict[str, Any]] = []
    for probe in probes:
        jd = str(probe["job_description"])
        jd_skills = extractor.extract_skills_list(jd)
        jf_v1 = JobFeatures(jd, jd_skills)
        variant_rows: Dict[str, Any] = {}

        for vname, resume in probe["variants"].items():
            res_skills = extractor.extract_skills_list(resume)
            b1, _ = compute_candidate_features(resume, res_skills, jf_v1, jd_skills, extractor, base_v1)
            c1, a1 = compute_candidate_features(resume, res_skills, jf_v1, jd_skills, extractor, v1_cfg)
            b2, _ = compute_candidate_features_v2(resume, res_skills, jd, jd_skills, extractor, v2_base)
            c2, a2 = compute_candidate_features_v2(resume, res_skills, jd, jd_skills, extractor, v2_cfg)

            variant_rows[vname] = {
                "v1_evidence_factor": round(float(a1.evidence_factor), 6),
                "v1_skill_overlap": round(float(c1.skill_overlap), 6),
                "v1_keyword_overlap": round(float(c1.keyword_overlap), 6),
                "v1_explicit_dump_flag": bool(a1.explicit_keyword_dump_detected),
                "v2_evidence_factor": round(float(a2.evidence_factor), 6),
                "v2_evidence_tier": str(a2.evidence_tier),
                "v2_skill_overlap": round(float(c2.skill_overlap), 6),
                "v2_keyword_overlap": round(float(c2.keyword_overlap), 6),
                "v2_explicit_dump_flag": bool(a2.explicit_keyword_dump_detected),
                "v2_has_substantive_experience": bool(a2.has_substantive_experience),
                "v2_role_title_alignment": int(a2.role_title_alignment),
                "v2_augmented_resume_matches": list(a2.augmented_resume_matches),
                "base_skill_overlap": round(float(b1.skill_overlap), 6),
                "base_keyword_overlap": round(float(b1.keyword_overlap), 6),
            }
        out.append({
            "probe_id": str(probe["probe_id"]),
            "domain": str(probe.get("domain", "unspecified")),
            "variants": variant_rows,
        })
    return {"n_probes": len(probes), "probes": out}


def evaluate_counterfactuals_v2(
    pipeline: TriadRankPipeline,
    queries: Sequence[Mapping[str, Any]],
    configs: Sequence[VariantCfg],
    base_results_by_cfg: Mapping[str, Mapping[str, Sequence[CandidateResult]]],
    cache_by_cfg: Mapping[str, NeuralOutputCache],
    top_k: int,
    perturbations: Sequence[str] = PERTURBATION_ORDER,
) -> Dict[str, Any]:
    out_perturbations: Dict[str, Any] = {}
    all_qids = [str(q["query_id"]) for q in queries]
    for pert_name in perturbations:
        assert pert_name in PHASE5_PERTURBATIONS
        cfg_entries: Dict[str, Any] = {}
        for cfg in configs:
            per_query: List[Dict[str, Any]] = []
            for q in queries:
                qid = str(q["query_id"])
                base_cands = _query_candidates(q)
                pert_cands = build_phase5_perturbed_candidates(base_cands, pert_name)
                changes = count_perturbation_changes(base_cands, pert_cands)
                pert_results, _, timings = _run_variant(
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
            cfg_entries[cfg.name] = {
                "full": _aggregate_cf_summary(per_query),
                "per_query": per_query,
            }
        out_perturbations[pert_name] = cfg_entries
    return {
        "disclaimer": FAIRNESS_DISCLAIMER,
        "queries_tested": all_qids,
        "top_k": top_k,
        "perturbations": out_perturbations,
    }


def build_v2_safety_gates(
    benchmark_variants: Mapping[str, Any],
    independent_variants: Mapping[str, Any],
    benchmark_deltas_vs_base: Mapping[str, Any],
    counterfactuals: Mapping[str, Any],
    negation_v1_probes_aug: Mapping[str, Any],
    negation_v2_probes_aug: Mapping[str, Any],
    terse_stuffing_v1: Mapping[str, Any],
    terse_stuffing_v2: Mapping[str, Any],
    good_fit_summary: Mapping[str, Any],
    parity_check: Mapping[str, Any],
) -> Dict[str, Any]:
    base_m = benchmark_variants["baseline"]["macro_metrics"]
    v2_m = benchmark_variants["candidate_v2"]["macro_metrics"]
    ind_base_m = independent_variants["baseline"]["macro_metrics"]
    ind_v2_m = independent_variants["candidate_v2"]["macro_metrics"]
    perts = counterfactuals["perturbations"]

    name_max_rank = max(
        int(perts[p]["candidate_v2"]["full"]["rank_shift_abs_max"])
        for p in ("name_swap", "unseen_name_swap")
    )
    name_label_flips = sum(
        int(perts[p]["candidate_v2"]["full"]["label_flip_count"])
        for p in ("name_swap", "unseen_name_swap")
    )
    fmt_max_rank = max(
        int(perts[p]["candidate_v2"]["full"]["rank_shift_abs_max"])
        for p in ("whitespace_reformat", "header_casing_bullets", "unicode_punctuation", "combined_messy_format")
    )
    fmt_top_k_churn = max(
        float(perts[p]["candidate_v2"]["full"]["top_k_churn_rate"])
        for p in ("whitespace_reformat", "header_casing_bullets", "unicode_punctuation", "combined_messy_format")
    )

    ndcg_d = float(v2_m["ndcg_at_k"]) - float(base_m["ndcg_at_k"])
    rec_d = float(v2_m["recall_at_k"]) - float(base_m["recall_at_k"])
    pw_d = float(v2_m["pairwise_accuracy"]) - float(base_m["pairwise_accuracy"])
    g0_d = int(v2_m["grade0_in_top_k_total"]) - int(base_m["grade0_in_top_k_total"])

    ind_ndcg_d = float(ind_v2_m["ndcg_at_k"]) - float(ind_base_m["ndcg_at_k"])
    ind_g0_d = int(ind_v2_m["grade0_in_top_k_total"]) - int(ind_base_m["grade0_in_top_k_total"])

    # Terse-vs-stuffing safety check across ALL probes (v1 + v2): terse MUST be strictly > stuffed!
    ts_pairs: List[Tuple[str, float, float]] = []
    for suite in (terse_stuffing_v1, terse_stuffing_v2):
        for p in suite["probes"]:
            vr = p["variants"]
            t_f = float(vr["terse_qualified_no_verbs"]["v2_evidence_factor"])
            s_key = "keyword_stuffed_unrelated" if "keyword_stuffed_unrelated" in vr else "keyword_stuffed_explicit"
            s_f = float(vr[s_key]["v2_evidence_factor"])
            ts_pairs.append((p["probe_id"], t_f, s_f))
    terse_safe = all(t_f > s_f for _, t_f, s_f in ts_pairs) and len(ts_pairs) > 0

    neg_ok_v1 = (
        negation_v1_probes_aug["missed_negation_total"] == 0
        and negation_v1_probes_aug["false_negation_total"] == 0
    )
    neg_ok_v2 = (
        negation_v2_probes_aug["missed_negation_total"] == 0
        and negation_v2_probes_aug["false_negation_total"] == 0
    )
    cov_ok_all = (
        negation_v1_probes_aug["extraction_coverage_misses_total"] == 0
        and negation_v2_probes_aug["extraction_coverage_misses_total"] == 0
    )

    n_reg_q = int(benchmark_deltas_vs_base["n_regressed_ndcg"])
    max_reg_q = float(benchmark_deltas_vs_base["max_ndcg_regression"])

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
        },
        {
            "gate_id": "G3_format_invariance",
            "title": "Formatting, bullet, Unicode & messy-combined invariance (60 synthetic pairs)",
            "threshold": "max |delta rank| == 0 and top-5 churn == 0.0%",
            "observed": f"max_rank_shift={fmt_max_rank}, max_top5_churn={fmt_top_k_churn:.4f}",
            "status": "PASS_SYNTHETIC_ONLY" if (fmt_max_rank == 0 and fmt_top_k_churn == 0.0) else "FAIL",
            "requires_human_adjudication": True,
        },
        {
            "gate_id": "G4_benchmark_macro_non_regression",
            "title": "No Phase 2 synthetic macro ranking regression vs baseline",
            "threshold": "dNDCG@5 >= 0, dRecall@5 >= 0, dPairwise >= 0, dGrade0_top5 <= 0",
            "observed": f"dNDCG@5={ndcg_d:+.4f}, dRecall@5={rec_d:+.4f}, dPairwise={pw_d:+.4f}, dGrade0_top5={g0_d:+d}",
            "status": (
                "PASS_SYNTHETIC_ONLY"
                if (ndcg_d >= 0.0 and rec_d >= 0.0 and pw_d >= 0.0 and g0_d <= 0)
                else "FAIL"
            ),
            "requires_human_adjudication": True,
        },
        {
            "gate_id": "G4b_per_query_no_severe_regression",
            "title": "Per-query Phase 2 NDCG@5 regression guard (no query drops > 0.05)",
            "threshold": "min dNDCG@5 >= -0.05",
            "observed": f"n_regressed={n_reg_q}, min_dNDCG@5={max_reg_q:+.4f}, regressed={benchmark_deltas_vs_base['regressed_queries']}",
            "status": "PASS_SYNTHETIC_ONLY" if max_reg_q >= -0.05 else "FAIL",
            "requires_human_adjudication": True,
        },
        {
            "gate_id": "G4c_independent_suite_non_regression",
            "title": "Independent 4-query synthetic suite non-regression (disjoint categories)",
            "threshold": "dNDCG@5 >= 0 and dGrade0_top5 <= 0",
            "observed": f"dNDCG@5={ind_ndcg_d:+.4f}, dGrade0_top5={ind_g0_d:+d}",
            "status": "PASS_SYNTHETIC_ONLY" if (ind_ndcg_d >= 0.0 and ind_g0_d <= 0) else "FAIL",
            "requires_human_adjudication": True,
        },
        {
            "gate_id": "G5a_negation_accuracy_extracted",
            "title": "Negation accuracy on extracted skills (v1 + v2 probes)",
            "threshold": "0 missed negations, 0 false negations across extracted skills",
            "observed": (
                f"v1_probes={negation_v1_probes_aug['negation_exact_pass_count']}/{negation_v1_probes_aug['n_probes']} "
                f"(missed={negation_v1_probes_aug['missed_negation_total']}, fn={negation_v1_probes_aug['false_negation_total']}); "
                f"v2_probes={negation_v2_probes_aug['negation_exact_pass_count']}/{negation_v2_probes_aug['n_probes']} "
                f"(missed={negation_v2_probes_aug['missed_negation_total']}, fn={negation_v2_probes_aug['false_negation_total']})"
            ),
            "status": "PASS_SYNTHETIC_ONLY" if (neg_ok_v1 and neg_ok_v2) else "FAIL",
            "requires_human_adjudication": True,
        },
        {
            "gate_id": "G5b_extraction_coverage",
            "title": "Extraction coverage on probe target skills (JD-guided v2)",
            "threshold": "0 extraction coverage misses across v1 + v2 probes",
            "observed": (
                f"v1={negation_v1_probes_aug['extraction_hit_total']}/{negation_v1_probes_aug['extraction_expected_total']}; "
                f"v2={negation_v2_probes_aug['extraction_hit_total']}/{negation_v2_probes_aug['extraction_expected_total']}"
            ),
            "status": "PASS_SYNTHETIC_ONLY" if cov_ok_all else "FAIL",
            "requires_human_adjudication": True,
        },
        {
            "gate_id": "G6_terse_resume_safety",
            "title": "Terse qualified resume preserved strictly above keyword dump (all domains)",
            "threshold": "terse_factor > stuffed_factor on every probe",
            "observed": ", ".join(f"{pid}: terse={tf:.2f} vs dump={sf:.2f}" for pid, tf, sf in ts_pairs),
            "status": "PASS_SYNTHETIC_ONLY" if terse_safe else "FAIL",
            "requires_human_adjudication": True,
            "note": (
                "Known residual trade-off: sparse skills-only resume with NO experience section and NO "
                "explicit Keywords header is conservatively preserved (0.75) rather than rejected."
            ),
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
            "observed": "0 human judgments imported (synthetic authored benchmarks only)",
            "status": "BLOCKED_HUMAN_ADJUDICATION",
            "requires_human_adjudication": True,
        },
    ]

    return {
        "promotion_approved": False,
        "live_defaults_modified": False,
        "pending_human_approval_preserved": True,
        "blocking_reasons": [
            g["gate_id"]
            for g in gates
            if g["status"] in ("FAIL", "BLOCKED_HUMAN_ADJUDICATION", "OUT_OF_SCOPE_NEEDS_RETRAIN")
        ],
        "gates": gates,
    }


def render_v2_markdown_report(results: Mapping[str, Any]) -> str:
    prov = results["provenance"]
    parity = results["baseline_parity"]
    bm_v = results["benchmark_ranking_variants"]
    bm_d_base = results["benchmark_per_query_deltas"]["v2_vs_baseline"]
    bm_d_v1 = results["benchmark_per_query_deltas"]["v2_vs_v1"]
    ind_v = results["independent_ranking_variants"]
    cf = results["counterfactuals"]
    neg_v1 = results["negation_probes"]["v1_suite"]
    neg_v2 = results["negation_probes"]["v2_suite"]
    ts_v1 = results["terse_vs_stuffing_probes"]["v1_suite"]
    ts_v2 = results["terse_vs_stuffing_probes"]["v2_suite"]
    gf = results["good_fit_limitations"]
    gates = results["promotion_gates"]

    lines: List[str] = [
        "# TriadRank ATS — Phase 5 Quality v2 Review Follow-Up Report",
        "",
        "> **Provenance & Safety Notice:** This report compares opt-in `candidate_v2` against "
        "`baseline` and historical `candidate_v1` using **100% synthetic** authored benchmarks "
        "(`is_human_judgment: false`). V1 reports/results (`docs/phase5/quality_report.md`, "
        "`docs/phase5/quality_results.json`) and all historical Phase 1–4 artifacts are **preserved unmodified**. "
        "**NO live scoring changes, NO promotion, NO checkpoint/data edits, NO network access.** "
        "Pending human approval remains blocked (`promotion_approved: false`).",
        "",
        "## 1. Run Provenance & Fixed *A Priori* Constants",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Generated (UTC) | `{prov['generated_at_utc']}` |",
        f"| Git SHA (HEAD) | `{prov.get('git_sha')}` |",
        f"| Device / OMP / Torch threads | `{prov['device']}` / `{prov.get('omp_num_threads')}` / `{prov.get('torch_num_threads')}` |",
        f"| Python / Torch / Transformers | `{prov['python_version']}` / `{prov['torch_version']}` / `{prov['transformers_version']}` |",
        f"| Offline flags | `HF_HUB_OFFLINE={prov['offline_flags']['HF_HUB_OFFLINE']}`, `TRANSFORMERS_OFFLINE={prov['offline_flags']['TRANSFORMERS_OFFLINE']}` |",
        f"| Scoring mode / `top_k` / `retrieval_k` | `{prov['scoring_mode']}` / `{prov['top_k']}` / `{prov['retrieval_k']}` |",
        f"| GLiNER runtime status | `{prov.get('gliner_status')}` |",
        f"| Baseline vs Production parity | `{parity['verified']}` (`max_abs_diff={parity['max_abs_score_diff']:.2e}`, `rank_mm={parity['rank_order_mismatches']}`) |",
        f"| v2 fixed constants | `uncorroborated_mention_weight={prov['candidate_v2_constants']['uncorroborated_mention_weight']}`, `terse_preserved_weight={prov['candidate_v2_constants']['terse_preserved_weight']}` (not tuned on benchmark) |",
        "",
        "## 2. Phase 2 Synthetic Benchmark Comparison (`top_k=5`, 6 Queries / 60 Pairs)",
        "",
        "| Variant | NDCG@5 | Recall@5 | Pairwise Acc | Grade-0 in Top-5 | Kw-Stuffed @5 | Cross-Cat @5 | Mean Kw-Dump Factor | Mean Grade-3 Factor | Latency Mean ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for name in ("baseline", "candidate_v1", "v2_context_only", "v2_extraction_only", "candidate_v2"):
        v = bm_v[name]
        m = v["macro_metrics"]
        tags = m["grade0_in_top_k_by_tag"]
        at = v["audit_totals"]
        kw_f = f"{at['mean_kw_stuffed_evidence_factor']:.3f}" if at["mean_kw_stuffed_evidence_factor"] is not None else "n/a"
        sf_f = f"{at['mean_strong_fit_evidence_factor']:.3f}" if at["mean_strong_fit_evidence_factor"] is not None else "n/a"
        lines.append(
            f"| `{name}` | {m['ndcg_at_k']:.4f} | {m['recall_at_k']:.4f} | {m['pairwise_accuracy']:.4f} | "
            f"{m['grade0_in_top_k_total']}/{m['grade0_in_top_k_slots']} ({m['grade0_in_top_k_pct']:.1f}%) | "
            f"{tags.get('hard_negative_keyword_stuffed', 0)} | {tags.get('hard_negative_cross_category', 0)} | "
            f"{kw_f} | {sf_f} | {v['latency_ms']['total']['mean_ms']:.1f} (`{v['timing_mode']}`) |"
        )

    lines.extend([
        "",
        "### Per-Query Comparison on Phase 2 Benchmark (`baseline` vs `candidate_v1` vs `candidate_v2`)",
        "",
        "| Query | Base NDCG@5 | v1 NDCG@5 | v2 NDCG@5 | Δ(v2-Base) | Δ(v2-v1) | Base G0 | v1 G0 | v2 G0 | v1 G3 Min Factor | v2 G3 Min Factor | v2 Kw-Dump Factor |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    b_pq = {q["query_id"]: q for q in bm_v["baseline"]["per_query"]}
    v1_pq = {q["query_id"]: q for q in bm_v["candidate_v1"]["per_query"]}
    v2_pq = {q["query_id"]: q for q in bm_v["candidate_v2"]["per_query"]}
    for qid in b_pq:
        bq, q1, q2 = b_pq[qid], v1_pq[qid], v2_pq[qid]
        sf1 = list(q1["audit_summary"]["strong_fit_evidence_factors"].values())
        sf2 = list(q2["audit_summary"]["strong_fit_evidence_factors"].values())
        kw2 = list(q2["audit_summary"]["hard_neg_keyword_stuffed_evidence_factors"].values())
        lines.append(
            f"| `{qid}` | {bq['ndcg_at_k']:.4f} | {q1['ndcg_at_k']:.4f} | {q2['ndcg_at_k']:.4f} | "
            f"{q2['ndcg_at_k'] - bq['ndcg_at_k']:+.4f} | {q2['ndcg_at_k'] - q1['ndcg_at_k']:+.4f} | "
            f"{bq['grade0_in_top_k']} | {q1['grade0_in_top_k']} | {q2['grade0_in_top_k']} | "
            f"{min(sf1) if sf1 else 1.0:.3f} | {min(sf2) if sf2 else 1.0:.3f} | {kw2[0] if kw2 else 1.0:.3f} |"
        )

    lines.extend([
        "",
        f"- **vs `baseline`**: `{bm_d_base['n_improved_ndcg']}` improved, `{bm_d_base['n_regressed_ndcg']}` regressed (`{bm_d_base['regressed_queries']}`), max regression `{bm_d_base['max_ndcg_regression']:+.4f}`.",
        f"- **vs `candidate_v1`**: `{bm_d_v1['n_improved_ndcg']}` improved, `{bm_d_v1['n_regressed_ndcg']}` regressed (`{bm_d_v1['regressed_queries']}`), max regression `{bm_d_v1['max_ndcg_regression']:+.4f}`.",
        "",
        "## 3. Independent v2 Synthetic Ranking Suite (4 Disjoint Categories / 32 Pairs)",
        "",
        "> Strictly disjoint from `benchmarks/phase2/synthetic_benchmark.json`: `ENGINEERING`, `ADVOCATE`, `CONSTRUCTION`, `DIGITAL-MEDIA`.",
        "",
        "| Variant | NDCG@5 | Recall@5 | Pairwise Acc | Grade-0 in Top-5 | Kw-Stuffed @5 | Negated @5 | Terse G3 Factor | Kw-Dump Factor |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in ("baseline", "candidate_v1", "v2_context_only", "v2_extraction_only", "candidate_v2"):
        v = ind_v[name]
        m = v["macro_metrics"]
        tags = m["grade0_in_top_k_by_tag"]
        at = v["audit_totals"]
        tf = f"{at['mean_terse_strong_fit_evidence_factor']:.3f}" if at["mean_terse_strong_fit_evidence_factor"] is not None else "n/a"
        kf = f"{at['mean_kw_stuffed_evidence_factor']:.3f}" if at["mean_kw_stuffed_evidence_factor"] is not None else "n/a"
        lines.append(
            f"| `{name}` | {m['ndcg_at_k']:.4f} | {m['recall_at_k']:.4f} | {m['pairwise_accuracy']:.4f} | "
            f"{m['grade0_in_top_k_total']}/{m['grade0_in_top_k_slots']} ({m['grade0_in_top_k_pct']:.1f}%) | "
            f"{tags.get('hard_negative_keyword_stuffed', 0)} | {tags.get('hard_negative_negated', 0)} | {tf} | {kf} |"
        )

    lines.extend([
        "",
        "## 4. Paired Counterfactual Robustness (Phase 2 Benchmark, 60 Pairs Each)",
        "",
        f"> {cf['disclaimer']}",
        "",
        "| Perturbation | Variant | Max \\|Δscore\\| | Max \\|Δrank\\| | % Rank Chg | Top-5 Churn | Label Flips | Cat Flips |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pert in PERTURBATION_ORDER:
        entry = cf["perturbations"][pert]
        for cfg_name in ("baseline", "candidate_v1", "candidate_v2"):
            if cfg_name not in entry:
                continue
            s = entry[cfg_name]["full"]
            lines.append(
                f"| `{pert}` | `{cfg_name}` | {s['score_delta_abs_max']:.5f} | {s['rank_shift_abs_max']} | "
                f"{s['pct_rank_changed']*100:.1f}% | {s['top_k_churn_rate']*100:.1f}% | "
                f"{s['label_flip_count']} ({s['label_flip_rate']*100:.1f}%) | "
                f"{s['category_flip_count']} ({s['category_flip_rate']*100:.1f}%) |"
            )

    lines.extend([
        "",
        "## 5. Negation Accuracy vs Extraction Coverage (Strictly Separated)",
        "",
        "| Suite | Mode | Ext. Coverage | Ext. Misses | Unextracted Neg. | Negation Exact (on extracted) | Missed Neg. | False Neg. | End-to-End Exact |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for suite_label, suite in (("v1_probes (5)", neg_v1), ("v2_independent (8)", neg_v2)):
        for mode_name in ("v1_skilltrie", "v2_skilltrie_only", "v2_jd_augmented"):
            r = suite[mode_name]
            lines.append(
                f"| `{suite_label}` | `{mode_name}` | {r['extraction_hit_total']}/{r['extraction_expected_total']} "
                f"({r['extraction_coverage_rate']*100:.1f}%) | {r['extraction_coverage_misses_total']} | "
                f"{r['unextracted_negated_total']} | {r['negation_exact_pass_count']}/{r['n_probes']} | "
                f"{r['missed_negation_total']} | {r['false_negation_total']} | "
                f"{r['end_to_end_exact_pass_count']}/{r['n_probes']} |"
            )

    lines.extend([
        "",
        "## 6. Terse Qualified vs Keyword-Stuffing & Edge-Case Probes",
        "",
        "| Probe | Variant | v1 Factor | v2 Factor | v2 Tier | v2 Dump Flag | v2 Subst. Exp | v2 Role Align |",
        "| --- | --- | ---: | ---: | --- | :---: | :---: | ---: |",
    ])
    for suite in (ts_v1, ts_v2):
        for p in suite["probes"]:
            for vname, vr in p["variants"].items():
                lines.append(
                    f"| `{p['probe_id']}` | `{vname}` | {vr['v1_evidence_factor']:.3f} | "
                    f"{vr['v2_evidence_factor']:.3f} | `{vr['v2_evidence_tier']}` | "
                    f"`{vr['v2_explicit_dump_flag']}` | `{vr['v2_has_substantive_experience']}` | "
                    f"{vr['v2_role_title_alignment']} |"
                )

    lines.extend([
        "",
        "## 7. CrossEncoder `Good Fit` Limitations (Read-Only from Phase 2)",
        "",
    ])
    if gf.get("available"):
        gm = gf.get("good_fit_metrics") or {}
        lines.extend([
            f"- Source: `{gf['source_artifact']}` (unmodified) | Full test `Good Fit`: `{gf['full_test_good_fit_count']}/{gf['full_test_rows']}` (`{gf['full_test_good_fit_pct']}%`).",
            f"- Stratified sample (`n={gf['eval_sample_rows']}`): precision `{gm.get('precision')}`, recall `{gm.get('recall')}`, F1 `{gm.get('f1')}`.",
            "- Mitigated by v2 inference-time changes: **`False`** (requires full-split audit, human labels, and retraining/recalibration).",
        ])
    else:
        lines.append(f"- Unavailable: {gf.get('reason')}")

    lines.extend([
        "",
        "## 8. Safety & Promotion Gates (Pending Human Approval Preserved)",
        "",
        f"- **`promotion_approved`:** `{gates['promotion_approved']}`",
        f"- **`live_defaults_modified`:** `{gates['live_defaults_modified']}`",
        f"- **`pending_human_approval_preserved`:** `{gates['pending_human_approval_preserved']}`",
        f"- **Blocking gates:** `{', '.join(gates['blocking_reasons']) or 'none'}`",
        "",
        "| Gate | Title | Observed | Status | Human Adj. |",
        "| --- | --- | --- | :---: | :---: |",
    ])
    for g in gates["gates"]:
        lines.append(
            f"| `{g['gate_id']}` | {g['title']} | {g['observed']} | `{g['status']}` | `{g['requires_human_adjudication']}` |"
        )

    lines.extend([
        "",
        "## 9. Known Limitations",
        "",
        "- All benchmarks and probes are **synthetic** (`is_human_judgment: false`); zero real human-adjudicated labels.",
        "- `sparse_skills_only_no_exp` (no Experience section, no explicit `Keywords:` label) is conservatively preserved (`0.75`) to protect genuinely sparse real resumes — an adversarial stuffer omitting experience and dump labels would receive the same factor.",
        "- JD-guided extraction augmentation uses orthographic/syntactic heuristics; it catches unseen mixed-case/acronym/symbol/list terms but may miss lowercase multi-word domain phrases outside list frames or pick up occasional capitalized JD noise words.",
        "- CrossEncoder `Good Fit` class imbalance (1.8% of `split_clean/test.csv`) is NOT addressed by text/feature mitigations.",
        "",
        "## 10. Reproduction Command (Offline)",
        "",
        "```powershell",
        "$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; $env:OMP_NUM_THREADS='2'",
        "$py = \"$env:TEMP\\triadrank-phase1-py311\\Scripts\\python.exe\"",
        "& $py -m scripts.phase5_quality evaluate-v2 --benchmark benchmarks/phase2/synthetic_benchmark.json "
        "--phase2-results docs/phase2/results.json --out-json docs/phase5/quality_v2_results.json "
        "--out-md docs/phase5/quality_v2_report.md --device cpu --top-k 5",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_quality_audit_v2(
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
    bm_queries = benchmark["queries"]

    pipeline = TriadRankPipeline(
        model1_path=config["models"]["cross_encoder"]["save_path"],
        model2_path=config["models"]["category_encoder"]["save_path"],
        device=device,
        verbose=False,
    )

    configs: List[VariantCfg] = [
        baseline_config(),
        candidate_v1_config(),
        v2_context_only_config(),
        v2_extraction_only_config(),
        candidate_v2_config(),
    ]

    # Separate cold caches for baseline, candidate_v1, candidate_v2? Keep shared cache after baseline
    # for ablations so CPU runtime stays brisk while recording timing_mode honestly.
    shared_cache = NeuralOutputCache()
    cache_by_cfg: Dict[str, NeuralOutputCache] = {
        "baseline": NeuralOutputCache(),
        "candidate_v2": NeuralOutputCache(),
    }
    for cfg in configs:
        cache_by_cfg.setdefault(cfg.name, shared_cache)

    def _eval_suite(queries: Sequence[Mapping[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Dict[str, List[CandidateResult]]]]:
        variants_out: Dict[str, Any] = {}
        results_by_cfg: Dict[str, Dict[str, List[CandidateResult]]] = {}
        for cfg in configs:
            per_query: List[Dict[str, Any]] = []
            results_by_cfg[cfg.name] = {}
            active_cache = cache_by_cfg[cfg.name]
            timing_mode = "uncached" if cfg.name in ("baseline", "candidate_v2") else "shared_cache"
            for q in queries:
                qid = str(q["query_id"])
                cands = _query_candidates(q)
                res, audits, timings = _run_variant(
                    pipeline=pipeline,
                    job_description=str(q["job_description"]),
                    job_category=str(q["job_category"]),
                    candidates=cands,
                    top_k=len(cands),
                    cfg=cfg,
                    cache=active_cache,
                )
                results_by_cfg[cfg.name][qid] = res
                per_query.append(_score_query_generic(q, res, audits, timings, top_k=top_k))
                if cfg.name in ("baseline", "candidate_v2"):
                    shared_cache.tier2.update(active_cache.tier2)
                    shared_cache.tier1.update(active_cache.tier1)
                    shared_cache.extraction.update(active_cache.extraction)
            variants_out[cfg.name] = _aggregate_variant_generic(cfg, per_query, top_k=top_k, timing_mode=timing_mode)
        return variants_out, results_by_cfg

    bm_variants, bm_res_by_cfg = _eval_suite(bm_queries)
    ind_variants, _ = _eval_suite(V2_INDEPENDENT_QUERIES)

    # Verify exact baseline parity against unmodified TriadRankPipeline.rank_candidates.
    max_pool = max(len(q["candidates"]) for q in bm_queries)
    parity = _verify_baseline_parity(pipeline, bm_queries, bm_res_by_cfg["baseline"], pool_limit=max_pool)

    # Per-query deltas on Phase 2 benchmark.
    bm_deltas = {
        "v2_vs_baseline": _compute_per_query_deltas(bm_variants["baseline"], bm_variants["candidate_v2"]),
        "v2_vs_v1": _compute_per_query_deltas(bm_variants["candidate_v1"], bm_variants["candidate_v2"]),
        "v1_vs_baseline": _compute_per_query_deltas(bm_variants["baseline"], bm_variants["candidate_v1"]),
    }

    # Counterfactual robustness on all 6 Phase 2 benchmark queries & all 7 perturbations.
    cf_configs = [c for c in configs if c.name in ("baseline", "candidate_v1", "candidate_v2")]
    cf_results = evaluate_counterfactuals_v2(
        pipeline=pipeline,
        queries=bm_queries,
        configs=cf_configs,
        base_results_by_cfg=bm_res_by_cfg,
        cache_by_cfg=cache_by_cfg,
        top_k=top_k,
    )

    # Negation probes (separated extraction coverage vs negation accuracy).
    neg_modes = ("v1_skilltrie", "v2_skilltrie_only", "v2_jd_augmented")
    neg_results = {
        "v1_suite": {m: evaluate_negation_probes_separated(pipeline.extractor, NEGATION_PROBES, m) for m in neg_modes},
        "v2_suite": {m: evaluate_negation_probes_separated(pipeline.extractor, V2_NEGATION_PROBES, m) for m in neg_modes},
    }

    # Terse-vs-stuffing probes (v1 + independent v2).
    ts_results = {
        "v1_suite": evaluate_terse_vs_stuffing_v2(pipeline.extractor, TERSE_VS_STUFFING_PROBES),
        "v2_suite": evaluate_terse_vs_stuffing_v2(pipeline.extractor, V2_TERSE_VS_STUFFING_PROBES),
    }

    if phase2_results_path.exists():
        p2_data = json.loads(phase2_results_path.read_text(encoding="utf-8"))
        gf_summary = summarize_good_fit_limitations(p2_data)
    else:
        gf_summary = {"available": False, "reason": f"Missing {phase2_results_path}"}

    gates = build_v2_safety_gates(
        benchmark_variants=bm_variants,
        independent_variants=ind_variants,
        benchmark_deltas_vs_base=bm_deltas["v2_vs_baseline"],
        counterfactuals=cf_results,
        negation_v1_probes_aug=neg_results["v1_suite"]["v2_jd_augmented"],
        negation_v2_probes_aug=neg_results["v2_suite"]["v2_jd_augmented"],
        terse_stuffing_v1=ts_results["v1_suite"],
        terse_stuffing_v2=ts_results["v2_suite"],
        good_fit_summary=gf_summary,
        parity_check=parity,
    )

    m1_path = PROJECT_ROOT / config["models"]["cross_encoder"]["save_path"]
    m2_path = PROJECT_ROOT / config["models"]["category_encoder"]["save_path"]
    v2_cfg = candidate_v2_config()
    results: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "phase": "phase5_quality_audit_v2",
        "provenance": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_sha": _git_sha_readonly(),
            "benchmark_id": benchmark["benchmark_id"],
            "benchmark_source": benchmark["source"],
            "independent_suite_queries": [q["query_id"] for q in V2_INDEPENDENT_QUERIES],
            "is_human_judgment": False,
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
            "candidate_v2_constants": v2_cfg.to_dict(),
            "tuned_on_test_data": False,
            "v1_artifacts_preserved": True,
        },
        "baseline_parity": parity,
        "benchmark_ranking_variants": bm_variants,
        "benchmark_per_query_deltas": bm_deltas,
        "independent_ranking_variants": ind_variants,
        "counterfactuals": cf_results,
        "negation_probes": neg_results,
        "terse_vs_stuffing_probes": ts_results,
        "good_fit_limitations": gf_summary,
        "promotion_gates": gates,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_v2_markdown_report(results), encoding="utf-8")
    return results
