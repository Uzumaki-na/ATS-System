"""Shared ScoringPolicy comparisons and component ablations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from pipeline.scoring import Features, Mode, ScoringPolicy
from scripts.phase2.metrics import (
    ndcg_at_k,
    ndcg_full_pool_at_k,
    ndcg_tie_aware_at_k,
    pairwise_accuracy,
    recall_at_k,
)


@dataclass(frozen=True)
class AblationSpec:
    name: str
    mode: Mode
    policy: ScoringPolicy
    description: str


def build_ablation_specs(base_policy: ScoringPolicy) -> List[AblationSpec]:
    """Build standard mode comparisons and component ablations from the shared ScoringPolicy."""
    def _renorm(content: float, category: float, ce: float) -> ScoringPolicy:
        total = content + category + ce
        if total <= 0:
            raise ValueError("Ablation weights must have positive sum")
        return ScoringPolicy(
            skill=base_policy.skill,
            keyword=base_policy.keyword,
            content=content / total,
            category=category / total,
            cross_encoder=ce / total,
        )

    skill_only = ScoringPolicy(
        skill=1.0,
        keyword=0.0,
        content=1.0,
        category=0.0,
        cross_encoder=0.0,
    )
    keyword_only = ScoringPolicy(
        skill=0.0,
        keyword=1.0,
        content=1.0,
        category=0.0,
        cross_encoder=0.0,
    )
    return [
        AblationSpec("weighted", "weighted", base_policy, "Production weighted blend (skill Jaccard + keyword + category + cross-encoder)"),
        AblationSpec("coverage", "coverage", base_policy, "Coverage blend (distinct JD skill coverage + keyword + category + cross-encoder)"),
        AblationSpec("legacy", "legacy", base_policy, "Legacy multiplicative baseline (cross_encoder * category_factor)"),
        AblationSpec("content_only", "weighted", _renorm(1.0, 0.0, 0.0), "Content overlap only (Tier 3 skill Jaccard + keyword)"),
        AblationSpec("skill_only", "weighted", skill_only, "Skill overlap (Jaccard) only"),
        AblationSpec("keyword_only", "weighted", keyword_only, "Keyword overlap (Jaccard) only"),
        AblationSpec("category_only", "weighted", _renorm(0.0, 1.0, 0.0), "Category penalty factor only"),
        AblationSpec("cross_encoder_only", "weighted", _renorm(0.0, 0.0, 1.0), "Cross-encoder raw regression score only"),
        AblationSpec("no_category", "weighted", _renorm(base_policy.content, 0.0, base_policy.cross_encoder), "Weighted blend with category weight zeroed and renormalized"),
        AblationSpec("no_cross_encoder", "weighted", _renorm(base_policy.content, base_policy.category, 0.0), "Weighted blend with cross-encoder weight zeroed and renormalized"),
    ]


def score_record_with_spec(record: Mapping[str, Any], spec: AblationSpec) -> float:
    """Compute a single candidate score using the shared pipeline.scoring.ScoringPolicy."""
    features: Features = record["features"]
    factor = float(record["penalty_factor"])
    raw = float(record["raw_score"])
    return float(spec.policy.explain(features, factor, raw, spec.mode).total)


def evaluate_ablations_for_query(
    scored_records: Sequence[Mapping[str, Any]],
    full_pool_grades: Mapping[str, float],
    base_policy: ScoringPolicy,
    k_ndcg: int = 5,
    k_recall: int = 5,
    retrieval_k: Optional[int] = None,
    min_relevant_grade: float = 2.0,
) -> Dict[str, Any]:
    """Compare modes and component ablations on one query's shortlisted/scored records.

    Explicitly reports the retrieval assumption and preserves full-pool denominators
    for recall and full-pool NDCG.
    """
    pool_size = len(full_pool_grades)
    if retrieval_k is None or retrieval_k >= pool_size:
        retrieval_assumption = "uncapped_full_pool_shared_features"
    else:
        retrieval_assumption = f"shared_retrieved_pool_top_{retrieval_k}_from_active_mode"

    specs = build_ablation_specs(base_policy)
    results: Dict[str, Any] = {}
    for spec in specs:
        scores = [score_record_with_spec(r, spec) for r in scored_records]
        cids = [str(r["candidate_id"]) for r in scored_records]
        grades = [float(full_pool_grades[cid]) for cid in cids]

        # Deterministic descending order (input order breaks ties, matching production)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        ranked_ids = [cids[i] for i in order]

        rec = recall_at_k(ranked_ids, full_pool_grades, k=k_recall, min_grade=min_relevant_grade)
        pw = pairwise_accuracy(scores, grades)

        results[spec.name] = {
            "mode": spec.mode,
            "description": spec.description,
            "weights": {
                "skill": spec.policy.skill,
                "keyword": spec.policy.keyword,
                "content": spec.policy.content,
                "category": spec.policy.category,
                "cross_encoder": spec.policy.cross_encoder,
            },
            "ndcg_at_k": round(ndcg_full_pool_at_k(ranked_ids, full_pool_grades, k=k_ndcg), 6),
            "ndcg_retrieved_at_k": round(ndcg_at_k(scores, grades, k=k_ndcg), 6),
            "ndcg_tie_aware_at_k": round(ndcg_tie_aware_at_k(scores, grades, k=k_ndcg), 6),
            "pairwise_accuracy": round(pw["accuracy"], 6) if pw["accuracy"] is not None else None,
            "pairwise_ties": pw["ties"],
            "pairwise_total_pairs": pw["total_pairs"],
            "recall_at_k": round(rec["recall"], 6) if rec["recall"] is not None else None,
            "recall_hits": rec["hits"],
            "recall_total_relevant": rec["total_relevant"],
            "missing_from_ranking_count": rec["missing_from_ranking_count"],
            "ranked_ids": ranked_ids,
        }

    return {
        "retrieval_assumption": retrieval_assumption,
        "pool_size": pool_size,
        "scored_count": len(scored_records),
        "k_ndcg": int(k_ndcg),
        "k_recall": int(k_recall),
        "min_relevant_grade": float(min_relevant_grade),
        "variants": results,
    }


def aggregate_ablation_results(
    per_query_ablations: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Macro-average ablation metrics across queries."""
    if not per_query_ablations:
        return {}
    variant_names = list(per_query_ablations[0]["variants"].keys())
    summary: Dict[str, Any] = {}
    for name in variant_names:
        rows = [q["variants"][name] for q in per_query_ablations if name in q["variants"]]
        def _mean(field: str) -> Optional[float]:
            vals = [float(r[field]) for r in rows if r.get(field) is not None]
            return round(sum(vals) / len(vals), 6) if vals else None
        summary[name] = {
            "description": rows[0]["description"],
            "mode": rows[0]["mode"],
            "n_queries": len(rows),
            "ndcg_at_k": _mean("ndcg_at_k"),
            "ndcg_tie_aware_at_k": _mean("ndcg_tie_aware_at_k"),
            "pairwise_accuracy": _mean("pairwise_accuracy"),
            "recall_at_k": _mean("recall_at_k"),
            "mean_pairwise_ties": _mean("pairwise_ties"),
        }
    return summary
