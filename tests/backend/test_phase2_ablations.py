"""Offline tests for Phase 2 production-path execution, ablations, and reproducibility."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import pipeline.inference as inference
from pipeline.scoring import ScoringPolicy
from scripts.phase2.__main__ import build_parser
from scripts.phase2.ablations import evaluate_ablations_for_query
from scripts.phase2.runner import (
    evaluate_counterfactuals,
    evaluate_ranking_and_ablations,
    render_markdown_report,
    stratified_sample_indices,
)


@pytest.fixture
def controlled_pipeline(monkeypatch):
    """Real TriadRankPipeline.rank_candidates orchestration with deterministic heads."""
    pipe = inference.TriadRankPipeline.__new__(inference.TriadRankPipeline)
    pipe.top_k = 3
    pipe.retrieval_k = 3
    pipe.scoring_mode = "weighted"
    pipe.policy = ScoringPolicy.from_config({})
    pipe.device = "cpu"
    pipe.tier3_use_skill_overlap = True
    pipe.name_to_id = {"ENGINEERING": 0, "FINANCE": 1}
    pipe.id_to_name = {0: "ENGINEERING", 1: "FINANCE"}
    pipe.category_similarity = {}
    pipe.category_penalty = 0.5
    pipe._models_trained = False
    pipe.extractor = SimpleNamespace(
        gliner_status="disabled_test",
        extract_skills_list=lambda jd: ["Python", "PostgreSQL"],
        extract=lambda text: {
            "skills": {"tools": [s for s in ("Python", "PostgreSQL", "Docker", "Excel") if s in text]}
        },
    )
    pipe._cat_tokenizer = lambda texts, **_: {
        "input_ids": torch.tensor([int("Ledger" in t) for t in texts], dtype=torch.long),
        "attention_mask": torch.ones(len(texts)),
    }
    pipe.model2 = SimpleNamespace(
        predict=lambda ids, mask: {
            "predicted_class": ids,
            "confidence": torch.full((ids.shape[0],), 0.9),
            "probabilities": torch.nn.functional.one_hot(ids, 2).float(),
        }
    )
    pipe._cross_tokenizer = None
    monkeypatch.setattr(
        inference,
        "load_inference_batch",
        lambda resumes, **_: {
            "input_ids": torch.tensor(
                [0.9 if "FastAPI" in t else (0.5 if "Python" in t else 0.1) for t in resumes],
                dtype=torch.float32,
            ),
            "attention_mask": torch.ones(len(resumes)),
        },
    )
    pipe.model1 = SimpleNamespace(
        predict=lambda ids, mask, **_: {
            "score": ids,
            "predicted_class": torch.tensor([2 if v > 0.7 else (1 if v > 0.3 else 0) for v in ids.tolist()]),
            "probabilities": torch.tensor(
                [[0.05, 0.15, 0.80] if v > 0.7 else ([0.20, 0.65, 0.15] if v > 0.3 else [0.80, 0.15, 0.05]) for v in ids.tolist()],
                dtype=torch.float32,
            ),
        }
    )
    return pipe


def test_production_path_ablations_and_full_denominator_when_retrieval_truncates(controlled_pipeline):
    benchmark = {
        "benchmark_id": "unit-test",
        "source": "synthetic_authored",
        "is_human_judgment": False,
        "queries": [
            {
                "query_id": "q1",
                "job_category": "ENGINEERING",
                "subrole": "Backend Engineer",
                "job_description": "Python PostgreSQL FastAPI backend services",
                "candidates": [
                    {"candidate_id": "c1", "resume_text": "Python PostgreSQL FastAPI backend engineer with experience.", "relevance_grade": 3, "difficulty_tag": "strong_fit"},
                    {"candidate_id": "c2", "resume_text": "Python PostgreSQL Docker Excel engineer.", "relevance_grade": 2, "difficulty_tag": "partial_fit"},
                    {"candidate_id": "c3", "resume_text": "Python scripting support engineer.", "relevance_grade": 1, "difficulty_tag": "weak_adjacent"},
                    {"candidate_id": "c4", "resume_text": "Ledger accounting compliance specialist.", "relevance_grade": 0, "difficulty_tag": "hard_negative_cross_category"},
                    {"candidate_id": "c5", "resume_text": "Unrelated warehouse operations profile without keywords.", "relevance_grade": 2, "difficulty_tag": "partial_fit"},
                ],
            }
        ],
    }

    res1 = evaluate_ranking_and_ablations(controlled_pipeline, benchmark, explicit_top_k=2, k_ndcg=2, k_recall=2)
    res2 = evaluate_ranking_and_ablations(controlled_pipeline, benchmark, explicit_top_k=2, k_ndcg=2, k_recall=2)
    res1.pop("_baseline_records_by_query")
    res2.pop("_baseline_records_by_query")

    assert res1["top_k_decoupling_all_verified"] is True
    assert res1["max_policy_agreement_abs_error"] < 1e-9
    q = res1["per_query"][0]
    assert q["retrieval_assumption"] == "shared_retrieved_pool_top_3_from_active_mode"
    # c5 (grade 2) is dropped by retrieval_k=3, yet MUST remain in denominator (total_relevant=3)
    assert q["metrics_at_k"]["recall_total_relevant"] == 3
    assert q["metrics_at_k"]["missing_from_retrieval_count"] == 2
    assert q["metrics_at_k"]["missing_from_returned_count"] == 3
    assert q["metrics_at_k"]["recall_at_2"] == pytest.approx(2.0 / 3.0)
    # Deterministic rankings reproducible across runs
    assert q["ranking_summary"] == res2["per_query"][0]["ranking_summary"]
    assert set(res1["ablations_macro"].keys()) == {
        "weighted",
        "coverage",
        "legacy",
        "content_only",
        "skill_only",
        "keyword_only",
        "category_only",
        "cross_encoder_only",
        "no_category",
        "no_cross_encoder",
    }
    # Ensure timing wrappers were cleanly restored
    assert controlled_pipeline._tier3_extraction.__func__ is inference.TriadRankPipeline._tier3_extraction


def test_ablation_weighted_vs_coverage_matches_shared_policy():
    from pipeline.scoring import JobFeatures

    job = JobFeatures("Python SQL", ["Python", "SQL"])
    rec_exact = {
        "candidate_id": "exact",
        "features": job.compare("Python SQL", ["Python", "SQL"]),
        "penalty_factor": 1.0,
        "raw_score": 0.5,
    }
    rec_extra = {
        "candidate_id": "extra",
        "features": job.compare("Python SQL", ["Python", "SQL", "Git", "Docker"]),
        "penalty_factor": 1.0,
        "raw_score": 0.5,
    }
    policy = ScoringPolicy.from_config({})
    ab = evaluate_ablations_for_query(
        [rec_exact, rec_extra],
        {"exact": 3, "extra": 3},
        base_policy=policy,
        k_ndcg=2,
        k_recall=2,
        retrieval_k=None,
    )
    assert ab["retrieval_assumption"] == "uncapped_full_pool_shared_features"
    # In weighted mode, exact beats extra (higher Jaccard). In coverage mode, they tie.
    assert ab["variants"]["weighted"]["ranked_ids"] == ["exact", "extra"]
    assert ab["variants"]["weighted"]["pairwise_total_pairs"] == 0
    assert ab["variants"]["coverage"]["ndcg_tie_aware_at_k"] == pytest.approx(1.0)


def test_latency_times_explicit_top_k_and_validates_positive_top_k(controlled_pipeline):
    benchmark = {
        "benchmark_id": "latency-test",
        "source": "synthetic_authored",
        "is_human_judgment": False,
        "queries": [
            {
                "query_id": "q1",
                "job_category": "ENGINEERING",
                "subrole": "Backend Engineer",
                "job_description": "Python PostgreSQL FastAPI backend services",
                "candidates": [
                    {"candidate_id": "c1", "resume_text": "Python PostgreSQL FastAPI backend engineer with experience.", "relevance_grade": 3, "difficulty_tag": "strong_fit"},
                    {"candidate_id": "c2", "resume_text": "Python PostgreSQL Docker Excel engineer.", "relevance_grade": 2, "difficulty_tag": "partial_fit"},
                    {"candidate_id": "c3", "resume_text": "Python scripting support engineer.", "relevance_grade": 1, "difficulty_tag": "weak_adjacent"},
                    {"candidate_id": "c4", "resume_text": "Ledger accounting compliance specialist.", "relevance_grade": 0, "difficulty_tag": "hard_negative_cross_category"},
                ],
            }
        ],
    }

    for bad_k in (0, -2, False):
        with pytest.raises(ValueError, match="explicit_top_k"):
            evaluate_ranking_and_ablations(controlled_pipeline, benchmark, explicit_top_k=bad_k)

    # Record which top_k is active whenever _tier3_extraction runs inside the timed wrapper
    timed_top_ks = []
    orig_rank = controlled_pipeline.rank_candidates

    def spy_rank(*args, **kwargs):
        active_top_k = kwargs.get("top_k")
        orig_t3 = controlled_pipeline._tier3_extraction
        if getattr(orig_t3, "__name__", "") == "wrap_t3":
            timed_top_ks.append(active_top_k)
        return orig_rank(*args, **kwargs)

    controlled_pipeline.rank_candidates = spy_rank
    res = evaluate_ranking_and_ablations(controlled_pipeline, benchmark, explicit_top_k=2, k_ndcg=2, k_recall=2)
    base_records = res.pop("_baseline_records_by_query")
    assert timed_top_ks == [2]
    assert res["latency_scope"] == "production_rank_candidates_top_k_2"

    cf = evaluate_counterfactuals(
        controlled_pipeline,
        benchmark,
        base_records,
        max_queries=1,
        top_k=2,
        perturbation_names=["name_swap", "contact_swap"],
    )
    assert cf["perturbations"]["contact_swap"]["changed_count_total"] == 0
    assert cf["perturbations"]["contact_swap"]["unchanged_count_total"] == 4
    assert cf["perturbations"]["name_swap"]["unchanged_count_total"] == 4


@pytest.mark.parametrize("max_rows", [1, 2, 3, 4, 5, 7, 10, 50, 99, 100, 359, 360, 361, 500, 3533, 3534, 4000])
def test_stratified_sample_indices_exact_count_on_skewed_distribution(max_rows: int):
    labels = np.array([0] * 900 + [1] * 2569 + [2] * 65, dtype=int)
    idx1 = stratified_sample_indices(labels, max_rows=max_rows, seed=42)
    idx2 = stratified_sample_indices(labels, max_rows=max_rows, seed=42)
    expected_n = min(len(labels), max_rows)
    assert len(idx1) == expected_n
    assert len(set(idx1.tolist())) == expected_n
    assert np.array_equal(idx1, idx2)
    assert np.all(idx1[:-1] < idx1[1:])
    if max_rows >= 3:
        assert set(labels[idx1].tolist()) == {0, 1, 2}


def test_stratified_sample_indices_full_and_negative():
    labels = np.array([0, 0, 1, 1, 2], dtype=int)
    assert np.array_equal(stratified_sample_indices(labels, max_rows=0), np.arange(5))
    with pytest.raises(ValueError, match="max_rows"):
        stratified_sample_indices(labels, max_rows=-1)


def test_cli_validates_positive_top_k_and_nonnegative_max_ce_rows():
    parser = build_parser()
    assert parser.parse_args(["evaluate", "--top-k", "1", "--max-ce-rows", "0"]).max_ce_rows == 0
    for bad_args in (
        ["evaluate", "--top-k", "0"],
        ["evaluate", "--top-k", "-5"],
        ["evaluate", "--max-ce-rows", "-1"],
        ["evaluate", "--max-cf-queries", "0"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(bad_args)


def test_render_markdown_report_is_dynamic_for_human_benchmark_and_windows_pytest():
    results = {
        "provenance": {
            "generated_at_utc": "2026-01-01T00:00:00+00:00",
            "git_sha": "abc1234",
            "device": "cpu",
            "torch_num_threads": 2,
            "python_version": "3.11.15",
            "torch_version": "2.9.1+cpu",
            "transformers_version": "4.57.6",
            "env": {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            "checkpoints": {
                "cross_encoder": {"partial_sha256_16": "1111", "size_bytes": 100},
                "category_encoder": {"partial_sha256_16": "2222", "size_bytes": 200},
            },
            "runtime": {"gliner_status": "loaded"},
            "benchmark_path": "tmp/custom_human.json",
            "benchmark_source": "human_adjudicated",
            "benchmark_is_human_judgment": True,
            "max_cf_queries": 2,
            "max_ce_rows": 0,
        },
        "ranking": {
            "benchmark_id": "custom-human-v1",
            "source": "human_adjudicated",
            "is_human_judgment": True,
            "active_scoring_mode": "weighted",
            "configured_retrieval_k": 50,
            "explicit_top_k": 3,
            "latency_scope": "production_rank_candidates_top_k_3",
            "top_k_decoupling_all_verified": True,
            "max_policy_agreement_abs_error": 0.0,
            "ablation_retrieval_assumption": "uncapped_full_pool_shared_features",
            "benchmark_summary": {
                "n_queries": 2,
                "n_categories": 2,
                "total_pairs": 8,
                "min_candidates_per_query": 4,
                "max_candidates_per_query": 4,
                "hard_negative_pool_count": 2,
            },
            "macro_metrics": {
                "n_queries": 2,
                "ndcg_at_3": 0.91,
                "recall_at_3": 0.75,
                "pairwise_accuracy": None,
                "min_relevant_grade": 2.0,
                "hard_negative_topk_rate": 0.0,
                "hard_negatives_in_top_k_count": 0,
                "hard_negatives_in_top_k_by_tag": {},
            },
            "latency_ms": {
                stage: {"mean_ms": 1.0, "median_ms": 1.0, "p95_ms": 1.0, "max_ms": 1.0}
                for stage in ("tier3", "tier2", "tier1", "total", "per_candidate_total")
            },
            "ablations_macro": {
                "weighted": {
                    "mode": "weighted",
                    "ndcg_at_k": 0.91,
                    "ndcg_tie_aware_at_k": 0.91,
                    "pairwise_accuracy": None,
                    "recall_at_k": 0.75,
                }
            },
            "per_query": [
                {
                    "query_id": "hq1",
                    "job_category": "FINANCE",
                    "pool_size": 4,
                    "metrics_at_k": {
                        "ndcg_at_3": 0.91,
                        "recall_at_3": 0.75,
                        "recall_hits": 3,
                        "recall_total_relevant": 4,
                        "pairwise_accuracy": None,
                        "pairwise_ties": 0,
                    },
                    "hard_negatives_in_top_k": [],
                    "latency_ms": {"total_ms": 12.3},
                },
                {
                    "query_id": "hq2",
                    "job_category": "ACCOUNTANT",
                    "pool_size": 4,
                    "metrics_at_k": {
                        "ndcg_at_3": 0.91,
                        "recall_at_3": 0.75,
                        "recall_hits": 3,
                        "recall_total_relevant": 4,
                        "pairwise_accuracy": None,
                        "pairwise_ties": 0,
                    },
                    "hard_negatives_in_top_k": [],
                    "latency_ms": {"total_ms": 10.1},
                },
            ],
        },
        "counterfactuals": {
            "disclaimer": "Diagnostic only.",
            "queries_tested": ["hq1", "hq2"],
            "top_k": 3,
            "perturbations": {
                "contact_swap": {
                    "changed_count_total": 6,
                    "unchanged_count_total": 2,
                    "score_delta_abs_mean": 0.0,
                    "score_delta_abs_max": 0.0,
                    "rank_shift_abs_mean": 0.0,
                    "rank_shift_abs_max": 0,
                    "pct_rank_changed": 0.0,
                    "top_k_churn_rate": 0.0,
                    "label_flip_rate": 0.0,
                    "category_flip_rate": 0.0,
                }
            },
        },
        "calibration": {
            "category_encoder": {"available": False, "reason": "skipped"},
            "cross_encoder": {"available": False, "reason": "skipped"},
        },
    }
    md = render_markdown_report(results)
    assert "human-adjudicated" in md
    assert "100% synthetic authored" not in md
    assert "60 pairs" not in md
    assert "60-pair" not in md
    assert "3,534" not in md
    assert "BPO" not in md
    assert "gliner` is not installed" not in md
    assert "4 candidates/query = 8 pairs" in md
    assert "6 / 2" in md
    assert "N/A" in md
    assert "(Get-ChildItem tests/backend/test_phase2*.py).FullName" in md
    assert "--max-ce-rows 0" in md
    assert "tmp/custom_human.json" in md
