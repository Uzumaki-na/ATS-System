"""Offline regression tests for Phase 2 ranking, calibration, and slice metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from scripts.phase2.metrics import (
    brier_multiclass,
    dcg_at_k,
    ece_multiclass,
    latency_summary,
    ndcg_at_k,
    ndcg_full_pool_at_k,
    ndcg_tie_aware_at_k,
    nll_multiclass,
    pairwise_accuracy,
    per_class_metrics,
    recall_at_k,
)


def test_graded_ndcg_ideal_reversed_and_edge_cases():
    grades = [3, 2, 1, 0]
    assert ndcg_at_k([0.9, 0.7, 0.4, 0.1], grades, k=4) == pytest.approx(1.0)
    reversed_ndcg = ndcg_at_k([0.1, 0.4, 0.7, 0.9], grades, k=4)
    assert 0.0 < reversed_ndcg < 0.7
    assert ndcg_at_k([0.9, 0.8], [0, 0], k=2) == 0.0
    assert ndcg_at_k([], [], k=5) == 0.0
    assert ndcg_at_k([0.9], [3], k=0) == 0.0
    assert dcg_at_k([3, 2], k=10) == pytest.approx((7.0 / math.log2(2)) + (3.0 / math.log2(3)))


def test_ndcg_tie_aware_is_order_invariant_and_matches_expected_average():
    # Equal scores: input order changes deterministic ndcg, but NOT tie-aware ndcg.
    t1 = ndcg_tie_aware_at_k([0.5, 0.5, 0.5], [3, 0, 0], k=2)
    t2 = ndcg_tie_aware_at_k([0.5, 0.5, 0.5], [0, 0, 3], k=2)
    assert t1 == pytest.approx(t2)
    # Deterministic tie-break puts first item first
    assert ndcg_at_k([0.5, 0.5], [3, 0], k=1) == pytest.approx(1.0)
    assert ndcg_at_k([0.5, 0.5], [0, 3], k=1) == pytest.approx(0.0)
    assert ndcg_tie_aware_at_k([0.5, 0.5], [0, 3], k=1) == pytest.approx(0.5)


def test_recall_and_full_pool_ndcg_keep_dropped_items_in_denominator():
    full_pool = {"a": 3, "b": 3, "c": 2, "d": 1, "e": 0}
    # Simulate retrieval_k truncating out "a" (grade 3) and "c" (grade 2)
    ranked_subset = ["b", "d", "e"]
    rec = recall_at_k(ranked_subset, full_pool, k=3, min_grade=2)
    assert rec["hits"] == 1
    assert rec["total_relevant"] == 3
    assert rec["recall"] == pytest.approx(1.0 / 3.0)
    assert rec["missing_from_ranking_count"] == 2

    # IDCG still sees BOTH grade-3 items in the full pool
    ndcg = ndcg_full_pool_at_k(ranked_subset, full_pool, k=2)
    ideal_2 = (7.0 / math.log2(2)) + (7.0 / math.log2(3))
    actual_2 = (7.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert ndcg == pytest.approx(actual_2 / ideal_2)

    with pytest.raises(ValueError, match="duplicate"):
        recall_at_k(["b", "b"], full_pool, k=2)
    with pytest.raises(ValueError, match="Unknown candidate"):
        recall_at_k(["ghost"], full_pool, k=1)


def test_pairwise_accuracy_handles_ties_and_degenerate_labels():
    res = pairwise_accuracy([0.9, 0.5, 0.5, 0.1], [3, 2, 1, 0])
    # Ordered grade pairs: 6 total. Only (2,1) is tied -> 5 + 0.5 = 5.5 / 6
    assert res["total_pairs"] == 6
    assert res["ties"] == 1
    assert res["correct"] == 5
    assert res["wrong"] == 0
    assert res["accuracy"] == pytest.approx(5.5 / 6.0)

    rev = pairwise_accuracy([0.1, 0.9], [3, 0])
    assert rev["accuracy"] == pytest.approx(0.0)

    deg = pairwise_accuracy([0.1, 0.9], [2, 2])
    assert deg["total_pairs"] == 0
    assert deg["accuracy"] is None


@pytest.mark.parametrize("scores,grades", [
    ([0.1], [1, 2]),
    ([float("nan")], [1]),
    ([0.5], [-1]),
])
def test_ranking_metrics_reject_malformed_inputs(scores, grades):
    with pytest.raises(ValueError):
        ndcg_at_k(scores, grades, k=1)
    with pytest.raises(ValueError):
        pairwise_accuracy(scores, grades)


def test_calibration_metrics_exact_values_and_validation():
    # Perfectly confident and correct
    probs = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    targets = [0, 1, 2]
    assert ece_multiclass(probs, targets, n_bins=10)["ece"] == pytest.approx(0.0)
    assert brier_multiclass(probs, targets) == pytest.approx(0.0)
    assert nll_multiclass(probs, targets) == pytest.approx(0.0, abs=1e-9)

    # Completely wrong with 0.8 confidence
    bad_probs = [[0.8, 0.2], [0.2, 0.8]]
    bad_targets = [1, 0]
    ece_res = ece_multiclass(bad_probs, bad_targets, n_bins=10)
    assert ece_res["ece"] == pytest.approx(0.8)
    assert ece_res["accuracy"] == pytest.approx(0.0)
    assert brier_multiclass(bad_probs, bad_targets) == pytest.approx(1.28)
    assert nll_multiclass(bad_probs, bad_targets) == pytest.approx(-math.log(0.2))


@pytest.mark.parametrize("probs,targets", [
    ([[0.5, 0.2]], [0]),               # row doesn't sum to 1 (e.g. raw ranking score)
    ([[0.5, 0.5]], [2]),               # out-of-range label
    ([[float("nan"), 0.5]], [0]),      # NaN probability
    ([[-0.1, 1.1]], [0]),              # negative probability
    ([], []),                          # empty
    ([0.7, 0.3], [0, 1]),              # 1D ranking scores instead of 2D class probs
])
def test_calibration_rejects_non_probability_and_malformed_inputs(probs, targets):
    with pytest.raises(ValueError):
        ece_multiclass(probs, targets)
    with pytest.raises(ValueError):
        brier_multiclass(probs, targets)
    with pytest.raises(ValueError):
        nll_multiclass(probs, targets)


def test_per_class_and_low_support_slices_with_missing_class():
    names = ["A", "B", "C", "D"]
    targets = [0, 0, 0, 0, 0, 1, 1, 2]  # D has 0 support; B=2, C=1
    preds = [0, 0, 0, 0, 1, 1, 2, 2]
    res = per_class_metrics(preds, targets, names, low_support_threshold=5, very_low_support_threshold=2)
    assert res["zero_support_classes"] == ["D"]
    assert res["slices"]["low_support"]["classes"] == ["B", "C"]
    assert res["slices"]["very_low_support"]["classes"] == ["C"]
    assert res["slices"]["regular_support"]["classes"] == ["A"]
    assert res["accuracy"] == pytest.approx(6 / 8)


def test_latency_summary_handles_empty_and_valid():
    assert latency_summary([])["n"] == 0
    assert latency_summary([])["mean_ms"] is None
    lat = latency_summary([10.0, 20.0, 30.0])
    assert lat["mean_ms"] == pytest.approx(20.0)
    assert lat["median_ms"] == pytest.approx(20.0)
    assert lat["total_ms"] == pytest.approx(60.0)
    with pytest.raises(ValueError):
        latency_summary([-1.0])
