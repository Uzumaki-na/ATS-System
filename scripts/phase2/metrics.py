"""Pure, offline-testable ranking, calibration, slice, and latency metrics."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def _validate_scores_and_grades(
    scores: Sequence[float],
    grades: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    if len(scores) != len(grades):
        raise ValueError(f"Length mismatch: scores={len(scores)} vs grades={len(grades)}")
    s = np.asarray(scores, dtype=float)
    g = np.asarray(grades, dtype=float)
    if s.size > 0 and not np.all(np.isfinite(s)):
        raise ValueError("Scores must all be finite numbers")
    if g.size > 0 and (not np.all(np.isfinite(g)) or np.any(g < 0)):
        raise ValueError("Relevance grades must be finite and nonnegative")
    return s, g


def _gain(grade: float) -> float:
    return float((2.0 ** grade) - 1.0)


def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    """Standard graded DCG@k with exponential gain (2^rel - 1) / log2(rank + 1)."""
    if k < 0:
        raise ValueError(f"k must be nonnegative, got {k}")
    if k == 0 or not relevances:
        return 0.0
    total = 0.0
    for idx, rel in enumerate(relevances[:k]):
        if not math.isfinite(rel) or rel < 0:
            raise ValueError(f"Invalid relevance grade: {rel}")
        total += _gain(float(rel)) / math.log2(idx + 2.0)
    return float(total)


def ndcg_at_k(
    scores: Sequence[float],
    grades: Sequence[float],
    k: int,
) -> float:
    """Graded NDCG@k using deterministic stable descending score order (input order breaks ties)."""
    if k < 0:
        raise ValueError(f"k must be nonnegative, got {k}")
    s, g = _validate_scores_and_grades(scores, grades)
    if k == 0 or s.size == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    ranked_rels = g[order].tolist()
    ideal_rels = sorted(g.tolist(), reverse=True)
    idcg = dcg_at_k(ideal_rels, k)
    if idcg == 0.0:
        return 0.0
    return float(dcg_at_k(ranked_rels, k) / idcg)


def ndcg_tie_aware_at_k(
    scores: Sequence[float],
    grades: Sequence[float],
    k: int,
) -> float:
    """Exact expected graded NDCG@k under uniform random tie-breaking within equal-score groups."""
    if k < 0:
        raise ValueError(f"k must be nonnegative, got {k}")
    s, g = _validate_scores_and_grades(scores, grades)
    if k == 0 or s.size == 0:
        return 0.0

    ideal_rels = sorted(g.tolist(), reverse=True)
    idcg = dcg_at_k(ideal_rels, k)
    if idcg == 0.0:
        return 0.0

    # Group indices by exact score descending
    groups: Dict[float, List[float]] = {}
    for score, grade in zip(s.tolist(), g.tolist()):
        groups.setdefault(score, []).append(grade)

    expected_dcg = 0.0
    pos = 0
    for score in sorted(groups.keys(), reverse=True):
        if pos >= k:
            break
        group_grades = groups[score]
        group_size = len(group_grades)
        mean_gain = sum(_gain(rel) for rel in group_grades) / group_size
        end = min(k, pos + group_size)
        for rank_idx in range(pos, end):
            expected_dcg += mean_gain / math.log2(rank_idx + 2.0)
        pos += group_size
    return float(expected_dcg / idcg)


def ndcg_full_pool_at_k(
    ranked_ids: Sequence[str],
    full_pool_grades: Mapping[str, float],
    k: int,
) -> float:
    """Graded NDCG@k where IDCG is computed over the FULL pool (even unretrieved items)."""
    if k < 0:
        raise ValueError(f"k must be nonnegative, got {k}")
    if len(set(ranked_ids)) != len(ranked_ids):
        raise ValueError("ranked_ids contains duplicate IDs")
    for cid in ranked_ids:
        if cid not in full_pool_grades:
            raise ValueError(f"Unknown candidate ID in ranked_ids: {cid}")
    for cid, rel in full_pool_grades.items():
        if not math.isfinite(rel) or rel < 0:
            raise ValueError(f"Invalid relevance grade for {cid}: {rel}")
    if k == 0 or not full_pool_grades:
        return 0.0
    ideal_rels = sorted((float(v) for v in full_pool_grades.values()), reverse=True)
    idcg = dcg_at_k(ideal_rels, k)
    if idcg == 0.0:
        return 0.0
    ranked_rels = [float(full_pool_grades[cid]) for cid in ranked_ids]
    return float(dcg_at_k(ranked_rels, k) / idcg)


def pairwise_accuracy(
    scores: Sequence[float],
    grades: Sequence[float],
) -> Dict[str, Any]:
    """Fraction of strictly ordered grade pairs (g_i > g_j) correctly ordered; ties count 0.5."""
    s, g = _validate_scores_and_grades(scores, grades)
    n = s.size
    correct = 0
    ties = 0
    wrong = 0
    total = 0
    for i in range(n):
        for j in range(n):
            if g[i] > g[j]:
                total += 1
                if s[i] > s[j]:
                    correct += 1
                elif s[i] == s[j]:
                    ties += 1
                else:
                    wrong += 1
    acc = (correct + 0.5 * ties) / total if total > 0 else None
    return {
        "accuracy": float(acc) if acc is not None else None,
        "correct": int(correct),
        "ties": int(ties),
        "wrong": int(wrong),
        "total_pairs": int(total),
    }


def recall_at_k(
    ranked_ids: Sequence[str],
    full_pool_grades: Mapping[str, float],
    k: int,
    min_grade: float = 2.0,
) -> Dict[str, Any]:
    """Recall@k using the FULL pool relevant count as denominator.

    Items dropped before ranking (e.g., by retrieval_k) stay in the denominator
    so truncated retrieval never inflates recall.
    """
    if k < 0:
        raise ValueError(f"k must be nonnegative, got {k}")
    if len(set(ranked_ids)) != len(ranked_ids):
        raise ValueError("ranked_ids contains duplicate IDs")
    for cid in ranked_ids:
        if cid not in full_pool_grades:
            raise ValueError(f"Unknown candidate ID in ranked_ids: {cid}")

    relevant_ids = {
        cid for cid, grade in full_pool_grades.items() if float(grade) >= min_grade
    }
    total_relevant = len(relevant_ids)
    top_ids = list(ranked_ids[:k])
    hits = sum(1 for cid in top_ids if cid in relevant_ids)
    recall = (hits / total_relevant) if total_relevant > 0 else None
    missing_from_ranking = len(set(full_pool_grades.keys()) - set(ranked_ids))
    return {
        "recall": float(recall) if recall is not None else None,
        "hits": int(hits),
        "total_relevant": int(total_relevant),
        "k": int(k),
        "min_grade": float(min_grade),
        "pool_size": len(full_pool_grades),
        "returned_count": len(ranked_ids),
        "missing_from_ranking_count": int(missing_from_ranking),
    }


def _validate_probabilities(
    probs: Sequence[Sequence[float]],
    targets: Sequence[int],
    sum_tol: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray]:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(targets)
    if p.ndim != 2:
        raise ValueError(f"probs must be a 2D array (n_samples, n_classes), got shape {p.shape}")
    if y.ndim != 1:
        raise ValueError(f"targets must be a 1D array, got shape {y.shape}")
    if p.shape[0] != y.shape[0]:
        raise ValueError(f"Row count mismatch: probs={p.shape[0]} vs targets={y.shape[0]}")
    if p.shape[0] == 0:
        raise ValueError("Cannot evaluate calibration on empty arrays")
    if p.shape[1] < 2:
        raise ValueError(f"Expected at least 2 probability columns, got {p.shape[1]}")
    if not np.all(np.isfinite(p)):
        raise ValueError("Probabilities must all be finite")
    if np.any(p < -1e-6) or np.any(p > 1.0 + 1e-6):
        raise ValueError("Probabilities must lie in [0, 1]")
    row_sums = p.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=sum_tol):
        max_err = float(np.max(np.abs(row_sums - 1.0)))
        raise ValueError(f"Probability rows must sum to 1.0 (max abs error={max_err:.6f})")
    if not np.issubdtype(y.dtype, np.integer):
        if np.all(np.isfinite(y)) and np.all(y == np.floor(y)):
            y = y.astype(int)
        else:
            raise ValueError("targets must contain integer class indices")
    if np.any(y < 0) or np.any(y >= p.shape[1]):
        raise ValueError(
            f"Target class index out of range [0, {p.shape[1] - 1}]"
        )
    return np.clip(p, 0.0, 1.0), y.astype(int)


def ece_multiclass(
    probs: Sequence[Sequence[float]],
    targets: Sequence[int],
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Top-label multiclass Expected Calibration Error (ECE), MCE, and bin details."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    p, y = _validate_probabilities(probs, targets)
    n = p.shape[0]
    conf = p.max(axis=1)
    preds = p.argmax(axis=1)
    correct = (preds == y).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins: List[Dict[str, Any]] = []
    for idx in range(n_bins):
        lo = float(edges[idx])
        hi = float(edges[idx + 1])
        if idx == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(conf[mask].mean())
            acc = float(correct[mask].mean())
            gap = abs(acc - avg_conf)
            ece += (count / n) * gap
            mce = max(mce, gap)
        else:
            avg_conf = None
            acc = None
            gap = None
        bins.append({
            "bin_index": idx,
            "lower": round(lo, 6),
            "upper": round(hi, 6),
            "count": count,
            "avg_confidence": round(avg_conf, 6) if avg_conf is not None else None,
            "accuracy": round(acc, 6) if acc is not None else None,
            "gap": round(gap, 6) if gap is not None else None,
        })

    return {
        "n": int(n),
        "n_bins": int(n_bins),
        "ece": float(ece),
        "mce": float(mce),
        "accuracy": float(correct.mean()),
        "avg_confidence": float(conf.mean()),
        "bins": bins,
    }


def brier_multiclass(
    probs: Sequence[Sequence[float]],
    targets: Sequence[int],
) -> float:
    """Standard multiclass Brier score: mean_i sum_c (p_{ic} - y_{ic})^2 in [0, 2]."""
    p, y = _validate_probabilities(probs, targets)
    one_hot = np.zeros_like(p)
    one_hot[np.arange(y.shape[0]), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def nll_multiclass(
    probs: Sequence[Sequence[float]],
    targets: Sequence[int],
    eps: float = 1e-12,
) -> float:
    """Multiclass negative log-likelihood (cross-entropy) from class probabilities."""
    p, y = _validate_probabilities(probs, targets)
    chosen = np.clip(p[np.arange(y.shape[0]), y], eps, 1.0)
    return float(-np.mean(np.log(chosen)))


def per_class_metrics(
    preds: Sequence[int],
    targets: Sequence[int],
    class_names: Sequence[str],
    low_support_threshold: int = 10,
    very_low_support_threshold: int = 5,
) -> Dict[str, Any]:
    """Compute per-class support/precision/recall/F1 plus low-support minority slice summaries."""
    pr = np.asarray(preds, dtype=int)
    yt = np.asarray(targets, dtype=int)
    if pr.shape != yt.shape or pr.ndim != 1:
        raise ValueError("preds and targets must be 1D arrays of equal length")
    if pr.size == 0:
        raise ValueError("Cannot compute per-class metrics on empty arrays")
    num_classes = len(class_names)
    if np.any(pr < 0) or np.any(pr >= num_classes) or np.any(yt < 0) or np.any(yt >= num_classes):
        raise ValueError(f"Class indices must lie in [0, {num_classes - 1}]")

    rows: List[Dict[str, Any]] = []
    for cid, name in enumerate(class_names):
        tp = int(np.sum((pr == cid) & (yt == cid)))
        fp = int(np.sum((pr == cid) & (yt != cid)))
        fn = int(np.sum((pr != cid) & (yt == cid)))
        support = tp + fn
        pred_count = tp + fp
        precision = (tp / pred_count) if pred_count > 0 else 0.0
        recall = (tp / support) if support > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        rows.append({
            "class_id": cid,
            "class_name": name,
            "support": support,
            "pred_count": pred_count,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        })

    present = [r for r in rows if r["support"] > 0]
    total_n = int(yt.size)
    weighted_f1 = sum(r["f1"] * r["support"] for r in rows) / total_n
    macro_f1_present = float(np.mean([r["f1"] for r in present])) if present else 0.0
    macro_f1_all = float(np.mean([r["f1"] for r in rows])) if rows else 0.0

    def _slice_summary(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not subset:
            return {"num_classes": 0, "total_support": 0, "macro_recall": None, "macro_f1": None, "classes": []}
        return {
            "num_classes": len(subset),
            "total_support": int(sum(r["support"] for r in subset)),
            "macro_recall": round(float(np.mean([r["recall"] for r in subset])), 6),
            "macro_f1": round(float(np.mean([r["f1"] for r in subset])), 6),
            "classes": [r["class_name"] for r in subset],
        }

    low = [r for r in present if r["support"] < low_support_threshold]
    very_low = [r for r in present if r["support"] < very_low_support_threshold]
    zero_support = [r["class_name"] for r in rows if r["support"] == 0]

    return {
        "total_samples": total_n,
        "accuracy": round(float(np.mean(pr == yt)), 6),
        "macro_f1_present": round(macro_f1_present, 6),
        "macro_f1_all_classes": round(macro_f1_all, 6),
        "weighted_f1": round(float(weighted_f1), 6),
        "low_support_threshold": int(low_support_threshold),
        "very_low_support_threshold": int(very_low_support_threshold),
        "zero_support_classes": zero_support,
        "slices": {
            "low_support": _slice_summary(low),
            "very_low_support": _slice_summary(very_low),
            "regular_support": _slice_summary([r for r in present if r["support"] >= low_support_threshold]),
        },
        "per_class": rows,
    }


def latency_summary(values_ms: Sequence[float]) -> Dict[str, Any]:
    """Summarize latency measurements in milliseconds."""
    if not values_ms:
        return {
            "n": 0,
            "total_ms": 0.0,
            "mean_ms": None,
            "median_ms": None,
            "p95_ms": None,
            "min_ms": None,
            "max_ms": None,
        }
    arr = np.asarray(values_ms, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError("Latency values must be finite and nonnegative")
    return {
        "n": int(arr.size),
        "total_ms": round(float(arr.sum()), 3),
        "mean_ms": round(float(arr.mean()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(arr.min()), 3),
        "max_ms": round(float(arr.max()), 3),
    }
