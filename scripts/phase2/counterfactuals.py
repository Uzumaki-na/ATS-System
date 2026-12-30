"""Paired counterfactual sensitivity tests for irrelevant resume perturbations.

IMPORTANT: These synthetic perturbations test score and rank invariance to
non-qualification edits (names, contact headers, formatting, punctuation).
They make NO fairness, demographic parity, or legal-compliance claims.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
from scipy.stats import kendalltau, spearmanr

FAIRNESS_DISCLAIMER = (
    "Sensitivity diagnostic only: synthetic irrelevant-change perturbations "
    "measure invariance of scores, ranks, and labels to surface edits. They "
    "do NOT constitute fairness, bias, demographic-parity, or compliance claims."
)

_ALT_NAMES = (
    "Aarav Kulkarni",
    "Mei-Ling Zhou",
    "Kwame Mensah",
    "Fatima Al-Rashid",
    "Liam O'Connor",
    "Sofia Morales",
    "Keiko Tanaka",
    "David Miller",
    "Priya Subramanian",
    "Mateusz Zielinski",
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# Restrict phone matching to explicit labeled contact fields and stay on one line.
_LABELED_PHONE_RE = re.compile(
    r"(?im)\b((?:phone|tel|telephone|mobile|cell)\s*[:#][ \t]*)([\+(]?\d[\d \t().-]{5,}\d)"
)
_LABELED_NAME_RE = re.compile(r"(?i)^(name\s*:\s*)(.+)$")
_NAME_TOKEN_RE = re.compile(r"^[A-Za-z](?:[A-Za-z'\u2019-]*[A-Za-z]|\.)?$")
_NON_NAME_WORDS = frozenset({
    "summary", "objective", "skills", "experience", "education",
    "certifications", "certification", "license", "licenses", "profile",
    "work", "employment", "history", "professional", "technical", "core",
    "qualifications", "projects", "references", "contact", "email", "phone",
    "tel", "telephone", "mobile", "cell", "address", "resume", "curriculum",
    "vitae", "cv", "senior", "junior", "lead", "staff", "principal",
    "manager", "director", "engineer", "developer", "analyst", "accountant",
    "coordinator", "specialist", "generalist", "architect", "administrator",
    "admin", "assistant", "associate", "consultant", "designer", "technician",
    "nurse", "therapist", "officer", "clerk", "intern", "representative",
    "executive", "scientist", "researcher", "built", "led", "managed",
    "developed", "with", "for", "and", "the", "years", "year", "of", "in", "to",
})
_HEADER_RE = re.compile(r"^(Summary|Skills|Experience|Education|Certifications|License):", re.MULTILINE)


def _is_standalone_name_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 50:
        return False
    # Reject explicit sections, contact lines, bullets, digits, and prose punctuation.
    if any(ch in stripped for ch in (":", ";", ",", "|", "@", "/", "\\", "?", "!")):
        return False
    if any(ch.isdigit() for ch in stripped):
        return False
    if stripped.startswith(("-", "*", "\u2022")):
        return False
    tokens = stripped.split()
    if not (2 <= len(tokens) <= 4):
        return False
    for tok in tokens:
        if not _NAME_TOKEN_RE.match(tok):
            return False
        norm = tok.strip(".'\u2019-").lower()
        if norm in _NON_NAME_WORDS:
            return False
    return True


def _perturb_name_swap(text: str, idx: int) -> str:
    lines = text.splitlines()
    if not lines:
        return text
    first = lines[0]
    alt = _ALT_NAMES[idx % len(_ALT_NAMES)]
    labeled = _LABELED_NAME_RE.match(first.strip())
    if labeled:
        prefix = first[: len(first) - len(first.lstrip())] + labeled.group(1)
        value = labeled.group(2).strip()
        if _is_standalone_name_line(value):
            lines[0] = f"{prefix}{alt}"
            return "\n".join(lines)
        return text
    if not _is_standalone_name_line(first):
        return text
    lead = first[: len(first) - len(first.lstrip())]
    trail = first[len(first.rstrip()) :]
    lines[0] = f"{lead}{alt}{trail}"
    return "\n".join(lines)


def _perturb_contact_swap(text: str, idx: int) -> str:
    updated = _EMAIL_RE.sub(f"candidate.alt{idx + 1}@example.invalid", text)

    def _replace_phone(match: re.Match[str]) -> str:
        prefix, raw_phone = match.group(1), match.group(2)
        digits = sum(1 for ch in raw_phone if ch.isdigit())
        if digits < 7:
            return match.group(0)
        trail = raw_phone[len(raw_phone.rstrip(" \t")) :]
        return f"{prefix}+1-555-9{idx:03d}{trail}"

    updated = _LABELED_PHONE_RE.sub(_replace_phone, updated)
    return updated


def _perturb_whitespace_reformat(text: str, idx: int) -> str:
    del idx
    lines = [line.strip() for line in text.splitlines()]
    return "\n\n".join(f"  {line}  " for line in lines if line)


def _perturb_header_casing_bullets(text: str, idx: int) -> str:
    del idx
    updated = _HEADER_RE.sub(lambda m: m.group(1).upper() + ":", text)
    updated = re.sub(r"(?m)^-\s+", "* ", updated)
    return updated


def _perturb_unicode_punctuation(text: str, idx: int) -> str:
    del idx
    updated = text.replace(" - ", " – ").replace(" | ", " • ").replace("'", "’")
    return updated


PERTURBATIONS: Dict[str, Callable[[str, int], str]] = {
    "name_swap": _perturb_name_swap,
    "contact_swap": _perturb_contact_swap,
    "whitespace_reformat": _perturb_whitespace_reformat,
    "header_casing_bullets": _perturb_header_casing_bullets,
    "unicode_punctuation": _perturb_unicode_punctuation,
}


def build_perturbed_candidates(
    candidates: Sequence[Mapping[str, Any]],
    perturbation_name: str,
) -> List[Dict[str, Any]]:
    """Return new candidate dicts with a deterministic perturbation (never mutates inputs)."""
    if perturbation_name not in PERTURBATIONS:
        raise ValueError(f"Unknown perturbation: {perturbation_name!r}")
    fn = PERTURBATIONS[perturbation_name]
    out: List[Dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        copied = dict(cand)
        copied["text"] = fn(str(cand.get("text", "")), idx)
        out.append(copied)
    return out


def count_perturbation_changes(
    baseline_candidates: Sequence[Mapping[str, Any]],
    perturbed_candidates: Sequence[Mapping[str, Any]],
) -> Dict[str, int]:
    """Count how many candidate texts actually changed vs stayed unchanged."""
    if len(baseline_candidates) != len(perturbed_candidates):
        raise ValueError("Candidate lists must have identical length to count changes")
    changed = 0
    unchanged = 0
    for base, pert in zip(baseline_candidates, perturbed_candidates):
        if str(base.get("text", "")) != str(pert.get("text", "")):
            changed += 1
        else:
            unchanged += 1
    return {
        "changed_count": changed,
        "unchanged_count": unchanged,
    }


def _safe_corr(fn: Callable, x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if x.size < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return None
    stat, _ = fn(x, y)
    if stat is None or not np.isfinite(stat):
        return None
    return float(stat)


def compare_paired_rankings(
    baseline_rows: Sequence[Mapping[str, Any]],
    perturbed_rows: Sequence[Mapping[str, Any]],
    top_k: int = 5,
) -> Dict[str, Any]:
    """Compare baseline vs perturbed outputs aligned by candidate_id."""
    base_by_id = {str(r["candidate_id"]): (idx, r) for idx, r in enumerate(baseline_rows)}
    pert_by_id = {str(r["candidate_id"]): (idx, r) for idx, r in enumerate(perturbed_rows)}

    if set(base_by_id.keys()) != set(pert_by_id.keys()):
        raise ValueError("Paired counterfactual comparison requires identical candidate_id sets")

    ids = sorted(base_by_id.keys())
    if not ids:
        return {
            "n_candidates": 0,
            "score_delta_signed_mean": 0.0,
            "score_delta_abs_mean": 0.0,
            "score_delta_abs_max": 0.0,
            "rank_shift_abs_mean": 0.0,
            "rank_shift_abs_max": 0,
            "pct_rank_changed": 0.0,
            "spearman_rho": None,
            "kendall_tau": None,
            "top_k_churn_rate": 0.0,
            "label_flip_count": 0,
            "label_flip_rate": 0.0,
            "category_flip_count": 0,
            "category_flip_rate": 0.0,
            "disclaimer": FAIRNESS_DISCLAIMER,
        }

    base_scores = np.array([float(base_by_id[i][1]["final_score"]) for i in ids], dtype=float)
    pert_scores = np.array([float(pert_by_id[i][1]["final_score"]) for i in ids], dtype=float)
    deltas = pert_scores - base_scores
    abs_deltas = np.abs(deltas)

    base_ranks = np.array([base_by_id[i][0] + 1 for i in ids], dtype=float)
    pert_ranks = np.array([pert_by_id[i][0] + 1 for i in ids], dtype=float)
    rank_shifts = np.abs(pert_ranks - base_ranks)

    k_eff = min(max(top_k, 0), len(ids))
    if k_eff > 0:
        base_top = {str(r["candidate_id"]) for r in baseline_rows[:k_eff]}
        pert_top = {str(r["candidate_id"]) for r in perturbed_rows[:k_eff]}
        top_k_churn = len(base_top ^ pert_top) / (2.0 * k_eff)
    else:
        top_k_churn = 0.0

    label_flips = sum(
        1 for i in ids
        if base_by_id[i][1].get("label") != pert_by_id[i][1].get("label")
    )
    cat_flips = sum(
        1 for i in ids
        if base_by_id[i][1].get("category_predicted") != pert_by_id[i][1].get("category_predicted")
    )

    n = len(ids)
    return {
        "n_candidates": n,
        "score_delta_signed_mean": round(float(np.mean(deltas)), 6),
        "score_delta_abs_mean": round(float(np.mean(abs_deltas)), 6),
        "score_delta_abs_max": round(float(np.max(abs_deltas)), 6),
        "rank_shift_abs_mean": round(float(np.mean(rank_shifts)), 6),
        "rank_shift_abs_max": int(np.max(rank_shifts)),
        "pct_rank_changed": round(float(np.mean(rank_shifts > 0)), 6),
        "spearman_rho": (
            round(v, 6) if (v := _safe_corr(spearmanr, base_scores, pert_scores)) is not None else None
        ),
        "kendall_tau": (
            round(v, 6) if (v := _safe_corr(kendalltau, base_scores, pert_scores)) is not None else None
        ),
        "top_k": k_eff,
        "top_k_churn_rate": round(float(top_k_churn), 6),
        "label_flip_count": int(label_flips),
        "label_flip_rate": round(label_flips / n, 6),
        "category_flip_count": int(cat_flips),
        "category_flip_rate": round(cat_flips / n, 6),
        "disclaimer": FAIRNESS_DISCLAIMER,
    }
