"""Independent synthetic diagnostic probes for Phase 5 quality remediation.

All probes here are strictly synthetic diagnostic fixtures (NO real applicant
data, NO fabricated human judgments). They are kept separate from
``benchmarks/phase2/synthetic_benchmark.json`` so benchmark metrics and
targeted edge-case probes are never conflated.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Mapping, Sequence

from scripts.phase2.counterfactuals import (
    PERTURBATIONS as PHASE2_PERTURBATIONS,
    _HEADER_RE,
    _is_standalone_name_line,
    _LABELED_NAME_RE,
)

# Fresh names strictly disjoint from scripts.phase2.counterfactuals._ALT_NAMES.
_UNSEEN_ALT_NAMES = (
    "Zara Al-Mansoor",
    "Kenji Watanabe",
    "Nadia Kowalczyk",
    "Tunde Adeyemi",
    "Elinor Bergstrom",
    "Mateo Castellanos",
    "Ananya Krishnamurthy",
    "Caleb MacLeod",
    "Hana Novakova",
    "Youssef Benali",
)


def _perturb_unseen_name_swap(text: str, idx: int) -> str:
    lines = text.splitlines()
    if not lines:
        return text
    first = lines[0]
    alt = _UNSEEN_ALT_NAMES[idx % len(_UNSEEN_ALT_NAMES)]
    labeled = _LABELED_NAME_RE.match(first.strip())
    if labeled and _is_standalone_name_line(labeled.group(2).strip()):
        prefix = first[: len(first) - len(first.lstrip())] + labeled.group(1)
        lines[0] = f"{prefix}{alt}"
        return "\n".join(lines)
    if not _is_standalone_name_line(first):
        return text
    lead = first[: len(first) - len(first.lstrip())]
    trail = first[len(first.rstrip()) :]
    lines[0] = f"{lead}{alt}{trail}"
    return "\n".join(lines)


def _perturb_combined_messy_format(text: str, idx: int) -> str:
    del idx
    updated = _HEADER_RE.sub(lambda m: m.group(1).upper() + ":", text)
    updated = re.sub(r"(?m)^-\s+", "\u2022 ", updated)
    updated = updated.replace(" - ", " \u2013 ").replace(" | ", " \u2022 ").replace("'", "\u2019")
    lines = [ln.strip() for ln in updated.splitlines() if ln.strip()]
    return "\n\n".join(f"\t{ln}  " for ln in lines)


PHASE5_PERTURBATIONS: Dict[str, Callable[[str, int], str]] = {
    **PHASE2_PERTURBATIONS,
    "unseen_name_swap": _perturb_unseen_name_swap,
    "combined_messy_format": _perturb_combined_messy_format,
}


def build_phase5_perturbed_candidates(
    candidates: Sequence[Mapping[str, Any]],
    perturbation_name: str,
) -> List[Dict[str, Any]]:
    if perturbation_name not in PHASE5_PERTURBATIONS:
        raise ValueError(f"Unknown perturbation: {perturbation_name!r}")
    fn = PHASE5_PERTURBATIONS[perturbation_name]
    return [
        {**dict(cand), "text": fn(str(cand.get("text", "")), idx)}
        for idx, cand in enumerate(candidates)
    ]


# Targeted negated-requirement probes (purely synthetic; tests negation handling & non-over-filtering).
NEGATION_PROBES: List[Dict[str, Any]] = [
    {
        "probe_id": "neg_preposed_single",
        "job_description": "Backend Engineer requiring Python, FastAPI, PostgreSQL, Docker, Kubernetes, and Redis.",
        "job_skills": ["Python", "FastAPI", "PostgreSQL", "Docker", "Kubernetes", "Redis"],
        "resume_text": (
            "Summary: Backend developer with 4 years building Python and FastAPI services.\n"
            "Experience:\n"
            "- Built PostgreSQL APIs in Python and FastAPI.\n"
            "- No experience with Kubernetes.\n"
        ),
        "expected_negated": ["Kubernetes"],
        "expected_kept": ["Python", "FastAPI", "PostgreSQL"],
    },
    {
        "probe_id": "neg_postposed_colon",
        "job_description": "Backend Engineer requiring Python, PostgreSQL, Redis, and Docker.",
        "job_skills": ["Python", "PostgreSQL", "Redis", "Docker"],
        "resume_text": (
            "Skills: Python: 5 years, PostgreSQL: 4 years, Redis: none, Docker: N/A.\n"
            "Experience:\n"
            "- Deployed Python APIs backed by PostgreSQL.\n"
        ),
        "expected_negated": ["Redis", "Docker"],
        "expected_kept": ["Python", "PostgreSQL"],
    },
    {
        "probe_id": "neg_coordinated_list",
        "job_description": "Backend Engineer requiring Python, FastAPI, Redis, Celery, and Kubernetes.",
        "job_skills": ["Python", "FastAPI", "Redis", "Celery", "Kubernetes"],
        "resume_text": (
            "Summary: Built Python FastAPI services for 3 years.\n"
            "Note: Without any experience in Redis, Celery, or Kubernetes.\n"
        ),
        "expected_negated": ["Redis", "Celery", "Kubernetes"],
        "expected_kept": ["Python", "FastAPI"],
    },
    {
        "probe_id": "neg_mixed_affirmed_retained",
        "job_description": "Backend Engineer requiring Python, Redis, and Docker.",
        "job_skills": ["Python", "Redis", "Docker"],
        "resume_text": (
            "Summary: Formerly had no experience with Redis.\n"
            "Experience:\n"
            "- Deployed Redis caching and Docker containers for Python APIs in production.\n"
        ),
        "expected_negated": [],
        "expected_kept": ["Python", "Redis", "Docker"],
    },
    {
        "probe_id": "neg_all_negated_vs_demonstrated",
        "job_description": "FP&A Analyst requiring Excel, SQL, Tableau, NetSuite, and Anaplan.",
        "job_skills": ["Excel", "SQL", "Tableau", "NetSuite", "Anaplan"],
        "resume_text": (
            "Summary: Analyst experienced in Excel and SQL.\n"
            "Notes: Not familiar with NetSuite. Never used Anaplan. Unfamiliar with Tableau.\n"
        ),
        "expected_negated": ["Tableau", "NetSuite", "Anaplan"],
        "expected_kept": ["Excel", "SQL"],
    },
]


# Diagnostic probe comparing terse qualified resumes vs keyword-stuffed profiles.
# Purpose: honestly expose the recall / false-positive risk of dampening bare list mentions.
TERSE_VS_STUFFING_PROBES: List[Dict[str, Any]] = [
    {
        "probe_id": "terse_vs_stuffed_python",
        "job_description": (
            "Senior Backend Python Engineer. Build REST APIs with Python, FastAPI, "
            "PostgreSQL, Redis, Celery, Docker, Kubernetes, and pytest."
        ),
        "job_skills": ["Python", "FastAPI", "PostgreSQL", "Redis", "Celery", "Docker", "Kubernetes", "pytest"],
        "variants": {
            "demonstrated_qualified": (
                "Summary: Senior Backend Python Engineer with 6 years building REST APIs.\n"
                "Skills: Python, FastAPI, PostgreSQL, Redis, Celery, Docker, Kubernetes, pytest.\n"
                "Experience:\n"
                "- Built FastAPI services in Python with PostgreSQL, Redis, and Celery; deployed with Docker and Kubernetes; wrote pytest suites.\n"
            ),
            "terse_qualified_no_verbs": (
                "Senior Backend Python Engineer (2019 - 2025)\n"
                "Skills: Python, FastAPI, PostgreSQL, Redis, Celery, Docker, Kubernetes, pytest.\n"
                "Roles: Backend Engineer, Northwind Systems. Python Developer, Harbor Tech.\n"
            ),
            "keyword_stuffed_unrelated": (
                "Summary: Motivated worker. Keywords: Python, FastAPI, PostgreSQL, Redis, Celery, Docker, Kubernetes, pytest.\n"
                "Skills: Python, FastAPI, PostgreSQL, Redis, Celery, Docker, Kubernetes, pytest, Retail.\n"
                "Experience:\n"
                "- Retail Associate, Corner Mart (2020 - 2025): Stocked shelves and ran cash register.\n"
            ),
        },
    }
]


def summarize_good_fit_limitations(phase2_results: Mapping[str, Any]) -> Dict[str, Any]:
    """Read-only summary of Phase 2's CrossEncoder 'Good Fit' class limitations.

    Does NOT alter Phase 2 evidence or fabricate labels.
    """
    ce = (phase2_results.get("calibration") or {}).get("cross_encoder") or {}
    if not ce.get("available"):
        return {"available": False, "reason": ce.get("reason", "Phase 2 cross_encoder calibration unavailable")}

    full_rows = int(ce.get("full_test_rows", 0))
    full_counts = ce.get("full_test_label_counts") or {}
    good_fit_full = int(full_counts.get("2", 0))
    cls_rows = (ce.get("classification") or {}).get("per_class") or []
    good_fit_row = next((r for r in cls_rows if r.get("class_name") == "Good Fit"), None)

    return {
        "available": True,
        "source_artifact": "docs/phase2/results.json",
        "full_test_rows": full_rows,
        "full_test_good_fit_count": good_fit_full,
        "full_test_good_fit_pct": round(100.0 * good_fit_full / full_rows, 3) if full_rows else None,
        "full_test_label_counts": full_counts,
        "eval_sample_rows": int(ce.get("n_evaluated", 0)),
        "eval_stratified_sample": bool(ce.get("stratified_sample", False)),
        "good_fit_metrics": good_fit_row,
        "ece_10bin": (ce.get("calibration") or {}).get("ece_10bin"),
        "macro_f1": (ce.get("classification") or {}).get("macro_f1_present"),
        "weighted_f1": (ce.get("classification") or {}).get("weighted_f1"),
        "mitigated_by_phase5_candidate": False,
        "explanation": (
            "Severe class imbalance (65/3,534 = 1.8% 'Good Fit' in split_clean/test.csv) "
            "and silver/weak labels cause low Good Fit precision (0.154), recall (0.286), "
            "and F1 (0.200) on the 360-row stratified sample. Inference-time text/feature "
            "mitigations in Phase 5 do NOT fix CrossEncoder classification head imbalance; "
            "remediation requires full-split audit, human-adjudicated labels, and model retraining "
            "or recalibration — explicitly out of scope without modifying models/data."
        ),
        "required_remediation_steps": [
            "Evaluate full 3,534-row test split (--max-ce-rows 0) before setting classification thresholds.",
            "Collect blind, multi-annotator human-adjudicated labels (grades 0-3 and fit tiers) with QWK >= 0.70.",
            "Revisit CrossEncoder loss weighting / focal loss / class-balanced sampling and post-hoc temperature scaling.",
            "Keep ranking scores (final_score, raw_score) strictly separate from calibrated class probabilities.",
        ],
    }
