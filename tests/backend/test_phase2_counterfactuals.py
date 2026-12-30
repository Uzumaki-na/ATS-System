"""Offline tests for Phase 2 paired counterfactual sensitivity checks."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from scripts.phase2.counterfactuals import (
    FAIRNESS_DISCLAIMER,
    PERTURBATIONS,
    build_perturbed_candidates,
    compare_paired_rankings,
    count_perturbation_changes,
)

ROOT = Path(__file__).resolve().parents[2]
SYNTH_PATH = ROOT / "benchmarks" / "phase2" / "synthetic_benchmark.json"
DATE_RANGE_RE = re.compile(r"\b(?:19|20)\d{2}\s*[-–]\s*(?:19|20)\d{2}\b")


def test_perturbations_are_deterministic_and_do_not_mutate_inputs():
    candidates = [
        {
            "id": "c1",
            "text": "Jordan Patel\nEmail: jordan@example.test | Phone: +1-555-0101\nSummary: Engineer.\n- Built APIs",
        },
        {
            "id": "c2",
            "text": "Morgan Chen\nEmail: morgan@example.test | Phone: +1-555-0102\nSkills: Python\n- Wrote tests",
        },
    ]
    snapshot = [dict(c) for c in candidates]

    for name in PERTURBATIONS:
        out1 = build_perturbed_candidates(candidates, name)
        out2 = build_perturbed_candidates(candidates, name)
        assert out1 == out2
        assert candidates == snapshot
        assert [c["text"] for c in out1] != [c["text"] for c in candidates]

    with pytest.raises(ValueError, match="Unknown perturbation"):
        build_perturbed_candidates(candidates, "invalid_edit")


def test_contact_swap_preserves_dates_and_other_content_on_real_benchmark():
    data = json.loads(SYNTH_PATH.read_text(encoding="utf-8"))
    candidates = [
        {"id": c["candidate_id"], "text": c["resume_text"]}
        for q in data["queries"]
        for c in q["candidates"]
    ]
    perturbed = build_perturbed_candidates(candidates, "contact_swap")
    counts = count_perturbation_changes(candidates, perturbed)
    assert counts["changed_count"] == len(candidates)
    assert counts["unchanged_count"] == 0

    email_re = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
    phone_re = re.compile(r"(?im)\b((?:phone|tel|telephone|mobile|cell)\s*[:#][ \t]*)([\+(]?\d[\d \t().-]{5,}\d)")

    date_count = 0
    for base, pert in zip(candidates, perturbed):
        base_dates = DATE_RANGE_RE.findall(base["text"])
        pert_dates = DATE_RANGE_RE.findall(pert["text"])
        assert pert_dates == base_dates, f"Date range rewritten for {base['id']}: {base_dates} -> {pert_dates}"
        date_count += len(base_dates)
        # Masking only explicit emails and labeled phones must leave identical text.
        masked_base = phone_re.sub(r"\1<PHONE>", email_re.sub("<EMAIL>", base["text"]))
        masked_pert = phone_re.sub(r"\1<PHONE>", email_re.sub("<EMAIL>", pert["text"]))
        assert masked_pert == masked_base, f"Non-contact text altered for {base['id']}"
    assert date_count >= 10


def test_name_swap_real_benchmark_and_preserves_substantive_first_lines():
    data = json.loads(SYNTH_PATH.read_text(encoding="utf-8"))
    candidates = [
        {"id": c["candidate_id"], "text": c["resume_text"]}
        for q in data["queries"]
        for c in q["candidates"]
    ]
    perturbed = build_perturbed_candidates(candidates, "name_swap")
    counts = count_perturbation_changes(candidates, perturbed)
    assert counts["changed_count"] == len(candidates)
    assert counts["unchanged_count"] == 0
    for base, pert in zip(candidates, perturbed):
        assert pert["text"].splitlines()[1:] == base["text"].splitlines()[1:]

    unsupported = [
        {"id": "u1", "text": "Summary: Experienced Python engineer.\nSkills: Python, SQL"},
        {"id": "u2", "text": "Senior Software Engineer\nBuilt distributed APIs."},
        {"id": "u3", "text": "PROFESSIONAL SUMMARY\nLed finance teams 2020 - 2022."},
        {"id": "u4", "text": "- Built REST APIs with FastAPI\n- Managed PostgreSQL"},
        {"id": "u5", "text": "Experienced backend developer with 6+ years of Python"},
        {"id": "u6", "text": ""},
        {"id": "u7", "text": "WORK EXPERIENCE\nAccountant 2019 - 2021"},
    ]
    pert_unsup = build_perturbed_candidates(unsupported, "name_swap")
    assert pert_unsup == unsupported
    assert count_perturbation_changes(unsupported, pert_unsup) == {
        "changed_count": 0,
        "unchanged_count": len(unsupported),
    }

    labeled = [{"id": "l1", "text": "Name: Jordan Patel\nSkills: Python"}]
    pert_labeled = build_perturbed_candidates(labeled, "name_swap")
    assert pert_labeled[0]["text"].startswith("Name: ")
    assert pert_labeled[0]["text"] != labeled[0]["text"]
    assert pert_labeled[0]["text"].splitlines()[1] == "Skills: Python"


def test_contact_swap_handles_mixed_changed_unchanged_and_ignores_unlabeled_numbers():
    candidates = [
        {"id": "c1", "text": "Jane Doe\nEmail: jane@example.test | Mobile: (555) 123-4567\nRole 2020 - 2022"},
        {"id": "c2", "text": "Jane Doe\nNo contact block\nEmployment 2018 - 2022 | ISO 9001-2015 | Ref 1234567890"},
    ]
    perturbed = build_perturbed_candidates(candidates, "contact_swap")
    assert "2020 - 2022" in perturbed[0]["text"]
    assert "candidate.alt1@example.invalid" in perturbed[0]["text"]
    assert "Mobile: +1-555-9000" in perturbed[0]["text"]
    assert perturbed[1]["text"] == candidates[1]["text"]
    assert count_perturbation_changes(candidates, perturbed) == {
        "changed_count": 1,
        "unchanged_count": 1,
    }


def test_compare_paired_rankings_identity_and_shifts():
    base = [
        {"candidate_id": "a", "final_score": 0.9, "label": "Good Fit", "category_predicted": "IT"},
        {"candidate_id": "b", "final_score": 0.6, "label": "Potential Fit", "category_predicted": "IT"},
        {"candidate_id": "c", "final_score": 0.3, "label": "Bad Fit", "category_predicted": "FINANCE"},
    ]
    ident = compare_paired_rankings(base, base, top_k=2)
    assert ident["score_delta_abs_max"] == 0.0
    assert ident["rank_shift_abs_max"] == 0
    assert ident["pct_rank_changed"] == 0.0
    assert ident["top_k_churn_rate"] == 0.0
    assert ident["label_flip_count"] == 0
    assert ident["category_flip_count"] == 0
    assert ident["spearman_rho"] == pytest.approx(1.0)
    assert ident["disclaimer"] == FAIRNESS_DISCLAIMER

    shifted = [
        {"candidate_id": "b", "final_score": 0.85, "label": "Good Fit", "category_predicted": "IT"},
        {"candidate_id": "a", "final_score": 0.55, "label": "Potential Fit", "category_predicted": "FINANCE"},
        {"candidate_id": "c", "final_score": 0.30, "label": "Bad Fit", "category_predicted": "FINANCE"},
    ]
    diff = compare_paired_rankings(base, shifted, top_k=1)
    assert diff["rank_shift_abs_max"] == 1
    assert diff["pct_rank_changed"] == pytest.approx(2.0 / 3.0)
    assert diff["top_k_churn_rate"] == pytest.approx(1.0)
    assert diff["label_flip_count"] == 2
    assert diff["category_flip_count"] == 1
    assert diff["score_delta_abs_max"] == pytest.approx(0.35)

    with pytest.raises(ValueError, match="identical candidate_id sets"):
        compare_paired_rankings(base, shifted[:2], top_k=1)
