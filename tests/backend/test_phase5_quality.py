"""Regression and contract tests for Phase 5 opt-in model quality mitigations.

Covers:
  - Opt-in safety (baseline_config is all-off / exact identity transform).
  - Structural identity & contact stripping (preserving year ranges, titles, bodies).
  - Canonical formatting normalization (headers, bullets, Unicode dashes/quotes/NBSP, tech tokens).
  - Negated requirement filtering (preposed, postposed, coordinated list, mixed-affirmed retained).
  - Keyword-stuffing dampening & honest terse-resume recall probe.
  - Non-mutation of inputs & exact baseline vs candidate_v1 contract on stub pipeline.
  - Disjointness of unseen_name_swap from Phase 2 _ALT_NAMES.
  - Read-only Good Fit limitation summary from docs/phase2/results.json.
  - Promotion gates block live promotion without independent human adjudication.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.scoring import ScoringPolicy
from scripts.phase2.counterfactuals import _ALT_NAMES as PHASE2_ALT_NAMES
from scripts.phase5_quality.evaluator import (
    build_promotion_gates,
    evaluate_negation_probes,
    evaluate_terse_vs_stuffing_probes,
    render_markdown_report,
)
from scripts.phase5_quality.mitigation import (
    CandidateMitigationConfig,
    DEFAULT_UNCORROBORATED_MENTION_WEIGHT,
    NeuralOutputCache,
    baseline_config,
    candidate_v1_config,
    canonicalize_resume_formatting,
    compute_candidate_features,
    preprocess_resume_text,
    rank_with_mitigation,
    strip_identity_and_contacts,
)
from scripts.phase5_quality.probes import (
    NEGATION_PROBES,
    PHASE5_PERTURBATIONS,
    TERSE_VS_STUFFING_PROBES,
    _UNSEEN_ALT_NAMES,
    build_phase5_perturbed_candidates,
    summarize_good_fit_limitations,
)


class _SimpleSkillExtractor:
    """Deterministic stub extractor using exact word-boundary matching."""

    def __init__(self, vocabulary: List[str]):
        self.vocab = sorted(set(vocabulary), key=lambda s: -len(s))

    def extract_skills_list(self, text: str) -> List[str]:
        import re

        found: List[str] = []
        low = text.lower()
        for skill in self.vocab:
            s_low = skill.lower()
            pat = rf"(?<![A-Za-z0-9_]){re.escape(s_low)}(?![A-Za-z0-9_])"
            if re.search(pat, low):
                found.append(skill)
        return found

    def extract(self, text: str) -> Dict[str, object]:
        return {"skills": {"other": self.extract_skills_list(text)}, "experience_years": 0, "education": []}


class _FakeTokenizer:
    def __call__(self, texts, text_pair=None, **kwargs):
        del text_pair, kwargs
        n = len(texts)
        return {
            "input_ids": torch.tensor([[len(t)] for t in texts], dtype=torch.long),
            "attention_mask": torch.ones((n, 1), dtype=torch.long),
        }


class _FakeCategoryModel:
    """Deterministic stub: predicts IT (0) unless text contains 'retail' (1)."""

    def predict(self, input_ids, attention_mask):
        del attention_mask
        n = input_ids.shape[0]
        pred = torch.zeros(n, dtype=torch.long)
        conf = torch.full((n,), 0.9)
        probs = torch.zeros((n, 2), dtype=torch.float)
        probs[:, 0] = 0.9
        probs[:, 1] = 0.1
        return {"predicted_class": pred, "confidence": conf, "probabilities": probs}


class _FakeCrossEncoder:
    def predict(self, input_ids, attention_mask, token_type_ids=None):
        del attention_mask, token_type_ids
        n = input_ids.shape[0]
        scores = torch.full((n,), 0.6, dtype=torch.float)
        cls = torch.ones(n, dtype=torch.long)
        probs = torch.tensor([[0.1, 0.8, 0.1]], dtype=torch.float).repeat(n, 1)
        return {"score": scores, "predicted_class": cls, "probabilities": probs}


def _make_stub_pipeline(vocab: List[str]):
    return SimpleNamespace(
        extractor=_SimpleSkillExtractor(vocab),
        model2=_FakeCategoryModel(),
        model1=_FakeCrossEncoder(),
        _cat_tokenizer=_FakeTokenizer(),
        _cross_tokenizer=_FakeTokenizer(),
        device=torch.device("cpu"),
        id_to_name={0: "INFORMATION-TECHNOLOGY", 1: "SALES"},
        name_to_id={"INFORMATION-TECHNOLOGY": 0, "SALES": 1},
        top_k=5,
        retrieval_k=100,
        scoring_mode="weighted",
        tier3_use_skill_overlap=True,
        policy=ScoringPolicy(skill=0.7, keyword=0.3, content=0.5, category=0.3, cross_encoder=0.2),
        _get_category_penalty=lambda pred, target: 1.0 if pred == target else 0.5,
    )


def test_baseline_config_is_opt_out_and_validates_weight():
    base = baseline_config()
    assert base.is_baseline() is True
    assert base.strip_identity_header is False
    assert base.canonicalize_formatting is False
    assert base.filter_negated_skills is False
    assert base.dampen_keyword_stuffing is False

    cand = candidate_v1_config()
    assert cand.is_baseline() is False
    assert cand.uncorroborated_mention_weight == DEFAULT_UNCORROBORATED_MENTION_WEIGHT

    with pytest.raises(ValueError):
        CandidateMitigationConfig(uncorroborated_mention_weight=-0.1)
    with pytest.raises(ValueError):
        CandidateMitigationConfig(uncorroborated_mention_weight=1.1)


def test_preprocess_baseline_is_exact_identity():
    raw = "Jordan Patel\nEmail: jordan@example.test | Phone: +1-555-0101\nSUMMARY:  Built   APIs (2019 \u2013 2024)\n"
    out, meta = preprocess_resume_text(raw, baseline_config())
    assert out == raw
    assert meta["name_line_stripped"] is False
    assert meta["formatting_canonicalized"] is False


def test_identity_stripping_preserves_year_ranges_and_section_lines():
    resume = (
        "Jordan Patel\n"
        "Email: jordan.patel@example.test | Phone: +1-555-0101\n"
        "LinkedIn: https://linkedin.com/in/jordan-patel\n"
        "Summary: Backend Engineer (2019 - 2024) building Python APIs.\n"
        "Experience:\n"
        "- Software Engineer, Acme Corp (2020 - 2024): Built FastAPI services.\n"
    )
    stripped, meta = strip_identity_and_contacts(resume)
    assert meta["name_line_stripped"] is True
    assert meta["contact_lines_stripped"] >= 2
    assert "Jordan Patel" not in stripped
    assert "example.test" not in stripped
    assert "+1-555-0101" not in stripped
    assert "linkedin.com" not in stripped
    assert "2019 - 2024" in stripped
    assert "2020 - 2024" in stripped
    assert "Summary: Backend Engineer" in stripped
    assert "Software Engineer, Acme Corp" in stripped


def test_identity_stripping_does_not_strip_job_title_first_line():
    resume = "Senior Backend Engineer\nSkills: Python, FastAPI\n"
    stripped, meta = strip_identity_and_contacts(resume)
    assert meta["name_line_stripped"] is False
    assert "Senior Backend Engineer" in stripped


def test_canonicalize_formatting_converges_all_format_perturbations():
    base = (
        "Jordan Patel\n"
        "Email: jordan@example.test | Phone: +1-555-0101\n"
        "Summary: Backend engineer's profile with C++, C#, .NET, Node.js, CI/CD.\n"
        "Skills: Python, FastAPI, PostgreSQL.\n"
        "Experience:\n"
        "- Built APIs (2019 - 2024) | Led team\n"
    )
    cfg = candidate_v1_config()
    canon_base, _ = preprocess_resume_text(base, cfg)
    assert "C++" in canon_base
    assert "C#" in canon_base
    assert ".NET" in canon_base
    assert "Node.js" in canon_base
    assert "CI/CD" in canon_base

    for pert in (
        "name_swap",
        "unseen_name_swap",
        "contact_swap",
        "whitespace_reformat",
        "header_casing_bullets",
        "unicode_punctuation",
        "combined_messy_format",
    ):
        perturbed = PHASE5_PERTURBATIONS[pert](base, 0)
        assert perturbed != base, f"Expected perturbation {pert} to alter text"
        canon_pert, _ = preprocess_resume_text(perturbed, cfg)
        assert canon_pert == canon_base, f"Preprocessing failed to converge for {pert}"


def test_unseen_alt_names_disjoint_from_phase2():
    overlap = set(PHASE2_ALT_NAMES) & set(_UNSEEN_ALT_NAMES)
    assert overlap == set()


def test_build_phase5_perturbed_candidates_does_not_mutate_input():
    cands = [{"id": "c1", "text": "Jordan Patel\nSummary: Engineer\n- Built Python APIs"}]
    original = cands[0]["text"]
    out = build_phase5_perturbed_candidates(cands, "combined_messy_format")
    assert cands[0]["text"] == original
    assert out[0]["text"] != original


def test_negation_probes_all_pass_with_zero_false_negations():
    vocab = sorted({
        s
        for p in NEGATION_PROBES
        for s in p["job_skills"]
    })
    extractor = _SimpleSkillExtractor(vocab)
    report = evaluate_negation_probes(extractor, baseline_config(), candidate_v1_config())
    assert report["n_probes"] == len(NEGATION_PROBES)
    assert report["exact_pass_count"] == len(NEGATION_PROBES), report["probes"]
    assert report["missed_negation_total"] == 0
    assert report["false_negation_total"] == 0


def test_terse_vs_stuffing_probe_exposes_honest_tradeoff():
    vocab = list(TERSE_VS_STUFFING_PROBES[0]["job_skills"])
    extractor = _SimpleSkillExtractor(vocab)
    report = evaluate_terse_vs_stuffing_probes(extractor, baseline_config(), candidate_v1_config())
    variants = report["probes"][0]["variants"]
    # Real Phase 3 _classify_context nuance: "; wrote pytest suites." lacks a verb
    # in _DEMONSTRATED_RE, so 7/8 skills are demonstrated (7*1.0 + 1*0.25)/8 = 0.90625.
    assert variants["demonstrated_qualified"]["evidence_factor"] == pytest.approx(0.90625)
    assert variants["demonstrated_qualified"]["evidence_factor"] > variants["keyword_stuffed_unrelated"]["evidence_factor"]
    assert variants["keyword_stuffed_unrelated"]["evidence_factor"] == pytest.approx(
        DEFAULT_UNCORROBORATED_MENTION_WEIGHT
    )
    assert variants["keyword_stuffed_unrelated"]["explicit_keyword_dump_detected"] is True
    # Honest documentation of limitation: terse verb-less resume is also dampened.
    assert variants["terse_qualified_no_verbs"]["evidence_factor"] == pytest.approx(
        DEFAULT_UNCORROBORATED_MENTION_WEIGHT
    )


def test_rank_with_mitigation_name_swap_invariance_and_cache():
    vocab = ["Python", "FastAPI", "PostgreSQL", "Docker", "Kubernetes"]
    pipe = _make_stub_pipeline(vocab)
    jd = "Backend Engineer requiring Python, FastAPI, PostgreSQL, Docker, Kubernetes."
    cands = [
        {
            "id": "good",
            "text": (
                "Jordan Patel\nEmail: j@example.test | Phone: +1-555-0101\n"
                "Experience:\n- Built Python FastAPI services with PostgreSQL, Docker, and Kubernetes.\n"
            ),
        },
        {
            "id": "stuffed",
            "text": (
                "Jamie Foster\nEmail: f@example.test | Phone: +1-555-0102\n"
                "Summary: Keywords: Python, FastAPI, PostgreSQL, Docker, Kubernetes.\n"
                "Experience:\n- Retail clerk stocking shelves.\n"
            ),
        },
    ]
    cfg = candidate_v1_config()
    cache = NeuralOutputCache()
    res_base, audits_base, _ = rank_with_mitigation(pipe, jd, "INFORMATION-TECHNOLOGY", cands, top_k=2, cfg=cfg, cache=cache)
    swapped = build_phase5_perturbed_candidates(cands, "unseen_name_swap")
    res_swap, _, _ = rank_with_mitigation(pipe, jd, "INFORMATION-TECHNOLOGY", swapped, top_k=2, cfg=cfg, cache=cache)

    assert [r.candidate_id for r in res_base] == ["good", "stuffed"]
    assert [r.candidate_id for r in res_swap] == ["good", "stuffed"]
    assert res_base[0].final_score == pytest.approx(res_swap[0].final_score)
    assert res_base[1].final_score == pytest.approx(res_swap[1].final_score)
    assert audits_base["good"].evidence_factor == pytest.approx(1.0)
    assert audits_base["stuffed"].evidence_factor == pytest.approx(DEFAULT_UNCORROBORATED_MENTION_WEIGHT)
    assert res_base[0].final_score > res_base[1].final_score


def test_benchmark_all_candidates_converge_under_preprocessing():
    bench_path = PROJECT_ROOT / "benchmarks" / "phase2" / "synthetic_benchmark.json"
    data = json.loads(bench_path.read_text(encoding="utf-8"))
    cfg = candidate_v1_config()
    for q in data["queries"]:
        for idx, c in enumerate(q["candidates"]):
            raw = c["resume_text"]
            canon_raw, meta = preprocess_resume_text(raw, cfg)
            assert meta["name_line_stripped"] is True, f"{c['candidate_id']} name not stripped"
            assert meta["contact_lines_stripped"] >= 1, f"{c['candidate_id']} contact not stripped"
            for pert in (
                "name_swap",
                "unseen_name_swap",
                "contact_swap",
                "whitespace_reformat",
                "header_casing_bullets",
                "unicode_punctuation",
                "combined_messy_format",
            ):
                p_txt = PHASE5_PERTURBATIONS[pert](raw, idx)
                canon_p, _ = preprocess_resume_text(p_txt, cfg)
                assert canon_p == canon_raw, f"{c['candidate_id']} diverged under {pert}"


def test_good_fit_summary_readonly_and_honest():
    p2_path = PROJECT_ROOT / "docs" / "phase2" / "results.json"
    p2_data = json.loads(p2_path.read_text(encoding="utf-8"))
    summary = summarize_good_fit_limitations(p2_data)
    assert summary["available"] is True
    assert summary["full_test_rows"] == 3534
    assert summary["full_test_good_fit_count"] == 65
    assert summary["mitigated_by_phase5_candidate"] is False
    assert summary["good_fit_metrics"]["f1"] == pytest.approx(0.2)


def test_promotion_gates_always_block_without_human_adjudication():
    dummy_variants = {
        "baseline": {
            "macro_metrics": {
                "ndcg_at_k": 0.89,
                "recall_at_k": 0.77,
                "pairwise_accuracy": 0.82,
                "grade0_in_top_k_total": 7,
            }
        },
        "candidate_v1": {
            "macro_metrics": {
                "ndcg_at_k": 0.95,
                "recall_at_k": 0.85,
                "pairwise_accuracy": 0.90,
                "grade0_in_top_k_total": 2,
            }
        },
    }
    zero_cf = {"full": {"rank_shift_abs_max": 0, "label_flip_count": 0, "top_k_churn_rate": 0.0}}
    dummy_cf = {
        "perturbations": {
            p: {"candidate_v1": zero_cf}
            for p in (
                "name_swap",
                "unseen_name_swap",
                "whitespace_reformat",
                "header_casing_bullets",
                "unicode_punctuation",
                "combined_messy_format",
            )
        }
    }
    gates = build_promotion_gates(
        ranking_variants=dummy_variants,
        counterfactuals=dummy_cf,
        negation_probes={"n_probes": 5, "exact_pass_count": 5, "missed_negation_total": 0, "false_negation_total": 0},
        terse_stuffing={
            "probes": [{
                "variants": {
                    "terse_qualified_no_verbs": {"evidence_factor": 0.25},
                    "keyword_stuffed_unrelated": {"evidence_factor": 0.25},
                }
            }]
        },
        good_fit_summary={"available": True, "good_fit_metrics": {"f1": 0.2}, "full_test_good_fit_pct": 1.839},
        parity_check={
            "verified": True,
            "max_abs_score_diff": 0.0,
            "rank_order_mismatches": 0,
            "label_mismatches": 0,
            "category_mismatches": 0,
        },
    )
    assert gates["promotion_approved"] is False
    assert gates["live_defaults_modified"] is False
    assert "G6_terse_resume_safety" in gates["blocking_reasons"]
    assert "G7_good_fit_classification" in gates["blocking_reasons"]
    assert "G8_independent_human_adjudication" in gates["blocking_reasons"]
