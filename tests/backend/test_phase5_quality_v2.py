"""Regression and contract tests for Phase 5 opt-in quality v2 mitigations.

Covers:
  - Opt-in safety: v2 baseline config is all-off and exact identity.
  - Domain-agnostic corroboration: Experience/Projects bullets with non-IT verbs
    or verb-less narrative lines are corroborated without IT-verb dependency.
  - Conservative terse-resume preservation: short structured resumes are NOT
    dampened to 0.25 alongside unrelated keyword dumps (with & without explicit
    Keywords header).
  - Honest residual edge case: sparse skills-only resume with no experience
    section and no dump header is conservatively preserved (0.75).
  - General non-hardcoded JD-guided extraction augmentation: catches unseen
    mixed-case tokens, acronyms, symbol tokens, and grammar-listed items while
    rejecting generic English prose filler.
  - Separation of extraction coverage misses from negation accuracy (on real
    empty/partial extractors).
  - Independent v2 negation probes & terse-vs-stuffing probes.
  - Formatting/name-swap convergence on both v2 independent queries and
    Phase 2 synthetic benchmark candidates.
  - Safety/promotion gates always preserve pending human approval.
"""

from __future__ import annotations

import json
import re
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
from scripts.phase5_quality.evaluator_v2 import (
    build_v2_safety_gates,
    evaluate_negation_probes_separated,
    evaluate_terse_vs_stuffing_v2,
)
from scripts.phase5_quality.mitigation import NeuralOutputCache
from scripts.phase5_quality.mitigation_v2 import (
    CandidateMitigationV2Config,
    DEFAULT_V2_TERSE_PRESERVED_WEIGHT,
    DEFAULT_V2_UNCORROBORATED_WEIGHT,
    augment_skills_with_jd_terms,
    candidate_v2_config,
    compute_candidate_features_v2,
    extract_jd_augmented_terms,
    parse_resume_sections,
    preprocess_resume_text_v2,
    rank_with_mitigation_v2,
    v2_baseline_config,
    v2_context_only_config,
    v2_extraction_only_config,
)
from scripts.phase5_quality.probes import NEGATION_PROBES, PHASE5_PERTURBATIONS, TERSE_VS_STUFFING_PROBES
from scripts.phase5_quality.probes_v2 import (
    V2_INDEPENDENT_QUERIES,
    V2_NEGATION_PROBES,
    V2_TERSE_VS_STUFFING_PROBES,
)


class _PartialSkillExtractor:
    """Stub extractor simulating SkillTrie with deliberate vocabulary gaps."""

    def __init__(self, vocabulary: List[str]):
        self.vocab = sorted(set(vocabulary), key=lambda s: -len(s))

    def extract_skills_list(self, text: str) -> List[str]:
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


class _FakeCatModel:
    def predict(self, input_ids, attention_mask):
        del attention_mask
        n = input_ids.shape[0]
        pred = torch.zeros(n, dtype=torch.long)
        conf = torch.full((n,), 0.9)
        probs = torch.zeros((n, 2), dtype=torch.float)
        probs[:, 0] = 0.9
        probs[:, 1] = 0.1
        return {"predicted_class": pred, "confidence": conf, "probabilities": probs}


class _FakeCE:
    def predict(self, input_ids, attention_mask, token_type_ids=None):
        del attention_mask, token_type_ids
        n = input_ids.shape[0]
        return {
            "score": torch.full((n,), 0.6, dtype=torch.float),
            "predicted_class": torch.ones(n, dtype=torch.long),
            "probabilities": torch.tensor([[0.1, 0.8, 0.1]], dtype=torch.float).repeat(n, 1),
        }


def _make_stub_pipeline(vocab: List[str], category: str = "ENGINEERING"):
    return SimpleNamespace(
        extractor=_PartialSkillExtractor(vocab),
        model2=_FakeCatModel(),
        model1=_FakeCE(),
        _cat_tokenizer=_FakeTokenizer(),
        _cross_tokenizer=_FakeTokenizer(),
        device=torch.device("cpu"),
        id_to_name={0: category, 1: "SALES"},
        name_to_id={category: 0, "SALES": 1},
        top_k=5,
        retrieval_k=100,
        scoring_mode="weighted",
        tier3_use_skill_overlap=True,
        policy=ScoringPolicy(skill=0.7, keyword=0.3, content=0.5, category=0.3, cross_encoder=0.2),
        _get_category_penalty=lambda pred, target: 1.0 if pred == target else 0.5,
    )


def test_v2_baseline_is_opt_out_and_validates_weights():
    base = v2_baseline_config()
    assert base.is_baseline() is True
    raw = "Maya Lee\nEmail: maya@example.test\nSUMMARY:   Worked   with AlphaTool (2020 \u2013 2024)\n"
    out, meta = preprocess_resume_text_v2(raw, base)
    assert out == raw
    assert meta["name_line_stripped"] is False

    cand = candidate_v2_config()
    assert cand.is_baseline() is False
    assert cand.uncorroborated_mention_weight == DEFAULT_V2_UNCORROBORATED_WEIGHT
    assert cand.terse_preserved_weight == DEFAULT_V2_TERSE_PRESERVED_WEIGHT

    assert v2_context_only_config().enable_jd_guided_extraction is False
    assert v2_extraction_only_config().enable_domain_agnostic_corroboration is False

    with pytest.raises(ValueError):
        CandidateMitigationV2Config(terse_preserved_weight=0.2, uncorroborated_mention_weight=0.5)
    with pytest.raises(ValueError):
        CandidateMitigationV2Config(terse_preserved_weight=1.2)


def test_jd_guided_extraction_is_general_and_rejects_prose_filler():
    jd = (
        "Platform Reliability Lead. Strong communication and collaboration skills. "
        "Requiring NovaTrace, KestrelDB, C++, .NET, CI/CD, SOC-2, and ZephyrGrid. "
        "Must have 5+ years experience in a fast-moving environment."
    )
    added = extract_jd_augmented_terms(jd, existing_skills=[])
    low = {t.casefold() for t in added}
    for expected in ("novatrace", "kestreldb", "c++", ".net", "ci/cd", "soc-2", "zephyrgrid"):
        assert expected in low, f"Missing expected augmented term {expected} in {added}"
    for rejected in ("strong", "communication", "collaboration", "skills", "environment", "years", "platform"):
        assert rejected not in low, f"Unexpected prose filler {rejected} in {added}"


def test_compound_skill_overlap_suppressed_generically():
    # Hyphenated codes (incl. 5-digit suffix), ampersand tokens, and multi-word acronyms
    # must NOT emit duplicate component fragments.
    jd_compounds = (
        "Compliance & Quality Lead. Manage ISO-27001, ISO-9001, SOC-2, SHRM-CP, and PCI-DSS. "
        "Requiring Minitab, GD&T, FP&A, and SAP QM."
    )
    added = extract_jd_augmented_terms(jd_compounds, existing_skills=[])
    low = {t.casefold() for t in added}
    for expected in ("iso-27001", "iso-9001", "soc-2", "shrm-cp", "pci-dss", "minitab", "gd&t", "fp&a", "sap qm"):
        assert expected in low, f"Missing compound term {expected} in {added}"
    for dup_frag in ("iso", "soc", "shrm", "cp", "pci", "dss", "gd", "fp", "sap", "qm"):
        assert dup_frag not in low, f"Unexpected duplicate fragment {dup_frag} in {added}"

    # Existing multi-word/compound skills must suppress sub-token duplicates and slash overlaps.
    jd_existing = (
        "Backend Engineer working on high-throughput REST API, SAP ERP, PL/pgSQL, "
        "and flux/variance analysis. Requiring FastAPI."
    )
    added_existing = extract_jd_augmented_terms(
        jd_existing,
        existing_skills=["REST API", "SAP ERP", "PL/pgSQL", "Flux", "Variance Analysis"],
    )
    assert [t.casefold() for t in added_existing] == ["fastapi"], added_existing

    # Standalone acronym occurring OUTSIDE a hyphenated compound is still retained in JD,
    # and compound-aware resume matching does not match bare acronym strictly inside SOC-2.
    jd_both = "SOC Analyst Lead requiring SOC-2 audit readiness."
    added_both = extract_jd_augmented_terms(jd_both, existing_skills=[])
    assert {t.casefold() for t in added_both} == {"soc", "soc-2"}, added_both
    _, _, _, added_res = augment_skills_with_jd_terms(
        jd_text=jd_both,
        base_jd_skills=[],
        resume_text="Experience: Assisted with SOC-2 readiness assessments.",
        base_resume_skills=[],
    )
    assert [t.casefold() for t in added_res] == ["soc-2"], added_res

    # Existing bare SOC with hyphenated SOC-2 in JD does not emit duplicate SOC.
    added_with_base_soc = extract_jd_augmented_terms("Compliance Lead requiring SOC-2.", existing_skills=["SOC"])
    assert [t.casefold() for t in added_with_base_soc] == ["soc-2"], added_with_base_soc


def test_domain_agnostic_corroboration_without_it_verbs():
    jd = "Senior Compliance Counsel requiring GDPR, OneTrust, and SOC-2."
    resume = (
        "Summary: Privacy Counsel with 6 years in regulated markets.\n"
        "Skills: GDPR, OneTrust, SOC-2.\n"
        "Experience:\n"
        "- Counsel, Meridian Law (2020 - 2025): GDPR program governance, OneTrust workflows, SOC-2 external audits.\n"
    )
    extractor = _PartialSkillExtractor(["GDPR"])
    feat, audit = compute_candidate_features_v2(
        resume_text=resume,
        resume_skills=extractor.extract_skills_list(resume),
        job_description=jd,
        job_skills=extractor.extract_skills_list(jd),
        extractor=extractor,
        cfg=candidate_v2_config(),
    )
    assert audit.evidence_factor == pytest.approx(1.0)
    assert audit.evidence_tier == "demonstrated"
    assert set(s.casefold() for s in feat.matched_skills) == {"gdpr", "onetrust", "soc-2"}


def test_terse_vs_stuffing_v2_separates_terse_from_keyword_dumps():
    extractor = _PartialSkillExtractor(["Python", "SQL"])
    for suite in (TERSE_VS_STUFFING_PROBES, V2_TERSE_VS_STUFFING_PROBES):
        report = evaluate_terse_vs_stuffing_v2(extractor, suite)
        for probe in report["probes"]:
            vr = probe["variants"]
            demo_key = next(k for k in vr if k.startswith("demonstrated"))
            assert vr[demo_key]["v2_evidence_factor"] >= 0.9, (probe["probe_id"], vr[demo_key])
            assert vr["terse_qualified_no_verbs"]["v2_evidence_factor"] >= (
                DEFAULT_V2_TERSE_PRESERVED_WEIGHT - 1e-6
            ), (probe["probe_id"], vr["terse_qualified_no_verbs"])
            assert vr["terse_qualified_no_verbs"]["v2_evidence_factor"] < 1.0 or (
                vr["terse_qualified_no_verbs"]["v2_evidence_tier"] == "demonstrated"
            )
            for dump_key in vr:
                if dump_key.startswith("keyword_stuffed"):
                    assert vr[dump_key]["v2_evidence_factor"] == pytest.approx(
                        DEFAULT_V2_UNCORROBORATED_WEIGHT
                    ), (probe["probe_id"], dump_key, vr[dump_key])
                    assert vr["terse_qualified_no_verbs"]["v2_evidence_factor"] > vr[dump_key]["v2_evidence_factor"]

    # Check honest residual edge cases explicitly.
    edge_probe = next(p for p in V2_TERSE_VS_STUFFING_PROBES if p["probe_id"] == "v2_ts_software_edge_cases")
    edge_report = evaluate_terse_vs_stuffing_v2(extractor, [edge_probe])["probes"][0]["variants"]
    assert edge_report["career_changer_projects"]["v2_evidence_factor"] == pytest.approx(1.0)
    assert edge_report["sparse_skills_only_no_exp"]["v2_evidence_factor"] == pytest.approx(
        DEFAULT_V2_TERSE_PRESERVED_WEIGHT
    )


def test_negation_evaluation_separates_extraction_coverage_from_negation_accuracy():
    # Extractor deliberately misses FastAPI, Excel, VaultMesh, etc.
    partial = _PartialSkillExtractor(["Python", "SQL", "PostgreSQL", "Docker", "Kubernetes", "Redis"])
    r_base = evaluate_negation_probes_separated(partial, NEGATION_PROBES, "v1_skilltrie")
    # Missing FastAPI/Excel MUST be counted as extraction coverage misses, NOT false negations!
    assert r_base["extraction_coverage_misses_total"] > 0
    assert r_base["false_negation_total"] == 0
    assert r_base["missed_negation_total"] == 0
    assert r_base["negation_exact_pass_count"] == len(NEGATION_PROBES)
    assert r_base["end_to_end_exact_pass_count"] < len(NEGATION_PROBES)

    # With general JD-guided v2 augmentation, coverage misses drop to 0 with 0 missed/false negations!
    r_v1_aug = evaluate_negation_probes_separated(partial, NEGATION_PROBES, "v2_jd_augmented")
    assert r_v1_aug["extraction_coverage_misses_total"] == 0
    assert r_v1_aug["negation_exact_pass_count"] == len(NEGATION_PROBES)
    assert r_v1_aug["end_to_end_exact_pass_count"] == len(NEGATION_PROBES), r_v1_aug["probes"]

    r_v2_aug = evaluate_negation_probes_separated(partial, V2_NEGATION_PROBES, "v2_jd_augmented")
    assert r_v2_aug["extraction_coverage_misses_total"] == 0
    assert r_v2_aug["missed_negation_total"] == 0
    assert r_v2_aug["false_negation_total"] == 0
    assert r_v2_aug["negation_exact_pass_count"] == len(V2_NEGATION_PROBES), r_v2_aug["probes"]
    assert r_v2_aug["end_to_end_exact_pass_count"] == len(V2_NEGATION_PROBES), r_v2_aug["probes"]


def test_parse_resume_sections_tracks_inline_and_block_headers():
    text = (
        "Alex Rivera\n"
        "Summary: Engineer\n"
        "Skills: Alpha, Beta\n"
        "Experience:\n"
        "- Role, Corp (2021 - 2024): Applied Alpha.\n"
        "Projects:\n"
        "- Tooling Lab: Built Beta.\n"
        "Notes: No Gamma.\n"
    )
    secs = {ln["text"].strip(): ln["section"] for ln in parse_resume_sections(text) if ln["text"].strip()}
    assert secs["Alex Rivera"] == "header"
    assert secs["Summary: Engineer"] == "summary"
    assert secs["Skills: Alpha, Beta"] == "skills"
    assert secs["- Role, Corp (2021 - 2024): Applied Alpha."] == "experience"
    assert secs["- Tooling Lab: Built Beta."] == "projects"
    assert secs["Notes: No Gamma."] == "summary"


def test_v2_independent_queries_are_disjoint_from_phase2_benchmark():
    p2 = json.loads((PROJECT_ROOT / "benchmarks" / "phase2" / "synthetic_benchmark.json").read_text(encoding="utf-8"))
    p2_qids = {q["query_id"] for q in p2["queries"]}
    p2_cids = {c["candidate_id"] for q in p2["queries"] for c in q["candidates"]}
    v2_qids = {q["query_id"] for q in V2_INDEPENDENT_QUERIES}
    v2_cids = {c["candidate_id"] for q in V2_INDEPENDENT_QUERIES for c in q["candidates"]}
    assert p2_qids & v2_qids == set()
    assert p2_cids & v2_cids == set()


def test_v2_rank_stub_name_and_format_invariance():
    q = V2_INDEPENDENT_QUERIES[0]
    pipe = _make_stub_pipeline(["AutoCAD"], category=q["job_category"])
    cands = [{"id": c["candidate_id"], "text": c["resume_text"]} for c in q["candidates"]]
    cfg = candidate_v2_config()
    cache = NeuralOutputCache()

    base_res, base_audits, _ = rank_with_mitigation_v2(pipe, q["job_description"], q["job_category"], cands, top_k=8, cfg=cfg, cache=cache)
    assert base_audits["v2_eq_01"].evidence_factor == pytest.approx(1.0)
    assert base_audits["v2_eq_02"].evidence_factor == pytest.approx(DEFAULT_V2_TERSE_PRESERVED_WEIGHT)
    assert base_audits["v2_eq_07"].evidence_factor == pytest.approx(DEFAULT_V2_UNCORROBORATED_WEIGHT)

    for pert in ("unseen_name_swap", "header_casing_bullets", "unicode_punctuation", "combined_messy_format"):
        pert_cands = [{"id": c["id"], "text": PHASE5_PERTURBATIONS[pert](c["text"], i)} for i, c in enumerate(cands)]
        pert_res, _, _ = rank_with_mitigation_v2(pipe, q["job_description"], q["job_category"], pert_cands, top_k=8, cfg=cfg, cache=cache)
        assert [r.candidate_id for r in pert_res] == [r.candidate_id for r in base_res]
        for a, b in zip(base_res, pert_res):
            assert a.final_score == pytest.approx(b.final_score)


def test_v2_safety_gates_preserve_pending_human_approval():
    dummy_m = {"macro_metrics": {"ndcg_at_k": 0.9, "recall_at_k": 0.8, "pairwise_accuracy": 0.85, "grade0_in_top_k_total": 4}}
    zero_cf = {"full": {"rank_shift_abs_max": 0, "label_flip_count": 0, "top_k_churn_rate": 0.0}}
    dummy_cf = {
        "perturbations": {
            p: {"candidate_v2": zero_cf}
            for p in (
                "name_swap", "unseen_name_swap", "whitespace_reformat",
                "header_casing_bullets", "unicode_punctuation", "combined_messy_format",
            )
        }
    }
    dummy_neg = {
        "n_probes": 5, "negation_exact_pass_count": 5, "missed_negation_total": 0,
        "false_negation_total": 0, "extraction_coverage_misses_total": 0,
        "extraction_hit_total": 10, "extraction_expected_total": 10,
    }
    dummy_ts = {
        "probes": [{
            "probe_id": "p",
            "variants": {
                "terse_qualified_no_verbs": {"v2_evidence_factor": 0.75},
                "keyword_stuffed_unrelated": {"v2_evidence_factor": 0.25},
            },
        }]
    }
    gates = build_v2_safety_gates(
        benchmark_variants={"baseline": dummy_m, "candidate_v2": dummy_m},
        independent_variants={"baseline": dummy_m, "candidate_v2": dummy_m},
        benchmark_deltas_vs_base={"n_regressed_ndcg": 0, "max_ndcg_regression": 0.0, "regressed_queries": []},
        counterfactuals=dummy_cf,
        negation_v1_probes_aug=dummy_neg,
        negation_v2_probes_aug=dummy_neg,
        terse_stuffing_v1=dummy_ts,
        terse_stuffing_v2=dummy_ts,
        good_fit_summary={"available": True, "good_fit_metrics": {"f1": 0.2}, "full_test_good_fit_pct": 1.839},
        parity_check={"verified": True, "max_abs_score_diff": 0.0, "rank_order_mismatches": 0, "label_mismatches": 0, "category_mismatches": 0},
    )
    assert gates["promotion_approved"] is False
    assert gates["live_defaults_modified"] is False
    assert gates["pending_human_approval_preserved"] is True
    assert "G6_terse_resume_safety" not in gates["blocking_reasons"]
    assert "G7_good_fit_classification" in gates["blocking_reasons"]
    assert "G8_independent_human_adjudication" in gates["blocking_reasons"]
