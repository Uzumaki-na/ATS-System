"""Ranking contracts that can run without checkpoints or external services."""

import pytest

from pipeline.scoring import JobFeatures, ScoringPolicy, category_factor


def test_jaccard_and_coverage_do_not_conflate_extra_skills():
    job = JobFeatures("Python SQL", ["Python", "SQL", "sql", "  "])
    exact = job.compare("Python SQL", ["python", "sql"])
    more = job.compare("Python SQL", ["python", "sql", "Git", "Docker", "Git"])
    partial = job.compare("Python", ["Python"])
    assert exact.skill_overlap == 1
    assert more.skill_overlap == 0.5
    assert more.skill_coverage == exact.skill_coverage == 1
    assert partial.skill_coverage == 0.5
    assert partial.matched_skills == ["Python"]
    assert [s.lower() for s in partial.unmatched_skills] == ["sql"]

    policy = ScoringPolicy.from_config({})
    assert policy.retrieval_score(more, "weighted") == pytest.approx(0.65)
    assert policy.retrieval_score(more, "coverage") == pytest.approx(1)
    assert policy.retrieval_score(partial, "coverage") == pytest.approx(0.5)


def test_no_extracted_job_skills_are_unknown_and_coverage_falls_back_to_keywords():
    features = JobFeatures("Engineer", []).compare("Systems engineer", ["SQL"])
    policy = ScoringPolicy.from_config({})
    assert features.skill_coverage is None
    assert features.skill_overlap == 0
    assert policy.retrieval_score(features, "weighted") == pytest.approx(0.15)
    assert policy.retrieval_score(features, "coverage") == pytest.approx(0.5)
    assert policy.explain(features, 1, 0, "coverage").total == pytest.approx(0.55)


def test_disabled_skill_scoring_only_uses_keywords_for_content():
    policy = ScoringPolicy.from_config({"tier3": {"use_skill_overlap": False}})
    features = JobFeatures("Java developer", []).compare("Java", [])
    assert policy.retrieval_score(features, "weighted") == 0.5
    assert policy.retrieval_score(features, "coverage") == 0.5


@pytest.mark.parametrize("mode,expected", [
    ("weighted", 0.5 * (0.7 * 0.5 + 0.3) + 0.3 * 0.85 + 0.2 * 0.4),
    ("coverage", 0.5 + 0.3 * 0.85 + 0.2 * 0.4),
    ("legacy", 0.4 * 0.85),
])
def test_score_decomposition_uses_actual_inputs(mode, expected):
    features = JobFeatures("Python", ["Python"]).compare("Python", ["Python", "Git"])
    score = ScoringPolicy.from_config({}).explain(features, 0.85, 0.4, mode)
    assert score.mode == mode
    assert score.total == pytest.approx(expected)
    assert all(c.contribution == pytest.approx(c.value * c.weight) for c in score.components)
    if mode != "legacy":
        assert sum(c.weight for c in score.components) == pytest.approx(1)
    assert score.components[-1].value == 0.4


@pytest.mark.parametrize("config", [
    {"tier3": {"skill_weight": -0.1, "keyword_weight": 1.1}},
    {"scoring": {"weights": {"content_overlap": 0.8}}},
    {"scoring": {"weights": {"cross_encoder": float("nan")}}},
])
def test_bad_weights_fail_before_inference(config):
    with pytest.raises(ValueError, match="weights"):
        ScoringPolicy.from_config(config)


def test_zero_category_factor_is_preserved_in_either_direction():
    assert category_factor("A", "B", {"B,A": 0.0}, 0.5) == 0.0
    assert category_factor("B", "A", {"B,A": 0.0}, 0.5) == 0.0
    assert category_factor("A", "A", {}, 0.5) == 1
    assert category_factor("A", "C", {}, 0.5) == 0.5


@pytest.fixture
def ranked_pipeline(monkeypatch):
    """Use real extraction orchestration, blend and ordering with controlled model heads."""
    from types import SimpleNamespace

    import torch
    import pipeline.inference as inference

    pipeline = inference.TriadRankPipeline.__new__(inference.TriadRankPipeline)
    pipeline.top_k = 2
    pipeline.retrieval_k = 2
    pipeline.scoring_mode = "weighted"
    pipeline.policy = ScoringPolicy.from_config({})
    pipeline.device = "cpu"
    pipeline.tier3_use_skill_overlap = True
    pipeline.name_to_id = {"ENGINEERING": 0, "FINANCE": 1}
    pipeline.id_to_name = {v: k for k, v in pipeline.name_to_id.items()}
    pipeline.category_similarity = {}
    pipeline.category_penalty = 0.5
    pipeline.extractor = SimpleNamespace(
        extract_skills_list=lambda jd: ["Python"],
        extract=lambda text: {"skills": {"tools": [name for name in ("Python", "Excel") if name in text]}},
    )
    pipeline._cat_tokenizer = lambda texts, **_: {
        "input_ids": torch.tensor([int("SQL" not in text) for text in texts]),
        "attention_mask": torch.ones(len(texts)),
    }
    pipeline.model2 = SimpleNamespace(predict=lambda ids, mask: {
        "predicted_class": ids, "confidence": mask,
        "probabilities": torch.nn.functional.one_hot(ids, 2).float(),
    })
    pipeline._cross_tokenizer = None
    monkeypatch.setattr(inference, "load_inference_batch", lambda resumes, **_: {
        "input_ids": torch.tensor([int("SQL" in text) for text in resumes]),
        "attention_mask": torch.ones(len(resumes)),
    })
    pipeline.model1 = SimpleNamespace(predict=lambda ids, mask, **_: {
        "score": ids.float(), "predicted_class": ids,
        "probabilities": torch.nn.functional.one_hot(ids, 3).float(),
    })
    return pipeline


def test_return_limit_does_not_change_the_winner_or_retrieval_pool(ranked_pipeline):
    candidates = [
        {"id": "first-in-overlap", "text": "Python"},
        {"id": "winner", "text": "Python SQL"},
        {"id": "outside-pool", "text": "SQL"},
    ]

    def rank(k):
        return ranked_pipeline.rank_candidates("Python", "ENGINEERING", candidates, top_k=k)

    full = rank(20)
    assert [r.candidate_id for r in full] == ["winner", "first-in-overlap"]
    for k in (None, 0, 1, 2):
        result = rank(k)
        assert [(r.candidate_id, r.final_score) for r in result] == [
            (r.candidate_id, r.final_score) for r in full[:k]
        ]
    assert full[0].score_breakdown.total == full[0].final_score
    assert ranked_pipeline.top_k == ranked_pipeline.retrieval_k == 2
    with pytest.raises(ValueError, match="top_k"):
        rank(-1)
    ranked_pipeline.retrieval_k = None
    assert len(rank(20)) == 3


def test_empty_results_skip_the_models_and_ties_preserve_input_order(ranked_pipeline):
    candidates = [{"id": name, "text": "Python"} for name in ("z", "a")]
    rank = ranked_pipeline.rank_candidates
    assert [r.candidate_id for r in rank("Python", "ENGINEERING", candidates)] == ["z", "a"]
    ranked_pipeline.model1 = None
    assert rank("Python", "ENGINEERING", []) == []
    assert rank("Python", "ENGINEERING", candidates, top_k=0) == []


@pytest.mark.parametrize("mode", ["weighted", "legacy", "coverage"])
def test_offline_comparison_and_serving_agree_for_identical_pools(ranked_pipeline, mode):
    from scripts.run_all_metrics import score_pool

    candidates = [
        {"id": "a", "text": "Python", "true_category": "FINANCE"},
        {"id": "b", "text": "Python SQL Excel", "true_category": "ENGINEERING"},
    ]
    report = score_pool(ranked_pipeline, "Python", "ENGINEERING", candidates)
    extra = next(row for row in report if row["candidate_id"] == "b")
    assert extra["coverage_score"] > extra["final_score"]
    ranked_pipeline.scoring_mode = mode
    results = ranked_pipeline.rank_candidates("Python", "ENGINEERING", candidates)
    from scripts.eval_rank_pdfs import _results_to_jsonable
    import json

    exported = json.loads(json.dumps(_results_to_jsonable(results)))
    for row, result in zip(exported, results):
        assert row["score_breakdown"]["mode"] == mode
        assert row["skill_coverage"] == result.features.skill_coverage
        assert sum(c["contribution"] for c in row["score_breakdown"]["components"]) == result.final_score
    key = "final_score" if mode == "weighted" else f"{mode}_score"
    assert {row["candidate_id"]: row[key] for row in report} == {
        r.candidate_id: r.final_score for r in results
    }
    ranked_pipeline.retrieval_k = 1
    with pytest.raises(ValueError, match="uncapped"):
        score_pool(ranked_pipeline, "Python", "ENGINEERING", candidates)


def test_pdf_cleanup_keeps_technical_names_and_degree_abbreviations():
    from data.loaders import clean_pdf_text, clean_resume_text

    text = "B.S. in CS. C++, C#, .NET, Next.js, CI/CD, scikit-learn. Contact dev@example.com"
    cleaned = clean_pdf_text(text)
    for name in ("B.S.", "C++", "C#", ".NET", "Next.js", "CI/CD", "scikit-learn"):
        assert name in cleaned
    assert "dev@example.com" not in cleaned
    assert clean_pdf_text(cleaned) == cleaned
    assert clean_resume_text(cleaned) == clean_resume_text(text)


@pytest.mark.parametrize("text,expected", [
    ("Professional experience and employment history", 0),
    ("3.5 years of experience in Python", 3.5),
    ("Jan 2020 - Present. Another role, 2022 to 2024.", 6),
    ("2017 – 2020 and 2019 — 2023. 2025 to Present", 7),
    ("2018 - June 2022. 2018 - June 2022.", 4),
    ("2018 - 2020 and 2019 - 2022. Phone +1 (212) 555-0199.", 4),
    ("2028 - Present. 2021 - 2017.", 0),
])
def test_experience_requires_duration_evidence_and_counts_each_year_once(text, expected):
    from data.loaders import clean_pdf_text
    from models.extractor import ResumeExtractor

    text = clean_pdf_text(text)
    assert "555-0199" not in text
    result = {"experience_years": 0}
    ResumeExtractor.__new__(ResumeExtractor)._extract_experience_years(text, result, reference_year=2026)
    assert result["experience_years"] == expected
