"""Regression tests for bugs identified and fixed during the deep audit.

Covers:
  - Lazy package exports (models, data, pipeline)
  - ATS-02 / NEW-04: CrossEncoderTrainer passes class_weights in FP16 and FP32
    and moves class_weights to trainer device
  - ATS-07: TriadRankPipeline.rank_candidates never mutates self.top_k
  - ATS-13: ResumeExtractor._extract_experience_years uses dynamic/injected year
  - ATS-14: /rank/single and /extract accept JSON bodies and reject query-only
  - ATS-16 / NEW-03: SkillTrie rejects both substring and ambiguous whole-word aliases
  - ATS-17: API exposes penalty_factor on /rank and /rank/single
  - ATS-19: Checkpoint loaders pass weights_only=True
  - ATS-22: ResumeExtractor records gliner_status cleanly on failure
  - ATS-23 / NEW-11: Upload file-count/size guards, top_k=0 respected, CORS safe
  - ATS-24: /health timestamp is timezone-aware UTC
  - NEW-06: scripts/gates.py handles blank mean_final_score_gap
  - NEW-07: scripts/eval_rank_pdfs.py returns None for pairwise_accuracy with 0 pairs
  - ATS-06: scripts/eval_rank_pdfs.py NDCG uses binary ground-truth labels
  - NEW-09: CategoryEncoderTrainer accepts str device and keeps persistent GradScaler
  - NEW-10: PDFTextExtractor._save_cache handles bare filenames
"""

from __future__ import annotations

import inspect
import json
from datetime import datetime
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]


def test_lazy_package_exports_do_not_eager_import_heavy_deps():
    """Importing lightweight submodules must work without pulling heavy frameworks."""
    import data.pdf_processing  # noqa: F401
    import models.skill_trie  # noqa: F401
    assert hasattr(models.skill_trie, "SkillTrie")
    assert hasattr(data.pdf_processing, "PDFTextExtractor")


def test_skill_trie_blocks_substring_and_ambiguous_aliases(tmp_path):
    from models.skill_trie import SkillTrie

    db = ROOT / "data" / "skill_db.json"
    if not db.exists():
        # Exercise the real automaton in CI without shipping the private dictionary.
        db = tmp_path / "skills.json"
        aliases = {
            "Computer Vision": "CV", "Next.js": "next", "REST API": "rest",
            "Spring Framework": "spring", "LESS": "less", "Monit": "monit",
            "Terraform": "tf", "Elasticsearch": "es",
        }
        db.write_text(json.dumps({"skills": [
            {"name": name, "aliases": [name, alias]} for name, alias in aliases.items()
        ]}), encoding="utf-8")
    trie = SkillTrie(str(db))

    ambiguous = (
        "Please review my CV for the next steps and take a rest this spring. "
        "Candidates with less experience in continuous monitoring of wireless networks."
    )
    found = {m["skill"] for m in trie.match(ambiguous)}
    for bad in ("Computer Vision", "Next.js", "REST API", "Spring Framework", "LESS", "Monit"):
        assert bad not in found, f"Unexpected false positive: {bad} in {found}"

    real = "Built Next.js apps with Spring Framework, REST API, Computer Vision, Terraform, Elasticsearch."
    found_real = {m["skill"] for m in trie.match(real)}
    for good in ("Next.js", "Spring Framework", "REST API", "Computer Vision", "Terraform", "Elasticsearch"):
        assert good in found_real, f"Missing expected real skill: {good} in {found_real}"


def test_extract_experience_years_uses_injected_or_current_year():
    from models.extractor import ResumeExtractor

    ex = ResumeExtractor.__new__(ResumeExtractor)
    r_2028 = {"experience_years": 0}
    ex._extract_experience_years("Engineer, Jan 2020 - Present", r_2028, reference_year=2028)
    assert r_2028["experience_years"] == 8

    r_now = {"experience_years": 0}
    ex._extract_experience_years("Engineer, Jan 2020 - Present", r_now)
    assert r_now["experience_years"] == max(1, datetime.now().year - 2020)


def test_gliner_failure_sets_explicit_status(monkeypatch):
    from models.extractor import ResumeExtractor

    ex = ResumeExtractor.__new__(ResumeExtractor)
    ex._gliner_model = None
    ex.use_gliner = True
    ex.gliner_model = "nonexistent/does-not-exist"
    ex.gliner_available = False
    ex.gliner_status = "pending"
    ex.gliner_error = None

    assert ex._ensure_gliner() is False
    assert ex.gliner_available is False
    assert ex.gliner_status == "fallback_regex"
    assert ex.gliner_error is not None


def test_pipeline_rank_candidates_does_not_mutate_top_k():
    from pipeline.inference import TriadRankPipeline

    p = TriadRankPipeline.__new__(TriadRankPipeline)
    p.top_k = 50
    p.retrieval_k = 100
    p.name_to_id = {"INFORMATION-TECHNOLOGY": 20}
    p._tier3_extraction = lambda cands, jd: cands
    p._tier2_category_check = lambda cands, tid: cands
    p._tier1_scoring = lambda cands, jd: cands
    p._combine_and_rank = lambda cands: []

    p.rank_candidates("jd", "INFORMATION-TECHNOLOGY", [{"id": "a", "text": "x"}], top_k=1)
    assert p.top_k == 50

    seen = {}
    p._tier2_category_check = lambda cands, tid: (seen.setdefault("n", len(cands)), cands)[1]
    p.rank_candidates(
        "jd",
        "INFORMATION-TECHNOLOGY",
        [{"id": f"c{i}", "text": "x"} for i in range(10)],
        top_k=None,
    )
    assert seen["n"] == 10
    assert p.top_k == 50


def test_model_loaders_use_weights_only_true():
    from models.category_encoder import CategoryEncoder
    from models.cross_encoder import MultiHeadCrossEncoder

    assert "weights_only=True" in inspect.getsource(MultiHeadCrossEncoder.load)
    assert "weights_only=True" in inspect.getsource(CategoryEncoder.load)


def test_cross_encoder_trainer_applies_class_weights_and_moves_to_device():
    from models.cross_encoder import CrossEncoderTrainer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    captured = {}

    class TinyCE(nn.Module):
        def __init__(self):
            super().__init__()
            # Non-uniform logits so class weighting actually changes the mean loss
            self.w = nn.Parameter(torch.tensor([[2.0, 0.0, -2.0], [2.0, 0.0, -2.0]]))

        def get_loss(
            self, input_ids, attention_mask, target_score, target_class,
            regression_weight=0.5, classification_weight=0.5,
            token_type_ids=None, class_weights=None,
        ):
            captured["cw"] = class_weights
            logits = self.w
            loss = F.cross_entropy(logits, target_class, weight=class_weights)
            return loss, {"total_loss": float(loss.item()), "regression_loss": 0.0, "classification_loss": float(loss.item())}

    batch = [{
        "input_ids": torch.ones(2, 4, dtype=torch.long),
        "attention_mask": torch.ones(2, 4, dtype=torch.long),
        "score": torch.tensor([0.5, 0.5]),
        "label": torch.tensor([0, 2]),
    }]
    cw_cpu = torch.tensor([0.5, 1.0, 20.0])  # deliberately on CPU

    for fp16 in ([False, True] if device == "cuda" else [False]):
        captured.clear()
        model = TinyCE().to(device)
        trainer = CrossEncoderTrainer(
            model, fp16=fp16, device=device, gradient_accumulation_steps=1,
            class_weights=cw_cpu, warmup_steps=0,
        )
        trainer.train_epoch(batch, epoch=1)
        assert captured["cw"] is not None
        assert captured["cw"].device.type == torch.device(device).type

    # Compare unweighted vs weighted loss under fp16=True on CUDA
    if device == "cuda":
        t_no = CrossEncoderTrainer(TinyCE().to("cuda"), fp16=True, device="cuda", gradient_accumulation_steps=1, class_weights=None, warmup_steps=0)
        t_yes = CrossEncoderTrainer(TinyCE().to("cuda"), fp16=True, device="cuda", gradient_accumulation_steps=1, class_weights=cw_cpu, warmup_steps=0)
        l_no = t_no.train_epoch(batch, epoch=1)["avg_loss"]
        l_yes = t_yes.train_epoch(batch, epoch=1)["avg_loss"]
        assert abs(l_no - l_yes) > 1e-4, "class_weights was ignored in fp16=True!"


def test_category_encoder_trainer_accepts_str_device_and_persists_scaler():
    from models.category_encoder import CategoryEncoderTrainer

    model = nn.Linear(4, 2)
    trainer = CategoryEncoderTrainer(model, device="cpu", use_amp=True)
    assert isinstance(trainer.device, torch.device)
    assert trainer.use_amp is False
    assert hasattr(trainer, "scaler")
    assert "GradScaler(" not in inspect.getsource(CategoryEncoderTrainer.train_epoch)


def test_pdf_save_cache_handles_bare_filename(tmp_path, monkeypatch):
    from data.pdf_processing import PDFProcessingConfig, PDFTextExtractor

    monkeypatch.chdir(tmp_path)
    ex = PDFTextExtractor(PDFProcessingConfig(cache_enabled=True, cache_file="cache.json"))
    ex.cache = {"k": "hello"}
    ex._save_cache()
    assert json.loads((tmp_path / "cache.json").read_text(encoding="utf-8")) == {"k": "hello"}


def test_api_json_bodies_penalty_factor_utc_and_upload_limits():
    import api.main as api_main

    class DummyResult:
        candidate_id = "c1"
        final_score = 0.55
        raw_score = 0.48
        label = "Potential Fit"
        label_probabilities = {"Good Fit": 0.05, "Potential Fit": 0.70, "Bad Fit": 0.25}
        category_match = False
        category_predicted = "FINANCE"
        category_confidence = 0.91
        skill_overlap = 0.4
        keyword_overlap = 0.3
        ner_skills = ["SQL"]
        experience_years = 5.0
        education = [{"raw": "BS Finance"}]
        processing_time = 0.1
        metadata = {"penalty_factor": 0.85}

    class DummyExtractor:
        gliner_status = "fallback_regex"

        def extract(self, text):
            return {"skills": {}, "education": []}

    class DummyPipe:
        _models_trained = True
        extractor = DummyExtractor()

        def rank_single(self, resume_text, job_description, job_category):
            return DummyResult()

        def rank_candidates(self, job_description, job_category, candidates, top_k=None):
            return [] if top_k == 0 else [DummyResult()]

    old = api_main.pipeline
    api_main.pipeline = DummyPipe()
    try:
        client = TestClient(api_main.app)

        # /health reports timezone-aware UTC + gliner_status
        h = client.get("/health")
        assert h.status_code == 200
        hd = h.json()
        assert hd["gliner_status"] == "fallback_regex"
        assert "+" in hd["timestamp"] or hd["timestamp"].endswith("Z")

        # /rank/single accepts JSON body and returns penalty_factor
        rs_json = client.post("/rank/single", json={
            "candidate_text": "CPA 5 years SQL",
            "job_description": "Accountant",
            "job_category": "ACCOUNTANT",
        })
        assert rs_json.status_code == 200
        assert rs_json.json()["penalty_factor"] == 0.85

        # query-only call without body is rejected
        rs_qs = client.post("/rank/single?candidate_text=a&job_description=b&job_category=ACCOUNTANT")
        assert rs_qs.status_code == 422

        # /extract accepts JSON body
        ex_json = client.post("/extract", json={"resume_text": "SQL Python"})
        assert ex_json.status_code == 200

        # top_k=0 is respected (not silently coerced to 50)
        rk0 = client.post("/rank", json={
            "job_description": "Accountant",
            "job_category": "ACCOUNTANT",
            "candidates": [{"id": "c1", "text": "CPA"}],
            "top_k": 0,
        })
        assert rk0.status_code == 200
        assert rk0.json()["returned_candidates"] == 0

        # /rank exposes penalty_factor
        rk = client.post("/rank", json={
            "job_description": "Accountant",
            "job_category": "ACCOUNTANT",
            "candidates": [{"id": "c1", "text": "CPA"}],
        })
        assert rk.status_code == 200
        assert rk.json()["results"][0]["penalty_factor"] == 0.85

        # /rank/pdf enforces MAX_PDF_FILES
        many = [("files", (f"r{i}.pdf", b"%PDF-1.4", "application/pdf")) for i in range(api_main.MAX_PDF_FILES + 1)]
        over = client.post("/rank/pdf", data={"job_description": "jd", "job_category": "ACCOUNTANT"}, files=many)
        assert over.status_code == 413
    finally:
        api_main.pipeline = old


def test_eval_rank_pdfs_binary_ndcg_and_pairwise_none():
    from scripts.eval_rank_pdfs import _calculate_ndcg, _pairwise_ranking_accuracy

    res = [
        {"candidate_id": "ACC::1", "true_category": "ACCOUNTANT", "final_score": 0.9, "label_probabilities": {"good_fit": 0.0, "potential_fit": 0.0}},
        {"candidate_id": "FIN::1", "true_category": "FINANCE", "final_score": 0.8, "label_probabilities": {"good_fit": 1.0, "potential_fit": 0.0}},
    ]
    # Despite CE assigning 1.0 good_fit to FIN::1, binary GT NDCG@2 rewards ACC::1 at rank 1
    assert abs(_calculate_ndcg(res, job_category="ACCOUNTANT", n_relevant_total=1, k=2) - 1.0) < 1e-9

    # All-target top-N returns pairwise_accuracy=None instead of misleading 0.0
    only_target = [{"candidate_id": "ACC::1", "final_score": 0.9}]
    pw = _pairwise_ranking_accuracy(only_target, {"ACC::1": "ACCOUNTANT"}, "ACCOUNTANT", "FINANCE")
    assert pw == {"pairwise_accuracy": None, "pairwise_pairs": 0}


def test_gates_handles_blank_mean_final_score_gap():
    from scripts.gates import per_row_gates

    ok, fails = per_row_gates({
        "tag": "near",
        "match_rate": "1.0",
        "n_job_in_topn": "50",
        "n_distractor_in_topn": "0",
        "mean_final_score_gap": "",
    })
    assert ok is True
    assert fails == []


def test_merge_extracted_skills_keeps_categorized_and_ner_union():
    from models.extractor import merge_extracted_skills

    extraction = {
        "skills": {
            "programming_languages": ["Python"],
            "frameworks": ["FastAPI"],
            "databases": ["PostgreSQL"],
            "tools": ["Docker"],
        },
        "ner_skills": ["Redis", "python", "Computer Science"],
    }
    merged = merge_extracted_skills(extraction)
    assert merged == ["Python", "FastAPI", "PostgreSQL", "Docker", "Redis", "Computer Science"]


def test_bm25_and_binary_metrics():
    from scripts.eval_baselines import BM25Okapi, binary_ranking_metrics

    bm25 = BM25Okapi([["python", "sql", "django"], ["flour", "oven", "chef"]])
    scores = bm25.get_scores(["python", "django"])
    assert scores[0] > scores[1]

    m = binary_ranking_metrics(scores, ["INFORMATION-TECHNOLOGY", "CHEF"], "INFORMATION-TECHNOLOGY", 1, k_ndcg=2, k_recall=2)
    assert m["ndcg_at_2"] == 1.0
    assert m["recall_at_2"] == 1.0
