"""Deterministic offline regression tests for TriadRank ATS Phase 4.

Covers:
  1. Single-pass PDF extraction parity (text, 1-indexed pages, fallback order, zero double-parse).
  2. Bounded inference concurrency: saturation (503 + Retry-After), queue timeout,
     cancellation/disconnect recovery, error recovery, shutdown drain, health responsiveness.
  3. Observability & OpenTelemetry privacy (low-cardinality allowlist, zero PII/path/body leakage,
     external export disabled by default; in-memory OTel SDK check when installed).
  4. Loopback-only guard and bounded validation in load test CLI.
  5. Model registry integrity, config drift, stale detection, path traversal rejection,
     and honest provenance validation (no invented human approvals).
  6. Release gate fail-closed behavior and meaningful exit codes (0, 2, 3, 4, 5, 6, 7).
  7. FastAPI /runtime/stats and /diagnostics/phase4 endpoints.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import httpx
import pytest

import api.main as api
from api.concurrency import BoundedAdmissionController, InferenceOverloadError
from api.observability import (
    ObservabilityManager,
    normalize_route,
    sanitize_attributes,
    status_class,
)
from data.loaders import clean_pdf_text
from data.pdf_processing import PDFProcessingConfig, PDFTextExtractor
from pipeline.inference import CandidateResult
from pipeline.registry import (
    build_config_fingerprint,
    compute_partial_sha256_16,
    compute_sha256,
    validate_registry_manifest,
)
from pipeline.scoring import JobFeatures, ScoringPolicy
from scripts.phase4.common import build_minimal_pdf, check_no_private_keys, ensure_loopback_url
from scripts.phase4 import load_test as load_test_mod
from scripts.phase4.release_gate import (
    EXIT_INTEGRITY,
    EXIT_MALFORMED,
    EXIT_MISSING,
    EXIT_MISSING_HUMAN_EVIDENCE,
    EXIT_OK,
    EXIT_REGRESSION,
    EXIT_STALE,
    evaluate_release_gate,
)


# ── 1. Single-pass PDF extraction & parity ────────────────────────────────────


def test_single_pass_pdf_matches_legacy_text_and_pages():
    pdf_bytes = build_minimal_pdf([
        ["Alice Example", "Senior Python Engineer with FastAPI and PostgreSQL experience."],
        ["Projects", "Built Kubernetes services, Redis caches, and automated pytest suites."],
    ])
    extractor = PDFTextExtractor(PDFProcessingConfig(cache_enabled=False))

    legacy_text = clean_pdf_text(extractor.extract_stream(io.BytesIO(pdf_bytes)))
    legacy_pages = [
        {"page": p["page"], "text": clean_pdf_text(p["text"])}
        for p in extractor.extract_pages_stream(io.BytesIO(pdf_bytes))
    ]
    legacy_pages = [p for p in legacy_pages if p["text"]]

    single_raw, single_pages_raw = extractor.extract_text_and_pages_stream(io.BytesIO(pdf_bytes))
    single_text = clean_pdf_text(single_raw)
    single_pages = [
        {"page": p["page"], "text": clean_pdf_text(p["text"])}
        for p in single_pages_raw
    ]
    single_pages = [p for p in single_pages if p["text"]]

    assert single_text == legacy_text
    assert single_pages == legacy_pages
    assert [p["page"] for p in single_pages] == [1, 2]


def test_single_pass_pdf_upload_parses_once_and_falls_back(monkeypatch):
    import data.pdf_processing as pdf_mod

    pdf_bytes = build_minimal_pdf([
        ["Candidate One", "Python FastAPI Docker Kubernetes PostgreSQL engineer with 6 years experience."],
        ["Education", "B.S. in Computer Science, Example University (2019)."],
    ])
    calls = {"plumber": 0, "pypdf": 0}
    orig_plumber = PDFTextExtractor.extract_text_and_pages_with_pdfplumber
    orig_pypdf = PDFTextExtractor.extract_text_and_pages_with_pypdf

    def counted_plumber(self, src):
        calls["plumber"] += 1
        return orig_plumber(self, src)

    def counted_pypdf(self, src):
        calls["pypdf"] += 1
        return orig_pypdf(self, src)

    monkeypatch.setattr(PDFTextExtractor, "extract_text_and_pages_with_pdfplumber", counted_plumber)
    monkeypatch.setattr(PDFTextExtractor, "extract_text_and_pages_with_pypdf", counted_pypdf)
    monkeypatch.setattr(pdf_mod, "PDF_LIBS_AVAILABLE", {"pdfplumber": True, "pypdf": True})

    extractor = PDFTextExtractor(PDFProcessingConfig(cache_enabled=False, extraction_method="auto"))
    stream = io.BytesIO(pdf_bytes)
    text, pages = extractor.extract_text_and_pages_stream(stream)
    assert "Candidate One" in text
    assert len(pages) == 2
    assert calls["plumber"] == 1
    assert calls["pypdf"] == 0
    assert not stream.closed

    # Fallback when pdfplumber returns empty
    monkeypatch.setattr(
        PDFTextExtractor,
        "extract_text_and_pages_with_pdfplumber",
        lambda self, src: (src.read(), None) and ("", []),
    )
    stream2 = io.BytesIO(pdf_bytes)
    text2, pages2 = extractor.extract_text_and_pages_stream(stream2)
    assert "Candidate One" in text2
    assert len(pages2) == 2
    assert calls["pypdf"] == 1
    assert not stream2.closed


def test_upload_route_uses_single_pass_without_calling_extract_stream(monkeypatch):
    from api.uploads import prepare_uploads
    from starlette.datastructures import UploadFile

    pdf_bytes = build_minimal_pdf([
        ["Single Pass Candidate", "Experienced Python, SQL, FastAPI, Docker, and Kubernetes engineer."],
    ])
    calls = {"single_pass": 0}
    orig = PDFTextExtractor.extract_text_and_pages_stream

    def wrapped(self, stream):
        calls["single_pass"] += 1
        return orig(self, stream)

    monkeypatch.setattr(PDFTextExtractor, "extract_text_and_pages_stream", wrapped)
    upload = UploadFile(file=io.BytesIO(pdf_bytes), filename="single.pdf")
    candidates, docs = prepare_uploads([upload], max_bytes=1024 * 1024)
    assert calls["single_pass"] == 1
    assert len(candidates) == 1
    assert candidates[0].get("pages") and candidates[0]["pages"][0]["page"] == 1
    assert docs[0].status == "not_returned"


# ── 2. Bounded concurrency, saturation, recovery, shutdown ────────────────────


def test_admission_saturation_timeout_cancel_error_and_recovery():
    async def exercise():
        ctrl = BoundedAdmissionController(
            max_concurrency=1,
            max_queue=1,
            queue_timeout_seconds=0.15,
            retry_after_seconds=2,
        )
        entered = asyncio.Event()
        release = asyncio.Event()

        async def holder():
            async with ctrl.slot():
                entered.set()
                await release.wait()

        t1 = asyncio.create_task(holder())
        await asyncio.wait_for(entered.wait(), timeout=1.0)

        # Second request enters the bounded queue (size 1) and times out while slot is held.
        with pytest.raises(InferenceOverloadError) as exc_to:
            async with ctrl.slot():
                pass
        assert exc_to.value.code == "inference_queue_timeout"
        assert exc_to.value.retry_after_seconds == 2

        # Fill queue with a cancellable waiter and verify immediate rejection of a 3rd.
        w_started = asyncio.Event()

        async def queued_waiter():
            w_started.set()
            async with ctrl.slot():
                pass

        t2 = asyncio.create_task(queued_waiter())
        await asyncio.wait_for(w_started.wait(), timeout=1.0)
        await asyncio.sleep(0.02)

        with pytest.raises(InferenceOverloadError) as exc_full:
            async with ctrl.slot():
                pass
        assert exc_full.value.code == "inference_overloaded"

        # Cancel queued waiter -> queue capacity recovers immediately.
        t2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t2
        snap = ctrl.snapshot()
        assert snap["queued"] == 0
        assert snap["active"] == 1

        # Release holder -> active capacity recovers.
        release.set()
        await t1
        assert ctrl.snapshot()["active"] == 0

        # Error inside slot must still release capacity.
        with pytest.raises(RuntimeError, match="boom"):
            async with ctrl.slot():
                raise RuntimeError("boom")
        assert ctrl.snapshot()["active"] == 0
        assert ctrl.snapshot()["error_total"] == 1

        # Subsequent normal acquisition succeeds.
        async with ctrl.slot():
            assert ctrl.snapshot()["active"] == 1
        assert ctrl.snapshot()["active"] == 0

        # Shutdown wakes queued waiters and rejects new work cleanly.
        ctrl.begin_shutdown()
        with pytest.raises(InferenceOverloadError) as exc_sd:
            async with ctrl.slot():
                pass
        assert exc_sd.value.code == "inference_shutting_down"

    asyncio.run(exercise())


def test_api_saturation_returns_503_retry_after_and_keeps_health_fast(monkeypatch):
    class SlowEngine:
        retrieval_k = 100
        scoring_mode = "weighted"
        _models_trained = True
        _supports_stage_callback = False
        extractor = SimpleNamespace(gliner_status="fallback_regex")

        def __init__(self):
            self.started = threading.Event()
            self.release = threading.Event()

        def rank_candidates(self, job_description, job_category, candidates, top_k):
            self.started.set()
            if not self.release.wait(5):
                raise TimeoutError("blocked")
            features = JobFeatures(job_description, ["Python"]).compare(candidates[0]["text"], ["Python"])
            bd = ScoringPolicy.from_config({}).explain(features, 1.0, 0.5, "weighted")
            return [
                CandidateResult(
                    candidate_id=candidates[0]["id"],
                    final_score=bd.total,
                    raw_score=0.5,
                    label="Potential Fit",
                    label_probabilities={"Good Fit": 0.2, "Potential Fit": 0.7, "Bad Fit": 0.1},
                    category_match=True,
                    category_predicted="ENGINEERING",
                    category_confidence=0.9,
                    skill_overlap=features.skill_overlap,
                    keyword_overlap=features.keyword_overlap,
                    metadata={"penalty_factor": 1.0},
                    features=features,
                    score_breakdown=bd,
                    ner_skills=["Python"],
                )
            ][:top_k]

    engine = SlowEngine()
    ctrl = BoundedAdmissionController(
        max_concurrency=1,
        max_queue=0,
        queue_timeout_seconds=1.0,
        retry_after_seconds=3,
    )
    obs = ObservabilityManager(otel_enabled=False)
    monkeypatch.setattr(api, "pipeline", engine)
    monkeypatch.setattr(api, "admission", ctrl)
    monkeypatch.setattr(api, "observability", obs)
    monkeypatch.setattr(api, "RATE_LIMIT_PER_MINUTE", 0)

    payload = {
        "job_description": "Python engineer",
        "job_category": "ENGINEERING",
        "candidates": [{"id": "c1", "text": "Python developer"}],
    }

    async def exercise():
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            t_in = asyncio.create_task(client.post("/rank", json=payload))
            try:
                assert await asyncio.to_thread(engine.started.wait, 3.0)
                # /health must remain responsive and 200 while inference holds the only slot.
                health = await asyncio.wait_for(client.get("/health"), timeout=2.0)
                assert health.status_code == 200

                # Concurrent /rank is rejected immediately with retryable 503 + Retry-After.
                sat = await asyncio.wait_for(client.post("/rank", json=payload), timeout=2.0)
                assert sat.status_code == 503
                assert sat.headers.get("retry-after") == "3"
                assert sat.headers.get("x-error-code") == "inference_overloaded"
                assert sat.json()["retryable"] is True

                stats = (await client.get("/runtime/stats")).json()
                assert stats["concurrency"]["active"] == 1
                assert stats["concurrency"]["rejected_full_total"] == 1
                assert stats["contains_private_data"] is False
            finally:
                engine.release.set()

            ok = await t_in
            assert ok.status_code == 200
            assert ctrl.snapshot()["active"] == 0

            # Follow-up request succeeds immediately after saturation clears.
            ok2 = await client.post("/rank", json=payload)
            assert ok2.status_code == 200

    asyncio.run(exercise())


# ── 3. Observability & OpenTelemetry privacy ──────────────────────────────────


def test_observability_low_cardinality_and_no_pii():
    assert normalize_route("/rank") == "/rank"
    assert normalize_route("/categories/12/name") == "/categories/{category_id}/name"
    assert normalize_route("/secret-candidate-id-12345") == "/other"
    assert status_class(200) == "2xx"
    assert status_class(503) == "5xx"

    attrs = sanitize_attributes({
        "route": "/users/alice@example.com/resume",
        "method": "POST",
        "status_class": "2xx",
        "resume_text": "SECRET RESUME CONTENT",
        "job_description": "SECRET JD CONTENT",
        "candidate_id": "cand-999",
        "filename": "private.pdf",
        "path": "/etc/passwd",
        "authorization": "Bearer secret",
        "app.version": "1.1.1",
    })
    assert set(attrs.keys()) == {"route", "method", "status_class", "app.version"}
    assert attrs["route"] == "/other"
    assert "SECRET" not in json.dumps(attrs)

    obs = ObservabilityManager(otel_enabled=False)
    obs.record_request("POST", "/rank/pdf", 200, 42.5)
    obs.record_request("GET", "/categories/5/name", 200, 1.2)
    obs.record_request("GET", "/unbounded-path-xyz", 404, 0.5)
    obs.record_stage("pdf_parse", 12.3, "ok")
    snap = obs.snapshot()
    assert snap["otel"]["external_export_enabled"] is False
    assert "POST /rank/pdf" in snap["routes"]
    assert "GET /categories/{category_id}/name" in snap["routes"]
    assert "GET /other" in snap["routes"]
    assert "unbounded-path-xyz" not in json.dumps(snap)
    assert snap["contains_private_data"] is False


def test_observability_in_memory_otel_when_sdk_installed():
    pytest.importorskip("opentelemetry.sdk")
    obs = ObservabilityManager(otel_enabled=True, exporter_mode="in_memory")
    assert obs.otel_active is True
    assert obs.otel_sdk_available is True
    with obs.request_span("POST", "/rank"):
        with obs.stage_span("tier3_extract"):
            time.sleep(0.002)
    obs.record_request("POST", "/rank", 200, 5.0)
    spans = obs.get_finished_spans()
    assert len(spans) >= 2
    for sp in spans:
        for k in (sp.attributes or {}).keys():
            assert k in {"route", "method", "status_class", "stage", "outcome", "app.version", "service.version"}
    metrics = obs.get_metrics_data()
    assert metrics is not None


# ── 4. Load test loopback guard & validation ──────────────────────────────────


@pytest.mark.parametrize("bad_url", [
    "https://example.com",
    "http://8.8.8.8:8000",
    "http://192.168.1.50:8000",
    "ftp://127.0.0.1:8000",
])
def test_load_test_rejects_non_loopback_targets(bad_url):
    with pytest.raises(ValueError, match="loopback"):
        ensure_loopback_url(bad_url)
    with pytest.raises(ValueError, match="loopback"):
        load_test_mod.run_load_test(bad_url, endpoint="/health", concurrency_levels=[1], requests_per_level=1)


def test_load_test_rejects_excessive_caps():
    with pytest.raises(ValueError, match="Concurrency"):
        load_test_mod.run_load_test("http://127.0.0.1:8000", concurrency_levels=[99])
    with pytest.raises(ValueError, match="requests_per_level"):
        load_test_mod.run_load_test("http://127.0.0.1:8000", requests_per_level=500)


# ── 5 & 6. Registry integrity & release gate fail-closed exit codes ───────────


def _make_fake_env(tmp_path: Path):
    cfg = {
        "inference": {
            "scoring": {"mode": "weighted", "weights": {"content_overlap": 0.5, "category": 0.3, "cross_encoder": 0.2}},
            "retrieval_k": 100,
            "top_k": 50,
            "batch_size": 32,
            "tier3": {
                "use_skill_overlap": True,
                "skill_weight": 0.7,
                "keyword_weight": 0.3,
                "skill_extractor_mode": "trie",
                "use_gliner": True,
            },
        },
        "penalties": {"category_mismatch": 0.5},
        "categories": {"id_to_name": {i: f"CAT_{i}" for i in range(24)}},
        "models": {
            "cross_encoder": {"pretrained_model": "bert-base-uncased", "max_seq_length": 384, "num_classes": 3, "save_path": "ce.pt"},
            "category_encoder": {"pretrained_model": "distilbert-base-uncased", "max_seq_length": 256, "num_classes": 24, "save_path": "cat.pt"},
            "extractor": {"spacy_model": "en_core_web_sm"},
        },
    }
    ce = tmp_path / "ce.pt"
    cat = tmp_path / "cat.pt"
    ce.write_bytes(b"cross-encoder-weights-v1")
    cat.write_bytes(b"category-encoder-weights-v1")
    cfg_fp, cfg_snap = build_config_fingerprint(cfg)
    now_iso = datetime.now(timezone.utc).isoformat()
    ce_size = ce.stat().st_size
    cat_size = cat.stat().st_size
    ce_partial = compute_partial_sha256_16(ce)
    cat_partial = compute_partial_sha256_16(cat)
    registry = {
        "schema_version": "1.0.0",
        "registry_id": "test-reg",
        "generated_at_utc": now_iso,
        "config_fingerprint_sha256": cfg_fp,
        "config_snapshot": cfg_snap,
        "compatibility": {"label_space_count": 24},
        "models": [
            {
                "model_id": "ce",
                "role": "cross_encoder",
                "version": "1.1.1",
                "artifact_path": "ce.pt",
                "size_bytes": ce_size,
                "partial_sha256_16": ce_partial,
                "sha256": compute_sha256(ce),
            },
            {
                "model_id": "cat",
                "role": "category_encoder",
                "version": "1.1.1",
                "artifact_path": "cat.pt",
                "size_bytes": cat_size,
                "partial_sha256_16": cat_partial,
                "sha256": compute_sha256(cat),
            },
        ],
        "quality_evidence": [
            {"evidence_type": "synthetic", "is_human_judgment": False, "evidence_id": "synth-1"},
        ],
        "approval_status": "pending_human_review",
    }
    eval_doc = {
        "provenance": {
            "generated_at_utc": now_iso,
            "benchmark_source": "synthetic_authored",
            "benchmark_is_human_judgment": False,
            "contains_private_data": False,
            "checkpoints": {
                "cross_encoder": {"path": "ce.pt", "exists": True, "size_bytes": ce_size, "partial_sha256_16": ce_partial},
                "category_encoder": {"path": "cat.pt", "exists": True, "size_bytes": cat_size, "partial_sha256_16": cat_partial},
            },
            "config_snapshot": {
                "scoring_mode": "weighted",
                "scoring_weights": {"content_overlap": 0.5, "category": 0.3, "cross_encoder": 0.2},
                "retrieval_k": 100,
                "default_top_k": 50,
                "batch_size": 32,
                "tier3": {
                    "use_skill_overlap": True,
                    "skill_weight": 0.7,
                    "keyword_weight": 0.3,
                    "skill_extractor_mode": "trie",
                    "use_gliner_configured": True,
                },
                "category_max_seq_length": 256,
                "cross_max_seq_length": 384,
            },
            "runtime": {
                "models_trained": True,
                "effective_scoring_mode": "weighted",
                "num_categories": 24,
            },
        },
        "ranking": {
            "benchmark_id": "synth-bench-v1",
            "source": "synthetic_authored",
            "is_human_judgment": False,
            "macro_metrics": {"n_queries": 6, "ndcg_at_5": 0.89, "pairwise_accuracy": 0.81, "hard_negative_topk_rate": 0.23},
        },
    }
    shared_env = {
        "python_version": "3.11.15",
        "platform": "test-os",
        "processor": "test-cpu",
        "cpu_count_logical": 4,
        "torch_version": "2.9.1+cpu",
        "torch_num_threads": 4,
        "cuda_available": False,
        "transformers_version": "4.57.6",
        "spacy_version": "3.7.5",
        "env": {
            "MODEL_DEVICE": "cpu",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        },
    }
    ckpts = {
        "cross_encoder": {"path": "ce.pt", "size_bytes": ce_size, "partial_sha256_16": ce_partial},
        "category_encoder": {"path": "cat.pt", "size_bytes": cat_size, "partial_sha256_16": cat_partial},
    }
    parity_hex = "a" * 64
    pdf_parity_hex = "b" * 64
    base_prof = {
        "generated_at_utc": now_iso,
        "contains_private_data": False,
        "environment": shared_env,
        "pdf": {
            "extraction_method": "auto",
            "warmup": 1,
            "repetitions": 3,
            "synthetic": {"docs_per_batch": 8, "total_pages_per_batch": 16, "batch_ms": {"mean_ms": 500.0}},
            "synthetic_parity_sha256": pdf_parity_hex,
        },
        "pipeline": {
            "benchmark_id": "synth-bench-v1",
            "benchmark_is_human_judgment": False,
            "queries_profiled": 6,
            "candidates_per_query": 10,
            "top_k": 5,
            "warmup": 1,
            "repetitions": 2,
            "torch_num_threads": 4,
            "scoring_mode": "weighted",
            "gliner_status": "fallback_regex",
            "checkpoints": ckpts,
            "stages_ms": {"total_ms": {"mean_ms": 2000.0}},
            "parity_sha256": parity_hex,
        },
    }
    after_prof = {
        "generated_at_utc": now_iso,
        "contains_private_data": False,
        "environment": shared_env,
        "pdf": {
            "extraction_method": "auto",
            "warmup": 1,
            "repetitions": 3,
            "synthetic": {"docs_per_batch": 8, "total_pages_per_batch": 16, "batch_ms": {"mean_ms": 280.0}},
            "synthetic_parity_sha256": pdf_parity_hex,
        },
        "pipeline": {
            "benchmark_id": "synth-bench-v1",
            "benchmark_is_human_judgment": False,
            "queries_profiled": 6,
            "candidates_per_query": 10,
            "top_k": 5,
            "warmup": 1,
            "repetitions": 2,
            "torch_num_threads": 4,
            "scoring_mode": "weighted",
            "gliner_status": "fallback_regex",
            "checkpoints": ckpts,
            "stages_ms": {"total_ms": {"mean_ms": 1950.0}},
            "parity_sha256": parity_hex,
        },
    }
    return cfg, registry, eval_doc, base_prof, after_prof


def test_registry_and_release_gate_exit_codes(tmp_path: Path):
    cfg, reg, ev, base_p, after_p = _make_fake_env(tmp_path)
    reg_p = tmp_path / "reg.json"
    ev_p = tmp_path / "eval.json"
    base_path = tmp_path / "base.json"
    after_path = tmp_path / "after.json"

    def _write_all(r=reg, e=ev, b=base_p, a=after_p):
        reg_p.write_text(json.dumps(r), encoding="utf-8")
        ev_p.write_text(json.dumps(e), encoding="utf-8")
        base_path.write_text(json.dumps(b), encoding="utf-8")
        after_path.write_text(json.dumps(a), encoding="utf-8")

    _write_all()
    ok = evaluate_release_gate(
        registry_path=reg_p, eval_path=ev_p, profile_path=after_path,
        baseline_path=base_path, project_root=tmp_path, cfg=cfg,
    )
    assert ok["passed"] is True
    assert ok["exit_code"] == EXIT_OK
    assert ok["evidence_status"] == "synthetic_and_measured_only"

    # Require human evidence fails closed with EXIT_MISSING_HUMAN_EVIDENCE (7).
    hum = evaluate_release_gate(
        registry_path=reg_p, eval_path=ev_p, profile_path=after_path,
        baseline_path=base_path, project_root=tmp_path, cfg=cfg,
        require_human_evidence=True,
    )
    assert hum["exit_code"] == EXIT_MISSING_HUMAN_EVIDENCE

    # Missing file -> EXIT_MISSING (3).
    miss = evaluate_release_gate(
        registry_path=tmp_path / "nope.json", eval_path=ev_p, profile_path=after_path,
        baseline_path=base_path, project_root=tmp_path, cfg=cfg,
    )
    assert miss["exit_code"] == EXIT_MISSING

    # Malformed JSON -> EXIT_MALFORMED (2).
    reg_p.write_text("{not valid json", encoding="utf-8")
    mal = evaluate_release_gate(
        registry_path=reg_p, eval_path=ev_p, profile_path=after_path,
        baseline_path=base_path, project_root=tmp_path, cfg=cfg,
    )
    assert mal["exit_code"] == EXIT_MALFORMED

    # Integrity mismatch (tampered SHA-256) -> EXIT_INTEGRITY (4).
    bad_sha = json.loads(json.dumps(reg))
    bad_sha["models"][0]["sha256"] = "0" * 64
    _write_all(r=bad_sha)
    tam = evaluate_release_gate(
        registry_path=reg_p, eval_path=ev_p, profile_path=after_path,
        baseline_path=base_path, project_root=tmp_path, cfg=cfg,
    )
    assert tam["exit_code"] == EXIT_INTEGRITY

    # Parity drift -> EXIT_INTEGRITY (4).
    bad_par = json.loads(json.dumps(after_p))
    bad_par["pipeline"]["parity_sha256"] = "different"
    _write_all(a=bad_par)
    par = evaluate_release_gate(
        registry_path=reg_p, eval_path=ev_p, profile_path=after_path,
        baseline_path=base_path, project_root=tmp_path, cfg=cfg,
    )
    assert par["exit_code"] == EXIT_INTEGRITY

    # Stale timestamp -> EXIT_STALE (5).
    old_iso = (datetime.now(timezone.utc) - timedelta(days=120)).isoformat()
    stale_reg = json.loads(json.dumps(reg))
    stale_reg["generated_at_utc"] = old_iso
    _write_all(r=stale_reg)
    st = evaluate_release_gate(
        registry_path=reg_p, eval_path=ev_p, profile_path=after_path,
        baseline_path=base_path, project_root=tmp_path, cfg=cfg,
    )
    assert st["exit_code"] == EXIT_STALE

    # Latency regression -> EXIT_REGRESSION (6).
    slow_after = json.loads(json.dumps(after_p))
    slow_after["pipeline"]["stages_ms"]["total_ms"]["mean_ms"] = 3500.0
    _write_all(a=slow_after)
    regr = evaluate_release_gate(
        registry_path=reg_p, eval_path=ev_p, profile_path=after_path,
        baseline_path=base_path, project_root=tmp_path, cfg=cfg,
    )
    assert regr["exit_code"] == EXIT_REGRESSION

    # Invented human approval without human evidence -> EXIT_INTEGRITY (4).
    fake_app = json.loads(json.dumps(reg))
    fake_app["approval_status"] = "approved_human"
    rep = validate_registry_manifest(fake_app, tmp_path, cfg=cfg)
    assert rep["ok"] is False
    assert rep["failure_category"] == "integrity"

    # Path traversal outside project root rejected.
    trav = json.loads(json.dumps(reg))
    trav["models"][0]["artifact_path"] = "../outside.pt"
    rep2 = validate_registry_manifest(trav, tmp_path, cfg=cfg)
    assert rep2["ok"] is False
    assert rep2["failure_category"] == "integrity"


# ── 7. Runtime stats & Phase 4 diagnostics privacy ────────────────────────────


def test_runtime_stats_and_phase4_diagnostics_endpoint(monkeypatch):
    monkeypatch.setattr(api, "pipeline", SimpleNamespace(_models_trained=True, extractor=SimpleNamespace(gliner_status="fallback_regex")))
    client = TestClient(api.app)
    res = client.get("/runtime/stats")
    assert res.status_code == 200
    body = res.json()
    assert body["source"] == "live_runtime"
    assert body["contains_private_data"] is False
    assert body["otel"]["external_export_enabled"] is False
    assert "max_concurrency" in body["concurrency"]
    assert check_no_private_keys(body, {"resume_text", "job_description", "candidate_text", "filename"}) == []
    client.close()
