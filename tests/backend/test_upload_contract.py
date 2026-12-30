"""Exercise the public FastAPI contracts without network access or trained models."""

from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api.main as api
from data.pdf_processing import PDFTextExtractor
from pipeline.inference import CandidateResult
from pipeline.scoring import JobFeatures, ScoringPolicy

VALID = b"%PDF-1.7 sample"
FORM = {"job_description": "Python SQL", "job_category": "ENGINEERING"}


class Engine:
    retrieval_k = 100
    scoring_mode = "coverage"
    _models_trained = True
    extractor = SimpleNamespace(gliner_status="disabled")

    def rank_candidates(self, job_description, job_category, candidates, top_k):
        assert job_category == "ENGINEERING"
        assert len({c["id"] for c in candidates}) == len(candidates)
        return [self._result(c["id"], job_description, c["text"]) for c in reversed(candidates)][:top_k]

    def rank_single(self, resume_text, job_description, job_category):
        return self._result("single", job_description, resume_text)

    def _result(self, candidate_id, jd, text):
        features = JobFeatures(jd, ["Python", "SQL"]).compare(text, ["Python", "Excel"])
        breakdown = ScoringPolicy.from_config({}).explain(features, 0.75, 0.4, self.scoring_mode)
        return CandidateResult(
            candidate_id=candidate_id, final_score=breakdown.total, raw_score=0.4,
            label="Potential Fit", label_probabilities={"Potential Fit": 1},
            category_match=False, category_predicted="INFORMATION-TECHNOLOGY",
            category_confidence=0.95, skill_overlap=features.skill_overlap,
            keyword_overlap=features.keyword_overlap, metadata={"penalty_factor": 0.75},
            features=features, score_breakdown=breakdown, ner_skills=["Python", "Excel"],
        )


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "pipeline", Engine())
    monkeypatch.setattr(api, "RATE_LIMIT_PER_MINUTE", 0)
    monkeypatch.setattr(api, "MAX_PDF_BYTES", 64)
    monkeypatch.setattr(api, "MAX_PDF_FILES", 8)

    def extract(self, stream):
        assert not self.config.cache_enabled
        stream.seek(0)
        data = stream.read()
        if b"broken" in data:
            raise RuntimeError("private file path")
        if b"scan" in data:
            return "too short"
        return "Engineer with extensive production experience in Python and Excel."

    monkeypatch.setattr(PDFTextExtractor, "extract_stream", extract)
    # No context manager here. The real lifespan loads the trained models.
    test_client = TestClient(api.app)
    yield test_client
    test_client.close()


def post_pdf(client, *files, **form):
    return client.post("/rank/pdf", data={**FORM, **form}, files=[
        ("files", (name, data, "application/pdf")) for name, data in files
    ])


def test_partial_failures_keep_order_and_duplicate_filenames(client):
    response = post_pdf(
        client, ("same.pdf", VALID), ("empty.pdf", b""), ("image.png", b"png"),
        ("other.pdf", b"plain text"), ("same.pdf", VALID), ("big.pdf", VALID * 6),
        ("scan.pdf", VALID + b"scan"), ("bad.pdf", VALID + b"broken"),
    )
    assert response.status_code == 200
    assert "private file path" not in response.text
    data = response.json()
    assert data["total_candidates"] == data["scored_candidates"] == data["returned_candidates"] == 2
    assert data["retrieval_k"] == 100 and data["scoring_mode"] == "coverage"
    docs = data["documents"]
    assert [d["index"] for d in docs] == list(range(1, 9))
    assert len({d["document_id"] for d in docs}) == 8
    assert [d["code"] for d in docs] == [
        None, "empty", "unsupported_type", "invalid_pdf", None, "too_large",
        "insufficient_text", "extraction_failed",
    ]
    assert all(d["message"] and d["status"] == "skipped" for d in docs if d["code"])
    assert [r["document_id"] for r in data["results"]] == [docs[4]["document_id"], docs[0]["document_id"]]
    assert [r["candidate_id"] for r in data["results"]] == ["same.pdf#5", "same.pdf#1"]
    assert [d["status"] for d in (docs[0], docs[4])] == ["ranked", "ranked"]


@pytest.mark.parametrize("top_k,expected", [(0, 0), (1, 1), (3, 2)])
def test_not_returned_is_distinct_from_failed_extraction(client, top_k, expected):
    result = post_pdf(client, ("a.pdf", VALID), ("b.pdf", VALID), top_k=str(top_k)).json()
    assert result["returned_candidates"] == expected
    assert result["scored_candidates"] == (2 if top_k else 0)
    statuses = [d["status"] for d in result["documents"]]
    assert statuses.count("ranked") == expected
    assert statuses.count("not_returned") == 2 - expected
    if expected:
        assert result["results"][0]["candidate_id"] == "b.pdf"


def test_bad_files_return_structured_failures_and_size_guard_precedes_parser(client, monkeypatch):
    def never_parse(*args):
        pytest.fail("Oversized PDF reached the parser")

    monkeypatch.setattr(PDFTextExtractor, "extract_stream", never_parse)
    assert post_pdf(client, ("large.pdf", VALID * 6)).status_code == 413
    assert post_pdf(client, *[("a.pdf", VALID)] * 9).status_code == 413
    bad = post_pdf(client, ("none.pdf", b""), ("file.txt", b"hello"))
    assert bad.status_code == 400
    assert [d["code"] for d in bad.json()["detail"]["documents"]] == ["empty", "unsupported_type"]


def test_pdf_fallback_rewinds_stream_without_caching_or_closing(monkeypatch):
    import data.pdf_processing as module

    monkeypatch.setattr(module, "PDF_LIBS_AVAILABLE", {"pdfplumber": True, "pypdf": True})
    reader = PDFTextExtractor(module.PDFProcessingConfig(cache_enabled=False))
    stream = BytesIO(VALID)
    monkeypatch.setattr(reader, "extract_with_pdfplumber", lambda file: file.read() and "")
    monkeypatch.setattr(reader, "extract_with_pypdf", lambda file: file.read().decode())
    assert reader.extract_stream(stream) == VALID.decode()
    assert not stream.closed and not reader.cache


def test_api_routes_share_score_and_evidence_contract(client):
    text = "Engineer with extensive production experience in Python and Excel."
    pdf = post_pdf(client, ("resume.pdf", VALID)).json()["results"][0]
    batch = client.post("/rank", json={**FORM, "candidates": [{"id": "a", "text": text}]}).json()["results"][0]
    single = client.post("/rank/single", json={**FORM, "candidate_text": text}).json()
    for result in (pdf, batch, single):
        assert result["skill_coverage"] == 0.5
        assert result["skill_overlap"] == 0.3333
        assert result["matched_job_skills"] == ["Python"]
        assert result["unmatched_job_skills"] == ["SQL"]
        assert result["score_breakdown"] == pdf["score_breakdown"]
        components = result["score_breakdown"]["components"]
        assert result["final_score"] == round(sum(c["contribution"] for c in components), 4)
        assert result["penalty_factor"] == 0.75


def test_invalid_input_never_reaches_inference(client):
    c = {"id": "a", "text": "test"}
    payload = {**FORM, "candidates": [c]}
    for change in ({"candidates": []}, {"candidates": [c, c]}, {"job_description": "   "},
                   {"top_k": -1}, {"top_k": True}, {"candidates": [{"id": "a", "text": " "}]}):
        assert client.post("/rank", json={**payload, **change}).status_code == 422
    assert post_pdf(client, ("resume.pdf", VALID), top_k="-1").status_code == 422
    assert post_pdf(client, ("resume.pdf", VALID), job_description="   ").status_code == 422


def test_validation_errors_do_not_echo_candidate_text(client):
    private = "Engineer at a confidential employer"
    candidate = {"id": "duplicate", "text": private}
    response = client.post("/rank", json={**FORM, "candidates": [candidate, candidate]})
    assert response.status_code == 422
    assert private not in response.text
    error = response.json()["detail"][0]
    assert error["loc"] == ["body", "candidates"]
    assert "unique" in error["msg"]


def test_model_failure_does_not_leak_exception_text(client, monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("private error detail")

    monkeypatch.setattr(api.pipeline, "rank_candidates", fail)
    response = post_pdf(client, ("a.pdf", VALID))
    assert response.status_code == 500
    assert "private error detail" not in response.text
    assert response.headers["x-error-code"] == "ranking_failed"
    assert response.headers["x-request-id"] in response.json()["detail"]


def test_health_remains_responsive_during_inference(monkeypatch):
    import asyncio
    import threading
    import httpx

    engine = Engine()
    started, release = threading.Event(), threading.Event()
    original = engine.rank_candidates

    def slow_rank(**kwargs):
        started.set()
        if not release.wait(5):
            raise TimeoutError("Health check stalled behind inference")
        return original(**kwargs)

    monkeypatch.setattr(engine, "rank_candidates", slow_rank)
    monkeypatch.setattr(api, "pipeline", engine)

    async def exercise():
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            request = asyncio.create_task(client.post("/rank", json={
                **FORM, "candidates": [{"id": "a", "text": "Python"}],
            }))
            try:
                assert await asyncio.to_thread(started.wait, 3)
                health = await asyncio.wait_for(client.get("/health"), timeout=2)
                assert health.status_code == 200
                assert not request.done()
            finally:
                release.set()
            assert (await request).status_code == 200

    asyncio.run(exercise())
