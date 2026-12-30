"""Phase 5 backend API security, capabilities, limits, and contract tests.

All tests run fully offline without loading trained models or touching live ports.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import List

import pytest
from fastapi.testclient import TestClient

import api.main as api
from api.rate_limit import BoundedRateLimiter, parse_trusted_proxies, resolve_client_ip
from api.security import (
    SecretRedactionFilter,
    redact_sensitive_text,
    resolve_cors_origins,
    verify_bearer_token,
)
from api.uploads import prepare_uploads, sanitize_filename
from api.version import DEFAULT_APP_VERSION, get_app_version
from data.pdf_processing import PDFTextExtractor
from pipeline.inference import CandidateResult
from pipeline.scoring import JobFeatures, ScoringPolicy

ROOT = Path(__file__).resolve().parents[2]
VALID_PDF = b"%PDF-1.7 sample resume payload"
VALID_TEXT = "Senior engineer with extensive production experience in Python, SQL, and Docker."
FORM = {"job_description": "Python SQL engineer", "job_category": "ENGINEERING"}


class DummyEngine:
    retrieval_k = 100
    scoring_mode = "weighted"
    _models_trained = True
    extractor = SimpleNamespace(
        gliner_status="disabled",
        extract=lambda text: {"skills": {"tools": ["Python"]}, "education": []},
        extract_skills_list=lambda text: ["Python", "SQL"],
    )

    def _result(self, candidate_id: str, job_description: str, resume_text: str) -> CandidateResult:
        features = JobFeatures(job_description, ["Python", "SQL"]).compare(resume_text, ["Python"])
        breakdown = ScoringPolicy.from_config({}).explain(features, 0.75, 0.62, self.scoring_mode)
        return CandidateResult(
            candidate_id=candidate_id,
            final_score=breakdown.total,
            raw_score=0.62,
            label="Potential Fit",
            label_probabilities={"Good Fit": 0.15, "Potential Fit": 0.70, "Bad Fit": 0.15},
            category_match=False,
            category_predicted="INFORMATION-TECHNOLOGY",
            category_confidence=0.88,
            skill_overlap=features.skill_overlap,
            keyword_overlap=features.keyword_overlap,
            metadata={"penalty_factor": 0.75},
            features=features,
            score_breakdown=breakdown,
            ner_skills=["Python"],
            experience_years=4.0,
            education=[{"raw": "B.S. Computer Science"}],
            processing_time=0.05,
        )

    def rank_candidates(self, job_description, job_category, candidates, top_k=None):
        rows = [self._result(c["id"], job_description, c["text"]) for c in candidates]
        return rows if top_k is None else rows[:top_k]

    def rank_single(self, resume_text, job_description, job_category):
        return self._result("single", job_description, resume_text)


def _clear_security_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("TRIADRANK_ENV", "TRIADRANK_API_KEY", "TRIADRANK_CORS_ORIGINS", "TRUSTED_PROXIES"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    _clear_security_env(monkeypatch)
    monkeypatch.setattr(api, "pipeline", DummyEngine())
    monkeypatch.setattr(api, "RATE_LIMIT_PER_MINUTE", 0)
    monkeypatch.setattr(api, "TRUSTED_PROXIES", ())
    api._rate_limiter.clear()

    def fake_extract(self, stream):
        return VALID_TEXT

    monkeypatch.setattr(PDFTextExtractor, "extract_stream", fake_extract)
    tc = TestClient(api.app)
    yield tc
    tc.close()
    api._rate_limiter.clear()


async def _raw_asgi_post(
    path: str,
    chunks: List[bytes],
    headers: List[tuple[bytes, bytes]],
    *,
    client_addr: tuple[str, int] = ("198.51.100.10", 12345),
) -> tuple[int, dict[str, str], bytes]:
    """Send a raw chunked/streaming ASGI POST without setting Content-Length."""
    queue = list(chunks)
    sent_messages = []

    async def receive():
        if queue:
            body = queue.pop(0)
            return {"type": "http.request", "body": body, "more_body": bool(queue)}
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent_messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "client": client_addr,
        "server": ("testserver", 80),
    }
    await api.app(scope, receive, send)
    start = next(m for m in sent_messages if m["type"] == "http.response.start")
    resp_headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in start.get("headers", [])}
    body = b"".join(m.get("body", b"") for m in sent_messages if m["type"] == "http.response.body")
    return int(start["status"]), resp_headers, body


def _post_pdf(tc: TestClient, files, **form):
    return tc.post(
        "/rank/pdf",
        data={**FORM, **form},
        files=[("files", (name, data, "application/pdf")) for name, data in files],
    )


# ── Version & /capabilities ─────────────────────────────────────────


class TestVersionAndCapabilities:
    def test_version_reads_root_file_and_falls_back(self, tmp_path: Path):
        assert (ROOT / "VERSION").read_text(encoding="utf-8").strip() == "2.1.0"
        assert get_app_version() == "2.1.0"

        missing = tmp_path / "MISSING_VERSION"
        assert get_app_version(missing) == DEFAULT_APP_VERSION

        bad = tmp_path / "VERSION"
        bad.write_text("bad version!\n", encoding="utf-8")
        assert get_app_version(bad) == DEFAULT_APP_VERSION

        good = tmp_path / "VERSION"
        good.write_text("2.1.0-rc1\n", encoding="utf-8")
        assert get_app_version(good) == "2.1.0-rc1"

    def test_root_and_capabilities_contract_defaults(self, client: TestClient):
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert root_resp.json()["version"] == "2.1.0"

        cap_resp = client.get("/capabilities")
        assert cap_resp.status_code == 200
        assert cap_resp.headers["cache-control"] == "no-store"
        assert cap_resp.headers["pragma"] == "no-cache"
        assert cap_resp.headers["x-content-type-options"] == "nosniff"
        assert cap_resp.json() == {
            "version": "2.1.0",
            "max_pdf_files": 20,
            "max_pdf_bytes": 10_485_760,
            "max_batch_bytes": 26_214_400,
            "max_job_description_chars": 30_000,
            "auth_required": False,
            "ranking_version": "v2",
        }

    def test_dead_t_inf_removed_from_api_package(self):
        for py_file in (ROOT / "api").glob("*.py"):
            assert "t_inf" not in py_file.read_text(encoding="utf-8"), py_file.name


# ── Authentication ──────────────────────────────────────────────────


class TestAuthentication:
    def test_verify_bearer_token_edge_cases(self):
        assert verify_bearer_token("Bearer secret-key", "secret-key") is True
        assert verify_bearer_token("bearer secret-key", "secret-key") is True
        assert verify_bearer_token("Bearer  secret-key", "secret-key") is False
        assert verify_bearer_token("Basic secret-key", "secret-key") is False
        assert verify_bearer_token("Bearer ", "secret-key") is False
        assert verify_bearer_token("Bearer wrong", "secret-key") is False
        assert verify_bearer_token(None, "secret-key") is False
        assert verify_bearer_token("Bearer secret-key", "") is False

    def test_local_with_api_key_protects_sensitive_routes_only(self, client: TestClient, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("TRIADRANK_API_KEY", "test-secret-123")

        # Public endpoints remain open and reflect auth_required=True.
        assert client.get("/health").status_code == 200
        cap = client.get("/capabilities")
        assert cap.status_code == 200
        assert cap.json()["auth_required"] is True
        assert client.get("/categories").status_code == 200
        assert client.get("/categories/0/name").status_code == 200

        protected_calls = [
            lambda h: client.post("/rank", json={**FORM, "candidates": [{"id": "a", "text": VALID_TEXT}]}, headers=h),
            lambda h: client.post("/rank/single", json={**FORM, "candidate_text": VALID_TEXT}, headers=h),
            lambda h: client.post("/rank/pdf", data=FORM, files=[("files", ("r.pdf", VALID_PDF, "application/pdf"))], headers=h),
            lambda h: client.post("/extract", json={"resume_text": VALID_TEXT}, headers=h),
            lambda h: client.get("/runtime/stats", headers=h),
            lambda h: client.get("/diagnostics/phase2", headers=h),
            lambda h: client.get("/diagnostics/phase4", headers=h),
        ]

        for call in protected_calls:
            unauth = call({})
            assert unauth.status_code == 401
            assert unauth.headers["www-authenticate"] == "Bearer"
            assert unauth.headers["x-error-code"] == "unauthorized"
            assert unauth.headers["cache-control"] == "no-store"

            wrong = call({"Authorization": "Bearer wrong-token"})
            assert wrong.status_code == 401

        ok = client.post(
            "/rank/single",
            json={**FORM, "candidate_text": VALID_TEXT},
            headers={"Authorization": "Bearer test-secret-123"},
        )
        assert ok.status_code == 200
        assert ok.headers["cache-control"] == "no-store"

    def test_duplicate_authorization_headers_rejected(self, client: TestClient, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("TRIADRANK_API_KEY", "test-secret-123")
        status, headers, _ = asyncio.run(
            _raw_asgi_post(
                "/rank/single",
                [json.dumps({**FORM, "candidate_text": VALID_TEXT}).encode("utf-8")],
                [
                    (b"content-type", b"application/json"),
                    (b"authorization", b"Bearer test-secret-123"),
                    (b"authorization", b"Bearer bogus"),
                ],
            )
        )
        assert status == 401
        assert headers["x-error-code"] == "unauthorized"
        assert headers["cache-control"] == "no-store"

    def test_production_without_key_fails_closed_but_keeps_health_and_capabilities_public(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("TRIADRANK_ENV", "production")
        monkeypatch.delenv("TRIADRANK_API_KEY", raising=False)
        monkeypatch.delenv("TRIADRANK_REQUIRE_AUTH", raising=False)

        assert client.get("/health").status_code == 200
        cap_public = client.get("/capabilities")
        assert cap_public.status_code == 200
        assert cap_public.json()["auth_required"] is False
        assert cap_public.json()["ranking_version"] == "v2"

        monkeypatch.setenv("TRIADRANK_REQUIRE_AUTH", "1")
        cap = client.get("/capabilities")
        assert cap.status_code == 200
        assert cap.json()["auth_required"] is True

        for path, method in (
            ("/rank", "post"),
            ("/rank/single", "post"),
            ("/rank/pdf", "post"),
            ("/extract", "post"),
            ("/runtime/stats", "get"),
            ("/diagnostics/phase2", "get"),
            ("/diagnostics/phase4", "get"),
        ):
            resp = getattr(client, method)(path)
            assert resp.status_code == 503
            assert resp.headers["x-error-code"] == "auth_not_configured"
            assert resp.headers["cache-control"] == "no-store"

    def test_production_with_key_enforces_bearer(self, client: TestClient, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("TRIADRANK_ENV", "production")
        monkeypatch.setenv("TRIADRANK_API_KEY", "prod-key-xyz")

        assert client.get("/health").status_code == 200
        assert client.get("/capabilities").json()["auth_required"] is True
        assert client.get("/runtime/stats").status_code == 401
        ok = client.get("/runtime/stats", headers={"Authorization": "Bearer prod-key-xyz"})
        assert ok.status_code == 200


# ── Trusted Proxy & Bounded Rate Limiter ────────────────────────────


class TestRateLimitAndTrustedProxy:
    def test_parse_trusted_proxies_skips_invalid(self):
        nets = parse_trusted_proxies("10.0.0.0/8, not-an-ip, 127.0.0.1, ::1/128")
        assert len(nets) == 3

    def test_resolve_client_ip_trust_rules(self):
        from starlette.datastructures import Headers

        trusted = parse_trusted_proxies("10.0.0.0/8, 172.16.0.1")
        spoofed = Headers({"x-forwarded-for": "203.0.113.99", "x-real-ip": "203.0.113.88"})

        # Untrusted peer or empty trusted list ignores forwarding headers.
        assert resolve_client_ip("198.51.100.5", spoofed, trusted) == "198.51.100.5"
        assert resolve_client_ip("10.0.0.2", spoofed, ()) == "10.0.0.2"

        # Trusted peer walks XFF right-to-left to rightmost untrusted IP.
        chain = Headers({"x-forwarded-for": "1.1.1.1, 203.0.113.7, 172.16.0.1"})
        assert resolve_client_ip("10.0.0.2", chain, trusted) == "203.0.113.7"

        # Malformed hop halts walk and falls back safely.
        bad_chain = Headers({"x-forwarded-for": "203.0.113.7, garbage"})
        assert resolve_client_ip("10.0.0.2", bad_chain, trusted) == "10.0.0.2"

        # Falls back to X-Real-IP when XFF absent.
        real_only = Headers({"x-real-ip": "203.0.113.42"})
        assert resolve_client_ip("10.0.0.2", real_only, trusted) == "203.0.113.42"

    def test_bounded_rate_limiter_window_and_eviction(self):
        limiter = BoundedRateLimiter(max_keys=3, window_seconds=60.0)
        assert limiter.allow("a", 2, now=0.0) == (True, 0)
        assert limiter.allow("a", 2, now=1.0) == (True, 0)
        allowed, retry_after = limiter.allow("a", 2, now=2.0)
        assert allowed is False
        assert retry_after == 58

        # Recovers once oldest hit expires.
        assert limiter.allow("a", 2, now=61.0) == (True, 0)

        # Hard cap on keys prevents unbounded memory growth.
        for i in range(50):
            limiter.allow(f"ip-{i}", 5, now=62.0)
        assert limiter.key_count == 3

    def test_rate_limit_middleware_blocks_and_ignores_spoofed_xff(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(api, "RATE_LIMIT_PER_MINUTE", 2)
        monkeypatch.setattr(api, "TRUSTED_PROXIES", ())

        for idx in range(2):
            resp = client.post(
                "/extract",
                json={"resume_text": VALID_TEXT},
                headers={"X-Forwarded-For": f"203.0.113.{idx + 1}"},
            )
            assert resp.status_code == 200

        blocked = client.post(
            "/extract",
            json={"resume_text": VALID_TEXT},
            headers={"X-Forwarded-For": "203.0.113.200"},
        )
        assert blocked.status_code == 429
        assert int(blocked.headers["retry-after"]) >= 1
        assert blocked.headers["x-error-code"] == "rate_limit_exceeded"
        assert blocked.headers["cache-control"] == "no-store"

        # Public health/capabilities are never rate-limited.
        assert client.get("/health").status_code == 200
        assert client.get("/capabilities").status_code == 200


# ── Body Limits & Multipart Contract ────────────────────────────────


class TestBodyLimitsAndMultipart:
    def test_invalid_and_unicode_content_length_rejected_with_400(self, client: TestClient):
        for bad_cl in (b"abc", b"-1", b"10, 20", "\u00b2".encode("utf-8")):
            status, headers, _ = asyncio.run(
                _raw_asgi_post(
                    "/rank",
                    [b"{}"],
                    [(b"content-type", b"application/json"), (b"content-length", bad_cl)],
                )
            )
            assert status == 400
            assert headers["x-error-code"] == "invalid_content_length"
            assert headers["cache-control"] == "no-store"

    def test_content_length_and_chunked_caps_block_before_parsing(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(api, "MAX_JSON_BODY_BYTES", 200)
        monkeypatch.setattr(api, "MAX_BATCH_BYTES", 100)
        monkeypatch.setattr(api, "MAX_MULTIPART_OVERHEAD_BYTES", 200)

        def fail_extract(self, stream):
            pytest.fail("Oversized chunked request reached PDF extractor")

        monkeypatch.setattr(PDFTextExtractor, "extract_stream", fail_extract)

        # Declared Content-Length over cap -> 413.
        over_cl = client.post(
            "/rank",
            content=b"x" * 250,
            headers={"Content-Type": "application/json"},
        )
        assert over_cl.status_code == 413
        assert over_cl.headers["x-error-code"] == "payload_too_large"

        # Chunked JSON without Content-Length over cap -> 413.
        status_json, headers_json, _ = asyncio.run(
            _raw_asgi_post(
                "/rank",
                [b'{"job_description":"' + b"a" * 120, b"b" * 120 + b'"}'],
                [(b"content-type", b"application/json"), (b"transfer-encoding", b"chunked")],
            )
        )
        assert status_json == 413
        assert headers_json["x-error-code"] == "payload_too_large"

        # Chunked multipart without Content-Length over raw aggregate cap -> 413.
        boundary = "----triadrank-boundary"
        mp_body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="job_description"\r\n\r\nPython\r\n'
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="job_category"\r\n\r\nENGINEERING\r\n'
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="files"; filename="a.pdf"\r\n'
            f"Content-Type: application/pdf\r\n\r\n"
        ).encode("utf-8") + VALID_PDF + (b"x" * 400) + f"\r\n--{boundary}--\r\n".encode("utf-8")
        chunks = [mp_body[i : i + 100] for i in range(0, len(mp_body), 100)]
        status_mp, headers_mp, _ = asyncio.run(
            _raw_asgi_post(
                "/rank/pdf",
                chunks,
                [
                    (b"content-type", f"multipart/form-data; boundary={boundary}".encode("ascii")),
                    (b"transfer-encoding", b"chunked"),
                ],
            )
        )
        assert status_mp == 413
        assert headers_mp["x-error-code"] == "payload_too_large"

    def test_max_batch_bytes_enforces_sum_of_files(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(api, "MAX_PDF_BYTES", 80)
        monkeypatch.setattr(api, "MAX_BATCH_BYTES", 100)
        monkeypatch.setattr(api, "MAX_MULTIPART_OVERHEAD_BYTES", 1024 * 1024)

        def fail_extract(self, stream):
            pytest.fail("Batch exceeding MAX_BATCH_BYTES reached PDF extractor")

        monkeypatch.setattr(PDFTextExtractor, "extract_stream", fail_extract)

        # Each file is 60 bytes (<= MAX_PDF_BYTES=80), but sum is 120 (> MAX_BATCH_BYTES=100).
        file_a = VALID_PDF.ljust(60, b"A")
        file_b = VALID_PDF.ljust(60, b"B")
        resp = _post_pdf(client, [("a.pdf", file_a), ("b.pdf", file_b)])
        assert resp.status_code == 413
        assert "batch limit" in resp.json()["detail"].lower()

        # Direct prepare_uploads guard also enforces sum.
        from io import BytesIO
        from fastapi import UploadFile

        with pytest.raises(ValueError, match="batch limit"):
            prepare_uploads(
                [UploadFile(file=BytesIO(file_a), filename="a.pdf"), UploadFile(file=BytesIO(file_b), filename="b.pdf")],
                max_bytes=80,
                max_batch_bytes=100,
            )

    def test_multipart_field_count_type_and_extra_field_limits(self, client: TestClient):
        # Reject non-multipart and spoofed media-type prefix.
        for bad_ct in ("application/json", "multipart/form-data-evil; boundary=abc"):
            resp = client.post("/rank/pdf", content=b"x", headers={"Content-Type": bad_ct})
            assert resp.status_code == 422

        # Reject unexpected extra form field.
        extra = _post_pdf(client, [("a.pdf", VALID_PDF)], unexpected_field="boom")
        assert extra.status_code == 422
        assert extra.json()["detail"][0]["type"] == "extra_forbidden"

        # Reject too many files (> MAX_PDF_FILES) with 413 (not Starlette's 400).
        many_files = [("a.pdf", VALID_PDF)] * (api.MAX_PDF_FILES + 1)
        resp_many = _post_pdf(client, many_files)
        assert resp_many.status_code == 413

        # Reject oversized text form part (> MAX_FORM_PART_BYTES) with 413.
        oversized_part = "x" * (api.MAX_FORM_PART_BYTES + 1)
        resp_part = _post_pdf(client, [("a.pdf", VALID_PDF)], job_description=oversized_part)
        assert resp_part.status_code == 413

        # Reject too many form fields (> MAX_FORM_FIELDS) with 422.
        too_many_fields = {f"f{i}": "v" for i in range(api.MAX_FORM_FIELDS + 1)}
        resp_fields = _post_pdf(client, [("a.pdf", VALID_PDF)], **too_many_fields)
        assert resp_fields.status_code == 422
        assert "too many form fields" in resp_fields.json()["detail"][0]["msg"].lower()

        # Reject files sent as plain text field.
        text_file = client.post("/rank/pdf", data={**FORM, "files": "not-an-upload"})
        assert text_file.status_code == 422

        # Reject duplicate/invalid top_k values; allow blank top_k.
        assert _post_pdf(client, [("a.pdf", VALID_PDF)], top_k="abc").status_code == 422
        assert _post_pdf(client, [("a.pdf", VALID_PDF)], top_k=["1", "2"]).status_code == 422
        assert _post_pdf(client, [("a.pdf", VALID_PDF)], top_k="").status_code == 200

        # Reject oversized job_description text.
        too_long_jd = "x" * (api.MAX_JOB_DESCRIPTION_CHARS + 1)
        assert _post_pdf(client, [("a.pdf", VALID_PDF)], job_description=too_long_jd).status_code == 422

    def test_sanitize_filename_strips_traversal_and_controls(self):
        assert sanitize_filename("../../etc/passwd.pdf") == "passwd.pdf"
        assert sanitize_filename("C:\\secret\\bad\x00\r\nname.pdf") == "badname.pdf"
        long_name = sanitize_filename("a" * 400 + ".pdf")
        assert len(long_name) == 255
        assert long_name.endswith(".pdf")


# ── CORS, Security Headers & Log Redaction ──────────────────────────


class TestCorsHeadersAndRedaction:
    def test_resolve_cors_origins_policy(self, monkeypatch: pytest.MonkeyPatch):
        _clear_security_env(monkeypatch)
        assert resolve_cors_origins(["http://localhost:3000"]) == ["http://localhost:3000"]

        # Production defaults to same-origin only when env var unset.
        monkeypatch.setenv("TRIADRANK_ENV", "production")
        assert resolve_cors_origins(["http://localhost:3000", "*"]) == []

        # Production strips wildcard even when explicitly provided in env.
        monkeypatch.setenv("TRIADRANK_CORS_ORIGINS", "https://app.example.com, *")
        assert resolve_cors_origins() == ["https://app.example.com"]

        # Dev env override respected.
        monkeypatch.setenv("TRIADRANK_ENV", "local")
        monkeypatch.setenv("TRIADRANK_CORS_ORIGINS", "http://127.0.0.1:4173")
        assert resolve_cors_origins() == ["http://127.0.0.1:4173"]

    def test_cors_response_headers_and_no_credentials(self, client: TestClient):
        allowed = client.get("/capabilities", headers={"Origin": "http://localhost:3000"})
        assert allowed.status_code == 200
        assert allowed.headers.get("access-control-allow-origin") == "http://localhost:3000"
        assert allowed.headers.get("access-control-allow-credentials") is None
        expose = allowed.headers.get("access-control-expose-headers", "").lower()
        assert "retry-after" in expose
        assert "x-error-code" in expose

        denied = client.get("/capabilities", headers={"Origin": "https://evil.example"})
        assert denied.headers.get("access-control-allow-origin") is None

    def test_secret_redaction_filter(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("TRIADRANK_API_KEY", "super-secret-api-key")
        sample = "Authorization: Bearer abc.def token=hf_1234567890 email=user@example.com raw=super-secret-api-key"
        scrubbed = redact_sensitive_text(sample)
        assert "abc.def" not in scrubbed
        assert "hf_1234567890" not in scrubbed
        assert "user@example.com" not in scrubbed
        assert "super-secret-api-key" not in scrubbed

        flt = SecretRedactionFilter()
        record = logging.LogRecord(
            name="api.test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="Header Bearer mytok user@example.com",
            args=(),
            exc_info=None,
        )
        assert flt.filter(record) is True
        assert "mytok" not in record.getMessage()
        assert "user@example.com" not in record.getMessage()


# ── /rank/single Schema Alignment & Regressions ─────────────────────


class TestSingleRankAlignmentAndRegressions:
    def test_rank_single_preserves_legacy_and_adds_aligned_fields(self, client: TestClient):
        resp = client.post("/rank/single", json={**FORM, "candidate_text": VALID_TEXT})
        assert resp.status_code == 200
        data = resp.json()

        # Legacy keys preserved verbatim.
        for key in (
            "candidate_id",
            "final_score",
            "raw_score",
            "label",
            "label_probabilities",
            "category_match",
            "category_predicted",
            "penalty_factor",
            "skill_overlap",
            "keyword_overlap",
            "skills",
            "experience_years",
            "education",
            "score_breakdown",
            "skill_coverage",
            "matched_job_skills",
            "unmatched_job_skills",
            "evidence",
            "jd_evidence",
            "processing_time_seconds",
            "scoring_mode",
        ):
            assert key in data, f"Missing legacy field: {key}"

        assert data["label_probabilities"] == {
            "Good Fit": 0.15,
            "Potential Fit": 0.70,
            "Bad Fit": 0.15,
        }
        assert data["category_predicted"] == "INFORMATION-TECHNOLOGY"
        assert data["category_match"] is False

        # Aligned additive fields match /rank CandidateOutput contract.
        assert data["normalized_label_probabilities"] == {
            "good_fit": 0.15,
            "potential_fit": 0.70,
            "bad_fit": 0.15,
        }
        assert data["category"] == {
            "predicted": "INFORMATION-TECHNOLOGY",
            "match": False,
            "confidence": 0.88,
        }

    def test_rank_batch_error_logs_exception_type_without_message(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ):
        def boom(**kwargs):
            raise RuntimeError("sensitive resume snippet")

        monkeypatch.setattr(api.pipeline, "rank_candidates", boom)
        with caplog.at_level(logging.ERROR, logger="api.main"):
            resp = client.post("/rank", json={**FORM, "candidates": [{"id": "c1", "text": VALID_TEXT}]})
        assert resp.status_code == 500
        assert "sensitive resume snippet" not in resp.text
        assert "sensitive resume snippet" not in caplog.text
        assert "error_type=RuntimeError" in caplog.text
