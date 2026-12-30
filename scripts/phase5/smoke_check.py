"""Offline smoke verification for TriadRank ATS packaging, CI, and release images.

Uses pure Python stdlib (no httpx/pytest required) so it runs cleanly inside
minimal production and synthetic-smoke container images without extra test
dependencies, without network access, and without touching host ports 3000/8000.

Modes:
  synthetic-smoke (default):
    Pure ASGI invocation (no pipeline loaded) verifying:
      1. Root VERSION matches api.version.get_app_version().
      2. Default dev mode leaves auth optional (/capabilities reports auth_required=false).
      3. TRIADRANK_ENV=production without TRIADRANK_API_KEY fails closed (503 auth_not_configured).
      4. TRIADRANK_ENV=production with TRIADRANK_API_KEY requires exact Bearer token (401 on bad/missing).
      5. Optional GLiNER fallback contract reports gliner_status="fallback_regex" when unavailable.
      6. Optional check confirming no private skill_db.json is baked into the image.

  production:
    Loopback HTTP probe against a running production image with read-only mounted
    private assets and TRIADRANK_API_KEY from environment (never from CLI argv or
    logged):
      1. Optional non-root check (os.geteuid() != 0 on POSIX).
      2. GET /health returns 200 with status="healthy", pipeline_ready=true, models_loaded=true.
      3. GET /capabilities returns 200 with expected version and auth_required=true.
      4. Protected routes (/rank/single, /runtime/stats, /extract) reject missing/bad Bearer (401).
      5. Valid Bearer succeeds on /rank/single (finite score), /runtime/stats, and /extract.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}


class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


async def _asgi_request(
    app,
    method: str,
    path: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    json_body: Optional[dict] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    """Minimal pure-stdlib ASGI HTTP caller for zero-dependency container smoke checks."""
    body_bytes = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
    raw_headers = [
        (b"host", b"127.0.0.1"),
        (b"content-length", str(len(body_bytes)).encode("ascii")),
    ]
    if json_body is not None:
        raw_headers.append((b"content-type", b"application/json"))
    for k, v in (headers or {}).items():
        raw_headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": raw_headers,
        "client": ("127.0.0.1", 0),
        "server": ("127.0.0.1", 0),
    }

    sent_body = False

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.disconnect"}

    status_code = 500
    resp_headers: Dict[str, str] = {}
    chunks = []

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            for hk, hv in message.get("headers") or []:
                resp_headers[hk.decode("latin-1").lower()] = hv.decode("latin-1")
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    return status_code, resp_headers, b"".join(chunks)


def _validate_loopback_base_url(base_url: str) -> str:
    parsed = urlparse(base_url)
    if parsed.scheme != "http" or parsed.hostname not in _LOOPBACK_HOSTS:
        raise ValueError(f"Production smoke base_url must be http loopback (got {base_url!r}).")
    if parsed.username or parsed.password:
        raise ValueError("Production smoke base_url must not contain embedded credentials.")
    return base_url.rstrip("/")


def _build_synthetic_pdf(text: str) -> bytes:
    """Create a minimal, valid single-page PDF containing extractable ASCII text (stdlib only)."""
    safe_lines = []
    for raw_line in text.replace("\r", "\n").split("\n"):
        cleaned = "".join(ch if 32 <= ord(ch) <= 126 else " " for ch in raw_line).strip()
        if cleaned:
            cleaned = cleaned.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            safe_lines.append(cleaned)
    if not safe_lines:
        safe_lines = ["Empty resume"]

    ops = ["BT", "/F1 11 Tf", "50 740 Td", "14 TL"]
    for idx, line in enumerate(safe_lines):
        if idx == 0:
            ops.append(f"({line}) Tj")
        else:
            ops.append(f"T* ({line}) Tj")
    ops.append("ET")
    stream = "\n".join(ops).encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        b"4 0 obj\n<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def _encode_multipart(
    fields: List[Tuple[str, str]],
    files: List[Tuple[str, str, bytes, str]],
) -> Tuple[bytes, str]:
    """Encode multipart/form-data request body using stdlib only."""
    boundary = "----TriadRankSmokeBoundary7MA4YWxkTrZu0gW"
    parts: List[bytes] = []
    for name, value in fields:
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode("utf-8")
        )
    for field_name, filename, content, content_type in files:
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
            + content
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _http_raw_request(
    opener,
    base_url: str,
    method: str,
    path: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    body: Optional[bytes] = None,
    timeout: float = 15.0,
) -> Tuple[int, Dict[str, str], bytes]:
    req = Request(f"{base_url}{path}", data=body, headers=dict(headers or {}), method=method.upper())
    try:
        with opener.open(req, timeout=timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), hdrs, resp.read()
    except HTTPError as exc:
        hdrs = {k.lower(): v for k, v in exc.headers.items()}
        resp_body = exc.read()
        exc.close()
        return int(exc.code), hdrs, resp_body


def _http_json_request(
    opener,
    base_url: str,
    method: str,
    path: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    json_body: Optional[dict] = None,
    timeout: float = 15.0,
) -> Tuple[int, Dict[str, str], bytes]:
    data = json.dumps(json_body).encode("utf-8") if json_body is not None else None
    req_headers: Dict[str, str] = dict(headers or {})
    if json_body is not None:
        req_headers["Content-Type"] = "application/json"
    return _http_raw_request(opener, base_url, method, path, headers=req_headers, body=data, timeout=timeout)


def run_smoke_checks(*, check_no_private_assets: bool = False) -> dict:
    import api.main as api_main
    from api.version import get_app_version
    from models.extractor import ResumeExtractor
    from scripts.phase5.verify_assets import verify_assets

    results: Dict[str, Any] = {}

    # 1. Version parity
    version_txt = (PROJECT_ROOT / "VERSION").read_text(encoding="utf-8").strip()
    app_ver = get_app_version()
    assert version_txt == app_ver, f"VERSION mismatch: file={version_txt!r} vs api={app_ver!r}"
    results["version"] = app_ver

    async def _exercise():
        # Ensure smoke checks do not depend on a loaded ML pipeline.
        orig_pipeline = api_main.pipeline
        api_main.pipeline = None
        try:
            # 2. Dev mode (optional auth)
            with patch.dict(os.environ, {"TRIADRANK_ENV": "", "TRIADRANK_API_KEY": ""}, clear=False):
                sc, _, body = await _asgi_request(api_main.app, "GET", "/capabilities")
                assert sc == 200, f"/capabilities returned {sc}"
                caps_body = json.loads(body.decode("utf-8"))
                assert caps_body["version"] == app_ver
                assert caps_body["auth_required"] is False

                hsc, _, _ = await _asgi_request(api_main.app, "GET", "/health")
                assert hsc == 503, f"Expected /health 503 without pipeline, got {hsc}"

                esc, _, _ = await _asgi_request(
                    api_main.app,
                    "POST",
                    "/extract",
                    json_body={"resume_text": "Python engineer with 3 years experience."},
                )
                assert esc != 401, "Dev mode without API key unexpectedly returned 401"
                results["dev_mode"] = "ok"

            # 3. Production public portfolio mode (no API key, no strict flag) stays open;
            #    TRIADRANK_REQUIRE_AUTH=1 without API key still fails closed 503.
            with patch.dict(os.environ, {"TRIADRANK_ENV": "production", "TRIADRANK_API_KEY": "", "TRIADRANK_REQUIRE_AUTH": ""}, clear=False):
                sc, _, body = await _asgi_request(api_main.app, "GET", "/capabilities")
                assert sc == 200 and json.loads(body.decode("utf-8"))["auth_required"] is False

            with patch.dict(os.environ, {"TRIADRANK_ENV": "production", "TRIADRANK_API_KEY": "", "TRIADRANK_REQUIRE_AUTH": "1"}, clear=False):
                sc, _, body = await _asgi_request(api_main.app, "GET", "/capabilities")
                assert sc == 200 and json.loads(body.decode("utf-8"))["auth_required"] is True

                unconf_sc, unconf_hdrs, _ = await _asgi_request(
                    api_main.app,
                    "POST",
                    "/extract",
                    json_body={"resume_text": "Python engineer with 3 years experience."},
                )
                assert unconf_sc == 503, f"Expected 503 without key in strict auth mode, got {unconf_sc}"
                assert unconf_hdrs.get("x-error-code") == "auth_not_configured"
                results["prod_missing_key_fail_closed"] = "ok"

            # 4. Production mode with API key -> reject missing/wrong Bearer, allow valid Bearer past auth
            test_token = "smoke-test-bearer-token-only"
            with patch.dict(os.environ, {"TRIADRANK_ENV": "production", "TRIADRANK_API_KEY": test_token}, clear=False):
                r_no, _, _ = await _asgi_request(
                    api_main.app,
                    "POST",
                    "/extract",
                    json_body={"resume_text": "Python engineer with 3 years experience."},
                )
                assert r_no == 401

                r_bad, _, _ = await _asgi_request(
                    api_main.app,
                    "POST",
                    "/extract",
                    headers={"Authorization": "Bearer wrong-token"},
                    json_body={"resume_text": "Python engineer with 3 years experience."},
                )
                assert r_bad == 401

                r_ok, _, _ = await _asgi_request(
                    api_main.app,
                    "POST",
                    "/extract",
                    headers={"Authorization": f"Bearer {test_token}"},
                    json_body={"resume_text": "Python engineer with 3 years experience."},
                )
                assert r_ok == 503, f"Valid Bearer passed auth; expected unready 503, got {r_ok}"
                results["prod_bearer_auth"] = "ok"
        finally:
            api_main.pipeline = orig_pipeline

    asyncio.run(_exercise())

    # 5. GLiNER optional offline fallback contract (no network download)
    ext = object.__new__(ResumeExtractor)
    ext._gliner_model = None
    ext.use_gliner = True
    ext.gliner_model = "offline/nonexistent-gliner-smoke"
    ext.gliner_available = False
    ext.gliner_status = "pending"
    ext.gliner_error = None
    with patch.dict("sys.modules", {"gliner": None}):
        loaded = ext._ensure_gliner()
    assert loaded is False
    assert ext.gliner_status == "fallback_regex"
    assert ext.use_gliner is False
    results["gliner_offline_fallback"] = ext.gliner_status

    # 6. Optional check verifying no private skill_db.json baked into synthetic smoke image
    if check_no_private_assets:
        asset_rep = verify_assets(mode="synthetic-smoke", project_root=PROJECT_ROOT)
        assert asset_rep["ok"] is True, f"Synthetic smoke asset check failed: {asset_rep['errors']}"
        results["no_private_assets"] = "ok"

    results["ok"] = True
    return results


def run_production_smoke_checks(
    *,
    base_url: str,
    expected_version: str,
    api_key: Optional[str] = None,
    startup_timeout: float = 120.0,
    poll_interval: float = 2.0,
    request_timeout: float = 30.0,
    require_non_root: bool = False,
    check_pdf: bool = False,
) -> Dict[str, Any]:
    """Verify a running production container over loopback HTTP using stdlib only."""
    norm_url = _validate_loopback_base_url(base_url)
    token = os.environ.get("TRIADRANK_API_KEY", "") if api_key is None else api_key
    token = token.strip()
    if not token:
        raise ValueError("Production smoke requires non-empty TRIADRANK_API_KEY in environment.")
    if not expected_version or not expected_version.strip():
        raise ValueError("expected_version must be non-empty.")
    if startup_timeout <= 0 or poll_interval <= 0 or request_timeout <= 0:
        raise ValueError("Timeouts and poll_interval must be positive.")

    if require_non_root and hasattr(os, "geteuid"):
        if os.geteuid() == 0:
            raise AssertionError("Production container must run as non-root user.")

    opener = build_opener(ProxyHandler({}), _NoRedirectHandler())
    auth_hdr = {"Authorization": f"Bearer {token}"}
    bad_auth_hdr = {"Authorization": "Bearer invalid-smoke-token"}

    # 1. Wait for /health == 200 with trained models loaded
    deadline = time.monotonic() + startup_timeout
    health_body: Optional[Dict[str, Any]] = None
    last_health_state = "no response"
    while time.monotonic() < deadline:
        try:
            hsc, _, hraw = _http_json_request(opener, norm_url, "GET", "/health", timeout=min(5.0, request_timeout))
            if hsc == 200:
                parsed = json.loads(hraw.decode("utf-8"))
                if (
                    parsed.get("status") == "healthy"
                    and parsed.get("pipeline_ready") is True
                    and parsed.get("models_loaded") is True
                ):
                    health_body = parsed
                    break
                last_health_state = f"HTTP 200 unhealthy payload (status={parsed.get('status')!r})"
            else:
                last_health_state = f"HTTP {hsc}"
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            last_health_state = type(exc).__name__
        time.sleep(min(poll_interval, max(0.05, deadline - time.monotonic())))

    if health_body is None:
        raise AssertionError(
            f"Production /health did not become healthy with trained models within {startup_timeout:.0f}s "
            f"(last={last_health_state})."
        )

    # 2. /capabilities version and auth_required contract
    csc, _, craw = _http_json_request(opener, norm_url, "GET", "/capabilities", timeout=request_timeout)
    assert csc == 200, f"/capabilities returned HTTP {csc}"
    caps = json.loads(craw.decode("utf-8"))
    assert caps.get("version") == expected_version, (
        f"/capabilities version mismatch: expected={expected_version!r} actual={caps.get('version')!r}"
    )
    assert caps.get("auth_required") is True, "Production /capabilities must report auth_required=true."

    # 3. Protected POST /rank/single auth + real inference smoke
    rank_payload = {
        "candidate_text": (
            "Senior Python software engineer with 6 years experience in FastAPI, "
            "PostgreSQL, Docker, Kubernetes, PyTorch, and AWS."
        ),
        "job_description": (
            "Seeking a Senior Software Engineer skilled in Python, FastAPI, Docker, "
            "AWS, and distributed machine learning services."
        ),
        "job_category": "INFORMATION-TECHNOLOGY",
    }
    sc_no, _, _ = _http_json_request(opener, norm_url, "POST", "/rank/single", json_body=rank_payload, timeout=request_timeout)
    assert sc_no == 401, f"Unauthenticated /rank/single expected 401, got {sc_no}"
    sc_bad, _, _ = _http_json_request(
        opener, norm_url, "POST", "/rank/single", headers=bad_auth_hdr, json_body=rank_payload, timeout=request_timeout
    )
    assert sc_bad == 401, f"Wrong-token /rank/single expected 401, got {sc_bad}"
    sc_ok, _, rank_raw = _http_json_request(
        opener, norm_url, "POST", "/rank/single", headers=auth_hdr, json_body=rank_payload, timeout=request_timeout
    )
    assert sc_ok == 200, f"Authenticated /rank/single expected 200, got {sc_ok}"
    rank_body = json.loads(rank_raw.decode("utf-8"))
    final_score = rank_body.get("final_score")
    assert isinstance(final_score, (int, float)) and not isinstance(final_score, bool) and math.isfinite(float(final_score)), (
        f"Invalid final_score returned by /rank/single: {final_score!r}"
    )
    assert isinstance(rank_body.get("category_predicted"), str) and rank_body["category_predicted"], (
        "Missing category_predicted in /rank/single response."
    )

    # 4. Protected GET /runtime/stats auth + model state + no private data flag
    rsc_no, _, _ = _http_json_request(opener, norm_url, "GET", "/runtime/stats", timeout=request_timeout)
    assert rsc_no == 401, f"Unauthenticated /runtime/stats expected 401, got {rsc_no}"
    rsc_ok, _, rraw = _http_json_request(
        opener, norm_url, "GET", "/runtime/stats", headers=auth_hdr, timeout=request_timeout
    )
    assert rsc_ok == 200, f"Authenticated /runtime/stats expected 200, got {rsc_ok}"
    rstats = json.loads(rraw.decode("utf-8"))
    assert rstats.get("pipeline_ready") is True and rstats.get("models_loaded") is True
    assert rstats.get("contains_private_data") is False

    # 5. Protected POST /extract auth + extraction smoke
    ext_payload = {"resume_text": "Python engineer with 4 years of FastAPI and SQL experience."}
    esc_no, _, _ = _http_json_request(opener, norm_url, "POST", "/extract", json_body=ext_payload, timeout=request_timeout)
    assert esc_no == 401, f"Unauthenticated /extract expected 401, got {esc_no}"
    esc_ok, _, _ = _http_json_request(
        opener, norm_url, "POST", "/extract", headers=auth_hdr, json_body=ext_payload, timeout=request_timeout
    )
    assert esc_ok == 200, f"Authenticated /extract expected 200, got {esc_ok}"

    pdf_check_summary: Optional[Dict[str, Any]] = None
    if check_pdf:
        # 6. Protected POST /rank/pdf auth + synthetic PDF ranking smoke
        it_pdf = _build_synthetic_pdf(
            "Alex Rivera\n"
            "Senior Python Software Engineer\n"
            "Experience: 6 years building backend APIs and ML services.\n"
            "Skills: Python, FastAPI, Docker, Kubernetes, PostgreSQL, PyTorch, AWS.\n"
            "Education: Bachelor of Science in Computer Science."
        )
        chef_pdf = _build_synthetic_pdf(
            "Jordan Lee\n"
            "Executive Pastry Chef\n"
            "Experience: 7 years leading fine dining kitchen operations and menu planning.\n"
            "Skills: French pastry, baking, catering, food safety, kitchen inventory management.\n"
            "Education: Diploma in Culinary Arts."
        )
        mp_body, mp_ctype = _encode_multipart(
            fields=[
                (
                    "job_description",
                    "Seeking a Senior Python Software Engineer experienced with FastAPI, Docker, Kubernetes, PostgreSQL, AWS, and PyTorch.",
                ),
                ("job_category", "INFORMATION-TECHNOLOGY"),
                ("top_k", "5"),
            ],
            files=[
                ("files", "synthetic_it_engineer.pdf", it_pdf, "application/pdf"),
                ("files", "synthetic_pastry_chef.pdf", chef_pdf, "application/pdf"),
            ],
        )
        psc_no, _, _ = _http_raw_request(
            opener, norm_url, "POST", "/rank/pdf", headers={"Content-Type": mp_ctype}, body=mp_body, timeout=request_timeout
        )
        assert psc_no == 401, f"Unauthenticated /rank/pdf expected 401, got {psc_no}"
        psc_bad, _, _ = _http_raw_request(
            opener,
            norm_url,
            "POST",
            "/rank/pdf",
            headers={**bad_auth_hdr, "Content-Type": mp_ctype},
            body=mp_body,
            timeout=request_timeout,
        )
        assert psc_bad == 401, f"Wrong-token /rank/pdf expected 401, got {psc_bad}"
        psc_ok, _, praw = _http_raw_request(
            opener,
            norm_url,
            "POST",
            "/rank/pdf",
            headers={**auth_hdr, "Content-Type": mp_ctype},
            body=mp_body,
            timeout=max(request_timeout, 60.0),
        )
        assert psc_ok == 200, f"Authenticated /rank/pdf expected 200, got {psc_ok}"
        pdf_resp = json.loads(praw.decode("utf-8"))
        pdf_results = pdf_resp.get("results") or []
        pdf_docs = pdf_resp.get("documents") or []
        assert pdf_resp.get("total_candidates") == 2, f"Expected 2 total_candidates, got {pdf_resp.get('total_candidates')!r}"
        assert pdf_resp.get("returned_candidates") == 2, f"Expected 2 returned_candidates, got {pdf_resp.get('returned_candidates')!r}"
        assert len(pdf_results) == 2 and len(pdf_docs) == 2
        assert all(d.get("status") == "ranked" for d in pdf_docs), f"Unexpected document statuses: {[d.get('status') for d in pdf_docs]}"
        by_cid = {r.get("candidate_id"): r for r in pdf_results}
        assert "synthetic_it_engineer.pdf" in by_cid and "synthetic_pastry_chef.pdf" in by_cid
        it_score = by_cid["synthetic_it_engineer.pdf"].get("final_score")
        chef_score = by_cid["synthetic_pastry_chef.pdf"].get("final_score")
        assert isinstance(it_score, (int, float)) and not isinstance(it_score, bool) and math.isfinite(float(it_score))
        assert isinstance(chef_score, (int, float)) and not isinstance(chef_score, bool) and math.isfinite(float(chef_score))
        assert float(it_score) > float(chef_score), (
            f"Expected synthetic IT PDF ({it_score}) to outrank synthetic Chef PDF ({chef_score})."
        )
        assert pdf_results[0].get("candidate_id") == "synthetic_it_engineer.pdf"
        it_skills = by_cid["synthetic_it_engineer.pdf"].get("skills") or []
        assert len(it_skills) > 0, "Expected extracted skills on synthetic IT PDF."
        pdf_check_summary = {
            "ok": True,
            "returned_candidates": len(pdf_results),
            "top_candidate_id": pdf_results[0].get("candidate_id"),
            "top_score": it_score,
            "second_score": chef_score,
            "top_skill_count": len(it_skills),
        }

    summary = {
        "ok": True,
        "mode": "production",
        "version": expected_version,
        "auth_required": True,
        "models_loaded": True,
        "gliner_status": health_body.get("gliner_status"),
        "scoring_mode": rank_body.get("scoring_mode"),
        "rank_single_ok": True,
        "runtime_stats_ok": True,
        "extract_ok": True,
        "non_root_checked": bool(require_non_root and hasattr(os, "geteuid")),
    }
    if pdf_check_summary is not None:
        summary["rank_pdf"] = pdf_check_summary
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="TriadRank ATS offline smoke checks.")
    parser.add_argument("--mode", choices=("synthetic-smoke", "production"), default="synthetic-smoke")
    parser.add_argument("--check-no-private-assets", action="store_true")
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    parser.add_argument("--expected-version", default=None)
    parser.add_argument("--startup-timeout", type=float, default=120.0)
    parser.add_argument("--request-timeout", type=float, default=30.0)
    parser.add_argument("--require-non-root", action="store_true")
    parser.add_argument("--check-pdf", action="store_true")
    args = parser.parse_args(argv)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    if args.mode == "production":
        exp_ver = args.expected_version
        if not exp_ver:
            exp_ver = (PROJECT_ROOT / "VERSION").read_text(encoding="utf-8").strip()
        summary = run_production_smoke_checks(
            base_url=args.base_url,
            expected_version=exp_ver,
            startup_timeout=args.startup_timeout,
            request_timeout=args.request_timeout,
            require_non_root=args.require_non_root,
            check_pdf=args.check_pdf,
        )
    else:
        summary = run_smoke_checks(check_no_private_assets=args.check_no_private_assets)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
