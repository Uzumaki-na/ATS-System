"""Phase 5 Docker release hardening, Compose contract, and PDF smoke tests.

Strictly offline: tests static packaging invariants, dependency alignment,
synthetic PDF generation / multipart smoke checks against a local loopback
HTTP stub, and `docker compose config` validation when Docker Compose is present.
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

import pytest
import yaml

from data.pdf_processing import PDFProcessingConfig, PDFTextExtractor
from scripts.phase5 import smoke_check

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def test_dockerfile_and_dockerignore_release_hardening():
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")

    # Multi-stage Python 3.11 CPU build with offline, fail-closed, non-root defaults
    for required in (
        "FROM python:3.11-slim AS builder",
        "FROM python:3.11-slim AS runtime",
        "https://download.pytorch.org/whl/cpu",
        "USER appuser",
        "ARG INSTALL_GLINER=0",
        "ARG INSTALL_OBSERVABILITY=0",
        "ARG BAKE_MODELS=0",
        "HF_HOME=/opt/hf-cache",
        "HF_HUB_OFFLINE=1",
        "TRANSFORMERS_OFFLINE=1",
        "TRIADRANK_ENV=production",
        "MODEL_DEVICE=cpu",
        "UVICORN_WORKERS=1",
        "OTEL_EXPORTER_MODE=none",
        "> /app/BUILD_INFO",
        "Refusing to bake private data/skill_db.json into image",
        "Refusing to bake private checkpoint weights into image",
        "HEALTHCHECK",
    ):
        assert required in dockerfile, f"Missing expected Dockerfile directive: {required!r}"
    assert "> /app/VERSION" not in dockerfile

    # Build context excludes secrets, private assets, caches, tests, and local DBs
    ignore_lines = {
        line.strip()
        for line in dockerignore.splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for pattern in (
        ".git/",
        ".env",
        ".env.*",
        "datasets/",
        "checkpoints/",
        "data/skill_db.json",
        "jds/",
        "mlflow.db",
        "*.db",
        "*.sqlite",
        "**/*.pt",
        "**/*.safetensors",
        "**/*.pdf",
        "**/*.csv",
        "tests/",
        "the-lab/",
        "design-artifacts/",
        "benchmarks/",
    ):
        assert pattern in ignore_lines, f"Missing .dockerignore pattern: {pattern!r}"


def test_compose_explicit_readonly_mounts_and_fail_closed_defaults():
    compose_raw = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    compose = yaml.safe_load(compose_raw)
    svc = compose["services"]["triadrank-ats"]

    # Loopback bind by default, configurable isolated port
    ports = svc["ports"]
    assert len(ports) == 1
    assert "127.0.0.1" in str(ports[0])
    assert str(ports[0]).endswith(":8000")

    # Optional .env file so `compose config` works on clean checkouts
    env_files = svc["env_file"]
    assert isinstance(env_files, list) and len(env_files) == 1
    assert env_files[0]["path"] == ".env"
    assert env_files[0]["required"] is False

    # Fail-closed, offline CPU runtime environment
    env = svc["environment"]
    assert "${TRIADRANK_ENV:-production}" in str(env["TRIADRANK_ENV"])
    assert "TRIADRANK_API_KEY" in env
    assert "${TRIADRANK_API_KEY:-}" == str(env["TRIADRANK_API_KEY"])
    assert "${MODEL_DEVICE:-cpu}" == str(env["MODEL_DEVICE"])
    assert "${UVICORN_WORKERS:-1}" == str(env["UVICORN_WORKERS"])
    assert env["HF_HOME"] == "/opt/hf-cache"
    assert "HF_HUB_CACHE" in env
    assert "${HF_HUB_OFFLINE:-1}" == str(env["HF_HUB_OFFLINE"])
    assert "${TRANSFORMERS_OFFLINE:-1}" == str(env["TRANSFORMERS_OFFLINE"])
    assert env["TMPDIR"] == "/tmp"

    # Explicit read-only bind mounts with create_host_path=false
    mounts_by_target = {m["target"]: m for m in svc["volumes"]}
    for target in ("/app/data/skill_db.json", "/app/checkpoints", "/opt/hf-cache"):
        assert target in mounts_by_target, f"Missing required bind mount for {target}"
        m = mounts_by_target[target]
        assert m["type"] == "bind"
        assert m["read_only"] is True
        assert m["bind"]["create_host_path"] is False

    # Container hardening
    assert svc["read_only"] is True
    assert any(str(t).startswith("/tmp:") for t in svc["tmpfs"])
    assert "no-new-privileges:true" in svc["security_opt"]
    assert "ALL" in svc["cap_drop"]
    assert svc["restart"] == "unless-stopped"

    # .env.example documents all Compose configuration vars with blank secrets
    env_ex = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    for key in (
        "TRIADRANK_ENV=production",
        "TRIADRANK_API_KEY=",
        "TRIADRANK_IMAGE=",
        "BIND_ADDRESS=127.0.0.1",
        "HOST_PORT=8000",
        "TRIADRANK_SKILL_DB_PATH=",
        "TRIADRANK_CHECKPOINTS_DIR=",
        "TRIADRANK_HF_CACHE_DIR=",
        "HF_HUB_CACHE_CONTAINER=",
        "HF_HUB_OFFLINE=1",
        "TRANSFORMERS_OFFLINE=1",
        "MODEL_DEVICE=cpu",
        "UVICORN_WORKERS=1",
    ):
        assert key in env_ex, f"Missing .env.example entry: {key!r}"


def test_requirements_prod_and_ci_alignment():
    req_prod = (PROJECT_ROOT / "requirements-prod.txt").read_text(encoding="utf-8")
    req_ci = (PROJECT_ROOT / "requirements-ci.txt").read_text(encoding="utf-8")
    req_lock = (PROJECT_ROOT / "requirements-prod.lock.txt").read_text(encoding="utf-8")

    def _pkg_names(text: str) -> set[str]:
        names = set()
        for line in text.splitlines():
            s = line.split("#", 1)[0].strip()
            if not s or s.startswith("-"):
                continue
            for sep in ("==", ">=", "<=", "~=", "<", ">"):
                if sep in s:
                    s = s.split(sep, 1)[0].strip()
                    break
            names.add(s.lower())
        return names

    prod_pkgs = _pkg_names(req_prod)
    ci_pkgs = _pkg_names(req_ci)
    lock_pkgs = _pkg_names(req_lock)

    assert "-c requirements-prod.txt" in req_ci
    for forbidden in ("pytest", "httpx", "mlflow", "torchvision", "gliner"):
        assert forbidden not in prod_pkgs, f"Unexpected non-runtime package in requirements-prod.txt: {forbidden}"
        assert forbidden not in lock_pkgs, f"Unexpected non-runtime package in requirements-prod.lock.txt: {forbidden}"
    for forbidden_ci in ("mlflow", "torchvision", "gliner"):
        assert forbidden_ci not in ci_pkgs, f"Unexpected package in requirements-ci.txt: {forbidden_ci}"
    assert "pytest" in ci_pkgs and "httpx" in ci_pkgs

    for pin in ("torch==2.9.1", "transformers==4.57.6", "spacy==3.7.5", "numpy==1.26.4", "pandas==2.3.3"):
        assert pin in req_prod
        assert pin in req_ci
        assert pin in req_lock


def test_synthetic_pdf_and_multipart_encoder_round_trip():
    text = "Alex Rivera\nSenior Python Engineer\nSkills: Python, FastAPI, Docker, PostgreSQL."
    pdf_bytes = smoke_check._build_synthetic_pdf(text)
    assert pdf_bytes.startswith(b"%PDF-1.4\n")
    assert b"%%EOF" in pdf_bytes

    extractor = PDFTextExtractor(PDFProcessingConfig(cache_enabled=False))
    extracted = extractor.extract_stream(io.BytesIO(pdf_bytes))
    assert "Python" in extracted and "FastAPI" in extracted and "Docker" in extracted

    body, content_type = smoke_check._encode_multipart(
        fields=[("job_category", "INFORMATION-TECHNOLOGY")],
        files=[("files", "candidate.pdf", pdf_bytes, "application/pdf")],
    )
    assert content_type.startswith("multipart/form-data; boundary=")
    assert b'name="job_category"' in body
    assert b'filename="candidate.pdf"' in body
    assert pdf_bytes in body


def test_production_smoke_check_with_pdf_ranking():
    secret = "ephemeral-pdf-smoke-token-do-not-log"
    state = {"pdf_auth_enforced": True, "pdf_order_flipped": False}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send(self, code: int, body: dict):
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _authorized(self) -> bool:
            if self.headers.get("Authorization") == f"Bearer {secret}":
                return True
            self._send(401, {"detail": "unauthorized"})
            return False

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "healthy", "pipeline_ready": True, "models_loaded": True, "gliner_status": "fallback_regex"})
            elif self.path == "/capabilities":
                self._send(200, {"version": "2.0.0", "auth_required": True})
            elif self.path == "/runtime/stats":
                if self._authorized():
                    self._send(200, {"pipeline_ready": True, "models_loaded": True, "contains_private_data": False})
            else:
                self._send(404, {"detail": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or "0")
            if length:
                self.rfile.read(length)
            if self.path == "/rank/pdf":
                if state["pdf_auth_enforced"] and not self._authorized():
                    return
                results = [
                    {
                        "candidate_id": "synthetic_it_engineer.pdf",
                        "final_score": 0.41 if state["pdf_order_flipped"] else 0.87,
                        "skills": ["Python", "FastAPI", "Docker"],
                    },
                    {
                        "candidate_id": "synthetic_pastry_chef.pdf",
                        "final_score": 0.82 if state["pdf_order_flipped"] else 0.29,
                        "skills": ["baking"],
                    },
                ]
                if state["pdf_order_flipped"]:
                    results.reverse()
                self._send(
                    200,
                    {
                        "total_candidates": 2,
                        "returned_candidates": 2,
                        "results": results,
                        "documents": [
                            {"filename": "synthetic_it_engineer.pdf", "status": "ranked"},
                            {"filename": "synthetic_pastry_chef.pdf", "status": "ranked"},
                        ],
                    },
                )
                return
            if not self._authorized():
                return
            if self.path == "/rank/single":
                self._send(200, {"final_score": 0.84, "category_predicted": "INFORMATION-TECHNOLOGY", "scoring_mode": "weighted"})
            elif self.path == "/extract":
                self._send(200, {"skills": {"programming_language": ["Python"]}})
            else:
                self._send(404, {"detail": "not found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        res = smoke_check.run_production_smoke_checks(
            base_url=base_url,
            expected_version="2.0.0",
            api_key=secret,
            startup_timeout=5.0,
            poll_interval=0.1,
            check_pdf=True,
        )
        assert res["ok"] is True
        assert res["rank_pdf"]["ok"] is True
        assert res["rank_pdf"]["top_candidate_id"] == "synthetic_it_engineer.pdf"
        assert secret not in json.dumps(res)

        state["pdf_auth_enforced"] = False
        with pytest.raises(AssertionError, match="expected 401"):
            smoke_check.run_production_smoke_checks(
                base_url=base_url, expected_version="2.0.0", api_key=secret, startup_timeout=2.0, poll_interval=0.1, check_pdf=True
            )
        state["pdf_auth_enforced"] = True

        state["pdf_order_flipped"] = True
        with pytest.raises(AssertionError, match="outrank"):
            smoke_check.run_production_smoke_checks(
                base_url=base_url, expected_version="2.0.0", api_key=secret, startup_timeout=2.0, poll_interval=0.1, check_pdf=True
            )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_docker_compose_config_validates_if_available():
    if shutil.which("docker") is None:
        pytest.skip("docker CLI not installed")
    proc = subprocess.run(
        ["docker", "compose", "config", "--quiet"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"docker compose config failed: {proc.stderr}"
