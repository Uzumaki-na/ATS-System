"""Regression tests for Phase 5 loopback capacity & overload-recovery checks."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, Optional

import httpx
import pytest

from scripts.phase5_capacity import capacity_check as cc


def _make_response(
    status_code: int,
    json_body: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
) -> httpx.Response:
    req = httpx.Request("POST", "http://127.0.0.1:12345/rank/single")
    hdrs = dict(headers or {})
    if json_body is not None:
        return httpx.Response(status_code=status_code, json=json_body, headers=hdrs, request=req)
    return httpx.Response(status_code=status_code, headers=hdrs, request=req)


def _valid_sustained_summary(**overrides: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "total_requests": 10,
        "success_count": 10,
        "rate_limited_429_count": 0,
        "overload_503_count": 0,
        "non_overload_503_count": 0,
        "timeout_count": 0,
        "error_count": 0,
        "elapsed_seconds": 1.05,
        "throughput_rps": 9.524,
        "success_rps": 9.524,
        "latency_ms": {
            "n": 10,
            "total_ms": 500.0,
            "mean_ms": 50.0,
            "p50_ms": 48.0,
            "p95_ms": 70.0,
            "p99_ms": 75.0,
            "min_ms": 30.0,
            "max_ms": 80.0,
        },
        "success_latency_ms": {
            "n": 10,
            "total_ms": 500.0,
            "mean_ms": 50.0,
            "p50_ms": 48.0,
            "p95_ms": 70.0,
            "p99_ms": 75.0,
            "min_ms": 30.0,
            "max_ms": 80.0,
        },
    }
    base.update(overrides)
    return base


class _MockServer:
    def __init__(self, handler_fn: Callable[[BaseHTTPRequestHandler, str], None]) -> None:
        self.handler_fn = handler_fn
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def _dispatch(self, method: str) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length > 0:
                    self.rfile.read(length)
                outer.handler_fn(self, method)

            def do_GET(self) -> None:  # noqa: N802
                self._dispatch("GET")

            def do_POST(self) -> None:  # noqa: N802
                self._dispatch("POST")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self.server.server_address[1])
        assert self.port not in (3000, 8000)
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "_MockServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5.0)


def _send_json(
    handler: BaseHTTPRequestHandler,
    status: int,
    payload: Dict[str, Any],
    extra_headers: Optional[Dict[str, str]] = None,
) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    for k, v in (extra_headers or {}).items():
        handler.send_header(k, v)
    handler.end_headers()
    handler.wfile.write(body)


def test_port_and_loopback_guards() -> None:
    port = cc.pick_free_loopback_port()
    assert port > 0 and port not in cc.FORBIDDEN_SPAWN_PORTS

    for bad_port in (3000, 8000, -1, 70000, True):
        with pytest.raises(ValueError):
            cc.validate_spawn_port(bad_port)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        cc.validate_external_port_allowed("http://127.0.0.1:8000")
    with pytest.raises(ValueError):
        cc.validate_external_port_allowed("http://localhost:3000")
    with pytest.raises(ValueError):
        cc.validate_external_port_allowed("http://[::1]:8000")
    cc.validate_external_port_allowed("http://127.0.0.1:18765")

    with pytest.raises(ValueError):
        cc.run_capacity_check(
            base_url="http://127.0.0.1:18765",
            overload_burst_requests=0,
            require_overload_triggered=True,
        )


def test_classify_capacity_response_separates_429_and_overload_503() -> None:
    assert cc.classify_capacity_response(_make_response(200, {"ok": True})) == ("success", None)

    # 429 must NEVER be classified as admission overload_503 even if retryable=True.
    r429 = _make_response(
        429,
        {"detail": "Rate limit exceeded", "retryable": True},
        {"Retry-After": "1", "X-Error-Code": "rate_limit_exceeded"},
    )
    assert cc.classify_capacity_response(r429) == ("rate_limited_429", "rate_limit_exceeded")

    # Valid retryable admission overload 503.
    r503_ok = _make_response(
        503,
        {"detail": "Queue full", "code": "inference_overloaded", "retryable": True},
        {"Retry-After": "1", "X-Error-Code": "inference_overloaded"},
    )
    assert cc.classify_capacity_response(r503_ok) == ("overload_503", "inference_overloaded")

    # Invalid Retry-After header -> non_overload_503.
    r503_bad_ra = _make_response(
        503,
        {"detail": "Queue full", "code": "inference_overloaded", "retryable": True},
        {"Retry-After": "not-a-number", "X-Error-Code": "inference_overloaded"},
    )
    assert cc.classify_capacity_response(r503_bad_ra) == ("non_overload_503", "inference_overloaded")

    # Non-bool retryable -> non_overload_503.
    r503_int_retry = _make_response(
        503,
        {"detail": "Queue full", "code": "inference_overloaded", "retryable": 1},
        {"Retry-After": "1", "X-Error-Code": "inference_overloaded"},
    )
    assert cc.classify_capacity_response(r503_int_retry) == ("non_overload_503", "inference_overloaded")

    # Mismatched header code -> non_overload_503.
    r503_mismatch = _make_response(
        503,
        {"detail": "Queue full", "code": "inference_overloaded", "retryable": True},
        {"Retry-After": "1", "X-Error-Code": "inference_queue_timeout"},
    )
    assert cc.classify_capacity_response(r503_mismatch) == ("non_overload_503", "inference_queue_timeout")

    # Auth / unready 503 -> non_overload_503.
    r503_auth = _make_response(
        503,
        {"detail": "Auth missing"},
        {"X-Error-Code": "auth_not_configured"},
    )
    assert cc.classify_capacity_response(r503_auth) == ("non_overload_503", "auth_not_configured")

    assert cc.classify_capacity_response(_make_response(401, {"detail": "Unauthorized"})) == ("error", "unauthorized")
    assert cc.classify_capacity_response(_make_response(403, {"detail": "Forbidden"})) == ("error", "forbidden")
    assert cc.classify_capacity_response(_make_response(500, {"detail": "Boom"})) == ("error", "http_500")


def test_build_isolated_server_env_strips_overrides() -> None:
    dirty = {
        "MAX_CONCURRENT_INFERENCE": "8",
        "MAX_INFERENCE_QUEUE": "999",
        "INFERENCE_QUEUE_TIMEOUT_SECONDS": "1",
        "INFERENCE_RETRY_AFTER_SECONDS": "10",
        "RATE_LIMIT_PER_MINUTE": "5",
        "RATE_LIMIT_MAX_KEYS": "10",
        "MAX_PDF_FILES": "1",
        "MAX_PDF_BYTES": "1024",
        "ALLOW_RANDOM_FALLBACK": "1",
        "TRIADRANK_ENV": "production",
        "TRIADRANK_API_KEY": "should-be-stripped",
        "PATH": os.environ.get("PATH", ""),
    }
    env = cc.build_isolated_server_env(base_env=dirty, cpu_threads=2, api_key=None)
    for var in cc.ADMISSION_OVERRIDE_ENV_VARS:
        assert var not in env
    assert "TRIADRANK_ENV" not in env
    assert "TRIADRANK_API_KEY" not in env
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["MODEL_DEVICE"] == "cpu"
    assert env["OMP_NUM_THREADS"] == "2"
    assert env["MKL_NUM_THREADS"] == "2"

    env_with_key = cc.build_isolated_server_env(base_env=dirty, cpu_threads=2, api_key="secret-123")
    assert env_with_key["TRIADRANK_API_KEY"] == "secret-123"


def test_validate_sustained_results_catches_invalid_outcomes() -> None:
    assert cc.validate_sustained_results(_valid_sustained_summary(), 1.0)["valid"] is True

    # 2xx + 429 remains valid when sustained had real successes and no errors/timeouts.
    mixed = _valid_sustained_summary(
        total_requests=12,
        success_count=10,
        rate_limited_429_count=2,
        latency_ms={**_valid_sustained_summary()["latency_ms"], "n": 12},
    )
    assert cc.validate_sustained_results(mixed, 1.0)["valid"] is True

    zero_reqs = _valid_sustained_summary(
        total_requests=0,
        success_count=0,
        latency_ms={**_valid_sustained_summary()["latency_ms"], "n": 0},
        success_latency_ms={**_valid_sustained_summary()["success_latency_ms"], "n": 0},
    )
    res = cc.validate_sustained_results(zero_reqs, 1.0)
    assert res["valid"] is False and "sustained_no_requests" in res["reasons"]

    no_ok = _valid_sustained_summary(
        success_count=0,
        rate_limited_429_count=10,
        success_latency_ms={**_valid_sustained_summary()["success_latency_ms"], "n": 0},
    )
    res = cc.validate_sustained_results(no_ok, 1.0)
    assert res["valid"] is False and "sustained_no_successes" in res["reasons"]

    non_ov_503 = _valid_sustained_summary(success_count=9, non_overload_503_count=1)
    res = cc.validate_sustained_results(non_ov_503, 1.0)
    assert res["valid"] is False and any(r.startswith("sustained_non_overload_503") for r in res["reasons"])

    timeout = _valid_sustained_summary(success_count=9, timeout_count=1)
    res = cc.validate_sustained_results(timeout, 1.0)
    assert res["valid"] is False and any(r.startswith("sustained_timeouts") for r in res["reasons"])

    err = _valid_sustained_summary(success_count=9, error_count=1)
    res = cc.validate_sustained_results(err, 1.0)
    assert res["valid"] is False and any(r.startswith("sustained_errors") for r in res["reasons"])

    mismatch = _valid_sustained_summary(total_requests=11)
    res = cc.validate_sustained_results(mismatch, 1.0)
    assert res["valid"] is False and "sustained_count_mismatch" in res["reasons"]

    short_elapsed = _valid_sustained_summary(elapsed_seconds=0.2)
    res = cc.validate_sustained_results(short_elapsed, 1.0)
    assert res["valid"] is False and "sustained_duration_incomplete" in res["reasons"]

    bad_lat = _valid_sustained_summary(
        latency_ms={**_valid_sustained_summary()["latency_ms"], "p95_ms": 99.0, "max_ms": 80.0}
    )
    res = cc.validate_sustained_results(bad_lat, 1.0)
    assert res["valid"] is False and "sustained_invalid_metric:latency_ms" in res["reasons"]


def test_429_does_not_prove_admission_overload() -> None:
    state = {"lock": threading.Lock(), "in_flight": 0, "peak_in_flight": 0}

    def handler(h: BaseHTTPRequestHandler, method: str) -> None:
        if h.path == "/health":
            _send_json(h, 200, {"status": "healthy", "pipeline_ready": True, "models_loaded": True})
            return
        if h.path == "/runtime/stats":
            _send_json(h, 200, {"concurrency": {"active": 0, "queued": 0, "shutting_down": False}})
            return
        if h.path == "/rank/single":
            with state["lock"]:
                state["in_flight"] += 1
                cur = state["in_flight"]
                state["peak_in_flight"] = max(state["peak_in_flight"], cur)
            try:
                if cur >= 2:
                    time.sleep(0.05)
                    _send_json(
                        h,
                        429,
                        {"detail": "Rate limit exceeded", "retryable": True},
                        {"Retry-After": "1", "X-Error-Code": "rate_limit_exceeded"},
                    )
                    return
                time.sleep(0.08)
                _send_json(h, 200, {"final_score": 0.9})
            finally:
                with state["lock"]:
                    state["in_flight"] -= 1
            return
        _send_json(h, 404, {"detail": "not found"})

    with _MockServer(handler) as srv:
        report = cc.run_capacity_check(
            base_url=srv.base_url,
            endpoint="/rank/single",
            warmup_requests=1,
            sustained_seconds=1.0,
            sustained_concurrency=1,
            overload_burst_requests=6,
            overload_concurrency=6,
            timeout_seconds=5.0,
            recovery_timeout_seconds=10.0,
            recovery_probes=2,
            require_overload_triggered=True,
        )

    assert report["sustained_validation"]["valid"] is True
    assert report["overload_burst_summary"]["rate_limited_429_count"] > 0
    assert report["overload_burst_summary"]["overload_503_count"] == 0
    assert report["overload_burst_verification"]["admission_overload_proven"] is False
    assert report["overload_burst_verification"]["rate_limited_429_observed"] is True
    assert report["recovery"]["passed"] is False
    assert report["passed"] is False
    assert "overload_503_not_triggered_during_burst" in report["recovery"]["reasons"]
    assert "rate_limited_429_does_not_prove_admission_overload" in report["recovery"]["reasons"]


def test_overload_503_and_observed_drained_recovery_pass() -> None:
    state = {"lock": threading.Lock(), "in_flight": 0, "accepted": 0, "completed": 0, "rejected": 0}

    def handler(h: BaseHTTPRequestHandler, method: str) -> None:
        if h.path == "/health":
            _send_json(h, 200, {"status": "healthy", "pipeline_ready": True, "models_loaded": True})
            return
        if h.path == "/runtime/stats":
            with state["lock"]:
                snap = {
                    "active": 1 if state["in_flight"] > 0 else 0,
                    "queued": max(0, state["in_flight"] - 1),
                    "shutting_down": False,
                    "accepted_total": state["accepted"],
                    "completed_total": state["completed"],
                    "rejected_full_total": state["rejected"],
                    "rejected_shutdown_total": 0,
                    "queue_timeout_total": 0,
                    "cancelled_total": 0,
                    "error_total": 0,
                }
            _send_json(h, 200, {"concurrency": snap})
            return
        if h.path == "/rank/single":
            with state["lock"]:
                if state["in_flight"] >= 2:
                    state["rejected"] += 1
                    reject = True
                else:
                    state["in_flight"] += 1
                    state["accepted"] += 1
                    reject = False
            if reject:
                _send_json(
                    h,
                    503,
                    {"detail": "Queue full", "code": "inference_overloaded", "retryable": True},
                    {"Retry-After": "1", "X-Error-Code": "inference_overloaded"},
                )
                return
            try:
                time.sleep(0.08)
                _send_json(h, 200, {"final_score": 0.9})
            finally:
                with state["lock"]:
                    state["in_flight"] -= 1
                    state["completed"] += 1
            return
        _send_json(h, 404, {"detail": "not found"})

    with _MockServer(handler) as srv:
        report = cc.run_capacity_check(
            base_url=srv.base_url,
            endpoint="/rank/single",
            warmup_requests=1,
            sustained_seconds=1.0,
            sustained_concurrency=1,
            overload_burst_requests=8,
            overload_concurrency=8,
            timeout_seconds=5.0,
            recovery_timeout_seconds=10.0,
            recovery_probes=2,
            require_overload_triggered=True,
        )

    assert report["sustained_validation"]["valid"] is True
    assert report["overload_burst_summary"]["overload_503_count"] > 0
    assert report["overload_burst_verification"]["admission_overload_proven"] is True
    assert report["recovery"]["runtime_stats_observed"] is True
    assert report["recovery"]["queue_drained_before_probes"] is True
    assert report["recovery"]["queue_drained_after_probes"] is True
    assert report["recovery"]["queue_drained"] is True
    assert report["recovery"]["passed"] is True
    assert report["passed"] is True


def test_recovery_fails_when_runtime_stats_unavailable() -> None:
    def handler(h: BaseHTTPRequestHandler, method: str) -> None:
        if h.path == "/health":
            _send_json(h, 200, {"status": "healthy", "pipeline_ready": True, "models_loaded": True})
            return
        if h.path == "/runtime/stats":
            _send_json(h, 401, {"detail": "Unauthorized"}, {"X-Error-Code": "unauthorized"})
            return
        if h.path == "/rank/single":
            _send_json(h, 200, {"final_score": 0.8})
            return
        _send_json(h, 404, {"detail": "not found"})

    with _MockServer(handler) as srv:
        report = cc.run_capacity_check(
            base_url=srv.base_url,
            endpoint="/rank/single",
            warmup_requests=0,
            sustained_seconds=1.0,
            sustained_concurrency=1,
            overload_burst_requests=0,
            timeout_seconds=5.0,
            recovery_timeout_seconds=2.0,
            recovery_probes=2,
        )

    assert report["recovery"]["runtime_stats_observed"] is False
    assert report["recovery"]["queue_drained"] is False
    assert report["recovery"]["passed"] is False
    assert report["passed"] is False
    assert any("runtime_stats_unobserved_before_recovery" in r for r in report["recovery"]["reasons"])


def test_recovery_fails_when_queue_not_drained_or_stats_lost_after_probes() -> None:
    calls = {"stats": 0}

    def handler_stuck(h: BaseHTTPRequestHandler, method: str) -> None:
        if h.path == "/health":
            _send_json(h, 200, {"status": "healthy", "pipeline_ready": True, "models_loaded": True})
            return
        if h.path == "/runtime/stats":
            # Calls 1-3: before, after_sustained, and pre-probe drain check (since overload_burst=0).
            # Call 4: post-probe final check reports stuck queue.
            calls["stats"] += 1
            queued = 1 if calls["stats"] >= 4 else 0
            _send_json(h, 200, {"concurrency": {"active": 0, "queued": queued, "shutting_down": False}})
            return
        if h.path == "/rank/single":
            _send_json(h, 200, {"final_score": 0.8})
            return
        _send_json(h, 404, {"detail": "not found"})

    with _MockServer(handler_stuck) as srv:
        report = cc.run_capacity_check(
            base_url=srv.base_url,
            endpoint="/rank/single",
            warmup_requests=0,
            sustained_seconds=1.0,
            sustained_concurrency=1,
            sustained_interval_seconds=0.6,
            overload_burst_requests=0,
            timeout_seconds=5.0,
            recovery_timeout_seconds=2.0,
            recovery_probes=2,
        )

    assert report["recovery"]["runtime_stats_before_observed"] is True
    assert report["recovery"]["queue_drained_before_probes"] is True
    assert report["recovery"]["runtime_stats_after_observed"] is True
    assert report["recovery"]["queue_drained_after_probes"] is False
    assert report["recovery"]["queue_drained"] is False
    assert report["recovery"]["passed"] is False
    assert report["passed"] is False
    assert "admission_not_idle_after_recovery_probes" in report["recovery"]["reasons"]

    # Also verify losing /runtime/stats after recovery probes fails recovery.
    stats_calls = {"n": 0}

    def handler_lost_after(h: BaseHTTPRequestHandler, method: str) -> None:
        if h.path == "/health":
            _send_json(h, 200, {"status": "healthy", "pipeline_ready": True, "models_loaded": True})
            return
        if h.path == "/runtime/stats":
            stats_calls["n"] += 1
            if stats_calls["n"] <= 3:
                _send_json(h, 200, {"concurrency": {"active": 0, "queued": 0, "shutting_down": False}})
            else:
                _send_json(h, 503, {"detail": "unavailable"})
            return
        if h.path == "/rank/single":
            _send_json(h, 200, {"final_score": 0.8})
            return
        _send_json(h, 404, {"detail": "not found"})

    with _MockServer(handler_lost_after) as srv:
        report2 = cc.run_capacity_check(
            base_url=srv.base_url,
            endpoint="/rank/single",
            warmup_requests=0,
            sustained_seconds=1.0,
            sustained_concurrency=1,
            sustained_interval_seconds=0.6,
            overload_burst_requests=0,
            timeout_seconds=5.0,
            recovery_timeout_seconds=2.0,
            recovery_probes=1,
        )

    assert report2["recovery"]["runtime_stats_before_observed"] is True
    assert report2["recovery"]["runtime_stats_after_observed"] is False
    assert report2["recovery"]["queue_drained"] is False
    assert report2["recovery"]["passed"] is False
    assert report2["passed"] is False
    assert any("runtime_stats_unobserved_after_recovery_probes" in r for r in report2["recovery"]["reasons"])


def test_optional_auth_and_invalid_sustained_exit_code() -> None:
    secret = "unit-test-bearer-secret-xyz"
    state = {"stats_calls": 0}

    def auth_handler(h: BaseHTTPRequestHandler, method: str) -> None:
        if h.path == "/health":
            _send_json(h, 200, {"status": "healthy", "pipeline_ready": True, "models_loaded": True})
            return
        if h.headers.get("Authorization") != f"Bearer {secret}":
            _send_json(h, 401, {"detail": "Unauthorized"}, {"X-Error-Code": "unauthorized"})
            return
        if h.path == "/runtime/stats":
            state["stats_calls"] += 1
            _send_json(h, 200, {"concurrency": {"active": 0, "queued": 0, "shutting_down": False}})
            return
        if h.path == "/rank/single":
            _send_json(h, 200, {"final_score": 0.7})
            return
        _send_json(h, 404, {"detail": "not found"})

    with _MockServer(auth_handler) as srv:
        # With valid key: passes and secret never leaks into report JSON.
        ok_report = cc.run_capacity_check(
            base_url=srv.base_url,
            endpoint="/rank/single",
            warmup_requests=0,
            sustained_seconds=1.0,
            sustained_concurrency=1,
            overload_burst_requests=0,
            timeout_seconds=5.0,
            recovery_timeout_seconds=5.0,
            recovery_probes=2,
            api_key=secret,
        )
        assert ok_report["auth_header_configured"] is True
        assert ok_report["passed"] is True
        assert secret not in json.dumps(ok_report)

        # Without key: fails.
        bad_report = cc.run_capacity_check(
            base_url=srv.base_url,
            endpoint="/rank/single",
            warmup_requests=0,
            sustained_seconds=1.0,
            sustained_concurrency=1,
            overload_burst_requests=0,
            timeout_seconds=5.0,
            recovery_timeout_seconds=2.0,
            recovery_probes=1,
            api_key=None,
        )
        assert bad_report["sustained_validation"]["valid"] is False
        assert bad_report["passed"] is False

    # Sustained errors followed by healthy recovery must still exit non-zero (1).
    calls = {"sust": 0}

    def flaky_sustained(h: BaseHTTPRequestHandler, method: str) -> None:
        if h.path == "/health":
            _send_json(h, 200, {"status": "healthy", "pipeline_ready": True, "models_loaded": True})
            return
        if h.path == "/runtime/stats":
            _send_json(h, 200, {"concurrency": {"active": 0, "queued": 0, "shutting_down": False}})
            return
        if h.path == "/rank/single":
            calls["sust"] += 1
            if calls["sust"] == 1:
                _send_json(h, 500, {"detail": "boom"})
            else:
                _send_json(h, 200, {"final_score": 0.9})
            return
        _send_json(h, 404, {"detail": "not found"})

    with _MockServer(flaky_sustained) as srv:
        rc = cc.main([
            "--base-url", srv.base_url,
            "--warmup", "0",
            "--sustained-seconds", "1",
            "--sustained-concurrency", "1",
            "--overload-burst", "0",
            "--recovery-timeout", "5",
            "--recovery-probes", "1",
        ])
    assert rc == 1


def _pid_is_alive_windows(pid: int) -> bool:
    import ctypes
    from ctypes import wintypes

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return False
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object cleanup test")
@pytest.mark.parametrize("parent_exits_early", [False, True])
def test_windows_subprocess_tree_cleanup_does_not_touch_unrelated(parent_exits_early: bool) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        pid_file = Path(tmpdir) / "grandchild.pid"
        unrelated = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        parent_code = (
            "import pathlib, subprocess, sys, time\n"
            f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
            "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8')\n"
            + ("sys.exit(0)\n" if parent_exits_early else "time.sleep(60)\n")
        )
        parent = subprocess.Popen(
            [sys.executable, "-c", parent_code],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200),
        )
        job_handle = cc._attach_windows_job_object(parent)
        server = cc.ManagedServerProcess(proc=parent, job_handle=job_handle)
        try:
            assert job_handle is not None
            deadline = time.monotonic() + 10.0
            while not pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            assert pid_file.exists(), "Grandchild PID file was not written"
            grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
            assert _pid_is_alive_windows(grandchild_pid)
            if parent_exits_early:
                parent.wait(timeout=5.0)
                assert _pid_is_alive_windows(grandchild_pid)

            cc._stop_isolated_server(server, wait_timeout_s=5.0)
            # Idempotent second stop call.
            cc._stop_isolated_server(server, wait_timeout_s=5.0)

            wait_dead = time.monotonic() + 5.0
            while _pid_is_alive_windows(grandchild_pid) and time.monotonic() < wait_dead:
                time.sleep(0.05)
            assert not _pid_is_alive_windows(grandchild_pid), "Grandchild survived tree cleanup!"
            assert not _pid_is_alive_windows(parent.pid), "Parent survived tree cleanup!"
            assert unrelated.poll() is None, "Unrelated sibling process was unexpectedly terminated!"
        finally:
            cc._stop_isolated_server(server, wait_timeout_s=2.0)
            if unrelated.poll() is None:
                unrelated.terminate()
                unrelated.wait(timeout=5.0)
