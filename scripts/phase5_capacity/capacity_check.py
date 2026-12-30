"""Loopback-only sustained capacity & overload-recovery check for TriadRank ATS API.

Design & safety guarantees:
- Reuses ``scripts.phase4.common`` and ``scripts.phase4.load_test`` utilities where practical
  without modifying any Phase 4 script.
- Strictly refuses non-loopback targets (127.0.0.1, ::1, localhost only).
- When spawning an isolated local process, refuses ports 3000 and 8000, forces offline
  HuggingFace env vars, sets CPU thread caps, and strips admission/rate-limit overrides so
  normal default admission settings are exercised.
- Uses synthetic payloads only and NEVER records raw request/response text or API keys.
- Separately accounts for HTTP 2xx, HTTP 429 (rate limit), HTTP 503 retryable overload,
  HTTP 503 non-overload, client timeouts, and other errors.
- Includes explicit post-overload recovery verification (health, queue drain, and real
  inference probes honoring bounded Retry-After backoff) and exits non-zero on failure.
- Results reflect a bounded local run on a shared host and make NO production capacity claims.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from urllib.parse import urlparse

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase4.common import (
    check_no_private_keys,
    collect_environment_metadata,
    ensure_loopback_url,
    is_finite_number,
    is_strict_bool,
    is_strict_int,
    summarize_samples,
    utc_now_iso,
    write_json_atomic,
)
from scripts.phase4.load_test import (
    HARD_MAX_CONCURRENCY as PHASE4_MAX_CONCURRENCY,
    HARD_MAX_TIMEOUT_SECONDS,
    OVERLOAD_ERROR_CODES,
    _build_synthetic_fixture,
    _new_loopback_client,
)

# Forbidden ports for spawned isolated processes (never collide with existing services).
FORBIDDEN_SPAWN_PORTS = frozenset({3000, 8000})

# Hard safety bounds for local capacity checks.
HARD_MAX_SUSTAINED_CONCURRENCY = PHASE4_MAX_CONCURRENCY  # 16
# Overload burst must be able to exceed default max_concurrency (1) + max_queue (16) = 17.
HARD_MAX_OVERLOAD_CONCURRENCY = 32
HARD_MAX_OVERLOAD_REQUESTS = 64
HARD_MAX_SUSTAINED_SECONDS = 180.0
HARD_MAX_WARMUP_REQUESTS = 10
HARD_MAX_RECOVERY_TIMEOUT_SECONDS = 90.0
HARD_MAX_RECOVERY_PROBES = 5
HARD_MAX_BUCKET_SECONDS = 60.0

# Admission / rate-limit env vars stripped when spawning with default settings.
ADMISSION_OVERRIDE_ENV_VARS = (
    "MAX_CONCURRENT_INFERENCE",
    "MAX_INFERENCE_QUEUE",
    "INFERENCE_QUEUE_TIMEOUT_SECONDS",
    "INFERENCE_RETRY_AFTER_SECONDS",
    "RATE_LIMIT_PER_MINUTE",
    "RATE_LIMIT_MAX_KEYS",
    "MAX_PDF_FILES",
    "MAX_PDF_BYTES",
    "ALLOW_RANDOM_FALLBACK",
)

# Windows Job Object constants for safe descendant-tree termination.
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


@dataclass
class ManagedServerProcess:
    """Handle for an isolated spawned server and its process-tree boundary."""

    proc: subprocess.Popen[bytes]
    job_handle: Optional[int] = None
    process_group: bool = False
    closed: bool = False

SUPPORTED_ENDPOINTS = ("/rank/single", "/rank", "/rank/pdf", "/extract", "/health")

FORBIDDEN_OUTPUT_KEYS = (
    "candidate_text",
    "resume_text",
    "job_description",
    "authorization",
    "api_key",
    "triadrank_api_key",
    "hf_token",
)

CAPACITY_DISCLAIMER = (
    "Bounded local loopback measurement on a shared host with CPU inference and synthetic "
    "input only. Subject to OS scheduling, background processes, and thermal/CPU contention. "
    "These numbers do NOT constitute production capacity claims or SLO guarantees."
)


def _parse_retry_after_seconds(raw: Optional[str]) -> Optional[float]:
    if not raw:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        val = float(stripped)
    except ValueError:
        return None
    if not math.isfinite(val) or val < 0:
        return None
    return val


def classify_capacity_response(resp: httpx.Response) -> Tuple[str, Optional[str]]:
    """Classify an HTTP response with 429 and 503 accounted for separately.

    Returns (outcome, detail_code) where outcome is one of:
      - "success": HTTP 2xx
      - "rate_limited_429": HTTP 429 (regardless of retryable JSON field)
      - "overload_503": HTTP 503 matching retryable overload contract
      - "non_overload_503": HTTP 503 without valid overload contract (e.g. unready/auth misconfig)
      - "error": any other non-2xx HTTP status
    """
    code = int(resp.status_code)
    if 200 <= code < 300:
        return "success", None

    retry_after = (resp.headers.get("retry-after") or "").strip()
    header_code = (resp.headers.get("x-error-code") or "").strip()
    body: Optional[Dict[str, Any]] = None
    try:
        parsed = resp.json()
        if isinstance(parsed, dict):
            body = parsed
    except Exception:
        body = None

    body_code = body.get("code") if body is not None else None
    body_code_str = body_code if isinstance(body_code, str) and body_code.strip() else None

    if code == 429:
        detail = header_code or body_code_str or "http_429_rate_limited"
        return "rate_limited_429", detail

    if code == 503:
        retry_after_s = _parse_retry_after_seconds(retry_after)
        body_retryable = body.get("retryable") if body is not None else None
        valid_code = body_code_str is not None and body_code_str in OVERLOAD_ERROR_CODES
        header_consistent = (not header_code) or (header_code == body_code_str)
        if retry_after_s is not None and body_retryable is True and valid_code and header_consistent:
            return "overload_503", body_code_str
        detail = header_code or body_code_str or "http_503_non_overload"
        return "non_overload_503", detail

    if code == 401:
        return "error", header_code or "unauthorized"
    if code == 403:
        return "error", header_code or "forbidden"
    return "error", header_code or body_code_str or f"http_{code}"


def build_auth_headers(api_key: Optional[str]) -> Dict[str, str]:
    """Build Authorization header dict without ever exposing the token in reports."""
    token = (api_key or "").strip()
    if not token:
        return {}
    return {"Authorization": f"Bearer {token}"}


def resolve_api_key_from_env(env_name: str = "TRIADRANK_API_KEY") -> Optional[str]:
    if not env_name or not env_name.strip():
        return None
    val = os.environ.get(env_name.strip(), "").strip()
    return val or None


def pick_free_loopback_port(forbidden: frozenset[int] = FORBIDDEN_SPAWN_PORTS) -> int:
    """Pick an unused TCP port on 127.0.0.1 excluding forbidden ports."""
    for _ in range(20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        if port not in forbidden and port > 0:
            return port
    raise RuntimeError("Could not allocate a free loopback port outside forbidden ports.")


def validate_spawn_port(port: int) -> int:
    if isinstance(port, bool) or not isinstance(port, int):
        raise ValueError("port must be an integer.")
    if port == 0:
        return pick_free_loopback_port()
    if port < 1 or port > 65535:
        raise ValueError("port must be in [1, 65535] (or 0 for ephemeral).")
    if port in FORBIDDEN_SPAWN_PORTS:
        raise ValueError(f"Refusing forbidden port {port}; use a separate loopback port.")
    return port


def validate_external_port_allowed(base_url: str, allow_default_ports: bool = False) -> None:
    parsed = urlparse(base_url)
    port = parsed.port
    if port is None:
        return
    if not allow_default_ports and port in FORBIDDEN_SPAWN_PORTS:
        raise ValueError(
            f"Refusing target port {port} ({base_url}); use an isolated loopback port "
            "instead of existing ports 3000/8000."
        )


def build_isolated_server_env(
    base_env: Optional[Mapping[str, str]] = None,
    cpu_threads: int = 2,
    api_key: Optional[str] = None,
) -> Dict[str, str]:
    """Construct clean env for isolated local Uvicorn with default admission settings."""
    if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or cpu_threads < 1 or cpu_threads > 16:
        raise ValueError("cpu_threads must be an integer in [1, 16].")

    env = dict(os.environ if base_env is None else base_env)
    for var in ADMISSION_OVERRIDE_ENV_VARS:
        env.pop(var, None)

    # Ensure dev/local non-production mode unless caller explicitly configured an API key.
    if api_key and api_key.strip():
        env["TRIADRANK_API_KEY"] = api_key.strip()
    else:
        env.pop("TRIADRANK_API_KEY", None)
    env.pop("TRIADRANK_ENV", None)

    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["MODEL_DEVICE"] = "cpu"
    threads = str(cpu_threads)
    env["OMP_NUM_THREADS"] = threads
    env["MKL_NUM_THREADS"] = threads
    env["OPENBLAS_NUM_THREADS"] = threads
    env["NUMEXPR_NUM_THREADS"] = threads
    return env


def send_capacity_request(
    client: httpx.Client,
    base_url: str,
    endpoint: str,
    fixture: Dict[str, Any],
    timeout_s: float,
    headers: Optional[Mapping[str, str]] = None,
    started_monotonic: Optional[float] = None,
) -> Dict[str, Any]:
    req_headers = dict(headers) if headers else {}
    t0 = time.perf_counter()
    rel_t = (time.monotonic() - started_monotonic) if started_monotonic is not None else 0.0
    try:
        if endpoint == "/health":
            resp = client.get(f"{base_url}/health", timeout=timeout_s, headers=req_headers)
        elif endpoint == "/rank/pdf":
            resp = client.post(
                f"{base_url}{endpoint}",
                data=fixture["data"],
                files=fixture["files"],
                timeout=timeout_s,
                headers=req_headers,
            )
        else:
            resp = client.post(
                f"{base_url}{endpoint}",
                json=fixture["json"],
                timeout=timeout_s,
                headers=req_headers,
            )
        ms = (time.perf_counter() - t0) * 1000.0
        outcome, detail_code = classify_capacity_response(resp)
        retry_after_raw = resp.headers.get("retry-after")
        return {
            "t_offset_s": rel_t,
            "outcome": outcome,
            "status_code": int(resp.status_code),
            "detail_code": detail_code,
            "latency_ms": ms,
            "retry_after_s": _parse_retry_after_seconds(retry_after_raw),
        }
    except httpx.TimeoutException:
        return {
            "t_offset_s": rel_t,
            "outcome": "timeout",
            "status_code": None,
            "detail_code": "client_timeout",
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "retry_after_s": None,
        }
    except Exception:
        return {
            "t_offset_s": rel_t,
            "outcome": "error",
            "status_code": None,
            "detail_code": "client_error",
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "retry_after_s": None,
        }


def aggregate_capacity_rows(rows: Sequence[Mapping[str, Any]], elapsed_s: float) -> Dict[str, Any]:
    latencies = [float(r["latency_ms"]) for r in rows]
    ok_latencies = [float(r["latency_ms"]) for r in rows if r["outcome"] == "success"]
    rl_latencies = [float(r["latency_ms"]) for r in rows if r["outcome"] == "rate_limited_429"]
    ov_latencies = [float(r["latency_ms"]) for r in rows if r["outcome"] == "overload_503"]

    success = len(ok_latencies)
    rate_limited_429 = len(rl_latencies)
    overload_503 = len(ov_latencies)
    non_overload_503 = sum(1 for r in rows if r["outcome"] == "non_overload_503")
    timeout = sum(1 for r in rows if r["outcome"] == "timeout")
    error = sum(1 for r in rows if r["outcome"] == "error")

    status_hist: Dict[str, int] = {}
    rate_limit_429_codes: Dict[str, int] = {}
    overload_503_codes: Dict[str, int] = {}
    non_overload_503_codes: Dict[str, int] = {}
    error_codes: Dict[str, int] = {}
    retry_after_vals: List[float] = []

    for r in rows:
        sc = r.get("status_code")
        key = str(sc) if sc is not None else "none"
        status_hist[key] = status_hist.get(key, 0) + 1
        dcode = r.get("detail_code")
        outcome = r.get("outcome")
        if outcome == "rate_limited_429" and dcode:
            rate_limit_429_codes[dcode] = rate_limit_429_codes.get(dcode, 0) + 1
        elif outcome == "overload_503" and dcode:
            overload_503_codes[dcode] = overload_503_codes.get(dcode, 0) + 1
        elif outcome == "non_overload_503" and dcode:
            non_overload_503_codes[dcode] = non_overload_503_codes.get(dcode, 0) + 1
        elif outcome == "error" and dcode:
            error_codes[dcode] = error_codes.get(dcode, 0) + 1
        ra = r.get("retry_after_s")
        if ra is not None and is_finite_number(ra):
            retry_after_vals.append(float(ra))

    total = len(rows)
    safe_elapsed = elapsed_s if elapsed_s > 0 else 0.0
    return {
        "total_requests": total,
        "success_count": success,
        "rate_limited_429_count": rate_limited_429,
        "overload_503_count": overload_503,
        "non_overload_503_count": non_overload_503,
        "timeout_count": timeout,
        "error_count": error,
        "status_codes": status_hist,
        "rate_limit_429_codes": rate_limit_429_codes,
        "overload_503_codes": overload_503_codes,
        "non_overload_503_codes": non_overload_503_codes,
        "error_codes": error_codes,
        "retry_after_seconds": {
            "count": len(retry_after_vals),
            "min": round(min(retry_after_vals), 3) if retry_after_vals else None,
            "max": round(max(retry_after_vals), 3) if retry_after_vals else None,
        },
        "elapsed_seconds": round(safe_elapsed, 3),
        "throughput_rps": round(total / safe_elapsed, 3) if safe_elapsed > 0 else 0.0,
        "success_rps": round(success / safe_elapsed, 3) if safe_elapsed > 0 else 0.0,
        "latency_ms": summarize_samples(latencies),
        "success_latency_ms": summarize_samples(ok_latencies),
        "rate_limited_429_latency_ms": summarize_samples(rl_latencies),
        "overload_503_latency_ms": summarize_samples(ov_latencies),
    }


def build_time_buckets(
    rows: Sequence[Mapping[str, Any]],
    bucket_seconds: float,
    total_elapsed_s: float,
) -> List[Dict[str, Any]]:
    if not rows or bucket_seconds <= 0:
        return []
    n_buckets = max(1, int(math.ceil(max(total_elapsed_s, max(float(r.get("t_offset_s", 0.0)) for r in rows) + 1e-6) / bucket_seconds)))
    buckets: List[List[Mapping[str, Any]]] = [[] for _ in range(n_buckets)]
    for r in rows:
        idx = int(max(0.0, float(r.get("t_offset_s", 0.0))) // bucket_seconds)
        if idx >= n_buckets:
            idx = n_buckets - 1
        buckets[idx].append(r)

    out: List[Dict[str, Any]] = []
    for idx, b_rows in enumerate(buckets):
        start_s = round(idx * bucket_seconds, 2)
        end_s = round(min(total_elapsed_s, (idx + 1) * bucket_seconds), 2)
        span_s = max(end_s - start_s, 1e-3)
        agg = aggregate_capacity_rows(b_rows, span_s)
        out.append({
            "window_start_s": start_s,
            "window_end_s": end_s,
            "total_requests": agg["total_requests"],
            "success_count": agg["success_count"],
            "rate_limited_429_count": agg["rate_limited_429_count"],
            "overload_503_count": agg["overload_503_count"],
            "non_overload_503_count": agg["non_overload_503_count"],
            "timeout_count": agg["timeout_count"],
            "error_count": agg["error_count"],
            "throughput_rps": agg["throughput_rps"],
            "p50_ms": agg["latency_ms"]["p50_ms"],
            "p95_ms": agg["latency_ms"]["p95_ms"],
        })
    return out


def _check_health_once(
    client: httpx.Client,
    base_url: str,
    timeout_s: float,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        resp = client.get(f"{base_url}/health", timeout=timeout_s)
        ms = (time.perf_counter() - t0) * 1000.0
        healthy = False
        if resp.status_code == 200:
            try:
                hb = resp.json()
                healthy = (
                    isinstance(hb, dict)
                    and hb.get("status") == "healthy"
                    and is_strict_bool(hb.get("pipeline_ready"))
                    and hb["pipeline_ready"] is True
                    and is_strict_bool(hb.get("models_loaded"))
                    and hb["models_loaded"] is True
                )
            except Exception:
                healthy = False
        return {"ok": healthy, "status_code": int(resp.status_code), "latency_ms": ms}
    except Exception:
        return {"ok": False, "status_code": None, "latency_ms": (time.perf_counter() - t0) * 1000.0}


_SUSTAINED_COUNT_FIELDS = (
    "total_requests",
    "success_count",
    "rate_limited_429_count",
    "overload_503_count",
    "non_overload_503_count",
    "timeout_count",
    "error_count",
)


def _is_valid_latency_summary(summary: Any) -> bool:
    if not isinstance(summary, Mapping):
        return False
    n = summary.get("n")
    if not is_strict_int(n) or n < 0:
        return False
    fields = ("total_ms", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "min_ms", "max_ms")
    for field in fields:
        val = summary.get(field)
        if not is_finite_number(val) or float(val) < 0.0:
            return False
    if n > 0:
        lo = float(summary["min_ms"])
        p50 = float(summary["p50_ms"])
        p95 = float(summary["p95_ms"])
        p99 = float(summary["p99_ms"])
        hi = float(summary["max_ms"])
        if not (lo <= p50 <= p95 <= p99 <= hi):
            return False
    return True


def validate_sustained_results(
    sustained_summary: Mapping[str, Any],
    sustained_seconds_requested: float,
    elapsed_tolerance_s: float = 0.25,
) -> Dict[str, Any]:
    """Validate that a sustained load phase actually produced valid measurements."""
    reasons: List[str] = []
    counts: Dict[str, int] = {}
    counts_valid = True
    for field in _SUSTAINED_COUNT_FIELDS:
        val = sustained_summary.get(field)
        if not is_strict_int(val) or val < 0:
            counts_valid = False
            reasons.append(f"sustained_invalid_count:{field}")
        else:
            counts[field] = val

    if counts_valid:
        outcome_sum = (
            counts["success_count"]
            + counts["rate_limited_429_count"]
            + counts["overload_503_count"]
            + counts["non_overload_503_count"]
            + counts["timeout_count"]
            + counts["error_count"]
        )
        if outcome_sum != counts["total_requests"]:
            reasons.append("sustained_count_mismatch")
        if counts["total_requests"] == 0:
            reasons.append("sustained_no_requests")
        elif counts["success_count"] == 0:
            reasons.append("sustained_no_successes")
        if counts["non_overload_503_count"] > 0:
            reasons.append(f"sustained_non_overload_503:{counts['non_overload_503_count']}")
        if counts["timeout_count"] > 0:
            reasons.append(f"sustained_timeouts:{counts['timeout_count']}")
        if counts["error_count"] > 0:
            reasons.append(f"sustained_errors:{counts['error_count']}")

    elapsed = sustained_summary.get("elapsed_seconds")
    if not is_finite_number(elapsed) or float(elapsed) <= 0.0:
        reasons.append("sustained_invalid_elapsed")
    elif float(elapsed) + elapsed_tolerance_s < float(sustained_seconds_requested):
        reasons.append("sustained_duration_incomplete")

    for rate_field in ("throughput_rps", "success_rps"):
        val = sustained_summary.get(rate_field)
        if not is_finite_number(val) or float(val) < 0.0:
            reasons.append(f"sustained_invalid_metric:{rate_field}")

    for lat_field in ("latency_ms", "success_latency_ms"):
        if not _is_valid_latency_summary(sustained_summary.get(lat_field)):
            reasons.append(f"sustained_invalid_metric:{lat_field}")

    if counts_valid and _is_valid_latency_summary(sustained_summary.get("latency_ms")):
        if sustained_summary["latency_ms"]["n"] != counts["total_requests"]:
            reasons.append("sustained_latency_sample_mismatch")
    if counts_valid and _is_valid_latency_summary(sustained_summary.get("success_latency_ms")):
        if sustained_summary["success_latency_ms"]["n"] != counts["success_count"]:
            reasons.append("sustained_success_latency_sample_mismatch")

    return {
        "valid": len(reasons) == 0,
        "reasons": reasons,
    }


def _is_queue_drained_snapshot(snap: Optional[Mapping[str, Any]]) -> bool:
    if not isinstance(snap, Mapping):
        return False
    return (
        is_strict_int(snap.get("active"))
        and snap["active"] == 0
        and is_strict_int(snap.get("queued"))
        and snap["queued"] == 0
        and is_strict_bool(snap.get("shutting_down"))
        and snap["shutting_down"] is False
    )


def _fetch_runtime_concurrency(
    client: httpx.Client,
    base_url: str,
    headers: Mapping[str, str],
) -> Tuple[Optional[Dict[str, Any]], Optional[int]]:
    try:
        resp = client.get(f"{base_url}/runtime/stats", timeout=5.0, headers=dict(headers))
        status = int(resp.status_code)
        if status != 200:
            return None, status
        body = resp.json()
        if isinstance(body, dict) and isinstance(body.get("concurrency"), dict):
            return dict(body["concurrency"]), status
        return None, status
    except Exception:
        return None, None


def wait_for_server_ready(
    base_url: str,
    timeout_seconds: float,
    poll_interval_seconds: float = 0.5,
) -> float:
    deadline = time.monotonic() + timeout_seconds
    started = time.monotonic()
    last_status: Any = None
    with _new_loopback_client() as client:
        while time.monotonic() < deadline:
            res = _check_health_once(client, base_url, timeout_s=min(5.0, timeout_seconds))
            last_status = res["status_code"]
            if res["ok"]:
                return round(time.monotonic() - started, 3)
            time.sleep(poll_interval_seconds)
    raise RuntimeError(
        f"Isolated server at {base_url} did not become ready within {timeout_seconds:.1f}s "
        f"(last /health status={last_status})."
    )


def _get_windows_kernel32() -> Any:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = ctypes.c_void_p
    kernel32.SetInformationJobObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.TerminateJobObject.argtypes = [ctypes.c_void_p, wintypes.UINT]
    kernel32.TerminateJobObject.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = wintypes.BOOL
    return kernel32


def _attach_windows_job_object(proc: subprocess.Popen[bytes]) -> Optional[int]:
    """Bind spawned process (and its future descendants) to a kill-on-close Job Object."""
    if os.name != "nt":
        return None
    handle = getattr(proc, "_handle", None)
    if not handle:
        return None
    kernel32 = _get_windows_kernel32()
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    try:
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = kernel32.SetInformationJobObject(
            job,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            kernel32.CloseHandle(job)
            return None
        assigned = kernel32.AssignProcessToJobObject(job, ctypes.c_void_p(int(handle)))
        if not assigned:
            kernel32.CloseHandle(job)
            return None
        return int(job)
    except Exception:
        kernel32.CloseHandle(job)
        return None


def _taskkill_pid_tree(pid: int, timeout_s: float = 10.0) -> None:
    """Fallback tree cleanup targeting only the exact spawned PID (never image names)."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return
    try:
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            check=False,
        )
    except Exception:
        pass


def _start_isolated_server(
    port: int,
    cpu_threads: int,
    api_key: Optional[str],
    startup_timeout_seconds: float,
) -> Tuple[ManagedServerProcess, str, float]:
    env = build_isolated_server_env(cpu_threads=cpu_threads, api_key=api_key)
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "api.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--workers",
        "1",
        "--log-level",
        "warning",
    ]
    popen_kwargs: Dict[str, Any] = {
        "cwd": str(PROJECT_ROOT),
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    process_group = False
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
    else:
        popen_kwargs["start_new_session"] = True
        process_group = True

    proc = subprocess.Popen(cmd, **popen_kwargs)
    job_handle = _attach_windows_job_object(proc) if os.name == "nt" else None
    server = ManagedServerProcess(
        proc=proc,
        job_handle=job_handle,
        process_group=process_group,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        ready_s = wait_for_server_ready(base_url, timeout_seconds=startup_timeout_seconds)
    except Exception:
        _stop_isolated_server(server)
        raise
    return server, base_url, ready_s


def _stop_isolated_server(
    server: Union[ManagedServerProcess, subprocess.Popen[bytes]],
    wait_timeout_s: float = 10.0,
) -> None:
    if isinstance(server, ManagedServerProcess):
        managed = server
    else:
        managed = ManagedServerProcess(proc=server)

    if managed.closed:
        return
    proc = managed.proc
    try:
        if os.name == "nt":
            if managed.job_handle is not None:
                kernel32 = _get_windows_kernel32()
                job_ptr = ctypes.c_void_p(managed.job_handle)
                try:
                    if proc.poll() is None:
                        try:
                            proc.terminate()
                            proc.wait(timeout=min(wait_timeout_s, 5.0))
                        except subprocess.TimeoutExpired:
                            pass
                    # TerminateJobObject kills any surviving descendant even if the
                    # launcher root process already exited.
                    kernel32.TerminateJobObject(job_ptr, 1)
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        pass
                finally:
                    kernel32.CloseHandle(job_ptr)
                    managed.job_handle = None
            else:
                # Fallback without Job Object: kill the exact spawned PID tree only.
                _taskkill_pid_tree(proc.pid, timeout_s=max(5.0, wait_timeout_s))
                if proc.poll() is None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=min(wait_timeout_s, 5.0))
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        try:
                            proc.wait(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            pass
                else:
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass
        else:
            if managed.process_group:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=wait_timeout_s)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        pass
            elif proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=wait_timeout_s)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        pass
    finally:
        managed.closed = True


def _compute_counter_delta(
    before: Optional[Mapping[str, Any]],
    after: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, int]]:
    if not before or not after:
        return None
    fields = (
        "accepted_total",
        "completed_total",
        "rejected_full_total",
        "rejected_shutdown_total",
        "queue_timeout_total",
        "cancelled_total",
        "error_total",
    )
    delta: Dict[str, int] = {}
    for key in fields:
        b_val = before.get(key)
        a_val = after.get(key)
        if isinstance(b_val, int) and not isinstance(b_val, bool) and isinstance(a_val, int) and not isinstance(a_val, bool):
            delta[key] = a_val - b_val
    return delta


def run_capacity_check(
    base_url: str,
    endpoint: str = "/rank/single",
    warmup_requests: int = 2,
    sustained_seconds: float = 60.0,
    sustained_concurrency: int = 1,
    sustained_interval_seconds: float = 0.0,
    bucket_seconds: float = 10.0,
    overload_burst_requests: int = 24,
    overload_concurrency: int = 24,
    timeout_seconds: float = 45.0,
    recovery_timeout_seconds: float = 70.0,
    recovery_probes: int = 2,
    health_interval_seconds: float = 0.5,
    api_key: Optional[str] = None,
    require_overload_triggered: bool = False,
    spawned_local: bool = False,
    startup_ready_seconds: Optional[float] = None,
    cpu_threads_requested: Optional[int] = None,
) -> Dict[str, Any]:
    safe_url = ensure_loopback_url(base_url)
    if endpoint not in SUPPORTED_ENDPOINTS:
        raise ValueError(f"Unsupported endpoint '{endpoint}'.")
    if isinstance(warmup_requests, bool) or not isinstance(warmup_requests, int) or not (0 <= warmup_requests <= HARD_MAX_WARMUP_REQUESTS):
        raise ValueError(f"warmup_requests must be in [0, {HARD_MAX_WARMUP_REQUESTS}].")
    if not is_finite_number(sustained_seconds) or not (1.0 <= sustained_seconds <= HARD_MAX_SUSTAINED_SECONDS):
        raise ValueError(f"sustained_seconds must be in [1, {HARD_MAX_SUSTAINED_SECONDS}].")
    if isinstance(sustained_concurrency, bool) or not isinstance(sustained_concurrency, int) or not (1 <= sustained_concurrency <= HARD_MAX_SUSTAINED_CONCURRENCY):
        raise ValueError(f"sustained_concurrency must be in [1, {HARD_MAX_SUSTAINED_CONCURRENCY}].")
    if not is_finite_number(sustained_interval_seconds) or sustained_interval_seconds < 0:
        raise ValueError("sustained_interval_seconds must be finite and >= 0.")
    if not is_finite_number(bucket_seconds) or not (1.0 <= bucket_seconds <= HARD_MAX_BUCKET_SECONDS):
        raise ValueError(f"bucket_seconds must be in [1, {HARD_MAX_BUCKET_SECONDS}].")
    if isinstance(overload_burst_requests, bool) or not isinstance(overload_burst_requests, int) or not (0 <= overload_burst_requests <= HARD_MAX_OVERLOAD_REQUESTS):
        raise ValueError(f"overload_burst_requests must be in [0, {HARD_MAX_OVERLOAD_REQUESTS}].")
    if isinstance(overload_concurrency, bool) or not isinstance(overload_concurrency, int) or not (1 <= overload_concurrency <= HARD_MAX_OVERLOAD_CONCURRENCY):
        raise ValueError(f"overload_concurrency must be in [1, {HARD_MAX_OVERLOAD_CONCURRENCY}].")
    if not is_finite_number(timeout_seconds) or not (0.1 <= timeout_seconds <= HARD_MAX_TIMEOUT_SECONDS):
        raise ValueError(f"timeout_seconds must be in [0.1, {HARD_MAX_TIMEOUT_SECONDS}].")
    if not is_finite_number(recovery_timeout_seconds) or not (1.0 <= recovery_timeout_seconds <= HARD_MAX_RECOVERY_TIMEOUT_SECONDS):
        raise ValueError(f"recovery_timeout_seconds must be in [1, {HARD_MAX_RECOVERY_TIMEOUT_SECONDS}].")
    if isinstance(recovery_probes, bool) or not isinstance(recovery_probes, int) or not (1 <= recovery_probes <= HARD_MAX_RECOVERY_PROBES):
        raise ValueError(f"recovery_probes must be in [1, {HARD_MAX_RECOVERY_PROBES}].")
    if not is_finite_number(health_interval_seconds) or health_interval_seconds <= 0:
        raise ValueError("health_interval_seconds must be finite and > 0.")
    if require_overload_triggered and overload_burst_requests <= 0:
        raise ValueError("require_overload_triggered requires overload_burst_requests > 0.")

    auth_headers = build_auth_headers(api_key)
    fixture = _build_synthetic_fixture(endpoint)

    health_probes: List[Dict[str, Any]] = []
    stop_health = threading.Event()

    def _health_worker() -> None:
        with _new_loopback_client() as h_client:
            while not stop_health.is_set():
                health_probes.append(_check_health_once(h_client, safe_url, timeout_s=min(5.0, timeout_seconds)))
                stop_health.wait(health_interval_seconds)

    warmup_rows: List[Dict[str, Any]] = []
    sustained_rows: List[Dict[str, Any]] = []
    overload_rows: List[Dict[str, Any]] = []
    recovery_rows: List[Dict[str, Any]] = []

    warmup_elapsed = 0.0
    sustained_elapsed = 0.0
    overload_elapsed = 0.0

    stats_before: Optional[Dict[str, Any]] = None
    stats_before_status: Optional[int] = None
    stats_after_sustained: Optional[Dict[str, Any]] = None
    stats_after_overload: Optional[Dict[str, Any]] = None
    stats_after_recovery: Optional[Dict[str, Any]] = None

    with _new_loopback_client() as client:
        stats_before, stats_before_status = _fetch_runtime_concurrency(client, safe_url, auth_headers)

        # 1. Warmup phase
        t_warm = time.perf_counter()
        for _ in range(warmup_requests):
            warmup_rows.append(
                send_capacity_request(client, safe_url, endpoint, fixture, timeout_seconds, auth_headers, t_warm)
            )
        warmup_elapsed = time.perf_counter() - t_warm

        # Start concurrent /health responsiveness monitor across sustained + overload + recovery.
        health_thread = threading.Thread(target=_health_worker, daemon=True)
        health_thread.start()
        try:
            # 2. Sustained steady-load phase
            sustained_lock = threading.Lock()
            t_sust_mono = time.monotonic()
            sust_deadline = t_sust_mono + sustained_seconds

            def _sustained_worker() -> None:
                with _new_loopback_client() as w_client:
                    while time.monotonic() < sust_deadline:
                        row = send_capacity_request(
                            w_client,
                            safe_url,
                            endpoint,
                            fixture,
                            timeout_seconds,
                            auth_headers,
                            t_sust_mono,
                        )
                        with sustained_lock:
                            sustained_rows.append(row)
                        if sustained_interval_seconds > 0:
                            remaining = sust_deadline - time.monotonic()
                            if remaining <= 0:
                                break
                            time.sleep(min(sustained_interval_seconds, remaining))

            with ThreadPoolExecutor(max_workers=sustained_concurrency) as pool:
                futs = [pool.submit(_sustained_worker) for _ in range(sustained_concurrency)]
                for fut in as_completed(futs):
                    fut.result()
            sustained_elapsed = time.monotonic() - t_sust_mono
            stats_after_sustained, _ = _fetch_runtime_concurrency(client, safe_url, auth_headers)

            # 3. Bounded overload burst phase (intentionally exceeds default concurrency+queue if configured)
            if overload_burst_requests > 0:
                t_ov_mono = time.monotonic()
                effective_ov_conc = min(overload_concurrency, overload_burst_requests)
                # Use per-thread httpx clients so connection pool size never throttles the burst.
                local_clients = threading.local()
                created_clients: List[httpx.Client] = []
                created_lock = threading.Lock()

                def _burst_task(_: int) -> Dict[str, Any]:
                    c = getattr(local_clients, "client", None)
                    if c is None:
                        c = _new_loopback_client()
                        local_clients.client = c
                        with created_lock:
                            created_clients.append(c)
                    return send_capacity_request(
                        c, safe_url, endpoint, fixture, timeout_seconds, auth_headers, t_ov_mono
                    )

                try:
                    with ThreadPoolExecutor(max_workers=effective_ov_conc) as pool:
                        futs = [pool.submit(_burst_task, i) for i in range(overload_burst_requests)]
                        for fut in as_completed(futs):
                            overload_rows.append(fut.result())
                finally:
                    for c in created_clients:
                        c.close()
                overload_elapsed = time.monotonic() - t_ov_mono
                stats_after_overload, _ = _fetch_runtime_concurrency(client, safe_url, auth_headers)
            else:
                stats_after_overload = stats_after_sustained

            # 4. Explicit recovery verification phase
            recovery_started = time.monotonic()
            recovery_deadline = recovery_started + recovery_timeout_seconds
            recovery_reasons: List[str] = []
            health_recovered = False
            runtime_stats_before_observed = False
            queue_drained_before_probes = False
            runtime_stats_after_observed = False
            queue_drained_after_probes = False
            last_stats_before_status: Optional[int] = None
            last_stats_after_status: Optional[int] = None
            attempts = 0
            successes_in_row = 0

            # Wait for /health == 200 healthy AND observed drained admission queue.
            while time.monotonic() < recovery_deadline:
                h_res = _check_health_once(client, safe_url, timeout_s=min(5.0, timeout_seconds))
                health_recovered = bool(h_res["ok"])
                snap, snap_status = _fetch_runtime_concurrency(client, safe_url, auth_headers)
                last_stats_before_status = snap_status
                if snap is not None:
                    runtime_stats_before_observed = True
                    stats_after_recovery = snap
                    queue_drained_before_probes = _is_queue_drained_snapshot(snap)
                else:
                    queue_drained_before_probes = False

                if health_recovered and runtime_stats_before_observed and queue_drained_before_probes:
                    break
                remaining = recovery_deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(0.5, remaining))

            if not health_recovered:
                recovery_reasons.append("health_not_recovered")
            if not runtime_stats_before_observed:
                suffix = f":status={last_stats_before_status}" if last_stats_before_status is not None else ""
                recovery_reasons.append(f"runtime_stats_unobserved_before_recovery{suffix}")
            elif not queue_drained_before_probes:
                recovery_reasons.append("admission_queue_not_drained")

            # Run real post-recovery inference probes, honoring bounded Retry-After if 429/503.
            while successes_in_row < recovery_probes and time.monotonic() < recovery_deadline:
                remaining = recovery_deadline - time.monotonic()
                if remaining <= 0:
                    break
                attempts += 1
                row = send_capacity_request(
                    client,
                    safe_url,
                    endpoint,
                    fixture,
                    timeout_s=min(timeout_seconds, remaining),
                    headers=auth_headers,
                    started_monotonic=recovery_started,
                )
                recovery_rows.append(row)
                if row["outcome"] == "success":
                    successes_in_row += 1
                elif row["outcome"] in ("rate_limited_429", "overload_503"):
                    successes_in_row = 0
                    wait_s = row.get("retry_after_s")
                    if wait_s is None:
                        wait_s = 1.0
                    remaining_after = recovery_deadline - time.monotonic()
                    if remaining_after <= 0:
                        break
                    wait_s = max(0.5, min(wait_s, remaining_after))
                    time.sleep(wait_s)
                else:
                    successes_in_row = 0
                    recovery_reasons.append(f"unexpected_recovery_probe_outcome:{row['outcome']}:{row['detail_code']}")
                    break

            recovery_elapsed = time.monotonic() - recovery_started
            if successes_in_row < recovery_probes:
                recovery_reasons.append(
                    f"insufficient_recovery_probe_successes:{successes_in_row}/{recovery_probes}"
                )

            final_snap, final_status = _fetch_runtime_concurrency(client, safe_url, auth_headers)
            last_stats_after_status = final_status
            if final_snap is not None:
                stats_after_recovery = final_snap
                runtime_stats_after_observed = True
                if _is_queue_drained_snapshot(final_snap):
                    queue_drained_after_probes = True
                elif final_snap.get("shutting_down") is not False:
                    queue_drained_after_probes = False
                    recovery_reasons.append("admission_shutting_down_after_recovery")
                else:
                    queue_drained_after_probes = False
                    recovery_reasons.append("admission_not_idle_after_recovery_probes")
            else:
                runtime_stats_after_observed = False
                queue_drained_after_probes = False
                suffix = f":status={last_stats_after_status}" if last_stats_after_status is not None else ""
                recovery_reasons.append(f"runtime_stats_unobserved_after_recovery_probes{suffix}")

            runtime_stats_observed = runtime_stats_before_observed and runtime_stats_after_observed
            queue_drained = queue_drained_before_probes and queue_drained_after_probes

            ov_503_count = sum(1 for r in overload_rows if r["outcome"] == "overload_503")
            ov_429_count = sum(1 for r in overload_rows if r["outcome"] == "rate_limited_429")
            ov_other_503_count = sum(1 for r in overload_rows if r["outcome"] == "non_overload_503")
            if ov_other_503_count > 0:
                recovery_reasons.append(f"overload_burst_non_overload_503:{ov_other_503_count}")
            if require_overload_triggered and ov_503_count == 0:
                recovery_reasons.append("overload_503_not_triggered_during_burst")
                if ov_429_count > 0:
                    recovery_reasons.append("rate_limited_429_does_not_prove_admission_overload")

            recovery_passed = len(recovery_reasons) == 0
        finally:
            stop_health.set()
            health_thread.join(timeout=5.0)

    health_latencies = [float(p["latency_ms"]) for p in health_probes]
    health_ok = sum(1 for p in health_probes if p["ok"])

    sustained_summary = aggregate_capacity_rows(sustained_rows, sustained_elapsed)
    sustained_validation = validate_sustained_results(sustained_summary, sustained_seconds)
    overload_summary = aggregate_capacity_rows(overload_rows, overload_elapsed)
    recovery_summary = aggregate_capacity_rows(recovery_rows, recovery_elapsed)
    warmup_summary = aggregate_capacity_rows(warmup_rows, warmup_elapsed)
    combined_summary = aggregate_capacity_rows(
        list(sustained_rows) + list(overload_rows),
        sustained_elapsed + overload_elapsed,
    )

    overload_503_observed = overload_summary["overload_503_count"] > 0
    rate_limited_429_observed = overload_summary["rate_limited_429_count"] > 0
    overall_passed = bool(sustained_validation["valid"] and recovery_passed)

    warnings = [
        CAPACITY_DISCLAIMER,
        "Shared-host CPU contention and background processes can skew latency percentiles.",
    ]
    if stats_before is None:
        warnings.append(
            f"/runtime/stats unavailable before run (status={stats_before_status}); "
            "verified recovery requires observed drained admission queue from /runtime/stats."
        )
    if sustained_summary["rate_limited_429_count"] > 0:
        warnings.append(
            f"Sustained phase observed {sustained_summary['rate_limited_429_count']} HTTP 429 rate-limit responses."
        )
    if sustained_summary["overload_503_count"] > 0:
        warnings.append(
            f"Sustained phase observed {sustained_summary['overload_503_count']} retryable admission overload HTTP 503 responses."
        )
    if overload_burst_requests > 0 and not overload_503_observed:
        if rate_limited_429_observed:
            warnings.append(
                "Overload burst triggered HTTP 429 rate limiting but no retryable admission overload HTTP 503; "
                "HTTP 429 does not prove admission overload."
            )
        else:
            warnings.append(
                "Overload burst completed without triggering retryable admission overload HTTP 503."
            )

    report: Dict[str, Any] = {
        "schema_version": "1.1.0",
        "generated_at_utc": utc_now_iso(),
        "scope": "local_loopback_capacity_and_recovery",
        "target_host": "loopback",
        "spawned_local": bool(spawned_local),
        "startup_ready_seconds": startup_ready_seconds,
        "endpoint": endpoint,
        "fixture_type": "synthetic",
        "contains_private_data": False,
        "auth_header_configured": bool(auth_headers),
        "admission_settings_mode": "default" if spawned_local else "target_configured",
        "cpu_threads_requested": cpu_threads_requested,
        "passed": overall_passed,
        "environment": collect_environment_metadata(),
        "settings": {
            "warmup_requests": warmup_requests,
            "sustained_seconds": sustained_seconds,
            "sustained_concurrency": sustained_concurrency,
            "sustained_interval_seconds": sustained_interval_seconds,
            "bucket_seconds": bucket_seconds,
            "overload_burst_requests": overload_burst_requests,
            "overload_concurrency": overload_concurrency,
            "timeout_seconds": timeout_seconds,
            "recovery_timeout_seconds": recovery_timeout_seconds,
            "recovery_probes": recovery_probes,
            "health_interval_seconds": health_interval_seconds,
            "require_overload_triggered": require_overload_triggered,
        },
        "server_concurrency": {
            "before": stats_before,
            "after_sustained": stats_after_sustained,
            "after_overload": stats_after_overload,
            "after_recovery": stats_after_recovery,
            "delta_total": _compute_counter_delta(stats_before, stats_after_recovery),
        },
        "warmup_summary": warmup_summary,
        "sustained_summary": sustained_summary,
        "sustained_validation": sustained_validation,
        "sustained_buckets": build_time_buckets(sustained_rows, bucket_seconds, sustained_elapsed),
        "overload_burst_summary": overload_summary,
        "overload_burst_verification": {
            "overload_503_observed": overload_503_observed,
            "rate_limited_429_observed": rate_limited_429_observed,
            "require_overload_triggered": require_overload_triggered,
            "admission_overload_proven": overload_503_observed,
        },
        "combined_load_summary": combined_summary,
        "recovery": {
            "passed": recovery_passed,
            "time_to_recover_seconds": round(recovery_elapsed, 3),
            "attempts": attempts,
            "consecutive_successes": successes_in_row,
            "required_successes": recovery_probes,
            "health_ok": health_recovered,
            "runtime_stats_observed": runtime_stats_observed,
            "runtime_stats_before_observed": runtime_stats_before_observed,
            "runtime_stats_after_observed": runtime_stats_after_observed,
            "queue_drained_before_probes": queue_drained_before_probes,
            "queue_drained_after_probes": queue_drained_after_probes,
            "queue_drained": queue_drained,
            "reasons": recovery_reasons,
            "probe_summary": recovery_summary,
        },
        "health_during_load": {
            "probe_count": len(health_probes),
            "ok_count": health_ok,
            "availability_pct": round((health_ok / len(health_probes)) * 100.0, 2) if health_probes else 0.0,
            "latency_ms": summarize_samples(health_latencies),
        },
        "disclaimer": CAPACITY_DISCLAIMER,
        "warnings": warnings,
    }

    bad_keys = check_no_private_keys(report, FORBIDDEN_OUTPUT_KEYS)
    if bad_keys:
        raise RuntimeError(f"Refusing to emit report containing forbidden keys: {bad_keys}")
    return report


def _print_compact_summary(report: Mapping[str, Any]) -> None:
    sust = report["sustained_summary"]
    sust_val = report["sustained_validation"]
    ov = report["overload_burst_summary"]
    ov_ver = report["overload_burst_verification"]
    rec = report["recovery"]
    hl = report["health_during_load"]
    print(json.dumps({
        "passed": report["passed"],
        "endpoint": report["endpoint"],
        "spawned_local": report["spawned_local"],
        "startup_ready_seconds": report["startup_ready_seconds"],
        "sustained": {
            "valid": sust_val["valid"],
            "validation_reasons": sust_val["reasons"],
            "elapsed_s": sust["elapsed_seconds"],
            "total": sust["total_requests"],
            "ok_2xx": sust["success_count"],
            "rl_429": sust["rate_limited_429_count"],
            "ov_503": sust["overload_503_count"],
            "other_503": sust["non_overload_503_count"],
            "timeout": sust["timeout_count"],
            "error": sust["error_count"],
            "throughput_rps": sust["throughput_rps"],
            "success_rps": sust["success_rps"],
            "p50_ms": sust["latency_ms"]["p50_ms"],
            "p95_ms": sust["latency_ms"]["p95_ms"],
            "p99_ms": sust["latency_ms"]["p99_ms"],
            "success_p50_ms": sust["success_latency_ms"]["p50_ms"],
            "success_p95_ms": sust["success_latency_ms"]["p95_ms"],
        },
        "overload_burst": {
            "admission_overload_proven": ov_ver["admission_overload_proven"],
            "rate_limited_429_observed": ov_ver["rate_limited_429_observed"],
            "total": ov["total_requests"],
            "ok_2xx": ov["success_count"],
            "rl_429": ov["rate_limited_429_count"],
            "ov_503": ov["overload_503_count"],
            "other_503": ov["non_overload_503_count"],
            "timeout": ov["timeout_count"],
            "error": ov["error_count"],
            "overload_503_codes": ov["overload_503_codes"],
            "rate_limit_429_codes": ov["rate_limit_429_codes"],
            "p50_ms": ov["latency_ms"]["p50_ms"],
            "p95_ms": ov["latency_ms"]["p95_ms"],
        },
        "recovery": {
            "passed": rec["passed"],
            "time_to_recover_s": rec["time_to_recover_seconds"],
            "health_ok": rec["health_ok"],
            "runtime_stats_observed": rec["runtime_stats_observed"],
            "queue_drained": rec["queue_drained"],
            "consecutive_successes": rec["consecutive_successes"],
            "required_successes": rec["required_successes"],
            "reasons": rec["reasons"],
        },
        "health_during_load": {
            "probes": hl["probe_count"],
            "ok": hl["ok_count"],
            "availability_pct": hl["availability_pct"],
            "p95_ms": hl["latency_ms"]["p95_ms"],
        },
        "disclaimer": report["disclaimer"],
    }, indent=2))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bounded loopback-only sustained capacity & overload-recovery check."
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--base-url", type=str, help="Existing loopback URL (ports 3000/8000 refused).")
    target.add_argument(
        "--spawn-local",
        action="store_true",
        help="Spawn an isolated local Uvicorn server on a separate loopback port with default admission settings.",
    )
    parser.add_argument("--port", type=int, default=0, help="Port for --spawn-local (0=ephemeral; 3000/8000 forbidden).")
    parser.add_argument("--cpu-threads", type=int, default=2, help="CPU thread env cap for --spawn-local.")
    parser.add_argument("--startup-timeout", type=float, default=120.0, help="Max wait for --spawn-local /health readiness.")
    parser.add_argument("--endpoint", choices=SUPPORTED_ENDPOINTS, default="/rank/single")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--sustained-seconds", type=float, default=60.0)
    parser.add_argument("--sustained-concurrency", type=int, default=1)
    parser.add_argument("--sustained-interval", type=float, default=0.0)
    parser.add_argument("--bucket-seconds", type=float, default=10.0)
    parser.add_argument("--overload-burst", type=int, default=24)
    parser.add_argument("--overload-concurrency", type=int, default=24)
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--recovery-timeout", type=float, default=70.0)
    parser.add_argument("--recovery-probes", type=int, default=2)
    parser.add_argument("--health-interval", type=float, default=0.5)
    parser.add_argument("--api-key-env", type=str, default="TRIADRANK_API_KEY")
    parser.add_argument("--require-overload-triggered", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    api_key = resolve_api_key_from_env(args.api_key_env)
    server: Optional[ManagedServerProcess] = None
    startup_ready_s: Optional[float] = None
    cpu_threads_req: Optional[int] = None

    try:
        if args.spawn_local:
            port = validate_spawn_port(args.port)
            cpu_threads_req = args.cpu_threads
            server, base_url, startup_ready_s = _start_isolated_server(
                port=port,
                cpu_threads=args.cpu_threads,
                api_key=api_key,
                startup_timeout_seconds=args.startup_timeout,
            )
        else:
            base_url = ensure_loopback_url(args.base_url)
            validate_external_port_allowed(base_url)

        report = run_capacity_check(
            base_url=base_url,
            endpoint=args.endpoint,
            warmup_requests=args.warmup,
            sustained_seconds=args.sustained_seconds,
            sustained_concurrency=args.sustained_concurrency,
            sustained_interval_seconds=args.sustained_interval,
            bucket_seconds=args.bucket_seconds,
            overload_burst_requests=args.overload_burst,
            overload_concurrency=args.overload_concurrency,
            timeout_seconds=args.timeout,
            recovery_timeout_seconds=args.recovery_timeout,
            recovery_probes=args.recovery_probes,
            health_interval_seconds=args.health_interval,
            api_key=api_key,
            require_overload_triggered=args.require_overload_triggered,
            spawned_local=bool(args.spawn_local),
            startup_ready_seconds=startup_ready_s,
            cpu_threads_requested=cpu_threads_req,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    finally:
        if server is not None:
            _stop_isolated_server(server)

    if args.out is not None:
        write_json_atomic(args.out, report)
    _print_compact_summary(report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
