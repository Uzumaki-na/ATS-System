"""Loopback-only bounded load test CLI for TriadRank ATS API.

Safety guarantees:
- Strictly refuses non-loopback targets (127.0.0.1, ::1, localhost only).
- Conservative hard caps on concurrency, requests per level, duration, and timeouts.
- Uses synthetic fixtures only and NEVER writes raw resume/JD payloads to output.
- Reports cold vs warm phases, success/error/overload/timeout counts, p50/p95/p99,
  throughput, and concurrent /health responsiveness.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase4.common import (
    build_minimal_pdf,
    collect_environment_metadata,
    ensure_loopback_url,
    is_finite_number,
    is_strict_bool,
    summarize_samples,
    utc_now_iso,
    write_json_atomic,
)

# Conservative hard safety caps (cannot be bypassed for local bounded runs).
HARD_MAX_CONCURRENCY = 16
HARD_MAX_REQUESTS_PER_LEVEL = 100
HARD_MAX_TIMEOUT_SECONDS = 60.0
HARD_MAX_DURATION_SECONDS = 180.0

OVERLOAD_ERROR_CODES = frozenset({
    "inference_overloaded",
    "inference_queue_timeout",
    "inference_shutting_down",
})


def _new_loopback_client() -> httpx.Client:
    """Create a loopback-only httpx client ignoring proxy env vars and redirects."""
    return httpx.Client(trust_env=False, follow_redirects=False)


def _classify_response(resp: httpx.Response) -> tuple[str, Optional[str]]:
    """Classify response explicitly; unready 503s are errors, never overload."""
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

    if code == 503:
        body_code = body.get("code") if body is not None else None
        body_retryable = body.get("retryable") if body is not None else None
        valid_code = isinstance(body_code, str) and body_code in OVERLOAD_ERROR_CODES
        header_consistent = (not header_code) or (header_code == body_code)
        if retry_after and body_retryable is True and valid_code and header_consistent:
            return "overload", body_code
        return "error", body_code if isinstance(body_code, str) else (header_code or "http_503_non_overload")

    if code == 429:
        body_retryable = body.get("retryable") if body is not None else None
        if retry_after and body_retryable is True:
            return "overload", "rate_limited_retryable"
        return "error", "http_429_non_retryable"

    return "error", header_code or None


def _build_synthetic_fixture(endpoint: str) -> Dict[str, Any]:
    jd = (
        "Senior Backend Python Engineer. Requirements: Python, FastAPI, PostgreSQL, "
        "Redis, Docker, Kubernetes, CI/CD, pytest. Nice to have: AWS, Terraform."
    )
    resume = (
        "Synthetic Engineer\nSummary: Senior Backend Engineer with 6 years of Python experience.\n"
        "Skills: Python, FastAPI, PostgreSQL, Redis, Docker, Kubernetes, pytest, CI/CD, AWS.\n"
        "Experience:\n- Built and deployed FastAPI services backed by PostgreSQL and Redis.\n"
        "Education: B.S. in Computer Science (2019)."
    )
    if endpoint == "/rank/single":
        return {
            "json": {
                "candidate_text": resume,
                "job_description": jd,
                "job_category": "INFORMATION-TECHNOLOGY",
            }
        }
    if endpoint == "/rank":
        return {
            "json": {
                "job_description": jd,
                "job_category": "INFORMATION-TECHNOLOGY",
                "top_k": 3,
                "candidates": [
                    {"id": f"synth-{i}", "text": resume + f"\nTrack index {i}."}
                    for i in range(4)
                ],
            }
        }
    if endpoint == "/extract":
        return {"json": {"resume_text": resume}}
    if endpoint == "/rank/pdf":
        pdf_bytes = build_minimal_pdf([
            [
                "Synthetic PDF Candidate",
                "Senior Backend Python Engineer with 5 years experience.",
                "Skills: Python, FastAPI, PostgreSQL, Docker, Kubernetes, pytest, Redis.",
                "Built high-throughput REST APIs and automated CI/CD pipelines.",
                "Education: B.S. in Computer Science (2020).",
            ]
        ])
        return {
            "data": {
                "job_description": jd,
                "job_category": "INFORMATION-TECHNOLOGY",
                "top_k": "1",
            },
            "files": [("files", ("synthetic_resume.pdf", pdf_bytes, "application/pdf"))],
        }
    return {}


def _send_one(
    client: httpx.Client,
    base_url: str,
    endpoint: str,
    fixture: Dict[str, Any],
    timeout_s: float,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        if endpoint == "/health":
            resp = client.get(f"{base_url}/health", timeout=timeout_s)
        elif endpoint == "/rank/pdf":
            resp = client.post(
                f"{base_url}{endpoint}",
                data=fixture["data"],
                files=fixture["files"],
                timeout=timeout_s,
            )
        else:
            resp = client.post(
                f"{base_url}{endpoint}",
                json=fixture["json"],
                timeout=timeout_s,
            )
        ms = (time.perf_counter() - t0) * 1000.0
        code = int(resp.status_code)
        outcome, detail_code = _classify_response(resp)
        return {
            "outcome": outcome,
            "status_code": code,
            "detail_code": detail_code,
            "latency_ms": ms,
            "retry_after": resp.headers.get("retry-after"),
        }
    except httpx.TimeoutException:
        return {
            "outcome": "timeout",
            "status_code": None,
            "detail_code": "client_timeout",
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "retry_after": None,
        }
    except Exception:
        return {
            "outcome": "error",
            "status_code": None,
            "detail_code": "client_error",
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "retry_after": None,
        }


def _aggregate_outcomes(rows: List[Dict[str, Any]], elapsed_s: float) -> Dict[str, Any]:
    latencies = [r["latency_ms"] for r in rows]
    ok_latencies = [r["latency_ms"] for r in rows if r["outcome"] == "success"]
    success = sum(1 for r in rows if r["outcome"] == "success")
    overload = sum(1 for r in rows if r["outcome"] == "overload")
    timeout = sum(1 for r in rows if r["outcome"] == "timeout")
    error = sum(1 for r in rows if r["outcome"] == "error")
    status_hist: Dict[str, int] = {}
    overload_codes: Dict[str, int] = {}
    error_codes: Dict[str, int] = {}
    for r in rows:
        key = str(r["status_code"]) if r["status_code"] is not None else "none"
        status_hist[key] = status_hist.get(key, 0) + 1
        dcode = r.get("detail_code")
        if r["outcome"] == "overload" and dcode:
            overload_codes[dcode] = overload_codes.get(dcode, 0) + 1
        elif r["outcome"] == "error" and dcode:
            error_codes[dcode] = error_codes.get(dcode, 0) + 1
    total = len(rows)
    return {
        "total_requests": total,
        "success_count": success,
        "overload_count": overload,
        "timeout_count": timeout,
        "error_count": error,
        "status_codes": status_hist,
        "overload_codes": overload_codes,
        "error_codes": error_codes,
        "elapsed_seconds": round(elapsed_s, 3),
        "throughput_rps": round(total / elapsed_s, 3) if elapsed_s > 0 else 0.0,
        "success_rps": round(success / elapsed_s, 3) if elapsed_s > 0 else 0.0,
        "latency_ms": summarize_samples(latencies),
        "success_latency_ms": summarize_samples(ok_latencies),
    }


def _fetch_server_concurrency(client: httpx.Client, base_url: str) -> Optional[Dict[str, Any]]:
    try:
        resp = client.get(f"{base_url}/runtime/stats", timeout=5.0)
        if resp.status_code != 200:
            return None
        body = resp.json()
        if isinstance(body, dict) and isinstance(body.get("concurrency"), dict):
            return dict(body["concurrency"])
    except Exception:
        return None
    return None


def run_load_test(
    base_url: str,
    endpoint: str = "/rank/single",
    concurrency_levels: Optional[List[int]] = None,
    requests_per_level: int = 8,
    warmup_requests: int = 1,
    timeout_seconds: float = 30.0,
    max_duration_seconds: float = 120.0,
    health_interval_seconds: float = 0.25,
) -> Dict[str, Any]:
    safe_url = ensure_loopback_url(base_url)
    levels = concurrency_levels if concurrency_levels is not None else [1, 2, 4]
    if not levels or any(isinstance(c, bool) or not isinstance(c, int) or c < 1 or c > HARD_MAX_CONCURRENCY for c in levels):
        raise ValueError(f"Concurrency levels must be non-empty ints in [1, {HARD_MAX_CONCURRENCY}].")
    if isinstance(requests_per_level, bool) or not isinstance(requests_per_level, int) or requests_per_level < 1 or requests_per_level > HARD_MAX_REQUESTS_PER_LEVEL:
        raise ValueError(f"requests_per_level must be in [1, {HARD_MAX_REQUESTS_PER_LEVEL}].")
    if isinstance(warmup_requests, bool) or not isinstance(warmup_requests, int) or warmup_requests < 0 or warmup_requests > HARD_MAX_REQUESTS_PER_LEVEL:
        raise ValueError(f"warmup_requests must be in [0, {HARD_MAX_REQUESTS_PER_LEVEL}].")
    if not is_finite_number(timeout_seconds) or timeout_seconds <= 0 or timeout_seconds > HARD_MAX_TIMEOUT_SECONDS:
        raise ValueError(f"timeout_seconds must be in (0, {HARD_MAX_TIMEOUT_SECONDS}].")
    if not is_finite_number(max_duration_seconds) or max_duration_seconds <= 0 or max_duration_seconds > HARD_MAX_DURATION_SECONDS:
        raise ValueError(f"max_duration_seconds must be in (0, {HARD_MAX_DURATION_SECONDS}].")
    if not is_finite_number(health_interval_seconds) or health_interval_seconds <= 0:
        raise ValueError("health_interval_seconds must be finite and > 0.")

    fixture = _build_synthetic_fixture(endpoint)
    deadline = time.monotonic() + max_duration_seconds

    cold_rows: List[Dict[str, Any]] = []
    level_reports: List[Dict[str, Any]] = []
    all_warm_rows: List[Dict[str, Any]] = []
    all_warm_elapsed = 0.0
    health_probes: List[Dict[str, Any]] = []
    stop_health = threading.Event()
    server_concurrency_before: Optional[Dict[str, Any]] = None
    server_concurrency_after: Optional[Dict[str, Any]] = None

    def _health_worker() -> None:
        with _new_loopback_client() as h_client:
            while not stop_health.is_set() and time.monotonic() < deadline:
                t0 = time.perf_counter()
                try:
                    resp = h_client.get(f"{safe_url}/health", timeout=min(5.0, timeout_seconds))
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
                    health_probes.append({
                        "ok": healthy,
                        "status_code": int(resp.status_code),
                        "latency_ms": ms,
                    })
                except Exception:
                    health_probes.append({
                        "ok": False,
                        "status_code": None,
                        "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    })
                stop_health.wait(health_interval_seconds)

    with _new_loopback_client() as client:
        server_concurrency_before = _fetch_server_concurrency(client, safe_url)
        # Cold / warmup phase (first request recorded separately as cold)
        t_cold_start = time.perf_counter()
        for _ in range(max(0, warmup_requests)):
            if time.monotonic() >= deadline:
                break
            cold_rows.append(_send_one(client, safe_url, endpoint, fixture, timeout_seconds))
        cold_elapsed = time.perf_counter() - t_cold_start

        # Start concurrent /health responsiveness probes during warm load
        health_thread = threading.Thread(target=_health_worker, daemon=True)
        health_thread.start()
        try:
            for conc in levels:
                if time.monotonic() >= deadline:
                    break
                n_reqs = max(requests_per_level, conc)
                n_reqs = min(n_reqs, HARD_MAX_REQUESTS_PER_LEVEL)
                rows: List[Dict[str, Any]] = []
                t_start = time.perf_counter()
                with ThreadPoolExecutor(max_workers=conc) as pool:
                    futures = [
                        pool.submit(_send_one, client, safe_url, endpoint, fixture, timeout_seconds)
                        for _ in range(n_reqs)
                    ]
                    for fut in as_completed(futures):
                        rows.append(fut.result())
                elapsed = time.perf_counter() - t_start
                all_warm_rows.extend(rows)
                all_warm_elapsed += elapsed
                level_reports.append({
                    "concurrency": conc,
                    **_aggregate_outcomes(rows, elapsed),
                })
        finally:
            stop_health.set()
            health_thread.join(timeout=5.0)
        server_concurrency_after = _fetch_server_concurrency(client, safe_url)

    health_latencies = [p["latency_ms"] for p in health_probes]
    health_ok = sum(1 for p in health_probes if p["ok"])

    return {
        "schema_version": "1.0.0",
        "generated_at_utc": utc_now_iso(),
        "scope": "local_loopback_bounded",
        "target_host": "loopback",
        "endpoint": endpoint,
        "fixture_type": "synthetic",
        "contains_private_data": False,
        "environment": collect_environment_metadata(),
        "settings": {
            "concurrency_levels": levels,
            "requests_per_level": requests_per_level,
            "warmup_requests": warmup_requests,
            "timeout_seconds": timeout_seconds,
            "max_duration_seconds": max_duration_seconds,
        },
        **(
            {
                "server_concurrency": {
                    "before": server_concurrency_before,
                    "after": server_concurrency_after,
                }
            }
            if server_concurrency_before is not None or server_concurrency_after is not None
            else {}
        ),
        "cold_summary": _aggregate_outcomes(cold_rows, cold_elapsed),
        "warm_summary": _aggregate_outcomes(all_warm_rows, all_warm_elapsed),
        "by_concurrency": level_reports,
        "health_during_load": {
            "probe_count": len(health_probes),
            "ok_count": health_ok,
            "availability_pct": round((health_ok / len(health_probes)) * 100.0, 2) if health_probes else 0.0,
            "latency_ms": summarize_samples(health_latencies),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Bounded loopback-only load test for TriadRank ATS API.")
    parser.add_argument("--base-url", type=str, required=True, help="Loopback URL (e.g. http://127.0.0.1:8000)")
    parser.add_argument(
        "--endpoint",
        choices=("/rank/single", "/rank", "/rank/pdf", "/extract", "/health"),
        default="/rank/single",
    )
    parser.add_argument("--concurrency", type=str, default="1,2,4", help="Comma-separated concurrency levels.")
    parser.add_argument("--requests-per-level", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--max-duration", type=float, default=120.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    try:
        levels = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
        report = run_load_test(
            base_url=args.base_url,
            endpoint=args.endpoint,
            concurrency_levels=levels,
            requests_per_level=args.requests_per_level,
            warmup_requests=args.warmup,
            timeout_seconds=args.timeout,
            max_duration_seconds=args.max_duration,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.out is not None:
        write_json_atomic(args.out, report)
    print(json.dumps({
        "endpoint": report["endpoint"],
        "cold_p50_ms": report["cold_summary"]["latency_ms"]["p50_ms"],
        "warm_summary": {
            "total": report["warm_summary"]["total_requests"],
            "success": report["warm_summary"]["success_count"],
            "overload": report["warm_summary"]["overload_count"],
            "timeout": report["warm_summary"]["timeout_count"],
            "error": report["warm_summary"]["error_count"],
            "p50_ms": report["warm_summary"]["latency_ms"]["p50_ms"],
            "p95_ms": report["warm_summary"]["latency_ms"]["p95_ms"],
            "p99_ms": report["warm_summary"]["latency_ms"]["p99_ms"],
            "throughput_rps": report["warm_summary"]["throughput_rps"],
        },
        "health_during_load": report["health_during_load"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
