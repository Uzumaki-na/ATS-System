# Phase 5 Local Capacity & Overload-Recovery Report

> **Disclaimer**: Bounded local loopback measurement on a shared Windows host with CPU inference and synthetic input only. Subject to OS scheduling, background processes, and thermal/CPU contention. These numbers do **not** constitute production capacity claims or SLO guarantees.

Raw machine-readable evidence: [capacity_results.json](capacity_results.json) (schema `1.1.0`, `contains_private_data: false`).

## Test Configuration & Safety Controls

- **Target**: Isolated local Uvicorn subprocess (`127.0.0.1`, ephemeral port `0`, `--workers 1`, ports `3000`/`8000` forbidden and untouched).
- **Endpoint**: `POST /rank/single` (synthetic resume + JD fixture only; zero private text logged or stored).
- **Offline / CPU Controls**: `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `MODEL_DEVICE=cpu`, spawned server env `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=NUMEXPR_NUM_THREADS=2` (`cpu_threads_requested: 2`).
- **Admission Defaults**: All admission/rate-limit/fallback env overrides stripped; verified live via `/runtime/stats`: `max_concurrency=1`, `max_queue=16`, `queue_timeout_seconds=30.0`, `retry_after_seconds=1`.
- **Auth**: Optional auth mode (no `TRIADRANK_API_KEY` set; `auth_header_configured: false`). Bearer auth header forwarding is supported via `--api-key-env` when enabled.
- **Process Cleanup**: Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` + `TerminateJobObject`) with exact-PID `taskkill /PID <pid> /T /F` fallback; never kills by image name or touches unrelated processes.
- **Environment**: Python `3.11.15`, `Windows-10-10.0.26300-SP0`, 16 logical CPUs (`Intel64 Family 6 Model 183 Stepping 1`), `torch 2.9.1+cpu`, `transformers 4.57.6`, `spacy 3.7.5`, git SHA `3012968`. (`environment.env` reflects the client CLI process; `cpu_threads_requested=2` was applied to the spawned server.)
- **Startup Readiness**: `49.016 s` to `/health` HTTP 200 (`pipeline_ready=true`, `models_loaded=true`).

## Verification Script Fixes & Regression Tests

Updated [`scripts/phase5_capacity/capacity_check.py`](../../scripts/phase5_capacity/capacity_check.py) and added [`tests/backend/test_phase5_capacity.py`](../../tests/backend/test_phase5_capacity.py):

1. **Separate 429 vs. admission overload 503**: HTTP `429` (`rate_limited_429`) never counts as proof of admission overload; `admission_overload_proven` and `--require-overload-triggered` require actual retryable overload HTTP `503` matching `OVERLOAD_ERROR_CODES`, valid numeric `Retry-After`, strict `retryable: true`, and consistent `X-Error-Code`.
2. **Strict recovery verification**: Requires `/health` healthy, **observed** drained admission queue (`active=0`, `queued=0`, `shutting_down=false` as strict ints/bool) from `/runtime/stats` **both before and after** recovery probes, and consecutive HTTP `2xx` inference probes. Unavailable or `401`/`403` `/runtime/stats` fails verification instead of falling back to `/health`.
3. **Invalid sustained result failure**: `validate_sustained_results()` checks count conservation, non-zero requests and successes, elapsed duration, zero unexpected errors/timeouts/non-overload `503`s, and finite ordered latency metrics. CLI exits `1` whenever `sustained_validation.valid` or `recovery.passed` is false.
4. **Windows subprocess tree cleanup**: Job Object kill-on-close cleanup (plus exact-PID fallback) kills surviving descendants even when a launcher root exits early, without touching unrelated processes.

Regression suite result: `11 passed` (`pytest tests/backend/test_phase5_capacity.py -v`).

## Bounded Local Exercise Results (`2026-12-30T13:56:08Z`)

Overall result: **`passed: true`** (exit code `0`).

### Latency & Throughput

| Phase | Requests | Elapsed (s) | Throughput (rps) | Success RPS | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Min / Max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Warmup (`c=1`) | 2 | 5.070 | 0.394 | 0.394 | 2,534.9 | 2,534.9 | 3,611.9 | 3,707.6 | 1,338.3 / 3,731.5 |
| Sustained (`c=1`, target 60s) | 25 | 69.109 | 0.362 | 0.362 | 2,762.5 | 2,477.6 | 5,514.4 | 8,960.6 | 887.9 / 9,962.0 |
| Overload Burst (`24 req`, `c=24`) — all | 24 | 38.609 | 0.622 | 0.078 | 20,528.5 | 30,062.4 | 30,154.1 | 36,092.3 | 2.0 / 37,864.9 |
| Overload Burst — `2xx` only | 3 | 38.609 | — | 0.078 | 23,728.6 | 20,457.5 | 36,124.2 | 37,516.8 | 12,863.3 / 37,864.9 |
| Overload Burst — overload `503` only | 21 | 38.609 | — | — | 20,071.3 | 30,069.0 | 30,131.8 | 30,152.8 | 2.0 / 30,158.0 |
| Recovery Probes (`2` required) | 2 | 13.969 | 0.143 | 0.143 | 6,983.8 | 6,983.8 | 9,553.6 | 9,782.0 | 4,128.4 / 9,839.1 |
| Concurrent `/health` (`0.5s` interval) | 237 | — | — | — | 4.882 | 1.934 | 25.794 | 46.307 | 1.650 / 54.460 |

### Failures, Rate Limits & Overload Outcomes (Separated)

| Phase | HTTP `2xx` | Rate Limit `429` | Overload `503` | Non-Overload `503` | Client Timeout | Other Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Warmup | 2 | 0 | 0 | 0 | 0 | 0 |
| Sustained | 25 | 0 | 0 | 0 | 0 | 0 |
| Overload Burst | 3 | 0 | **21** (`inference_overloaded`: 7, `inference_queue_timeout`: 14) | 0 | 0 | 0 |
| Recovery Probes | 2 | 0 | 0 | 0 | 0 | 0 |
| Concurrent `/health` | 237 (100.0%) | 0 | 0 | 0 | 0 | 0 |

### Overload Proof, Admission Accounting & Recovery Verification

- **Admission overload proven**: `true` (7 immediate `inference_overloaded` HTTP `503` rejections with `Retry-After: 1` as fast as `2.014 ms`, plus 14 `inference_queue_timeout` HTTP `503` responses after ~30 s queue wait). `rate_limited_429_observed: false`.
- **Server `/runtime/stats` deltas**: `accepted_total=32`, `completed_total=32`, `rejected_full_total=7`, `queue_timeout_total=14`, `rejected_shutdown_total=0`, `cancelled_total=0`, `error_total=0`, `peak_active=1`, `peak_queued=16`. Exact match with client counts.
- **Recovery verified**: `passed=true`, `time_to_recover_seconds=13.969`, `health_ok=true`, `runtime_stats_observed=true`, `queue_drained_before_probes=true`, `queue_drained_after_probes=true`, `consecutive_successes=2/2`.

### Sustained 10 s Buckets (Showing Shared-Host Contention Drift)

| Window (s) | Reqs | `2xx` | Throughput (rps) | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–10 | 6 | 6 | 0.60 | 1,553.9 | 2,893.6 |
| 10–20 | 5 | 5 | 0.50 | 1,746.9 | 3,182.1 |
| 20–30 | 5 | 5 | 0.50 | 1,904.6 | 2,607.1 |
| 30–40 | 4 | 4 | 0.40 | 2,569.4 | 2,918.0 |
| 40–50 | 2 | 2 | 0.20 | 4,837.3 | 5,694.4 |
| 50–60 | 3 | 3 | 0.30 | 4,413.8 | 9,407.2 |
| 60–69.11 | 0 | 0 | 0.00 | 0.0 | 0.0 |

*(The trailing `60–69.11 s` bucket has 0 started requests because the final request started before `60 s` and finished at `69.11 s`.)*

## Limitations & Contention Notes

- **Shared-host CPU contention**: Latency rose substantially over the 60 s run (10 s bucket p50 climbed from `1.55 s` to `4.41–4.84 s`, single-request max `9.96 s`, overload `2xx` `12.9–37.9 s`, recovery probes `4.1–9.8 s`) on a shared host with other processes running (including unrelated services on ports `3000`/`8000`). Do not treat these latencies as isolated hardware benchmarks.
- **Single-process CPU only**: One Uvicorn worker, `MODEL_DEVICE=cpu`, `cpu_threads=2`, synthetic `/rank/single` payload only. Does not cover GPU inference, multi-worker/multi-replica rate limiting, PDF parsing (`/rank/pdf`), or batch ranking (`/rank`).
- **Auth not exercised live**: The live isolated run used default optional-auth mode (no key). Bearer auth forwarding and missing-auth failure paths are covered by mocked regression tests in `test_phase5_capacity.py`.
- **Rate-limit path not hit live**: Only 25 requests ran in sustained mode (below the default `100/min` rate limit), so HTTP `429` separation is validated by regression tests rather than the live CPU run.
- **No production SLO claim**: This report establishes functional admission saturation (`503` + `Retry-After`), `/health` responsiveness, and drained recovery on a bounded local host only.
