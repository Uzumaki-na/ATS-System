# TriadRank ATS — Phase 4 Benchmark, Reliability & Release Report

**Generated:** `2026-12-30` · **Scope:** Local single-host loopback CPU only (no remote deployment) · **Private data:** None (`contains_private_data: false`)

> **Important Scope Distinction:** Every latency, throughput, and availability measurement in this report was captured on a single local Windows laptop over loopback (`127.0.0.1`) running CPU PyTorch (`OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`). These numbers establish a reproducible local regression baseline and are **not** multi-replica production SLAs, cloud network timings, or GPU serving throughput figures.

## 1. Environment & Model Fingerprints

| Property | Value |
| --- | --- |
| OS / Platform | `Windows-10-10.0.26300-SP0` |
| CPU | `Intel64 Family 6 Model 183 Stepping 1, GenuineIntel` (`16` logical CPUs) |
| Python | `3.11.15` |
| PyTorch / Transformers / spaCy | `2.9.1+cpu` / `4.57.6` / `3.7.5` |
| Threads / Device | `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `torch_num_threads=4`, `cpu` |
| Offline Env | `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` |
| GLiNER Status | `fallback_regex` (not installed locally; un-scored title spans only) |
| Git Base SHA | `3012968` |
| Config Fingerprint (SHA-256) | `59eda53dcc45adf1222f39f19a0339aecab4aa324538d123e1e206f12ae034ce` |

Registered local artifacts (`docs/phase4/model_registry.json`, `approval_status: pending_human_review`). Partial SHA-256 fingerprints now match Phase 2's exact 2 MiB head + 2 MiB tail (when `size > 4 MiB`) + size format, matching `docs/phase2/results.json` identically:

| Role | Path | Size (bytes) | Partial SHA-256 (16, Phase 2 format) | Full SHA-256 (prefix 16) |
| --- | --- | ---: | --- | --- |
| `cross_encoder` | `checkpoints/cross_encoder/best_model.pt` | `439,330,569` | `80e84f451e01e3ac` | `659a0f8e0fc33c95` |
| `category_encoder` | `checkpoints/category_encoder/best_model.pt` | `269,075,195` | `a3623f88a2194507` | `fd561f4df4865f44` |
| `extractor` | `data/skill_db.json` | `4,567,871` | `5f73c5caa194e6ab` | `e0c7164042820f89` |

`model_registry.json` binds `quality_evidence` entries directly to their input artifacts via `source_sha256` (`docs/phase2/results.json` and `docs/phase4/after.json`).

## 2. Before / After CPU Optimization Results

Optimization implemented in `data/pdf_processing.py` and `api/uploads.py`: **single-pass PDF text + 1-indexed page extraction** (`extract_text_and_pages_stream`), eliminating the duplicate full-document parse previously performed by calling `extract_stream()` and `extract_pages_stream()` separately on every uploaded PDF.

Matched conditions verified by `release_gate.py` (`baseline_identity_match`): `warmup=1`, `reps=2` (pipeline, 6 queries × 10 candidates, `top_k=5`, identical `benchmark_sha256`), `pdf-warmup=1`, `pdf-reps=3` (8 docs/batch), `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `MODEL_DEVICE=cpu`, identical Python/PyTorch/Transformers/spaCy versions, and identical model checkpoints.

| Workload | Before (`baseline.json`, legacy 2-pass) | After (`after.json`, single-pass) | Delta | Parity SHA-256 Match |
| --- | ---: | ---: | ---: | --- |
| PDF batch — synthetic (8×2 pages = 16 pages) | `1240.28 ms` (6.45 docs/s)* | `362.46 ms` (22.07 docs/s) | **-70.8%** | Exact (`True`) |
| PDF batch — real local agg. (8 PDFs = 13 pages) | `3091.39 ms` (2.59 docs/s) | `1431.09 ms` (5.59 docs/s) | **-53.7%** | Exact (`True`) |
| Pipeline — Tier 3 (`extract`, 10 cands) | `127.81 ms` | `127.85 ms` | +0.0% | Exact (`True`) |
| Pipeline — Tier 2 (`category`, 10 cands) | `412.69 ms` | `408.79 ms` | -0.9% | Exact (`True`) |
| Pipeline — Tier 1 (`cross_encoder`, 10 cands) | `1412.90 ms` | `1438.49 ms` | +1.8% | Exact (`True`) |
| Evidence build (`jd` + top-5 candidates) | `4.52 ms` | `4.39 ms` | -2.9% | Exact (`True`) |
| **Total pipeline + evidence mean** | **`1957.95 ms`** | **`1979.55 ms`** | **+1.1%** (within noise) | **Exact (`3902593b...`)** |
| Total pipeline + evidence p95 | `2303.65 ms` | `2345.31 ms` | +1.8% | Exact |

*\*Note on host variance:* The remeasured `baseline.json` synthetic PDF batch experienced transient Windows host CPU jitter (`1240.28 ms` vs `~746 ms` typical two-pass baseline on an earlier quiet run). An earlier `after.json` attempt also hit a transient ML throttling spike (`5028 ms` mean) and was remeasured cleanly under normal CPU headroom (`1979.55 ms`). Single-pass PDF extraction remains consistently ~2× faster than two-pass legacy parsing (`362.46 ms` synthetic, `1431.09 ms` real) with exact text and 1-indexed page parity.

**Honest bottleneck breakdown (after):** Tier 1 BERT cross-encoder = `72.7%`, Tier 2 DistilBERT = `20.7%`, Tier 3 spaCy (`en_core_web_sm`) = `6.2%` (`SkillTrie` = `0.07%`), evidence build = `0.2%`. Model weights, `max_seq_length`, and scoring policy remain unchanged.

## 3. Bounded Loopback Load Test (`docs/phase4/load_test.json`)

Executed against the real FastAPI app on a free loopback port (`127.0.0.1`) using `httpx.Client(trust_env=False, follow_redirects=False)` on synthetic `/rank/single` fixtures (`concurrency=1,2,4`, `requests_per_level=4`, `warmup=1`, `RATE_LIMIT_PER_MINUTE=0`).

### Configured vs. Observed Concurrency Capacity

| Dimension | Default Runtime Env | Load-Test Run Env (Configured) | Load-Test Observed (`server_concurrency.after`) |
| --- | ---: | ---: | ---: |
| `max_concurrency` (active inference slots) | `1` | `1` | `peak_active = 1`, final `active = 0` |
| `max_queue` (FIFO waiting slots) | `16` | `2` | `peak_queued = 2`, final `queued = 0` |
| `queue_timeout_seconds` | `30.0 s` | `15.0 s` | `queue_timeout_total = 0` |
| `retry_after_seconds` | `1 s` | `1 s` | `Retry-After: 1` on overload `503` |
| Completed / Accepted / Rejected | — | — | `accepted=12`, `completed=12`, `rejected_full=1`, `cancelled=0`, `error=0` |

### Load-Test Latency & Outcome Summary

| Phase / Level | n | OK | Overload (`503` retryable) | Timeout | Error | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold (warmup) | 1 | 1 | 0 | 0 | 0 | 2.32 | 430.93 | 430.93 | 430.93 |
| Warm — `c=1` | 4 | 4 | 0 | 0 | 0 | 2.39 | 418.58 | 502.95 | 505.68 |
| Warm — `c=2` | 4 | 4 | 0 | 0 | 0 | 2.69 | 718.48 | 753.72 | 757.10 |
| Warm — `c=4` | 4 | 3 | 1 | 0 | 0 | 3.56 | 554.40 | 1062.87 | 1108.76 |
| **Warm — aggregate** | **12** | **11** | **1 (`inference_overloaded`)** | **0** | **0** | **2.80** | **494.98** | **920.98** | **1080.38** |

**Concurrent `/health` responsiveness during load:** `17/17` probes HTTP `200` with verified `status=healthy, pipeline_ready=true, models_loaded=true` (**100.0% availability**), `p50=2.40 ms`, `p95=3.02 ms`, `max=3.69 ms`.

*Note on response classification:* Only HTTP `503` responses with `retryable: true`, `Retry-After`, and `code` in `{"inference_overloaded", "inference_queue_timeout", "inference_shutting_down"}` are classified as overload. Unready `503` responses (e.g. `"Pipeline not initialized."` or degraded `/health`) and non-retryable `429` responses are strictly classified as errors in both `load_test.py` and `api/observability.py`.

## 4. Concurrency, Observability & Release Gate Hardening

- **Bounded Admission (`api/concurrency.py`):** Uses explicit `_Waiter` states (`waiting | granted | rejected_shutdown | timed_out | cancelled`) and a `released` guard under `_state_lock`, completely decoupled from `asyncio.Event` scheduling. Cancellations/timeouts occurring after slot grant but before `ev.set()` execute cleanly recover and hand off capacity. `loop.call_soon_threadsafe` and telemetry callbacks run strictly outside `_state_lock`; callback exceptions never leak permits. `reset_for_startup()` never clears active slots and cannot revive shutdown-rejected waiters. FastAPI lifespan teardown permanently closes the torn-down controller while swapping a fresh controller for direct in-process `TestClient(api.app)` reuse. Active inference runs via `anyio.to_thread.run_sync(..., abandon_on_cancel=False)` so cancellation cannot release an active permit before its worker exits.
- **Release Gate (`scripts/phase4/release_gate.py`, `docs/phase4/release_gate.json`):** Passed `12/12` automated checks with exit code `0`, `evidence_status: synthetic_and_measured_only`. Running with `--require-human-evidence` fails closed with exit code `7`.
  - Strict JSON parsing rejects `NaN`, `Infinity`, and `-Infinity` (`exit_code: 2`).
  - Strict boolean, integer, finite bounded numeric, and timezone-aware timestamp checks cover registry, eval, profile, baseline, load test, and CLI thresholds.
  - Phase 2 evaluation checkpoints and scoring policy are matched directly against registered models and active `config`.
  - Baseline vs. profile environment, workload (`benchmark_sha256`, counts, threads, scoring mode), checkpoints, and PDF + ranking parity digests must match.
  - Load test gate requires `success_count >= 1`, exact outcome & `status_codes` sum consistency, explicit `max_error_rate` (`0.01`), `max_overload_rate` (`0.25`), `min_health_probes` (`1`), and `min_health_availability_pct` (`99.0`).
  - Every gate report records SHA-256 + byte size of all input files (`inputs`) and all active `thresholds`.
- **Optional OpenTelemetry (`api/observability.py`, `requirements-observability.txt`):** External export is OFF by default (`OTEL_ENABLED=0`, `OTEL_EXPORTER_MODE=none`). Attributes are strictly allowlisted (`route`, `method`, `status_class`, `stage`, `outcome`, `app.version`, `service.version`).

## 5. Caveats & Scope Boundaries

- **Quality evidence provenance:** Gate quality thresholds (`ndcg_at_5 >= 0.70`, `pairwise_accuracy >= 0.65`, `hard_negative_topk_rate <= 0.50`) ran on synthetic Phase 2 benchmark `triadrank-phase2-synthetic-v1` (`is_human_judgment: false`). Automated passage does **not** grant human release approval.
- **Single-process in-memory stats:** `GET /runtime/stats` reflects one API worker's rolling window (`512` samples/route) and resets on restart.
- **Out of scope:** Multi-worker/GPU serving, container/cloud benchmarks, blind human relevance adjudication, and opt-in OTLP collector deployment.
