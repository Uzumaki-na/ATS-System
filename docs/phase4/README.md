# TriadRank ATS — Phase 4 Reproduction Guide

All Phase 4 commands run offline on loopback CPU without modifying `config.yaml`, weights, datasets, or prior Phase 1–3 artifacts.

## Artifacts

- [baseline.json](baseline.json) — pre-optimization CPU + two-pass legacy PDF baseline (`benchmark_sha256`, Phase 2-compatible 2 MiB partial SHA-256, `contains_private_data: false`).
- [after.json](after.json) — post-optimization CPU + single-pass PDF profile (matched env/workload/checkpoints, exact pipeline + PDF parity).
- [load_test.json](load_test.json) — bounded loopback HTTP load test (`/rank/single`, cold vs warm, `overload_codes`/`error_codes`, `server_concurrency` configured vs observed, concurrent `/health` probes).
- [model_registry.json](model_registry.json) — versioned local model registry with full SHA-256, Phase 2-compatible 2 MiB partial SHA-256, `config_fingerprint_sha256`, and `source_sha256` evidence binding (`approval_status: pending_human_review`).
- [release_gate.json](release_gate.json) — fail-closed release gate output (`12/12` checks, `exit_code: 0`, `synthetic_and_measured_only`, bound `inputs` provenance + `thresholds`).
- [results.json](results.json) — compact aggregate summary with `inputs` provenance consumed by `GET /diagnostics/phase4` and `/performance`.
- [report.md](report.md) — full technical report, configured vs. observed capacity, caveats, and local vs. deployment scope.

## Reproduction Commands (PowerShell)

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:MODEL_DEVICE = "cpu"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$py = "$env:TEMP\triadrank-phase1-py311\Scripts\python.exe"

# 1. Profile baseline (legacy 2-pass PDF) and current (single-pass PDF) with matched settings
& $py -m scripts.phase4.profile_cpu `
  --out docs/phase4/baseline.json `
  --warmup 1 --reps 2 --top-k 5 --max-queries 6 --threads 4 `
  --pdf-warmup 1 --pdf-reps 3 --synthetic-pdfs 8 `
  --real-pdf-dir datasets/resume_pdfs/ACCOUNTANT --real-pdf-limit 8 --pdf-mode legacy

& $py -m scripts.phase4.profile_cpu `
  --out docs/phase4/after.json `
  --warmup 1 --reps 2 --top-k 5 --max-queries 6 --threads 4 `
  --pdf-warmup 1 --pdf-reps 3 --synthetic-pdfs 8 `
  --real-pdf-dir datasets/resume_pdfs/ACCOUNTANT --real-pdf-limit 8 --pdf-mode auto

# 2. Build & validate local model registry
& $py -m scripts.phase4.registry build --out docs/phase4/model_registry.json --version 1.1.1
& $py -m scripts.phase4.registry validate --manifest docs/phase4/model_registry.json

# 3. Run bounded loopback-only load test against a running local API (trust_env=False, no redirects)
& $py -m scripts.phase4.load_test `
  --base-url http://127.0.0.1:8000 `
  --endpoint /rank/single --concurrency "1,2,4" --requests-per-level 4 --warmup 1 `
  --out docs/phase4/load_test.json

# 4. Run fail-closed release gate (add --require-human-evidence to fail closed with exit 7)
& $py -m scripts.phase4.release_gate `
  --registry docs/phase4/model_registry.json `
  --eval-results docs/phase2/results.json `
  --profile docs/phase4/after.json `
  --baseline docs/phase4/baseline.json `
  --load-test docs/phase4/load_test.json `
  --max-overload-rate 0.25 --max-error-rate 0.01 `
  --min-health-availability-pct 99.0 --min-health-probes 1 `
  --out docs/phase4/release_gate.json

# 5. Full backend suite (including model tests)
& $py -m pytest -q tests/backend
```

## Release Gate Exit Codes

| Code | Meaning |
| ---: | --- |
| `0` | All automated checks passed (does not imply human approval). |
| `2` | Malformed JSON, non-finite constant, invalid schema, out-of-bounds metric/count, or invalid CLI threshold. |
| `3` | Missing required artifact or checkpoint file. |
| `4` | Integrity, SHA-256, parity, provenance, checkpoint/policy, or baseline-identity mismatch. |
| `5` | Stale artifact older than `--max-age-days` (registry, eval, profile, baseline, or load test). |
| `6` | Quality threshold, latency regression, zero-success load run, error/overload rate, or health availability failure. |
| `7` | Human quality evidence required (`--require-human-evidence`) but absent/unverified. |
