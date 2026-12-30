# TriadRank ATS — Phase 2 Evaluation Suite

Phase 2 adds a standalone, offline-reproducible evaluation package under
`scripts/phase2/`, a synthetic fine-grained graded-relevance benchmark and blind
human-labeling workflow under `benchmarks/phase2/`, regression tests under
`tests/backend/test_phase2*.py`, and aggregate CPU evaluation outputs under
`docs/phase2/`.

No live inference code, config, weights, datasets, CI, UI, README, or prior
reports were modified.

## Artifacts

- [synthetic_benchmark.json](../../benchmarks/phase2/synthetic_benchmark.json) — 6 queries across 5 categories, 10 candidates per query (60 pairs), grades 0–3, hard negatives. Marked `source: synthetic_authored`, `is_human_judgment: false`.
- [schema.json](../../benchmarks/phase2/schema.json) — JSON Schema (Draft 2020-12).
- [rubric.md](../../benchmarks/phase2/rubric.md) — 0–3 grading rubric & blind labeling instructions.
- [human_judgments.template.csv.example](../../benchmarks/phase2/human_judgments.template.csv.example) — trackable header template for human-judgment imports (`.csv` files are gitignored by the root `.gitignore`).
- [report.md](report.md) — technical report with measured CPU results, caveats, and limitations.
- [results.json](results.json) — aggregate machine-readable metrics and provenance (zero raw private text).

## Reproduction Commands (PowerShell, Offline)

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$py = "$env:TEMP\triadrank-phase1-py311\Scripts\python.exe"

# 1. Offline regression tests (no checkpoints or network required)
& $py -m pytest (Get-ChildItem tests/backend/test_phase2*.py).FullName -v

# 2. Validate benchmark schema & provenance
& $py -m scripts.phase2 validate --benchmark benchmarks/phase2/synthetic_benchmark.json

# 3. Export blind labeling sheet (keeps key separate from annotators)
& $py -m scripts.phase2 export-blind `
  --benchmark benchmarks/phase2/synthetic_benchmark.json `
  --out-sheet "$env:TEMP\triadrank_blind_sheet.csv" `
  --out-key "$env:TEMP\triadrank_blind_key.json" `
  --seed 2026

# 4. Import adjudicated human judgments CSV or JSONL (partial allowed for agreement only)
& $py -m scripts.phase2 import-judgments `
  --judgments path/to/human_judgments.csv `
  --key "$env:TEMP\triadrank_blind_key.json" `
  --out path/to/imported_judgments.json

# 4b. Convert a COMPLETE, unambiguous adjudicated judgment set into an evaluation-ready benchmark
& $py -m scripts.phase2 build-human-benchmark `
  --base-benchmark benchmarks/phase2/synthetic_benchmark.json `
  --judgments path/to/complete_adjudicated.csv `
  --key "$env:TEMP\triadrank_blind_key.json" `
  --out path/to/human_benchmark.json

# 5. Bounded real-checkpoint CPU evaluation (--max-ce-rows 0 evaluates the full split)
& $py -m scripts.phase2 evaluate `
  --benchmark benchmarks/phase2/synthetic_benchmark.json `
  --out-json docs/phase2/results.json `
  --out-md docs/phase2/report.md `
  --device cpu `
  --top-k 5 `
  --max-cf-queries 3 `
  --max-ce-rows 360
```

## Portable Python Commands (bash / zsh / macOS / Linux)

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python3  # or your virtualenv python executable

"$PY" -m pytest tests/backend/test_phase2*.py -v
"$PY" -m scripts.phase2 validate --benchmark benchmarks/phase2/synthetic_benchmark.json
"$PY" -m scripts.phase2 evaluate \
  --benchmark benchmarks/phase2/synthetic_benchmark.json \
  --out-json docs/phase2/results.json \
  --out-md docs/phase2/report.md \
  --device cpu \
  --top-k 5 \
  --max-cf-queries 3 \
  --max-ce-rows 360
```
