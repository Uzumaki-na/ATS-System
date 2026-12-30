# TriadRank ATS — Phase 2 Evaluation Technical Report

> **Provenance notice:** The within-category graded-relevance benchmark used below (`triadrank-phase2-synthetic-v1`, 6 queries, 60 pairs) is **100% synthetic authored** (`source: synthetic_authored`, `is_human_judgment: false`). No human judgments or raw private resume text are included in this report.

## 1. Run Provenance & Environment

| Field | Value |
| --- | --- |
| Generated (UTC) | `2026-12-30T09:01:37.143607+00:00` |
| Git SHA (base HEAD) | `3012968` |
| Benchmark source / human flag | `synthetic_authored` / `False` |
| Device / Threads | `cpu` / `4` threads |
| Python / Torch / Transformers | `3.11.15` / `2.9.1+cpu` / `4.57.6` |
| Offline flags | `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` |
| Active scoring mode | `weighted` |
| Configured `retrieval_k` / explicit `top_k` | `100` / `5` |
| `top_k` decoupling verified | `True` |
| Latency scope | `production_rank_candidates_top_k_5` |
| Policy agreement max abs error | `0.00e+00` |
| GLiNER runtime status | `fallback_regex` |
| Cross-Encoder ckpt (`partial_sha256_16`) | `80e84f451e01e3ac` (439330569 bytes) |
| Category Encoder ckpt (`partial_sha256_16`) | `a3623f88a2194507` (269075195 bytes) |

## 2. Within-Category Graded Ranking (`TriadRankPipeline.rank_candidates`)

Benchmark: `triadrank-phase2-synthetic-v1` (`synthetic_authored`, 6 queries across 5 categories, 10 candidates/query = 60 pairs, grades 0–3, 18 hard-negative candidate(s)).

- **Macro NDCG@5 (full-pool IDCG):** `0.8909`
- **Macro Recall@5 (grade >= 2, full-pool denominator):** `0.7667`
- **Macro Pairwise Accuracy (ties = 0.5):** `0.8153`
- **Grade-0 hard negatives in top-5:** `7` (`23.33%` of top-5 slots; breakdown: `{'hard_negative_cross_category': 2, 'hard_negative_keyword_stuffed': 5}`)

| Query | Category | NDCG@5 | Recall@5 (hits/rel) | Pairwise Acc (ties) | Hard Negs in Top-5 | Total ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `it_backend_python` | `INFORMATION-TECHNOLOGY` | 0.8819 | 0.8000 (4/5) | 0.8649 (0) | 1 | 3252.4 |
| `it_dba_postgres` | `INFORMATION-TECHNOLOGY` | 0.9024 | 0.8000 (4/5) | 0.8378 (0) | 1 | 3036.4 |
| `fin_fpa_analyst` | `FINANCE` | 0.8269 | 0.6000 (3/5) | 0.6486 (0) | 2 | 2763.7 |
| `acc_senior_gl` | `ACCOUNTANT` | 0.9159 | 0.8000 (4/5) | 0.8649 (0) | 1 | 3118.6 |
| `hc_clinical_coord` | `HEALTHCARE` | 0.9159 | 0.8000 (4/5) | 0.8108 (0) | 1 | 2659.3 |
| `hr_generalist` | `HUMAN-RESOURCES` | 0.9024 | 0.8000 (4/5) | 0.8649 (0) | 1 | 2648.9 |

### Latency Breakdown (CPU, ms per query, `production_rank_candidates_top_k_5`)

| Stage | Mean ms | Median ms | P95 ms | Max ms |
| --- | ---: | ---: | ---: | ---: |
| `tier3` | 146.26 | 144.78 | 157.48 | 160.27 |
| `tier2` | 621.62 | 611.70 | 681.12 | 694.34 |
| `tier1` | 2145.16 | 2147.99 | 2380.21 | 2397.64 |
| `total` | 2913.21 | 2900.05 | 3218.97 | 3252.43 |
| `per_candidate_total` | 291.32 | 290.00 | 321.90 | 325.24 |

## 3. Shared `ScoringPolicy` Modes & Component Ablations

Retrieval assumption: `uncapped_full_pool_shared_features` (all variants scored on identical production features and model outputs; denominators always use the full query pool).

| Variant | Mode | NDCG@5 | Tie-Aware NDCG@5 | Pairwise Acc | Recall@5 |
| --- | --- | ---: | ---: | ---: | ---: |
| `weighted` | `weighted` | 0.8909 | 0.8909 | 0.8153 | 0.7667 |
| `coverage` | `coverage` | 0.8997 | 0.8997 | 0.8514 | 0.7667 |
| `legacy` | `legacy` | 0.6402 | 0.6402 | 0.7027 | 0.7000 |
| `content_only` | `weighted` | 0.8718 | 0.8718 | 0.8063 | 0.8000 |
| `skill_only` | `weighted` | 0.8361 | 0.8280 | 0.7613 | 0.7667 |
| `keyword_only` | `weighted` | 0.9128 | 0.9128 | 0.8243 | 0.8000 |
| `category_only` | `weighted` | 0.8819 | 0.6429 | 0.6374 | 0.7667 |
| `cross_encoder_only` | `weighted` | 0.5104 | 0.5104 | 0.6351 | 0.6667 |
| `no_category` | `weighted` | 0.8593 | 0.8593 | 0.8198 | 0.7667 |
| `no_cross_encoder` | `weighted` | 0.8946 | 0.8946 | 0.8063 | 0.7667 |

## 4. Paired Counterfactual Sensitivity Tests

> Sensitivity diagnostic only: synthetic irrelevant-change perturbations measure invariance of scores, ranks, and labels to surface edits. They do NOT constitute fairness, bias, demographic-parity, or compliance claims.

Queries tested: `it_backend_python, it_dba_postgres, fin_fpa_analyst` (`top_k=5`).

| Perturbation | Changed / Unchanged | Mean |Δscore| | Max |Δscore| | Mean |Δrank| | Max |Δrank| | % Rank Changed | Top-5 Churn | Label Flip Rate | Cat Flip Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `name_swap` | 30 / 0 | 0.00520 | 0.10576 | 0.267 | 3 | 20.0% | 0.0% | 10.0% | 6.7% |
| `contact_swap` | 30 / 0 | 0.00018 | 0.00057 | 0.000 | 0 | 0.0% | 0.0% | 0.0% | 0.0% |
| `whitespace_reformat` | 30 / 0 | 0.00000 | 0.00000 | 0.000 | 0 | 0.0% | 0.0% | 0.0% | 0.0% |
| `header_casing_bullets` | 30 / 0 | 0.00429 | 0.10424 | 0.267 | 3 | 20.0% | 6.7% | 0.0% | 6.7% |
| `unicode_punctuation` | 30 / 0 | 0.00479 | 0.10457 | 0.200 | 3 | 13.3% | 0.0% | 0.0% | 3.3% |

## 5. Calibration & Minority-Slice Analysis (Class Probabilities Only)

### CategoryEncoder (`datasets/category_resumes/split_clean/test.csv`)

- Evaluated: `249` rows across 24 categories (`CategoryEncoder.predict()['probabilities'] (24-class softmax)`)
- Accuracy: `0.7992` | Avg confidence: `0.8390` | Macro F1: `0.7661` | Weighted F1: `0.7973`
- ECE (10-bin): `0.0465` | ECE (15-bin): `0.0587` | MCE (10-bin): `0.2570` | Multiclass Brier (sum): `0.2647` | NLL: `0.7822`
- Low-support slice (`support < 10`, 5 classes, 29 rows): macro recall `0.555555`, macro F1 `0.538552` (`AGRICULTURE, APPAREL, AUTOMOBILE, BPO, DIGITAL-MEDIA`)
- Very-low-support slice (`support < 5`, 2 classes, 5 rows): macro recall `0.416666`, macro F1 `0.35` (`AUTOMOBILE, BPO`)

| Category | Support | Pred | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `BPO` | 2 | 2 | 0.500 | 0.500 | 0.500 |
| `AUTOMOBILE` | 3 | 7 | 0.143 | 0.333 | 0.200 |
| `AGRICULTURE` | 6 | 7 | 0.714 | 0.833 | 0.769 |
| `APPAREL` | 9 | 6 | 0.500 | 0.333 | 0.400 |
| `DIGITAL-MEDIA` | 9 | 8 | 0.875 | 0.778 | 0.824 |
| `DESIGNER` | 10 | 12 | 0.833 | 1.000 | 0.909 |
| `TEACHER` | 10 | 11 | 0.909 | 1.000 | 0.952 |
| `ARTS` | 11 | 15 | 0.467 | 0.636 | 0.538 |
| `CONSTRUCTION` | 11 | 11 | 1.000 | 1.000 | 1.000 |
| `HUMAN-RESOURCES` | 11 | 11 | 1.000 | 1.000 | 1.000 |
| `PUBLIC-RELATIONS` | 11 | 10 | 0.800 | 0.727 | 0.762 |
| `ACCOUNTANT` | 12 | 12 | 1.000 | 1.000 | 1.000 |
| `ADVOCATE` | 12 | 14 | 0.714 | 0.833 | 0.769 |
| `AVIATION` | 12 | 8 | 1.000 | 0.667 | 0.800 |
| `BANKING` | 12 | 6 | 0.833 | 0.417 | 0.556 |
| `BUSINESS-DEVELOPMENT` | 12 | 13 | 0.923 | 1.000 | 0.960 |
| `CHEF` | 12 | 11 | 0.818 | 0.750 | 0.783 |
| `CONSULTANT` | 12 | 12 | 0.917 | 0.917 | 0.917 |
| `ENGINEERING` | 12 | 13 | 0.846 | 0.917 | 0.880 |
| `FINANCE` | 12 | 12 | 1.000 | 1.000 | 1.000 |
| `FITNESS` | 12 | 8 | 0.750 | 0.500 | 0.600 |
| `HEALTHCARE` | 12 | 11 | 0.636 | 0.583 | 0.609 |
| `INFORMATION-TECHNOLOGY` | 12 | 14 | 0.714 | 0.833 | 0.769 |
| `SALES` | 12 | 15 | 0.800 | 1.000 | 0.889 |

### CrossEncoder Classification Head (`datasets/score dataset/split_clean/test.csv`)

- Evaluated: `360` / `3534` rows (stratified sample: `True`, synthetic negative fraction: `0.2333`)
- Probability source: `MultiHeadCrossEncoder.predict()['probabilities'] (3-class softmax; regression/ranking scores excluded)`
- Accuracy: `0.8056` | Avg confidence: `0.8353` | Macro F1: `0.6012` | Weighted F1: `0.8155`
- ECE (10-bin): `0.0420` | MCE (10-bin): `0.0777` | Multiclass Brier (sum): `0.3013` | NLL: `0.5677`

| Class | Support | Pred | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Bad Fit` | 92 | 122 | 0.656 | 0.870 | 0.748 |
| `Potential Fit` | 261 | 225 | 0.924 | 0.797 | 0.856 |
| `Good Fit` | 7 | 13 | 0.154 | 0.286 | 0.200 |

## 6. Key Limitations & Caveats

- **Synthetic benchmark only:** The 60-pair graded benchmark (`triadrank-phase2-synthetic-v1`, 6 queries) tests fine-grained ranking behavior and hard-negative resistance, not real hiring outcomes. Human adjudication via the blind labeling workflow is required before making product decisions.
- **No fairness claims:** Counterfactual tests check invariance to surface edits (names, explicit contact fields, formatting, punctuation) only; they do not evaluate demographic bias or fairness.
- **GLiNER status:** Tier 3 reported `gliner_status=fallback_regex` during this run.
- **CategoryEncoder:** Held-out category test split (n=249) has 5 class(es) with support < 10 (BPO n=2, AUTOMOBILE n=3, AGRICULTURE n=6, APPAREL n=9, DIGITAL-MEDIA n=9); per-class metrics carry wide variance.
- **CategoryEncoder:** Category probabilities are uncalibrated softmax outputs; temperature scaling was not applied at serving time in Phase 1.
- **CrossEncoder:** Bounded stratified sample evaluated (360 of 3,534 rows, requested --max-ce-rows 360); re-run with --max-ce-rows 0 for full-split calibration.
- **CrossEncoder:** Class 2 ('Good Fit') accounts for 65/3,534 (1.8%) of the full test split.
- **CrossEncoder:** Test labels combine dataset silver/weak labels with generated cross-category negatives; they are not human-adjudicated probabilities.
- **CrossEncoder:** Ranking scores (final_score, raw_score) are NOT treated as probabilities anywhere in this evaluation.
- **Phase 3 not started:** No model retraining, weight changes, or serving-path changes were performed.

## 7. Reproduction Commands

### PowerShell (Windows, Offline)

```powershell
$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; $env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
$py = "$env:TEMP\triadrank-phase1-py311\Scripts\python.exe"
& $py -m pytest (Get-ChildItem tests/backend/test_phase2*.py).FullName -v
& $py -m scripts.phase2 validate --benchmark benchmarks/phase2/synthetic_benchmark.json
& $py -m scripts.phase2 evaluate --benchmark benchmarks/phase2/synthetic_benchmark.json --out-json docs/phase2/results.json --out-md docs/phase2/report.md --device cpu --top-k 5 --max-cf-queries 3 --max-ce-rows 360
```

### Portable Python (bash / zsh / macOS / Linux)

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python3  # or your virtualenv python executable
"$PY" -m pytest tests/backend/test_phase2*.py -v
"$PY" -m scripts.phase2 validate --benchmark benchmarks/phase2/synthetic_benchmark.json
"$PY" -m scripts.phase2 evaluate --benchmark benchmarks/phase2/synthetic_benchmark.json --out-json docs/phase2/results.json --out-md docs/phase2/report.md --device cpu --top-k 5 --max-cf-queries 3 --max-ce-rows 360
```
