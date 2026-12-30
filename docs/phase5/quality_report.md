# TriadRank ATS — Phase 5 Model Quality Audit & Candidate Mitigation Report

> **Provenance & Safety Notice:** This evaluation uses the **100% synthetic authored** benchmark `triadrank-phase2-synthetic-v1` (6 queries, 60 pairs, `is_human_judgment: false`) and synthetic diagnostic probes. **NO live defaults, config files, model weights, datasets, or historical Phase 1–4 artifacts were modified.** Promotion into live defaults is **NOT approved** (`promotion_approved: false`) and remains blocked on independent human adjudication.

## 1. Run Provenance & Environment

| Field | Value |
| --- | --- |
| Generated (UTC) | `2026-12-30T14:12:29.161270+00:00` |
| Git SHA (HEAD) | `3012968` |
| Device / OMP threads / Torch threads | `cpu` / `2` / `2` |
| Python / Torch / Transformers | `3.11.15` / `2.9.1+cpu` / `4.57.6` |
| Offline flags | `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` |
| Active scoring mode / `top_k` / `retrieval_k` | `weighted` / `5` / `100` |
| GLiNER runtime status | `fallback_regex` |
| CrossEncoder ckpt (`partial_sha256_16`) | `80e84f451e01e3ac` |
| CategoryEncoder ckpt (`partial_sha256_16`) | `a3623f88a2194507` |
| Baseline vs Production parity verified | `True` (`max_abs_diff=0.00e+00`, `rank_mm=0`) |
| Uncorroborated mention weight (fixed *a priori*) | `0.25` (no tuning on test data) |

## 2. Baseline vs Opt-In Mitigations — Synthetic Ranking (`top_k=5`, Full-Pool Denominators)

| Variant | NDCG@5 | Tie-Aware NDCG@5 | Recall@5 | Pairwise Acc | Grade-0 in Top-5 | Kw-Stuffed in Top-5 | Cross-Cat in Top-5 | Same-Cat in Top-5 | Latency Mean ms (mode) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 0.8909 | 0.8909 | 0.7667 | 0.8153 | 7/30 (23.3%) | 5 | 2 | 0 | 28740.2 (`uncached`) |
| `ablation_identity` | 0.9007 | 0.9007 | 0.8000 | 0.8288 | 6/30 (20.0%) | 5 | 1 | 0 | 62070.8 (`shared_cache`) |
| `ablation_formatting` | 0.8909 | 0.8909 | 0.7667 | 0.8153 | 7/30 (23.3%) | 5 | 2 | 0 | 119.9 (`shared_cache`) |
| `ablation_negation` | 0.8909 | 0.8909 | 0.7667 | 0.8153 | 7/30 (23.3%) | 5 | 2 | 0 | 76.1 (`shared_cache`) |
| `ablation_stuffing` | 0.9116 | 0.9116 | 0.8000 | 0.8694 | 4/30 (13.3%) | 3 | 1 | 0 | 99.1 (`shared_cache`) |
| `candidate_v1` | 0.9011 | 0.9011 | 0.8333 | 0.8739 | 4/30 (13.3%) | 3 | 1 | 0 | 49214.1 (`uncached`) |

### Per-Query Comparison: `baseline` vs `candidate_v1`

| Query | Category | Base NDCG@5 | Cand NDCG@5 | Base Recall@5 | Cand Recall@5 | Base G0@5 | Cand G0@5 | Base Kw-Stuffed Factor | Cand Kw-Stuffed Factor | Cand Strong-Fit Factor (min) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `it_backend_python` | `INFORMATION-TECHNOLOGY` | 0.8819 | 0.9659 | 0.8000 | 1.0000 | 1 | 0 | 1.000 | 0.250 | 0.571 |
| `it_dba_postgres` | `INFORMATION-TECHNOLOGY` | 0.9024 | 0.9245 | 0.8000 | 0.8000 | 1 | 1 | 1.000 | 0.250 | 0.625 |
| `fin_fpa_analyst` | `FINANCE` | 0.8269 | 0.9245 | 0.6000 | 0.8000 | 2 | 1 | 1.000 | 0.250 | 0.400 |
| `acc_senior_gl` | `ACCOUNTANT` | 0.9159 | 0.7517 | 0.8000 | 0.8000 | 1 | 1 | 1.000 | 0.250 | 0.250 |
| `hc_clinical_coord` | `HEALTHCARE` | 0.9159 | 0.9497 | 0.8000 | 0.8000 | 1 | 0 | 1.000 | 0.250 | 0.250 |
| `hr_generalist` | `HUMAN-RESOURCES` | 0.9024 | 0.8904 | 0.8000 | 0.8000 | 1 | 1 | 1.000 | 0.250 | 0.250 |

### Audit Intervention Counts (`candidate_v1`, 60 Synthetic Candidates)

- Name lines stripped: `60`
- Standalone contact lines stripped: `60`
- Inline contact segments stripped: `0`
- Negated skills filtered: `0`
- Explicit keyword dumps flagged: `2`
- Mean keyword-stuffed evidence factor: `0.2500`
- Mean strong-fit (grade 3) evidence factor: `0.5201`

## 3. Paired Counterfactual Robustness (All 6 Queries = 60 Pairs)

> Sensitivity diagnostic only: synthetic irrelevant-change perturbations measure invariance of scores, ranks, and labels to surface edits. They do NOT constitute fairness, bias, demographic-parity, or compliance claims.

| Perturbation | Variant | Changed/Unch. | Mean \|Δscore\| | Max \|Δscore\| | Mean \|Δrank\| | Max \|Δrank\| | % Rank Chg | Top-5 Churn | Label Flips | Cat Flips |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `name_swap` | `baseline` | 60/0 | 0.00732 | 0.14894 | 0.367 | 6 | 23.3% | 3.3% | 4 (6.7%) | 5 (8.3%) |
| `name_swap` | `candidate_v1` | 60/0 | 0.00000 | 0.00000 | 0.000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `unseen_name_swap` | `baseline` | 60/0 | 0.00526 | 0.10649 | 0.200 | 4 | 8.3% | 3.3% | 2 (3.3%) | 4 (6.7%) |
| `unseen_name_swap` | `candidate_v1` | 60/0 | 0.00000 | 0.00000 | 0.000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `contact_swap` | `baseline` | 60/0 | 0.00020 | 0.00068 | 0.000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `contact_swap` | `candidate_v1` | 60/0 | 0.00000 | 0.00000 | 0.000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `whitespace_reformat` | `baseline` | 60/0 | 0.00000 | 0.00000 | 0.000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `whitespace_reformat` | `candidate_v1` | 60/0 | 0.00000 | 0.00000 | 0.000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `header_casing_bullets` | `baseline` | 60/0 | 0.00770 | 0.15124 | 0.367 | 6 | 25.0% | 6.7% | 2 (3.3%) | 5 (8.3%) |
| `header_casing_bullets` | `candidate_v1` | 60/0 | 0.00000 | 0.00000 | 0.000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `unicode_punctuation` | `baseline` | 60/0 | 0.00546 | 0.15022 | 0.133 | 3 | 10.0% | 0.0% | 1 (1.7%) | 2 (3.3%) |
| `unicode_punctuation` | `candidate_v1` | 60/0 | 0.00000 | 0.00000 | 0.000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `combined_messy_format` | `baseline` | 60/0 | 0.00798 | 0.15026 | 0.333 | 6 | 21.7% | 3.3% | 2 (3.3%) | 4 (6.7%) |
| `combined_messy_format` | `candidate_v1` | 60/0 | 0.00000 | 0.00000 | 0.000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |

### Direct Phase 2 Subset Comparison (`it_backend_python, it_dba_postgres, fin_fpa_analyst`, 30 Pairs)

| Perturbation | Base Max \|Δrank\| | Cand Max \|Δrank\| | Base % Rank Chg | Cand % Rank Chg | Base Top-5 Churn | Cand Top-5 Churn | Base Label Flips | Cand Label Flips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `name_swap` | 3 | 0 | 20.0% | 0.0% | 0.0% | 0.0% | 3 | 0 |
| `unseen_name_swap` | 4 | 0 | 16.7% | 0.0% | 6.7% | 0.0% | 1 | 0 |
| `contact_swap` | 0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 |
| `whitespace_reformat` | 0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 |
| `header_casing_bullets` | 3 | 0 | 20.0% | 0.0% | 6.7% | 0.0% | 0 | 0 |
| `unicode_punctuation` | 3 | 0 | 13.3% | 0.0% | 0.0% | 0.0% | 0 | 0 |
| `combined_messy_format` | 3 | 0 | 13.3% | 0.0% | 0.0% | 0.0% | 0 | 0 |

## 4. Targeted Negated-Requirement Probes

Exact pass rate: **2/5** (missed negations: `0`, false negations: `3`).

| Probe | Filtered Negated | Missed | False Neg | Base Skill Ovl | Cand Skill Ovl | Base KW Ovl | Cand KW Ovl | Pass |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | :---: |
| `neg_preposed_single` | `Kubernetes` | `none` | `FastAPI` | 0.500 | 0.333 | 0.294 | 0.235 | FAIL |
| `neg_postposed_colon` | `Docker, Redis` | `none` | `none` | 1.000 | 0.500 | 0.286 | 0.143 | PASS |
| `neg_coordinated_list` | `Kubernetes, Redis` | `none` | `FastAPI` | 0.600 | 0.200 | 0.312 | 0.188 | FAIL |
| `neg_mixed_affirmed_retained` | `none` | `none` | `none` | 1.000 | 1.000 | 0.214 | 0.214 | PASS |
| `neg_all_negated_vs_demonstrated` | `Netsuite, Anaplan` | `none` | `Excel` | 0.600 | 0.200 | 0.429 | 0.286 | FAIL |

## 5. Terse-Resume vs Keyword-Stuffing Trade-Off Probe

Probe `terse_vs_stuffed_python`:

| Variant | Evidence Factor | Base Skill Ovl | Cand Skill Ovl | Base KW Ovl | Cand KW Ovl | Keyword Dump Flag |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `demonstrated_qualified` | 1.000 | 0.556 | 0.556 | 0.542 | 0.542 | `False` |
| `terse_qualified_no_verbs` | 0.250 | 0.625 | 0.156 | 0.524 | 0.131 | `False` |
| `keyword_stuffed_unrelated` | 0.250 | 0.556 | 0.139 | 0.276 | 0.069 | `True` |

> **Honest limitation:** Because corroboration relies on local action-verb cues from Phase 3 (_classify_context), a terse real resume without action verbs is dampened identically to a bare keyword dump. Human review is required before enabling dampen_keyword_stuffing in production.

## 6. CrossEncoder `Good Fit` Classification Limitations (Read-Only from Phase 2)

- Source artifact: `docs/phase2/results.json` (unmodified)
- Full `split_clean/test.csv` rows: `3534` | `Good Fit` count: `65` (`1.839%`)
- Stratified eval sample (`n=360`): `Good Fit` precision `0.153846`, recall `0.285714`, F1 `0.2` (support=7, pred=13)
- Mitigated by Phase 5 `candidate_v1`: **`False`**
- Explanation: Severe class imbalance (65/3,534 = 1.8% 'Good Fit' in split_clean/test.csv) and silver/weak labels cause low Good Fit precision (0.154), recall (0.286), and F1 (0.200) on the 360-row stratified sample. Inference-time text/feature mitigations in Phase 5 do NOT fix CrossEncoder classification head imbalance; remediation requires full-split audit, human-adjudicated labels, and model retraining or recalibration — explicitly out of scope without modifying models/data.

Required remediation outside Phase 5:
- Evaluate full 3,534-row test split (--max-ce-rows 0) before setting classification thresholds.
- Collect blind, multi-annotator human-adjudicated labels (grades 0-3 and fit tiers) with QWK >= 0.70.
- Revisit CrossEncoder loss weighting / focal loss / class-balanced sampling and post-hoc temperature scaling.
- Keep ranking scores (final_score, raw_score) strictly separate from calibrated class probabilities.

## 7. Promotion Gates (Independent Human Adjudication Required)

- **`promotion_approved`:** `False`
- **`live_defaults_modified`:** `False`
- **Blocking gates:** `G5_negation_probes, G6_terse_resume_safety, G7_good_fit_classification, G8_independent_human_adjudication`

| Gate | Title | Threshold | Observed | Status | Human Adj. Required |
| --- | --- | --- | --- | :---: | :---: |
| `G1_baseline_parity` | Harness baseline matches production TriadRankPipeline | max |delta score| <= 1e-6, 0 rank/label/category mismatches | max_abs_diff=0.00e+00, rank_mm=0, label_mm=0, cat_mm=0 | `PASS_SYNTHETIC_ONLY` | `False` |
| `G2_name_swap_invariance` | Name swap & unseen-name swap invariance (60 synthetic pairs) | max |delta rank| == 0 and 0 label flips | max_rank_shift=0, label_flips=0 | `PASS_SYNTHETIC_ONLY` | `True` |
| `G3_format_invariance` | Formatting, bullet, Unicode & messy-combined invariance (60 synthetic pairs) | max |delta rank| == 0 and top-5 churn == 0.0% | max_rank_shift=0, max_top5_churn=0.0000 | `PASS_SYNTHETIC_ONLY` | `True` |
| `G4_ranking_non_regression` | No synthetic ranking regression vs baseline | dNDCG@5 >= 0, dRecall@5 >= 0, dPairwise >= 0, dGrade0_top5 <= 0 | dNDCG@5=+0.0102, dRecall@5=+0.0667, dPairwise=+0.0586, dGrade0_top5=-3 | `PASS_SYNTHETIC_ONLY` | `True` |
| `G5_negation_probes` | Targeted negated-requirement probes (no false filtering) | all probes pass, 0 missed negations, 0 false negations | 2/5 passed, missed=0, false_neg=3 | `FAIL` | `True` |
| `G6_terse_resume_safety` | Terse real resume recall vs keyword-stuffing discrimination | terse qualified resume must NOT be dampened to same factor as unrelated keyword dump | terse_factor=0.25, stuffed_factor=0.25 | `FAIL` | `True` |
| `G7_good_fit_classification` | CrossEncoder 'Good Fit' calibration & class imbalance | Full-split eval (n=3,534) + human-adjudicated labels + retraining/recalibration | phase2_sample_F1=0.2, full_split_pct=1.839% | `OUT_OF_SCOPE_NEEDS_RETRAIN` | `True` |
| `G8_independent_human_adjudication` | Independent blind human adjudication on real/approved benchmark | >= 2 blind annotators, QWK >= 0.70, 0 unresolved >=2-grade disagreements, non-synthetic source | 0 human judgments imported (synthetic_authored benchmark only) | `BLOCKED_HUMAN_ADJUDICATION` | `True` |

## 8. Reproduction Command (Offline)

```powershell
$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; $env:OMP_NUM_THREADS='2'
$py = "$env:TEMP\triadrank-phase1-py311\Scripts\python.exe"
& $py -m scripts.phase5_quality evaluate --benchmark benchmarks/phase2/synthetic_benchmark.json --phase2-results docs/phase2/results.json --out-json docs/phase5/quality_results.json --out-md docs/phase5/quality_report.md --device cpu --top-k 5
```
