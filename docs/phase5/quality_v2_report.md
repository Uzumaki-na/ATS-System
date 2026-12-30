# TriadRank ATS — Phase 5 Quality v2 Review Follow-Up Report

> **Provenance & Safety Notice:** This report compares opt-in `candidate_v2` against `baseline` and historical `candidate_v1` using **100% synthetic** authored benchmarks (`is_human_judgment: false`). V1 reports/results (`docs/phase5/quality_report.md`, `docs/phase5/quality_results.json`) and all historical Phase 1–4 artifacts are **preserved unmodified**. **NO live scoring changes, NO promotion, NO checkpoint/data edits, NO network access.** Pending human approval remains blocked (`promotion_approved: false`).

## 1. Run Provenance & Fixed *A Priori* Constants

| Field | Value |
| --- | --- |
| Generated (UTC) | `2026-12-30T14:31:35.429000+00:00` |
| Git SHA (HEAD) | `3012968` |
| Device / OMP / Torch threads | `cpu` / `2` / `2` |
| Python / Torch / Transformers | `3.11.15` / `2.9.1+cpu` / `4.57.6` |
| Offline flags | `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` |
| Scoring mode / `top_k` / `retrieval_k` | `weighted` / `5` / `100` |
| GLiNER runtime status | `fallback_regex` |
| Baseline vs Production parity | `True` (`max_abs_diff=0.00e+00`, `rank_mm=0`) |
| v2 fixed constants | `uncorroborated_mention_weight=0.25`, `terse_preserved_weight=0.75` (not tuned on benchmark) |

## 2. Phase 2 Synthetic Benchmark Comparison (`top_k=5`, 6 Queries / 60 Pairs)

| Variant | NDCG@5 | Recall@5 | Pairwise Acc | Grade-0 in Top-5 | Kw-Stuffed @5 | Cross-Cat @5 | Mean Kw-Dump Factor | Mean Grade-3 Factor | Latency Mean ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 0.8909 | 0.7667 | 0.8153 | 7/30 (23.3%) | 5 | 2 | 1.000 | 1.000 | 5129.1 (`uncached`) |
| `candidate_v1` | 0.9011 | 0.8333 | 0.8739 | 4/30 (13.3%) | 3 | 1 | 0.250 | 0.520 | 7604.9 (`shared_cache`) |
| `v2_context_only` | 0.9425 | 0.8667 | 0.8829 | 3/30 (10.0%) | 1 | 2 | 0.250 | 0.840 | 45.2 (`shared_cache`) |
| `v2_extraction_only` | 0.9175 | 0.8333 | 0.8423 | 5/30 (16.7%) | 5 | 0 | 1.000 | 1.000 | 153.5 (`shared_cache`) |
| `candidate_v2` | 0.9733 | 0.9333 | 0.8964 | 1/30 (3.3%) | 0 | 1 | 0.250 | 0.889 | 5867.7 (`uncached`) |

### Per-Query Comparison on Phase 2 Benchmark (`baseline` vs `candidate_v1` vs `candidate_v2`)

| Query | Base NDCG@5 | v1 NDCG@5 | v2 NDCG@5 | Δ(v2-Base) | Δ(v2-v1) | Base G0 | v1 G0 | v2 G0 | v1 G3 Min Factor | v2 G3 Min Factor | v2 Kw-Dump Factor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `it_backend_python` | 0.8819 | 0.9659 | 0.8904 | +0.0086 | -0.0755 | 1 | 0 | 1 | 0.571 | 0.917 | 0.250 |
| `it_dba_postgres` | 0.9024 | 0.9245 | 1.0000 | +0.0976 | +0.0755 | 1 | 1 | 0 | 0.625 | 0.917 | 0.250 |
| `fin_fpa_analyst` | 0.8269 | 0.9245 | 1.0000 | +0.1731 | +0.0755 | 2 | 1 | 0 | 0.400 | 0.857 | 0.250 |
| `acc_senior_gl` | 0.9159 | 0.7517 | 1.0000 | +0.0841 | +0.2483 | 1 | 1 | 0 | 0.250 | 0.896 | 0.250 |
| `hc_clinical_coord` | 0.9159 | 0.9497 | 0.9497 | +0.0337 | +0.0000 | 1 | 0 | 0 | 0.250 | 0.833 | 0.250 |
| `hr_generalist` | 0.9024 | 0.8904 | 1.0000 | +0.0976 | +0.1096 | 1 | 1 | 0 | 0.250 | 0.795 | 0.250 |

- **vs `baseline`**: `6` improved, `0` regressed (`[]`), max regression `+0.0086`.
- **vs `candidate_v1`**: `4` improved, `1` regressed (`['it_backend_python']`), max regression `-0.0755`.

## 3. Independent v2 Synthetic Ranking Suite (4 Disjoint Categories / 32 Pairs)

> Strictly disjoint from `benchmarks/phase2/synthetic_benchmark.json`: `ENGINEERING`, `ADVOCATE`, `CONSTRUCTION`, `DIGITAL-MEDIA`.

| Variant | NDCG@5 | Recall@5 | Pairwise Acc | Grade-0 in Top-5 | Kw-Stuffed @5 | Negated @5 | Terse G3 Factor | Kw-Dump Factor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 0.8626 | 0.8750 | 0.7717 | 5/20 (25.0%) | 3 | 2 | 1.000 | 1.000 |
| `candidate_v1` | 0.8724 | 0.8750 | 0.8152 | 3/20 (15.0%) | 1 | 2 | 0.438 | 0.438 |
| `v2_context_only` | 0.9119 | 0.9375 | 0.8804 | 2/20 (10.0%) | 1 | 1 | 0.865 | 0.438 |
| `v2_extraction_only` | 0.9574 | 1.0000 | 0.8696 | 4/20 (20.0%) | 4 | 0 | 1.000 | 1.000 |
| `candidate_v2` | 0.9867 | 1.0000 | 0.9674 | 2/20 (10.0%) | 1 | 1 | 0.769 | 0.250 |

## 4. Paired Counterfactual Robustness (Phase 2 Benchmark, 60 Pairs Each)

> Sensitivity diagnostic only: synthetic irrelevant-change perturbations measure invariance of scores, ranks, and labels to surface edits. They do NOT constitute fairness, bias, demographic-parity, or compliance claims.

| Perturbation | Variant | Max \|Δscore\| | Max \|Δrank\| | % Rank Chg | Top-5 Churn | Label Flips | Cat Flips |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `name_swap` | `baseline` | 0.14894 | 6 | 23.3% | 3.3% | 4 (6.7%) | 5 (8.3%) |
| `name_swap` | `candidate_v1` | 0.00000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `name_swap` | `candidate_v2` | 0.00000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `unseen_name_swap` | `baseline` | 0.10649 | 4 | 8.3% | 3.3% | 2 (3.3%) | 4 (6.7%) |
| `unseen_name_swap` | `candidate_v1` | 0.00000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `unseen_name_swap` | `candidate_v2` | 0.00000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `contact_swap` | `baseline` | 0.00068 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `contact_swap` | `candidate_v1` | 0.00000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `contact_swap` | `candidate_v2` | 0.00000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `whitespace_reformat` | `baseline` | 0.00000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `whitespace_reformat` | `candidate_v1` | 0.00000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `whitespace_reformat` | `candidate_v2` | 0.00000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `header_casing_bullets` | `baseline` | 0.15124 | 6 | 25.0% | 6.7% | 2 (3.3%) | 5 (8.3%) |
| `header_casing_bullets` | `candidate_v1` | 0.00000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `header_casing_bullets` | `candidate_v2` | 0.00000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `unicode_punctuation` | `baseline` | 0.15022 | 3 | 10.0% | 0.0% | 1 (1.7%) | 2 (3.3%) |
| `unicode_punctuation` | `candidate_v1` | 0.00000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `unicode_punctuation` | `candidate_v2` | 0.00000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `combined_messy_format` | `baseline` | 0.15026 | 6 | 21.7% | 3.3% | 2 (3.3%) | 4 (6.7%) |
| `combined_messy_format` | `candidate_v1` | 0.00000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |
| `combined_messy_format` | `candidate_v2` | 0.00000 | 0 | 0.0% | 0.0% | 0 (0.0%) | 0 (0.0%) |

## 5. Negation Accuracy vs Extraction Coverage (Strictly Separated)

| Suite | Mode | Ext. Coverage | Ext. Misses | Unextracted Neg. | Negation Exact (on extracted) | Missed Neg. | False Neg. | End-to-End Exact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1_probes (5)` | `v1_skilltrie` | 16/21 (76.2%) | 5 | 2 | 5/5 | 0 | 0 | 2/5 |
| `v1_probes (5)` | `v2_skilltrie_only` | 16/21 (76.2%) | 5 | 2 | 5/5 | 0 | 0 | 2/5 |
| `v1_probes (5)` | `v2_jd_augmented` | 21/21 (100.0%) | 0 | 0 | 5/5 | 0 | 0 | 5/5 |
| `v2_independent (8)` | `v1_skilltrie` | 11/36 (30.6%) | 25 | 9 | 7/8 | 1 | 0 | 1/8 |
| `v2_independent (8)` | `v2_skilltrie_only` | 11/36 (30.6%) | 25 | 9 | 8/8 | 0 | 0 | 1/8 |
| `v2_independent (8)` | `v2_jd_augmented` | 36/36 (100.0%) | 0 | 0 | 8/8 | 0 | 0 | 8/8 |

## 6. Terse Qualified vs Keyword-Stuffing & Edge-Case Probes

| Probe | Variant | v1 Factor | v2 Factor | v2 Tier | v2 Dump Flag | v2 Subst. Exp | v2 Role Align |
| --- | --- | ---: | ---: | --- | :---: | :---: | ---: |
| `terse_vs_stuffed_python` | `demonstrated_qualified` | 0.875 | 0.938 | `mixed` | `False` | `True` | 2 |
| `terse_vs_stuffed_python` | `terse_qualified_no_verbs` | 0.250 | 0.792 | `mixed` | `False` | `False` | 2 |
| `terse_vs_stuffed_python` | `keyword_stuffed_unrelated` | 0.250 | 0.250 | `uncorroborated_dump` | `True` | `True` | 0 |
| `v2_ts_quality_engineering` | `demonstrated_non_it_verbs` | 0.250 | 1.000 | `demonstrated` | `False` | `True` | 2 |
| `v2_ts_quality_engineering` | `terse_qualified_no_verbs` | 0.250 | 0.750 | `structured_preserved` | `False` | `False` | 2 |
| `v2_ts_quality_engineering` | `keyword_stuffed_explicit` | 0.250 | 0.250 | `uncorroborated_dump` | `True` | `True` | 0 |
| `v2_ts_quality_engineering` | `keyword_stuffed_no_label_unrelated_exp` | 0.250 | 0.250 | `uncorroborated_dump` | `True` | `True` | 0 |
| `v2_ts_legal_compliance` | `demonstrated_non_it_verbs` | 1.000 | 1.000 | `demonstrated` | `False` | `True` | 3 |
| `v2_ts_legal_compliance` | `terse_qualified_no_verbs` | 1.000 | 0.750 | `structured_preserved` | `False` | `False` | 2 |
| `v2_ts_legal_compliance` | `keyword_stuffed_explicit` | 1.000 | 0.250 | `uncorroborated_dump` | `True` | `True` | 0 |
| `v2_ts_legal_compliance` | `keyword_stuffed_no_label_unrelated_exp` | 1.000 | 0.250 | `uncorroborated_dump` | `False` | `True` | 0 |
| `v2_ts_software_edge_cases` | `demonstrated_qualified` | 0.625 | 1.000 | `demonstrated` | `False` | `True` | 2 |
| `v2_ts_software_edge_cases` | `terse_qualified_no_verbs` | 0.250 | 0.750 | `structured_preserved` | `False` | `False` | 2 |
| `v2_ts_software_edge_cases` | `career_changer_projects` | 0.250 | 1.000 | `demonstrated` | `False` | `True` | 2 |
| `v2_ts_software_edge_cases` | `sparse_skills_only_no_exp` | 0.250 | 0.750 | `structured_preserved` | `False` | `False` | 0 |
| `v2_ts_software_edge_cases` | `keyword_stuffed_explicit` | 0.250 | 0.250 | `uncorroborated_dump` | `True` | `True` | 0 |

## 7. CrossEncoder `Good Fit` Limitations (Read-Only from Phase 2)

- Source: `docs/phase2/results.json` (unmodified) | Full test `Good Fit`: `65/3534` (`1.839%`).
- Stratified sample (`n=360`): precision `0.153846`, recall `0.285714`, F1 `0.2`.
- Mitigated by v2 inference-time changes: **`False`** (requires full-split audit, human labels, and retraining/recalibration).

## 8. Safety & Promotion Gates (Pending Human Approval Preserved)

- **`promotion_approved`:** `False`
- **`live_defaults_modified`:** `False`
- **`pending_human_approval_preserved`:** `True`
- **Blocking gates:** `G7_good_fit_classification, G8_independent_human_adjudication`

| Gate | Title | Observed | Status | Human Adj. |
| --- | --- | --- | :---: | :---: |
| `G1_baseline_parity` | Harness baseline matches production TriadRankPipeline | max_abs_diff=0.00e+00, rank_mm=0, label_mm=0, cat_mm=0 | `PASS_SYNTHETIC_ONLY` | `False` |
| `G2_name_swap_invariance` | Name swap & unseen-name swap invariance (60 synthetic pairs) | max_rank_shift=0, label_flips=0 | `PASS_SYNTHETIC_ONLY` | `True` |
| `G3_format_invariance` | Formatting, bullet, Unicode & messy-combined invariance (60 synthetic pairs) | max_rank_shift=0, max_top5_churn=0.0000 | `PASS_SYNTHETIC_ONLY` | `True` |
| `G4_benchmark_macro_non_regression` | No Phase 2 synthetic macro ranking regression vs baseline | dNDCG@5=+0.0824, dRecall@5=+0.1667, dPairwise=+0.0811, dGrade0_top5=-6 | `PASS_SYNTHETIC_ONLY` | `True` |
| `G4b_per_query_no_severe_regression` | Per-query Phase 2 NDCG@5 regression guard (no query drops > 0.05) | n_regressed=0, min_dNDCG@5=+0.0086, regressed=[] | `PASS_SYNTHETIC_ONLY` | `True` |
| `G4c_independent_suite_non_regression` | Independent 4-query synthetic suite non-regression (disjoint categories) | dNDCG@5=+0.1241, dGrade0_top5=-3 | `PASS_SYNTHETIC_ONLY` | `True` |
| `G5a_negation_accuracy_extracted` | Negation accuracy on extracted skills (v1 + v2 probes) | v1_probes=5/5 (missed=0, fn=0); v2_probes=8/8 (missed=0, fn=0) | `PASS_SYNTHETIC_ONLY` | `True` |
| `G5b_extraction_coverage` | Extraction coverage on probe target skills (JD-guided v2) | v1=21/21; v2=36/36 | `PASS_SYNTHETIC_ONLY` | `True` |
| `G6_terse_resume_safety` | Terse qualified resume preserved strictly above keyword dump (all domains) | terse_vs_stuffed_python: terse=0.79 vs dump=0.25, v2_ts_quality_engineering: terse=0.75 vs dump=0.25, v2_ts_legal_compliance: terse=0.75 vs dump=0.25, v2_ts_software_edge_cases: terse=0.75 vs dump=0.25 | `PASS_SYNTHETIC_ONLY` | `True` |
| `G7_good_fit_classification` | CrossEncoder 'Good Fit' calibration & class imbalance | phase2_sample_F1=0.2, full_split_pct=1.839% | `OUT_OF_SCOPE_NEEDS_RETRAIN` | `True` |
| `G8_independent_human_adjudication` | Independent blind human adjudication on real/approved benchmark | 0 human judgments imported (synthetic authored benchmarks only) | `BLOCKED_HUMAN_ADJUDICATION` | `True` |

## 9. Known Limitations

- All benchmarks and probes are **synthetic** (`is_human_judgment: false`); zero real human-adjudicated labels.
- `sparse_skills_only_no_exp` (no Experience section, no explicit `Keywords:` label) is conservatively preserved (`0.75`) to protect genuinely sparse real resumes — an adversarial stuffer omitting experience and dump labels would receive the same factor.
- JD-guided extraction augmentation uses orthographic/syntactic heuristics; it catches unseen mixed-case/acronym/symbol/list terms but may miss lowercase multi-word domain phrases outside list frames or pick up occasional capitalized JD noise words.
- CrossEncoder `Good Fit` class imbalance (1.8% of `split_clean/test.csv`) is NOT addressed by text/feature mitigations.

## 10. Reproduction Command (Offline)

```powershell
$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; $env:OMP_NUM_THREADS='2'
$py = "$env:TEMP\triadrank-phase1-py311\Scripts\python.exe"
& $py -m scripts.phase5_quality evaluate-v2 --benchmark benchmarks/phase2/synthetic_benchmark.json --phase2-results docs/phase2/results.json --out-json docs/phase5/quality_v2_results.json --out-md docs/phase5/quality_v2_report.md --device cpu --top-k 5
```
