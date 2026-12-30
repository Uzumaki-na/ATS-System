# TriadRank ATS — Phase 3 Evidence, Comparison, Scoring Lab & Reliability

Phase 3 adds explainable, source-anchored evidence, side-by-side candidate comparison, an interactive scoring laboratory, and scoped model reliability diagnostics to TriadRank ATS without modifying `config.yaml`, model weights, ranking defaults, Phase 1/2 scoring math, or existing benchmarks/reports.

## 1. Objectives Implemented

1. **Structured Job Requirements (`pipeline/evidence.py`, `models/skill_trie.py`, `models/extractor.py`)**
   - Extracts deterministic requirements from actual JD wording using the exact skill set scored by `JobFeatures` (plus known `SkillTrie` aliases).
   - Tracks explicit priorities: `required`, `preferred`, or `unspecified` (`priority_basis`: `section_header`, `inline_cue`, or `none`) scoped to local clause/sub-clause spans (for skills, years, and degrees), preserving coordinated lists and standalone section-header inheritance while suppressing negated priority cues (e.g., `"not required"`). Missing cues stay `unspecified`; no requirements are invented.
   - Extracts explicit experience-year and degree wording when present (`scoring_linked: false`, marked clearly as display-only because TriadRank's scoring formula does not separately weight years or education).
   - Every requirement carries Unicode code-point offsets (`start`, `end`, `snippet`, `snippet_start`, `snippet_end`) guaranteed to slice exact wording from `jd_evidence.source_text`, plus all `occurrences` for duplicate mentions/aliases.

2. **Evidence-Backed Candidate Details (`pipeline/evidence.py`)**
   - Returns localized, contact-redacted excerpts (`snippet`) with exact code-point offsets (`snippet_start`, `snippet_end`, `match_text`).
   - Classifies each skill match as `exact` or `alias`, and context as `demonstrated`, `mentioned`, or `negated` within its local clause (stopping spillover across sentence boundaries, bullets, and inline `Skills:` headers on flattened PDF text, and detecting clear postposed negations such as `: no experience`, `: none`, `: N/A`, and `(0 years)` while preserving technical names like `C++`, `C#`, `.NET`, and `Node.js`).
   - Missing evidence is always `unknown` (no auto-rejection).
   - If Tier 3 `SkillTrie` counted a negated skill mention in Phase 1 scoring, `score_caveat` discloses: *"Counted as a lexical mention by Tier 3 SkillTrie; context appears negated."*
   - Links directly to actual `score_breakdown.components` without inventing neural token attribution (`CategoryEncoder` and `CrossEncoder` explicitly state no token-level attribution is produced).
   - Preserves Phase 1 `weighted`, `coverage`, and `legacy` scores, ordering, and API fields identically.

3. **Interactive Source Highlighting & Page-Aware PDF Evidence (`data/pdf_processing.py`, `api/uploads.py`, `the-lab/components/jd-requirements.tsx`, `the-lab/components/evidence-snippet.tsx`)**
   - `PDFTextExtractor.extract_pages_stream` and `extract_pages` produce 1-indexed per-page text without caching or closing upload streams.
   - Full PDFs and raw résumés are never persisted to disk or cache; only localized, contact-redacted snippets are returned (emails, URLs, and phone numbers redacted while preserving spaced year ranges like `2018 - 2022` and Unicode characters).
   - Frontend slices highlights using Unicode code points (`Array.from(text)`) so surrogate-pair characters (e.g., emoji) and expanding Unicode case-folds (e.g., Turkish `İ`) never drift offsets.
   - Gracefully degrades on plain text, failed scans, older responses without `jd_evidence`/`evidence`, mismatched offsets, or unavailable page numbers.

4. **Side-by-Side Candidate Comparison (`the-lab/components/candidate-compare.tsx`)**
   - Select 2–3 candidates by stable ID (`document_id ?? candidate_id`) in the Rankings table — safe even with duplicate filenames (`resume.pdf#1`, `resume.pdf#2`).
   - Compares official scores, category match/confidence/factor, overlap metrics, experience/education (marked not separately weighted), and shared structured JD requirements with click-through localized evidence excerpts.
   - Keyboard accessible checkboxes and disclosure buttons; responsive horizontal scroll with sticky first column on mobile.

5. **Interactive Scoring Laboratory (`the-lab/components/scoring-lab.tsx`, `the-lab/lib/evidence.ts`)**
   - Live client-side sliders for the run's real returned breakdown signals (`skill_overlap` or `skill_coverage`, `keyword_overlap`, `category`, `cross_encoder`).
   - Supports **Normalize weights to 100%** toggle, raw-sum warning when unnormalized, **Reset** to official weights, and live **Original vs. Simulated Rank / Δ Rank / Δ Score** table without re-running models.
   - Explicitly labeled **SIMULATION ONLY** — limited strictly to the returned scored candidates; official ranking is preserved.
   - Excludes candidates missing `score_breakdown` (or with incomplete signal sets) without causing fake rank shifts or invalid Spearman ρ on partial cohorts, orders by unrounded simulated score before 4-decimal display rounding, preserves official ranking and scores on Reset/default weights, and handles `legacy` multiplicative mode honestly.

6. **Model Reliability & Diagnostics (`the-lab/components/reliability-panel.tsx`, `GET /diagnostics/phase2`)**
   - Distinguishes three provenance tiers visually:
     - **Actual predictions**: current run outputs from SkillTrie, CategoryEncoder softmax, and CrossEncoder (ranking scores are not calibrated probabilities).
     - **Live simulation**: in-browser one-at-a-time weight perturbation sweep (`±10%`, `±20%`, `±50%`) showing candidates shifted, max `|Δ rank|`, and Spearman ρ on returned candidates.
     - **Synthetic evaluation**: read-only aggregate Phase 2 diagnostics served from `docs/phase2/results.json` (`is_human_judgment: false`), including shared-pool ablations, surface-edit counterfactual sensitivity (with explicit non-fairness disclaimer), and calibration ECE/Brier summaries.

## 2. API Additions (Backwards-Compatible)

All Phase 1/2 fields remain unchanged; new fields are optional:

- `RankResponse.jd_evidence` (`object | null`) — redacted JD `source_text`, `encoding: "unicode_codepoints"`, `requirements[]`, priority counts, `redacted`, `truncated`, `limitations`.
- `CandidateOutput.evidence` (`object | null`) — `page_numbers_available`, `page_count`, `redacted`, `requirements[]` (with `status`, `match_type`, `excerpts[]`, `score_caveat`), `component_links[]`, `limitations`.
- `POST /rank/single` — appends optional `evidence` and `jd_evidence` while preserving all existing keys.
- `GET /diagnostics/phase2` — returns allowlisted aggregate metrics from `docs/phase2/results.json` (zero raw private text), or HTTP 404 when absent.

## 3. GLiNER Assessment & Fallback Decision

- **Decision:** Do **not** install GLiNER; keep `fallback_regex` without changing `config.yaml`.
- **Reasoning:**
  - Inspection of `models/extractor.py` confirmed GLiNER is used **only** for un-scored experience job-title span extraction (`["job title", "position"]`).
  - Skills use the 31K Aho-Corasick `SkillTrie`, education uses regex (GLiNER structurally missed spelled-out degrees on real fixtures), experience years/date ranges use regex, and `ScoringPolicy` assigns zero weight to job titles.
  - Neither the `gliner` Python package (in `$env:TEMP\triadrank-phase1-py311`) nor the configured public model `urchade/gliner_medium-v2.1` (~780 MB) is present locally in the HF cache (`%USERPROFILE%\.cache\huggingface\hub`).
  - Installing an extra ~780 MB model solely for un-scored job-title spans is unrelated to Phase 3 evidence quality; runtime remains transparently reported as `gliner_status: fallback_regex`.

## 4. Verification Commands (Offline)

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$py = "$env:TEMP\triadrank-phase1-py311\Scripts\python.exe"

# Backend offline regression tests (Phase 1, 2, and 3)
& $py -m pytest -q -m "not model" `
  tests/backend/test_config.py tests/backend/test_pdf_processing.py `
  tests/backend/test_ranking_contract.py tests/backend/test_upload_contract.py `
  tests/backend/test_audit_fixes.py tests/backend/test_extractor.py `
  tests/backend/test_phase2_ablations.py tests/backend/test_phase2_benchmark.py `
  tests/backend/test_phase2_counterfactuals.py tests/backend/test_phase2_metrics.py `
  tests/backend/test_phase3_evidence.py

# Frontend quality gates (from the-lab/)
npx eslint --max-warnings=0
npm run typecheck
npm test
npm run build
npx playwright test ranking-contract.spec.ts phase3-evidence.spec.ts
```

## 5. Limitations & Assumptions

- **Rule-based evidence cues:** Priority (`required`/`preferred`/`unspecified`), negation, and demonstrated-vs-mentioned tags are deterministic heuristics for human review, not ground-truth judgments.
- **Scoring vs. negation:** Phase 1/2 `SkillTrie` scoring counts lexical mentions without negation filtering; Phase 3 surfaces a `score_caveat` instead of silently altering official scores.
- **Contact redaction:** Regex redaction catches standard emails, URLs, and phone patterns; unusual obfuscated formats could still slip through.
- **No neural attribution:** `CategoryEncoder` and `CrossEncoder` do not expose token-level saliency/attribution.
- **Synthetic Phase 2 benchmark:** Aggregate reliability metrics from `docs/phase2/results.json` come from `triadrank-phase2-synthetic-v1` (`is_human_judgment: false`) and are not fairness, bias, or hiring-outcome claims.
- **Scoring Lab scope:** Simulations apply strictly to returned scored candidates; candidates excluded by `retrieval_k` or `top_k` cannot be re-scored client-side.
