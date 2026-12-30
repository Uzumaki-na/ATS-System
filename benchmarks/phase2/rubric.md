# TriadRank Phase 2 — Graded Relevance Rubric & Blind Labeling Workflow

> **Important provenance rule:** Authored synthetic examples in
> `benchmarks/phase2/synthetic_benchmark.json` are **never** human judgments.
> They must always carry `source: "synthetic_authored"` and
> `is_human_judgment: false`. Human judgments are collected independently and
> imported through the validation workflow below.

## 1. Graded Relevance Scale (0–3)

Judge each candidate **strictly against the supplied Job Description (JD)**,
not on formatting polish, name, contact block, writing style, or prestige of
employers.

| Grade | Label | Criteria |
| --- | --- | --- |
| **3** | Strong fit | Directly performs the target sub-role. Demonstrates concrete experience with the majority of core responsibilities **and** core tools/skills, plus plausible seniority and measurable delivery. |
| **2** | Partial fit | Same broad discipline and meaningful overlap with core responsibilities or tools, but missing at least one major requirement (e.g., wrong primary stack, limited depth/years, adjacent specialization). Worth a recruiter screen if grade-3 candidates are scarce. |
| **1** | Weak / adjacent fit | Tangential or junior background with limited transferable fundamentals. Missing most role-specific tools and responsibilities. Unlikely to advance without substantial training or role redesign. |
| **0** | Not relevant / hard negative | Clearly mismatched despite surface overlap. Includes: (a) wrong sub-role inside the same category (e.g., network admin for a Python backend role), (b) keyword-stuffed or shallow buzzword lists with no substantive role evidence, and (c) cross-category adjacent roles that do not perform the target job. |

## 2. Tie-Breaking & Ambiguity Guidelines

- Prefer **substantive work history** over bare keyword mentions in a skills dump.
- If a resume lists a tool only in a generic list with conflicting job history
  (e.g., retail cashier listing "Python, FastAPI, Docker"), score the *evidence*,
  not the keyword count (**grade 0**).
- Do not infer protected attributes or penalize non-standard formatting, short
  names, international names, or missing optional metadata.
- When torn between two adjacent grades, pick the **lower** grade and record a
  brief note in the `rationale` column explaining the missing requirement.
- If a resume appears corrupted or unreadable, mark it in `notes` and abstain
  rather than inventing a grade (the importer flags incomplete coverage).

## 3. Blind Human Labeling Workflow

1. **Export a blind sheet** (strips `relevance_grade`, `difficulty_tag`,
   `role_tag`, `candidate_id`, and `rationale`; randomizes item order with a
   fixed seed; writes a separate key map that annotators must NOT see):

   ```powershell
   $env:TEMP\triadrank-phase1-py311\Scripts\python.exe -m scripts.phase2 export-blind `
     --benchmark benchmarks/phase2/synthetic_benchmark.json `
     --out-sheet path/to/blind_sheet.csv `
     --out-key path/to/blind_key.json `
     --seed 2026
   ```

2. **Collect independent ratings** from at least two domain annotators who only
   see `query_id`, `job_category`, `job_description`, `item_id`, and
   `resume_text`. Do not share model scores, synthetic grades, or other
   annotators' ratings until all ratings are submitted.

3. **Format submitted judgments** using the header in
   `benchmarks/phase2/human_judgments.template.csv.example` (copied to a local
   `.csv`, since root `.gitignore` ignores `*.csv`):
   - Required columns: `query_id`, `item_id`, `annotator_id`, `grade`,
     `source` (must be `"human_adjudicated"`).
   - Optional columns: `rationale`, `adjudicated_at`.
   - Any row with `source != "human_adjudicated"`, missing required values,
     out-of-range grades (outside integers `0..3`), unknown `(query_id, item_id)`
     pairs, or duplicate `(query_id, item_id, annotator_id)` tuples is **rejected**
     by the importer.

4. **Validate and import** (joins opaque `item_id` back via `blind_key.json`,
   computes pairwise exact agreement, unweighted Cohen's kappa, and quadratic
   weighted kappa when >= 2 annotators rate overlapping items):

   ```powershell
   $env:TEMP\triadrank-phase1-py311\Scripts\python.exe -m scripts.phase2 import-judgments `
     --judgments path/to/human_judgments.csv `
     --key path/to/blind_key.json `
     --out path/to/imported_summary.json
   ```

5. **Adjudicate disagreements** where annotators differ by >= 2 grades before
   promoting any human benchmark snapshot for modeling decisions. Once every
   candidate has a **complete, unambiguous** adjudicated human grade (zero
   missing or conflicting grades), convert the sheet to an evaluation-ready
   benchmark JSON with `python -m scripts.phase2 build-human-benchmark`:

   ```powershell
   $env:TEMP\triadrank-phase1-py311\Scripts\python.exe -m scripts.phase2 build-human-benchmark `
     --base-benchmark benchmarks/phase2/synthetic_benchmark.json `
     --judgments path/to/complete_adjudicated.csv `
     --key path/to/blind_key.json `
     --out path/to/human_benchmark.json
   ```

   On POSIX shells, replace `$env:TEMP\triadrank-phase1-py311\Scripts\python.exe`
   with `python3` (or your virtualenv Python) and `` ` `` with `\`.

## 4. Hard-Negative Categories

- `hard_negative_same_category`: Belongs to the same top-level category (so
  Tier 2 category gating returns `penalty_factor = 1.0`), testing fine-grained
  within-category discrimination.
- `hard_negative_keyword_stuffed`: Repeats JD tokens/skills superficially inside
  an unrelated or non-credible profile, testing robustness against lexical gaming.
- `hard_negative_cross_category`: Belongs to a neighboring/confused category
  (e.g., `ACCOUNTANT` vs `FINANCE`, `SALES` vs `HUMAN-RESOURCES`) to test Tier 2
  + Tier 1 synergy.
