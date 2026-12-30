# TriadRank ATS — 3-Tier Resume Scoring & Ranking

> Single-host CPU inference · FastAPI (Docker) backend · Next.js 16 frontend · Version `2.0.0` (see [`VERSION`](VERSION) & [`CHANGELOG.md`](CHANGELOG.md))

A complete Applicant Tracking System that scores real PDF résumés against a job
description and returns a ranked, explained shortlist. A skill extractor and two trained encoders
work together. The default final score is a weighted blend of content
overlap, category match, and a cross-encoder fit score. A FastAPI backend
serves the models in-process from a Dockerized container, and a Next.js
frontend (`the-lab/`) drives the same path a recruiter would.

**Live:** https://triadrank.vercel.app → Azure Container Apps · **Release runbook:** [`docs/phase5/deployment.md`](docs/phase5/deployment.md) · **Checklist:** [`docs/phase5/release-checklist.md`](docs/phase5/release-checklist.md)

---

## Table of contents

- [How it works (the pipeline)](#how-it-works-the-pipeline)
- [Run the backend (Docker — recommended)](#run-the-backend-docker--recommended)
- [Run the backend (local, no Docker)](#run-the-backend-local-no-docker)
- [Run the frontend (`the-lab/`)](#run-the-frontend-the-lab)
- [API endpoints](#api-endpoints)
- [Interactive ranker (`run.py`)](#interactive-ranker-runpy)
- [Training the models](#training-the-models)
- [Regression checks](#regression-checks)
- [Evaluation](#evaluation)
- [Configuration](#configuration)
- [Operations & release documentation](#operations--release-documentation)
- [Project structure](#project-structure)

---

## How it works (the pipeline)

Tier 3 selects a fixed pool. Both encoders score that same pool before the
engine trims the final ranking to the requested length.

```
                         ┌─────────────────────────────────────┐
   PDF résumés ─────────▶│  Tier 3 — Extractor                │
                         │  SkillTrie (Aho-Corasick, ~31k      │
                         │  skills, word-boundary guarded)     │
                         │  + GLiNER (zero-shot job titles)    │
                         │  + regex education (abbrev-safe)    │
                         │  → skill_overlap, keyword_overlap,  │
                         │    content_overlap, experience_years│
                         └───────────────┬─────────────────────┘
                                         │ retrieval_k
                         ┌───────────────▼─────────────────────┐
                         │  Tier 2 — Category Encoder          │
                         │  DistilBERT, 24-class, 3-layer head  │
                         │  → predicted category, confidence   │
                         │  → penalty_factor (soft table)      │
                         └───────────────┬─────────────────────┘
                                         │ same pool
                         ┌───────────────▼─────────────────────┐
                         │  Tier 1 — Cross-Encoder             │
                         │  BERT, multi-head                   │
                         │  → raw_score (regression, no Sigmoid)│
                         │  → label (Good/Potential/Bad Fit)   │
                         └───────────────┬─────────────────────┘
                                         │
                         ┌───────────────▼─────────────────────┐
                         │  Weighted blend                     │
                         │  final = 0.50·content_overlap       │
                         │        + 0.30·penalty_category      │
                         │        + 0.20·raw_score             │
                         │  (content = 0.70·skill + 0.30·kw)    │
                         └─────────────────────────────────────┘
```

### Ranking contract

With the same inputs, models and configuration, requesting one result gives
the first candidate in the longer ranking. The engine compares unrounded
scores. Ties preserve retrieval order, then input order.

- `inference.retrieval_k` controls the number of candidates passed to both
  encoders. The default is 100, so every usable PDF in a default upload
  batch reaches both encoders. Set it to `null` to score the whole pool.
- `top_k` caps the final list and defaults to 50. Asking for more than the
  retrieval depth returns at most that depth. Zero skips scoring and returns
  an empty list. Negative values receive HTTP 422.

### Scoring modes

The API, local ranker and evaluation scripts use `pipeline/scoring.py`.
The default `weighted` mode uses the following formula.

```text
final = 0.35 × skill_overlap + 0.15 × keyword_overlap
      + 0.30 × category_factor + 0.20 × raw_score
```

Both overlaps are Jaccard similarities. The category factor is 1 for an
exact match, a configured similarity for related categories and 0.5 by
default otherwise. For example, a factor of 0.75 contributes 0.225 to the
score. The cross-encoder produces a regression score and a separate fit
label. The label probabilities do not enter the formula.

To try **experimental coverage**, set `inference.scoring.mode` to `coverage`
in `config.yaml` and restart the backend. This replaces skill overlap in
retrieval and final scoring with the fraction of distinct job skills found
in the résumé. For a job mentioning Python and SQL, a résumé mentioning
Python, SQL and Git has coverage 1 and skill overlap 2/3. Extra words can
still affect keyword overlap and the encoders. If no job skills are detected,
coverage is `null` and keywords supply the full content contribution in this
mode. Each detected job skill counts equally, including optional mentions.
Missing evidence leaves proficiency unknown.

`legacy` uses weighted retrieval and multiplies the raw score by the category
factor. Configured weights must be finite, nonnegative and sum to one within
each tier.

See `the-lab/app/methodology/page.tsx` (and `/methodology` in the running app)
for the full, source-faithful write-up of each tier, including architecture
diagrams and citations.

---

## Run the backend (Docker — recommended)

The Python 3.11 Docker image does **not** bake private checkpoints or
`data/skill_db.json`. Provision `data/skill_db.json` with digest verification
(`scripts/build_skill_db.py`) and mount `data/skill_db.json`, `checkpoints/`,
and an offline HuggingFace base-model cache read-only at runtime.
`docker-compose.yml` sets `create_host_path: false` on every bind mount so
missing host assets fail closed instead of creating empty directories, and
binds `127.0.0.1:8000` by default. See
[`docs/phase5/deployment.md`](docs/phase5/deployment.md) and the companion
[`docs/phase5/docker-validation.md`](docs/phase5/docker-validation.md) runbook
for provisioning, trusted release gates, and rollback procedures.

```bash
cp .env.example .env          # set TRIADRANK_API_KEY, EXPECTED_SKILL_DB_SHA256, and host asset paths
docker compose up -d --build  # TRIADRANK_ENV=production requires Bearer TRIADRANK_API_KEY
docker compose logs -f triadrank-ats   # watch for "Pipeline initialized successfully"
```

Required offline Compose variables (see `.env.example` for full list):
- `TRIADRANK_ENV` (default `production` — protected endpoints require `Authorization: Bearer <TRIADRANK_API_KEY>`, failing closed with HTTP `503` if unset). Local dev defaults keep auth optional when `TRIADRANK_ENV` and `TRIADRANK_API_KEY` are unset.
- `TRIADRANK_SKILL_DB_PATH` (default `./data/skill_db.json` → mounted `:ro`) and `EXPECTED_SKILL_DB_SHA256`.
- `TRIADRANK_CHECKPOINTS_DIR` (default `./checkpoints` → mounted `:ro`).
- `TRIADRANK_HF_CACHE_DIR` (default `./hf-cache` → mounted `:ro` at `/opt/hf-cache`) and `HF_HUB_CACHE_CONTAINER` (`/opt/hf-cache/hub` for standard `HF_HOME` layout, or `/opt/hf-cache` for flat hub dir).
- `BIND_ADDRESS` (default `127.0.0.1`), `HOST_PORT` (default `8000`), `TRIADRANK_IMAGE` (default `triadrank-ats:2.0.0-rc`).
- `HF_TOKEN`, `CHECKPOINT_REPO_CROSS`, and `CHECKPOINT_REPO_CATEGORY` are **not** required for offline preprovisioned runtime.
- GLiNER is optional (`INSTALL_GLINER=0` default); when absent or offline the extractor falls back to regex job titles (`gliner_status="fallback_regex"`).

Smoke test once it's healthy:

```bash
curl http://127.0.0.1:8000/health        # → {"status":"healthy","models_loaded":true,...}
curl http://127.0.0.1:8000/capabilities  # → {"version":"2.0.0","auth_required":true,...}
curl http://127.0.0.1:8000/categories    # → {"categories":["ACCOUNTANT",...24 total]}
```

---

## Run the backend (local, no Docker)

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
# Place trained checkpoints in checkpoints/ or set CHECKPOINT_REPO_* env vars
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

---

## Run the frontend (`the-lab/`)

`the-lab/` is a Next.js 16 app (Turbopack, React 19). It talks to the backend
same-origin through a safe streaming App Router proxy, so the browser never
sees the backend URL.

```bash
cd the-lab
npm ci
npm run dev               # http://localhost:3000
```

`the-lab/app/api/[...path]/route.ts` (backed by `the-lab/lib/proxy.ts`)
replaces Next.js `rewrites()` to avoid ~10 MiB rewrite truncation and enforce:
- Fixed SSRF-safe `BACKEND_URL` (default `http://localhost:8000`; `redirect: "manual"`).
- Strict method + path allowlist (blocks path traversal and unlisted routes with `404`).
- Bounded streaming body cap (`MAX_PROXY_BODY_BYTES`, default `28 MiB`, hard cap `64 MiB`).
- Safe header allowlist (forwards valid `Authorization: Bearer <token>`; strips `Cookie`, `Host`, `Origin`, `Referer`, and forwarding headers).

The frontend reads live upload/auth limits from `GET /api/capabilities` and
keeps any API key, run results, and activity logs strictly in React memory
(never written to `localStorage`, `sessionStorage`, or cookies). The dropzone
accepts `.pdf` only (`/rank/pdf` rejects non-PDFs). See
[`docs/phase5/frontend.md`](docs/phase5/frontend.md) for details.

---

## API endpoints

When `TRIADRANK_ENV=production` (or whenever `TRIADRANK_API_KEY` is non-empty),
protected routes require `Authorization: Bearer <TRIADRANK_API_KEY>` (failing
closed with HTTP `503` if unset in production). See
[`docs/phase5/api.md`](docs/phase5/api.md) for full hardening, rate-limit, CORS,
and body-limit details.

| Method | Path | Auth | Purpose |
|--------|------|------|---------|
| GET | `/` | Public | API root. |
| GET | `/health` | Public | `200` + `models_loaded:true` when ready; `503` when degraded. |
| GET | `/capabilities` | Public | Version (`2.0.0`), upload/JD caps, and `auth_required` flag (`no-store`). |
| GET | `/categories` | Public | The 24 job categories. |
| GET | `/categories/{id}/name` | Public | Resolve a category id to its name. |
| POST | `/rank` | Protected | Rank pre-extracted candidate texts (JSON). |
| POST | `/rank/single` | Protected | Rank one candidate (JSON body: `candidate_text`, `job_description`, `job_category`). |
| POST | `/rank/pdf` | Protected | **Rank candidate PDF uploads** — the route the frontend uses. Multipart: `job_description`, `job_category`, `files`. |
| POST | `/extract` | Protected | Extract entities (skills/titles/education/years) from raw résumé text (JSON body: `resume_text`). |
| GET | `/diagnostics/phase2` | Protected | Aggregate Phase 2 evaluation diagnostics. |
| GET | `/diagnostics/phase4` | Protected | Saved Phase 4 CPU benchmark diagnostics. |
| GET | `/runtime/stats` | Protected | Live aggregate admission/runtime stats (no private payloads). |

### Reading a ranking

`/rank` accepts nonblank texts with unique candidate IDs. Both batch endpoints
accept an optional `top_k`. Responses report `total_candidates` (valid inputs),
`scored_candidates`, `returned_candidates`, `scoring_mode`, `retrieval_k` and
`processing_time_seconds` for the batch. The deprecated candidate field
`processing_time` repeats pipeline batch time.

Each result includes `score_breakdown.mode` and `score_breakdown.components`.
For each component, `value × weight = contribution`. Sum the unrounded
contributions and round to four decimals to reproduce `final_score`.
`matched_job_skills`, `unmatched_job_skills` and `skill_coverage` explain
the extracted skill evidence. Experience is estimated from stated durations
and overlapping year ranges, which can also include education. The UI shows
unknown when a duration or degree cannot be extracted.

### PDF outcomes

`/rank/pdf` returns an ordered `documents` entry for each file. Join a result
to its file by `document_id`. Unique filenames keep their original
`candidate_id`. Repeated filenames gain a one-based upload index, such as
`resume.pdf#2`.

| Status | Meaning |
|---|---|
| `ranked` | Included in the returned list |
| `not_returned` | Parsed successfully and outside the returned list |
| `skipped` | Failed validation or extraction. See `code` and `message` |

Mixed batches return HTTP 200 with valid results and file diagnostics.
When every file fails, read `detail.documents` on HTTP 400 or 413 if any file
was oversized. More than `MAX_PDF_FILES` (default 20) rejects the whole request
with 413. `MAX_PDF_BYTES` defaults to 10 MiB per file, `MAX_BATCH_BYTES`
defaults to 25 MiB aggregate across all uploaded files, and
`MAX_JOB_DESCRIPTION_CHARS` defaults to 30,000. `BodySizeLimitMiddleware`
enforces raw aggregate caps (`MAX_BATCH_BYTES + 1 MiB` multipart overhead for
`/rank/pdf`; `5 MiB` for JSON endpoints) before parsing and returns HTTP 413
(`X-Error-Code: payload_too_large`). Configure a matching request size limit
at ingress to bound incoming traffic.

---

## Interactive ranker (`run.py`)

`run.py` is an app-style CLI that walks you through selecting a résumé folder
(PDFs scanned recursively), a job-description `.txt`, a job category, local vs
API mode, local retrieval depth, final result limit and output format (CSV/JSON).
In API mode the server controls retrieval depth.

```bash
python run.py
```

Notes:
- Included dataset PDFs live at `datasets/resume_pdfs/<CATEGORY>/`.
- Job descriptions can be stored in `jds/<CATEGORY>.txt`.

---

## Training the models

Scripts live in `scripts/`. All accept `--help` for full argument lists.

### Model 1: Cross-Encoder (deep ranking)
```bash
cd scripts
python train_cross_encoder.py \
    --train_path "../datasets/score dataset/split/train.csv" \
    --val_path "../datasets/score dataset/split/val.csv"
```
Architecture: BERT encoder + multi-head output — regression head
`768→256→128→1` (raw logits + MSE, clamped at inference, no Sigmoid) and
classification head `768→128→64→3` (Good/Potential/Bad Fit).

### Model 2: Category Encoder (gatekeeper)
```bash
cd scripts
python train_category.py \
    --csv_path "../datasets/category_resumes/merged_resumes.csv"
```
Architecture: DistilBERT encoder + 3-layer classifier head
`768→768→384→24` (Xavier-uniform init, dropout). 24 job categories.
(Selects best checkpoint by `val_loss` by default; pass `--select_metric f1_macro` to override.)

### Model 3: Extractor (retrieval + entities)
Not a fine-tuned NER model — uses rule-based and zero-shot extraction:
- **Skills** — `SkillTrie`, an Aho-Corasick automaton over `data/skill_db.json`
  (~31k skills/aliases), word-boundary guarded. `data/skill_db.json` is excluded
  from git and Docker images; provision it via `scripts/build_skill_db.py` with
  `--expected-sha256`.
- **Job titles** — optional GLiNER zero-shot NER (`urchade/gliner_medium-v2.1`,
  labels `["job title","position"]`, threshold 0.5; `INSTALL_GLINER=0` default
  in Docker), falling back cleanly to regex (`gliner_status="fallback_regex"`).
- **Education / experience-years / date ranges** — regex.

---

## Regression checks

The GitHub Actions workflow in `.github/workflows/ci.yml` runs on pushes
and pull requests (`ranking`, `docker-smoke`, and `web` jobs; read-only
`contents: read` permissions, never pushing images). Reproduce the CPU checks
in a fresh Python 3.11 environment without private checkpoints or datasets:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 \
  python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -m pip install -r requirements-ci.txt
python -m compileall -q api data models pipeline scripts run.py
python -m pytest -q -m "not model" \
  tests/backend/test_config.py tests/backend/test_pdf_processing.py \
  tests/backend/test_ranking_contract.py tests/backend/test_upload_contract.py \
  tests/backend/test_audit_fixes.py tests/backend/test_phase3_evidence.py \
  tests/backend/test_phase2*.py tests/backend/test_phase4*.py \
  tests/backend/test_phase5_api.py tests/backend/test_phase5_capacity.py \
  tests/backend/test_phase5_quality*.py tests/backend/test_phase5_release*.py
```

Version `2.0.0` (root `VERSION`) aligns Python 3.11 CI, `requirements-prod.txt`,
`requirements-prod.lock.txt`, and the Docker `synthetic-smoke` offline job
(including `test_phase5_release.py` and `test_phase5_release_docker.py`).
For trusted release validation and rollback rehearsal, see
[`docs/phase5/deployment.md`](docs/phase5/deployment.md) and
[`docs/phase5/release-checklist.md`](docs/phase5/release-checklist.md).

Run the frontend checks with Node 24 from `the-lab/`:

```bash
npm ci
npm run lint -- --max-warnings=0
npm run typecheck
npm test
npm run build
npx playwright install --with-deps chromium
PLAYWRIGHT_USE_START=1 BACKEND_URL=http://127.0.0.1:19999 \
  npx playwright test --retries=0 \
  ranking-contract.spec.ts phase3-evidence.spec.ts phase4-performance.spec.ts phase5-frontend.spec.ts
```

With the full development dependencies, local datasets, skill dictionary,
spaCy model and trained checkpoints, run `python -m pytest` from the root.
With the API running, `npx playwright test` in `the-lab/` also exercises
the real PDF flow.

## Evaluation

**Historical results.** The tables below predate the updated retrieval
and PDF cleaning behavior. They measure category retrieval and component
performance. They do not establish gains for experimental coverage or
measure which candidate a recruiter would choose within one category.

`scripts/eval_rank_pdfs.py` uses the configured retrieval depth. Its optional
`--pipeline_top_k` override applies only to local evaluation. `--top_k` limits
the returned list. For full-pool comparisons, `scripts/run_all_metrics.py`
runs the production pipeline with uncapped retrieval and compares weighted,
coverage and legacy scores on the same features. It requires the local
artifacts and writes evaluation reports.

### 1. Strictly Unseen 24-Way PDF Retrieval (0% Train Overlap)

Evaluated on the **249 held-out real PDFs** (`datasets/category_resumes/split_clean/test_pdf_ids.txt`, all 24 categories, **0% CategoryEncoder and 0% CrossEncoder overlap**) across 10 job-category queries:

| Method | NDCG@10 | Δ vs. TriadRank | P@10 | Recall@20 |
| :--- | :---: | :---: | :---: | :---: |
| **TriadRank (`weighted`, 3-Tier)** | **0.8963** | — | **88.0%** | **92.5%** |
| TriadRank (`legacy`, `ce × pen`) | 0.8738 | −0.0225 | 88.0% | 94.2% |
| TF-IDF (1–2 gram) | 0.5974 | −0.2989 | 53.0% | 66.5% |
| TF-IDF (unigram) | 0.5845 | −0.3118 | 55.0% | 68.5% |
| **BM25 (`BM25Okapi`)** | **0.5241** | **−0.3722** | **48.0%** | **63.7%** |

### 2. Paired 20-Run Real-PDF Matrix (`10` categories × `near`/`far`, `100` PDFs/run)

> **Transparency note:** Because `test_pdf_ids.txt` has ~10 PDFs per category, the 100-PDF matrix draws from the full `datasets/resume_pdfs/` pool (which overlaps ~80% with `CategoryEncoder` training; `CrossEncoder` remains 0% overlap). Use Table 1 above as the primary leak-free retrieval metric.

| Split | TriadRank (`weighted`) | TriadRank (`legacy`) | TF-IDF (1–2g) | TF-IDF (1g) | BM25Okapi |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **All (20 runs) — NDCG@10 / P@10 / R@50** | **1.0000 / 100.0% / 97.1%** | 0.9926 / 99.0% / 96.6% | 0.8845 / 88.5% / 71.4% | 0.8667 / 86.5% / 70.7% | 0.8564 / 84.5% / 70.2% |
| Near (10 runs) — NDCG@10 / P@10 / R@50 | **1.0000 / 100.0% / 95.8%** | 0.9931 / 99.0% / 94.4% | 0.8409 / 84.0% / 66.0% | 0.8102 / 81.0% / 66.2% | 0.7953 / 77.0% / 66.2% |
| Far (10 runs) — NDCG@10 / P@10 / R@50 | **1.0000 / 100.0% / 98.4%** | 0.9922 / 99.0% / 98.8% | 0.9281 / 93.0% / 76.8% | 0.9233 / 92.0% / 75.2% | 0.9174 / 92.0% / 74.2% |

Top-50 scoring telemetry: **`845/1,000`** rows with nonzero `skill_overlap` (post-fix `SkillTrie`), labels `Potential Fit: 796 / Good Fit: 117 / Bad Fit: 87`, avg batch latency **`3.28s`** on GPU (`RTX 4050`).

### 3. Component-Level Zero-Leakage Benchmarks

| Component | Split / Scope | Key Result |
| :--- | :--- | :--- |
| **Tier 3 — `SkillTrie` (post-fix + stoplist)** | `n = 100` unseen Florex IT, `31,318` skills (`31,401` aliases) | **`49.88`** avg skills/résumé (median `35`, max `275`) vs `8.95` regex (**`5.57×`**); **`0`** substring FPs; **`0`** ambiguous alias hits |
| **Tier 2 — Category Encoder (DistilBERT)** | `split_clean/test.csv` (`n = 249`, 0% overlap) | **`79.92%` acc**, **`0.7714` macro F1**, **`0.8017` weighted F1**, **`ECE = 0.0536`** |
| **Tier 2 — Category Encoder (Real PDFs)** | `test_pdf_ids.txt` (`n = 249`, 0% overlap, `0` errors) | **`79.92%` acc**, **`0.7722` macro F1**, **`0.8025` weighted F1**, **`ECE = 0.0480`** |
| **Tier 2 — Unseen Florex IT** | `n = 342` (0 overlap, no `Project_manager`) | **`91.52%` acc**, **`0 / 342` (0.0%)** IT → BD errors |
| **Tier 1 — Cross-Encoder (BERT-base)** | `split_clean/test.csv` (`n = 3,534`, 0 resume & 0 JD overlap) | **`81.86%` acc**, **`0.8269` weighted F1**, **`MSE = 0.02232`**, **`MAE = 0.11595`** |
| **Tier 1 — Unseen Florex OOD (`token_type_ids=True`)** | `n = 342` IT résumés × 4 JDs | `IT×IT = 0.5011` (`28` Good) · `IT×BD = 0.4673` (**`d = +0.530`**, `p = 9.9e-12`) · `IT×Chef = 0.1939` (**`d = +5.516`**) · `IT×Acc = 0.1737` (**`d = +5.316`**) |

### Running Honest Evaluations

```bash
# End-to-end PDF ranking benchmark (binary ground-truth category NDCG)
python scripts/eval_rank_pdfs.py --matrix --pdf_dir datasets/resume_pdfs --jd_dir jds

# Reproducible lexical baselines (BM25Okapi + TF-IDF 1-gram / 1-2 gram)
python scripts/eval_baselines.py --pdf_dir datasets/resume_pdfs --jd_dir jds

# Component-level eval (CategoryEncoder + CrossEncoder w/ token_type_ids + SkillTrie)
python scripts/model_eval.py

# Quality gate checks on matrix CSV output
python scripts/gates.py reports/rank_eval_matrix_pdfs_<timestamp>.csv
```

All outputs are written under `reports/` with provenance metadata (`git_sha`,
`scoring_mode`, `skill_extractor_mode`, and candidate pool IDs).

---

## Configuration

All settings live in `config.yaml`. Key sections:

- `models.*` — pretrained model names, `save_path` per tier, `max_seq_length`.
- `inference` — `retrieval_k`, `top_k`, `threshold_score`, `device`, `tier3.*`
  (`use_gliner`, `skill_extractor_mode: "trie"`, `keyword_weight: 0.3`,
  `skill_weight: 0.7`).
- `inference.scoring` — `mode: "weighted"` (default), `"coverage"` or `"legacy"`, and the three
  blend weights (`content_overlap: 0.50`, `category: 0.30`, `cross_encoder: 0.20`).
- `penalties.category_similarity` — the soft related-category table (both
  orderings checked); `penalties.category_mismatch: 0.5` is the unrelated floor.

---

## Operations & release documentation

- [`CHANGELOG.md`](CHANGELOG.md) — `2.0.0` release notes vs `3012968` (`v1.1.1`).
- [`docs/phase5/deployment.md`](docs/phase5/deployment.md) — Python 3.11 runtime, private asset provisioning, auth contract, trusted `release.yml` gate, and rollback runbook.
- [`docs/phase5/release-checklist.md`](docs/phase5/release-checklist.md) — Fail-closed pre-release checklist and current human-approval status.
- [`docs/phase5/api.md`](docs/phase5/api.md) — Backend API hardening, `/capabilities`, auth, rate limiting, and body limits.
- [`docs/phase5/frontend.md`](docs/phase5/frontend.md) — Streaming App Router proxy, in-memory auth, and frontend verification.
- [`docs/phase5/capacity.md`](docs/phase5/capacity.md) — Bounded local CPU capacity & overload-recovery report.
- [`docs/phase5/quality_report.md`](docs/phase5/quality_report.md) & [`docs/phase5/quality_v2_report.md`](docs/phase5/quality_v2_report.md) — Synthetic offline quality diagnostics (`candidate_v2` not promoted).
- Companion operational runbooks (prepared separately by platform workers):
  - [`docs/phase5/docker-validation.md`](docs/phase5/docker-validation.md) — Docker Compose & container smoke validation.
  - [`docs/phase5/azure.md`](docs/phase5/azure.md) — Azure Container Apps backend deployment guide.
  - [`docs/phase5/vercel.md`](docs/phase5/vercel.md) — Vercel frontend (`the-lab/`) deployment guide.
- Earlier phase reports: [`docs/phase2/report.md`](docs/phase2/report.md), [`docs/phase3/README.md`](docs/phase3/README.md), [`docs/phase4/report.md`](docs/phase4/report.md).

---

## Project structure

```
ATS-System/
├── VERSION                     # Single source of truth for app version (2.0.0)
├── CHANGELOG.md                # Release history & 2.0.0 notes
├── .gitattributes              # LF normalization & binary asset rules
├── .github/workflows/          # ci.yml (offline CPU/Docker/web) + release.yml (trusted gate)
├── api/
│   ├── main.py                 # FastAPI app, routes, lifespan
│   ├── concurrency.py          # Bounded admission queue & 503 overload handling
│   ├── observability.py        # Optional OTel hooks & secret-redacting log filter
│   ├── rate_limit.py           # Bounded sliding-window rate limiter & trusted proxies
│   ├── security.py             # Auth, CORS, body limits, security headers
│   ├── uploads.py              # PDF validation and per-file outcomes
│   └── version.py              # Reads root VERSION
├── pipeline/
│   ├── inference.py            # Retrieval and reranking
│   ├── evidence.py             # Matched/unmatched skill & snippet evidence
│   ├── registry.py             # Model registry manifest & SHA-256 verification
│   └── scoring.py              # Shared features and score contributions
├── models/
│   ├── cross_encoder.py        # BERT + multi-head (regression + classification)
│   ├── category_encoder.py     # DistilBERT + 3-layer 24-class classifier
│   ├── extractor.py            # SkillTrie + optional GLiNER + regex fallback
│   └── skill_trie.py           # Aho-Corasick skill matcher
├── data/
│   ├── pdf_processing.py       # pdfplumber/pypdf text extraction
│   ├── loaders.py              # Dataset loaders + cleaning
│   └── skill_db.json           # Privately provisioned (~31k skills; gitignored & dockerignored)
├── config.yaml                 # All knobs (models, scoring, penalties)
├── Dockerfile                  # Multi-stage Python 3.11 CPU image (no private assets baked)
├── docker-compose.yml          # Hardened service with explicit :ro bind mounts
├── .env.example                # Runtime & Compose env template
├── requirements-prod.txt       # Runtime-only Python 3.11 CPU deps
├── requirements-prod.lock.txt  # Exact verified Python 3.11 CPU snapshot
├── requirements-ci.txt         # Constrained offline CI test deps
├── requirements-observability.txt  # Optional OpenTelemetry deps
├── run.py                      # Interactive CLI ranker
├── benchmarks/                 # Synthetic Phase 2 benchmark schema & fixture
├── docs/                       # Phase 2–5 reports, runbooks & release checklist
├── scripts/                    # build_skill_db.py, train_*, eval_*, phase2–phase5/
├── the-lab/                    # Next.js 16 frontend + streaming /api/[...path] proxy
├── tests/                      # Backend + frontend unit & Playwright suites
├── datasets/                   # Local training data + resume_pdfs/ (gitignored)
└── checkpoints/                # Trained best_model.pt per tier (gitignored)
```

---
