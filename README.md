# TriadRank ATS — 3-Tier Resume Scoring & Ranking

> **v1.0.1** · single-host CPU inference · FastAPI (Docker) backend · Next.js 16 frontend

A complete Applicant Tracking System that scores real PDF résumés against a job
description and returns a ranked, explained shortlist. Three trained models
cooperate in a tiered pipeline; the final score is a weighted blend of content
overlap, category match, and a cross-encoder fit score. A FastAPI backend
serves the models in-process from a Dockerized container, and a Next.js
frontend (`the-lab/`) drives the same path a recruiter would.

**Live:** https://triadrank.vercel.app → Azure Container Apps

---

## Table of contents

- [How it works (the pipeline)](#how-it-works-the-pipeline)
- [Run the backend (Docker — recommended)](#run-the-backend-docker--recommended)
- [Run the backend (local, no Docker)](#run-the-backend-local-no-docker)
- [Run the frontend (`the-lab/`)](#run-the-frontend-the-lab)
- [API endpoints](#api-endpoints)
- [Interactive ranker (`run.py`)](#interactive-ranker-runpy)
- [Training the models](#training-the-models)
- [Evaluation](#evaluation)
- [Configuration](#configuration)
- [Project structure](#project-structure)

---

## How it works (the pipeline)

Candidates flow through three tiers; each tier narrows the field and adds a
signal. The final score blends all three.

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
                                         │ top-K
                         ┌───────────────▼─────────────────────┐
                         │  Tier 2 — Category Encoder          │
                         │  DistilBERT, 24-class, 3-layer head  │
                         │  → predicted category, confidence   │
                         │  → penalty_factor (soft table)      │
                         └───────────────┬─────────────────────┘
                                         │ survivors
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

**The scoring formula (verified against live data):**

```
score_final      = 0.50 · content_overlap + 0.30 · penalty_category + 0.20 · score_ce
content_overlap  = 0.70 · skill_overlap   + 0.30 · keyword_overlap
```

- **Content overlap** (50%): how much of the job description's skills/keywords the
  résumé covers (Jaccard). This is the dominant signal — a candidate with thin
  coverage can't ride a good cross-encoder score to the top.
- **Category penalty** (30%): `1.0` for an exact category match, a fractional
  value from a soft `category_similarity` table for related categories
  (e.g. `FINANCE↔ACCOUNTANT: 0.85`, `INFORMATION-TECHNOLOGY↔ENGINEERING: 0.75`),
  and a `0.5` floor for unrelated categories. The code checks both orderings.
- **Cross-encoder score** (20%): BERT regression head output, used as a tie-breaker.

A `legacy` mode (`score_ce × penalty`) is retained in config for A/B comparison.
Weights live in `config.yaml → inference.scoring`
(`content_overlap: 0.50 / category: 0.30 / cross_encoder: 0.20`).

See `the-lab/app/methodology/page.tsx` (and `/methodology` in the running app)
for the full, source-faithful write-up of each tier, including architecture
diagrams and citations.

---

## Run the backend (Docker — recommended)

The Dockerized backend is the verified path. You need a `.env` for the HF
checkpoint repos.

```bash
cp .env.example .env          # fill in HF_TOKEN + the checkpoint repo ids
docker compose up -d --build  # first start downloads ~1.4 GB of weights
docker compose logs -f triadrank-ats   # watch for "Pipeline initialized successfully"
```

Smoke test once it's healthy:

```bash
curl http://localhost:8000/health        # → {"status":"healthy","models_loaded":true,...}
curl http://localhost:8000/categories    # → {"categories":["ACCOUNTANT",...24 total]}
```

See `.env.example` for the required environment variables (`HF_TOKEN`,
`CHECKPOINT_REPO_CROSS`, `CHECKPOINT_REPO_CATEGORY`, etc.).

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
same-origin through a proxy, so the browser never sees the backend URL.

```bash
cd the-lab
npm install
npm run dev               # http://localhost:3000
```

`the-lab/next.config.ts` defines `rewrites()` that proxies
`/api/:path*` → `${BACKEND_URL||http://localhost:8000}/:path*`. Set
`BACKEND_URL` only when the backend is not on `localhost:8000` (e.g. in a
compose setup: `BACKEND_URL=http://triadrank-ats:8000`). The sandbox fetches
the 24 categories at runtime from `/api/categories`, and the dropzone accepts
`.pdf` only (the `/rank/pdf` route rejects non-PDFs).

---

## API endpoints

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/` | API root. |
| GET | `/health` | `200` + `models_loaded:true` when ready; `503` when degraded. |
| GET | `/categories` | The 24 job categories. |
| POST | `/rank` | Rank pre-extracted candidate texts (JSON). |
| POST | `/rank/single` | Rank one candidate (JSON body: `candidate_text`, `job_description`, `job_category`). |
| POST | `/rank/pdf` | **Rank candidate PDF uploads** — the route the frontend uses. Multipart: `job_description`, `job_category`, `files`. |
| POST | `/extract` | Extract entities (skills/titles/education/years) from raw résumé text (JSON body: `resume_text`). |
| GET | `/categories/{id}/name` | Resolve a category id to its name. |

`/rank/pdf` response (per-candidate): `candidate_id`, `final_score`, `raw_score`,
`label` (Good/Potential/Bad Fit), `label_probabilities`, `category.{predicted,match,confidence}`,
`skill_overlap`, `keyword_overlap`, `skills[]`, `experience_years`, `education[]`,
`processing_time_seconds`.

---

## Interactive ranker (`run.py`)

`run.py` is an app-style CLI that walks you through selecting a résumé folder
(PDFs scanned recursively), a job-description `.txt`, a job category, local vs
API mode, `pipeline_top_k` / `top_k`, and output format (CSV/JSON).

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
  (~31k skills/aliases), word-boundary guarded.
- **Job titles** — GLiNER zero-shot NER (`urchade/gliner_medium-v2.1`, labels
  `["job title","position"]`, threshold 0.5), with regex fallback.
- **Education / experience-years / date ranges** — regex.

---

## Evaluation

All metrics below were generated by `scripts/run_all_metrics.py` against the retrained zero-leakage checkpoints (`checkpoints/*/training_summary.json`, `checkpoints/category_encoder/pdf_deployment_eval.json`, `reports/all_metrics_summary.json`, `reports/baselines.json`, `evaluation_report.{json,csv}`).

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
- `inference` — `top_k`, `threshold_score`, `device`, `tier3.*`
  (`use_gliner`, `skill_extractor_mode: "trie"`, `keyword_weight: 0.3`,
  `skill_weight: 0.7`).
- `inference.scoring` — `mode: "weighted"` (default) vs `"legacy"`, and the three
  blend weights (`content_overlap: 0.50`, `category: 0.30`, `cross_encoder: 0.20`).
- `penalties.category_similarity` — the soft related-category table (both
  orderings checked); `penalties.category_mismatch: 0.5` is the unrelated floor.

---

## Project structure

```
ATS-System/
├── api/main.py                 # FastAPI app + lifespan (loads the pipeline)
├── pipeline/inference.py       # TriadRankPipeline: the 3 tiers + weighted blend
├── models/
│   ├── cross_encoder.py        # BERT + multi-head (regression + classification)
│   ├── category_encoder.py     # DistilBERT + 3-layer 24-class classifier
│   ├── extractor.py            # SkillTrie + GLiNER titles + regex education
│   └── skill_trie.py           # Aho-Corasick skill matcher
├── data/
│   ├── skill_db.json           # ~31k skills/aliases for the SkillTrie
│   ├── pdf_processing.py       # pdfplumber/pypdf text extraction
│   └── loaders.py              # dataset loaders + cleaning
├── config.yaml                 # all knobs (models, scoring, penalties)
├── Dockerfile                  # CPU inference image (checkpoints fetched at runtime)
├── docker-compose.yml          # triadrank-ats service + hf-cache volume
├── requirements.txt            # full dev/training deps
├── requirements-prod.txt       # runtime-only deps baked into the image
├── run.py                      # interactive CLI ranker
├── scripts/                    # train_* / eval_rank_pdfs
├── the-lab/                    # Next.js 16 frontend (sandbox → results → detail)
├── tests/                      # backend + frontend test suites
├── datasets/                   # training data + resume_pdfs/<CATEGORY>/
└── checkpoints/                # trained best_model.pt per tier (gitignored)
```

---
