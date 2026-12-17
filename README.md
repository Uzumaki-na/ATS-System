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
| POST | `/rank/single` | Rank one candidate (used by probes). |
| POST | `/rank/pdf` | **Rank candidate PDF uploads** — the route the frontend uses. Multipart: `job_description`, `job_category`, `files`. |
| POST | `/extract` | Extract entities (skills/titles/education/years) from raw résumé text. |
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
    --csv_path "../datasets/category_resumes/Resume.csv"
```
Architecture: DistilBERT encoder + 3-layer classifier head
`768→768→384→24` (Xavier-uniform init, dropout). 24 job categories.

### Model 3: Extractor (retrieval + entities)
Not a fine-tuned NER model — uses rule-based and zero-shot extraction:
- **Skills** — `SkillTrie`, an Aho-Corasick automaton over `data/skill_db.json`
  (~31k skills/aliases), word-boundary guarded.
- **Job titles** — GLiNER zero-shot NER (`urchade/gliner_medium-v2.1`, labels
  `["job title","position"]`, threshold 0.5), with regex fallback.
- **Education / experience-years / date ranges** — regex.

---

## Evaluation

### End-to-End PDF Ranking Benchmark

Evaluated with `scripts/eval_rank_pdfs.py --matrix` across **20 runs** (**10 job categories** × `near` and `far` distractors, **100 PDF résumés per run**: 50 target + 50 distractor, `top_k = 50`; 1,209 unique PDFs). Source artifacts: `evaluation_report.csv` and `evaluation_report.json`.

#### TriadRank vs. Lexical Baselines (Ground-Truth Category Relevance)

| Method | NDCG@10 | Δ vs. TriadRank | P@10 | Recall@50 |
| :--- | :---: | :---: | :---: | :---: |
| **TriadRank (3-Tier)** | **0.9858** | — | **99.0%** | **98.0%** |
| TF-IDF (1–2 gram) | 0.8798 | +0.106 | 89.0% | 70.4% |
| TF-IDF (unigram) | 0.8651 | +0.121 | 87.0% | 71.0% |
| **BM25 (`BM25Okapi`)** | **0.8151** | **+0.171** | **81.0%** | **67.9%** |

> **Metric notes:**
> - Using the cross-encoder's graded relevance (`3·p_good + 2·p_potential`), `evaluation_report.csv` reports **0.9608 NDCG@10**, **0.9855 NDCG**, and **97.3% category match rate** (`match_rate`). The table above uses **binary ground-truth category relevance** (`1` if `true_category == job_category`, `0` otherwise) for a model-independent comparison.
> - **Latency:** **13.6s** average per 100-PDF batch (range `6.1s`–`23.8s`) on single-host CPU inference.

#### Near vs. Far Distractor Breakdown

On **near-domain distractors** (e.g., `ACCOUNTANT` vs. `FINANCE`, `SALES` vs. `BUSINESS-DEVELOPMENT`, `DESIGNER` vs. `DIGITAL-MEDIA`), lexical baselines drop sharply while TriadRank maintains high precision and recall:

| Split | Method | NDCG@10 | P@10 | Recall@50 |
| :--- | :--- | :---: | :---: | :---: |
| **Near (10 runs)** | **TriadRank** | **0.9716** | **98.0%** | **97.6%** |
| Near (10 runs) | TF-IDF (1–2 gram) | 0.7874 | 81.0% | 64.6% |
| Near (10 runs) | TF-IDF (unigram) | 0.7692 | 78.0% | 65.0% |
| Near (10 runs) | **BM25** | **0.7458** | **73.0%** | **62.4%** |
| **Far (10 runs)** | **TriadRank** | **1.0000** | **100.0%** | **98.4%** |
| Far (10 runs) | TF-IDF (1–2 gram) | 0.9722 | 97.0% | 76.2% |
| Far (10 runs) | **BM25** | **0.8844** | **89.0%** | **73.4%** |

### Component-Level Evaluation (`scripts/model_eval.py`)

Evaluated on real-world Florex résumés (`reports/model_eval_full.txt`):

| Component | Dataset / Scope | Key Result |
| :--- | :--- | :--- |
| **Tier 3 — `SkillTrie` (Aho-Corasick)** | `n = 100` IT résumés, 31,319 skills (31,408 aliases) | **27.2** avg skills/résumé (median 21, max 128) vs. **4.6** for regex baseline (**~5.9×** coverage) |
| **Tier 2 — Category Encoder (DistilBERT)** | 2,000 Florex résumés (`BUSINESS-DEVELOPMENT`, `INFORMATION-TECHNOLOGY`) | **73.40% accuracy** (1,468/2,000), **0.6892 Macro F1** (`95.5%` BD, `69.0%` IT) |
| **Tier 1 — Cross-Encoder (BERT)** | 500 samples | `0.4543` match vs. `0.4683` mismatch (`p = 1e-6`, `d = -0.337`); used as a **20%** tie-breaker |

### Running the Evaluation

```bash
python scripts/eval_rank_pdfs.py --matrix --use_api --api_url "http://localhost:8000/rank"
```

Outputs are written under `reports/` as `rank_eval_matrix_pdfs_<timestamp>.{json,csv}` (including `top10_job_precision`, `pairwise_accuracy`, `ndcg`, and `ndcg_at_10`).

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
