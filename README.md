# TriadRank ATS — 3-Tier Resume Scoring & Ranking

> **v1.0.0** — end-to-end verified live · single-host CPU inference · FastAPI (Docker) backend · Next.js 16 frontend

A complete Applicant Tracking System that scores real PDF résumés against a job
description and returns a ranked, explained shortlist. Three trained models
cooperate in a tiered pipeline; the final score is a weighted blend of content
overlap, category match, and a cross-encoder fit score. A FastAPI backend
serves the models in-process from a Dockerized container, and a Next.js
frontend (`the-lab/`) drives the same path a recruiter would.

> Verified end-to-end (browser → proxy → Docker → trained checkpoints → real scores).
> See [Verified state](#verified-state-as-of-2026-07-25) and [Should we deploy?](#should-we-deploy).

---

## Table of contents

- [How it works (the pipeline)](#how-it-works-the-pipeline)
- [How the models are served](#how-the-models-are-served)
- [Run the backend (Docker — recommended)](#run-the-backend-docker--recommended)
- [Run the backend (local, no Docker)](#run-the-backend-local-no-docker)
- [Run the frontend (`the-lab/`)](#run-the-frontend-the-lab)
- [API endpoints](#api-endpoints)
- [Interactive ranker (`run.py`)](#interactive-ranker-runpy)
- [Training the models](#training-the-models)
- [Evaluation](#evaluation)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Dataset schemas](#dataset-schemas)
- [Verified state (as of 2026-07-25)](#verified-state-as-of-2026-07-25)
- [Docker image status](#docker-image-status)
- [Should we deploy?](#should-we-deploy)
- [Next steps](#next-steps)
- [Known limitations (honest)](#known-limitations-honest)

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

## How the models are served

There is **no separate model server** (no Triton, no TorchServe, no on-call
inference microservice). The trained checkpoints plus the Tier-3 extractor are
loaded **in-process** inside the FastAPI/uvicorn process and kept resident for
the life of the container. This is the simplest thing that works for a
single-host CPU deploy and is the intended design.

**Startup sequence** (`api/main.py:34` lifespan → `pipeline/inference.py`):

1. uvicorn starts; `lifespan` constructs one `TriadRankPipeline` with the
   cross-encoder checkpoint path, the category-encoder checkpoint path, and the
   extractor's spaCy model name (`config → models.extractor.spacy_model`).
2. **Tier 1 & 2 (trained checkpoints)** — `MultiHeadCrossEncoder` and
   `CategoryEncoder` are instantiated and each calls `_load_checkpoint`
   (`pipeline/inference.py:161`), which resolves weights in this order:
   1. Local checkpoint file at `config → models.<tier>.save_path` (e.g.
      `checkpoints/cross_encoder/best_model.pt`) → load, `trained=True`.
   2. If missing and the `CHECKPOINT_REPO_*` env is set → `hf_hub_download`
      the `best_model.pt` from the private HF repo (auth via `HF_TOKEN`, cached
      under `HF_HOME`) → load, `trained=True`.
   3. If both fail and `ALLOW_RANDOM_FALLBACK=1` → random **untrained** weights,
      `trained=False`. The API then reports **degraded** (`/health → 503`).
   4. Otherwise → **raise**. The container exits; Docker's restart policy retries.
3. **Tier 3 (extractor)** — loaded differently, **not** via `_load_checkpoint`:
   spaCy `en_core_web_sm` is loaded as the backbone; the SkillTrie Aho-Corasick
   automaton is built once from `data/skill_db.json` (~31k patterns); and the
   GLiNER medium model is loaded for zero-shot job-title spans (with a silent
   regex fallback if GLiNER fails to load).
4. `lifespan` yields. The single pipeline object is shared across all requests
   for the process lifetime.

**Why a single CPU worker (`UVICORN_WORKERS=1`):** each worker loads its own
copy of BERT + DistilBERT + spaCy + GLiNER into RAM. One worker keeps the
memory footprint ~2–3 GB and avoids redundant model copies. Concurrency within
that worker is async FastAPI; CPU-bound inference is dispatched in batches.

**Checkpoints are NOT baked into the image.** The Dockerfile only ships the
Python package; the `.pt` weights are git- and docker-ignored. They are fetched
at first start from HuggingFace Hub into the `hf-cache` named volume (mounted
onto `HF_HOME`) and reused on every restart, so the cold-download cost (~1.4 GB)
is paid once per host.

**Fail-fast contract** — a broken server cannot silently serve noise:
- missing checkpoint + repo env set   → fetch from HF, load trained weights
- missing checkpoint + no repo env   → **raise** (container exits, restarts)
- `ALLOW_RANDOM_FALLBACK=1`          → random untrained weights, `/health → 503`

`/health` returns 503 when the pipeline is degraded (not ready, or running random
fallback weights), so Docker's healthcheck actually notices a broken server.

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

Requirements for the `.env` (see `.env.example`):

| Var | Purpose |
|-----|---------|
| `HF_TOKEN` | Read-scope token for the private checkpoint repos. **Rotate if it has ever been leaked** (chat transcripts included). |
| `CHECKPOINT_REPO_CROSS` | HF repo holding `best_model.pt` for the cross-encoder. |
| `CHECKPOINT_REPO_CATEGORY` | HF repo holding `best_model.pt` for the category encoder. |
| `MODEL_DEVICE` | `cpu` / `cuda` / `auto`. `api/main.py` honors this (overrides `config.yaml`). |
| `UVICORN_WORKERS` | Keep `1` on CPU. |
| `ALLOW_RANDOM_FALLBACK` | Dev/offline only. Set `1` to allow random untrained weights; API then reports degraded. Leave unset for prod. |

---

## Run the backend (local, no Docker)

```bash
python -m venv .venv && .venv\Scripts\activate          # Windows
pip install -r requirements.txt
python -m spacy download en_core_web_sm
# put your trained checkpoints at checkpoints/cross_encoder/best_model.pt
# and checkpoints/category_encoder/best_model.pt, OR set the CHECKPOINT_REPO_* env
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

### Model 1: Cross-Encoder (deep ranking)
```bash
cd scripts
python train_cross_encoder.py \
    --train_path ../datasets/score\ dataset/train.csv \
    --val_path ../datasets/score\ dataset/validation.csv \
    --epochs 20 --batch_size 16 --learning_rate 2e-5
```
Architecture: BERT encoder + multi-head output — regression head
`768→256→128→1` (raw logits + MSE, clamped at inference, no Sigmoid) and
classification head `768→128→64→3` (Good/Potential/Bad Fit).

### Model 2: Category Encoder (gatekeeper)
```bash
cd scripts
python train_category.py \
    --csv_path ../datasets/category\ resumes/Resume/Resume.csv \
    --pdf_dir ../datasets/category\ resumes/data/data \
    --epochs 10 --batch_size 32 --learning_rate 3e-5
```
Architecture: DistilBERT encoder + 3-layer classifier head
`768→768→384→24` (Xavier-uniform init, dropout). 24 job categories.

### Model 3: Extractor (retrieval + entities)
The extractor is **not** a fine-tuned spaCy NER model anymore (the old README's
"spaCy NER with custom training" is obsolete). Tier-3 extraction is now:
- **Skills** — `SkillTrie`, an Aho-Corasick automaton over `data/skill_db.json`
  (~31k skills/aliases), every-match word-boundary guarded.
- **Job titles** — GLiNER zero-shot NER (`urchade/gliner_medium-v2.1`, labels
  `["job title","position"]`, threshold 0.5), with a regex fallback if GLiNER
  fails to load.
- **Education / experience-years / date ranges** — regex (education is segmented
  on `re.split(r'\.\s+', text)` so abbreviation degrees survive).

```bash
cd scripts
python train_extractor.py \
    --data_path ../datasets/bi\ encoder\ retrieval\ dataset/resume_data_for_ranking.csv \
    --epochs 50 --batch_size 32
```

---

## Evaluation

`scripts/eval_rank_pdfs.py` evaluates ranking over PDF résumés. Supports a
single run (one category vs a distractor), matrix mode across categories with
near/far distractors (`--matrix`), and local vs API (`--use_api`).

```bash
python scripts/eval_rank_pdfs.py --matrix --use_api --api_url "http://localhost:8000/rank"
```

Outputs under `reports/`: `rank_eval_matrix_pdfs_<timestamp>.{json,csv}`. The
CSV adds ranking-quality metrics: `top10_job_precision`, `pairwise_accuracy`,
`ndcg` / `ndcg_at_10`. If no distractors appear in the returned Top-N, the
distractor mean and gap are left blank (not forced to 0.0).

The category encoder's honest generalization error is **~18%** (~82% accuracy),
*not* the ~96% an all-PDF eval reports — an all-PDF eval is train-contaminated
because training used `merged_resumes.csv` (3484 rows). Reproduce by splitting
on `merged_resumes.csv` and intersecting the test split with the PDF set. See
the [category-encoder limitation](#known-limitations-honest).

---

## Configuration

All settings live in `config.yaml`. Key sections:

- `models.*` — pretrained model names, `save_path` per tier, `max_seq_length`.
- `inference` — `top_k`, `threshold_score`, `device`, `tier3.*`
  (`use_gliner`, `skill_extractor_mode: "trie"`, `keyword_weight: 0.3`,
  `skill_weight: 0.7`).
- `inference.scoring` — `mode: "weighted"` (default) vs `"legacy"`, and the three
  blend weights.
- `penalties.category_similarity` — the soft related-category table (both
  orderings checked); `penalties.category_mismatch: 0.5` is the unrelated floor.

```yaml
inference:
  tier3:
    skill_extractor_mode: "trie"
    keyword_weight: 0.3
    skill_weight: 0.7
    use_gliner: true
    gliner_model: "urchade/gliner_medium-v2.1"
  scoring:
    mode: "weighted"
    weights:
      content_overlap: 0.50
      category: 0.30
      cross_encoder: 0.20

penalties:
  category_mismatch: 0.5
  category_similarity:
    "FINANCE,ACCOUNTANT": 0.85
    "INFORMATION-TECHNOLOGY,ENGINEERING": 0.75
    ...
```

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

## Dataset schemas

### Score dataset (cross-encoder) — `datasets/score dataset/`
| Column | Description |
|--------|-------------|
| `text` | Résumé text (or résumé ` SEP ` job-description pair) |
| `ats_score` | ATS score (0–1 or 0–100, normalized to 0–1) |
| `original_label` | `good_fit` / `potential_fit` / `bad_fit` |

### Category dataset — `datasets/category resumes/Resume/Resume.csv`
| Column | Description |
|--------|-------------|
| `ID` | Résumé identifier |
| `Resume_str` | Résumé text |
| `Resume_html` | Résumé HTML |
| `Category` | One of 24 job categories |

### Retrieval dataset (extractor) — `datasets/bi encoder retrieval dataset/`
| Column | Description |
|--------|-------------|
| `ID` | Résumé identifier |
| `career_objective`, `skills`, `work_experience`, `education`, `positions`, `companies`, `project_details` | Structured résumé fields |

### PDF résumés — `datasets/resume_pdfs/<CATEGORY>/`
Real PDFs organized by the 24 categories. Text is extracted with pdfplumber
(`x_tolerance=2, y_tolerance=2`, pypdf fallback) and cached for speed.

**24 categories:** ACCOUNTANT, ADVOCATE, AGRICULTURE, APPAREL, ARTS, AUTOMOBILE,
AVIATION, BANKING, BPO, BUSINESS-DEVELOPMENT, CHEF, CONSTRUCTION, CONSULTANT,
DESIGNER, DIGITAL-MEDIA, ENGINEERING, FINANCE, FITNESS, HEALTHCARE,
HUMAN-RESOURCES, INFORMATION-TECHNOLOGY, PUBLIC-RELATIONS, SALES, TEACHER.

---

## Verified state (as of 2026-07-25)

Proven live, browser → proxy → Docker container → trained checkpoints → real
scores in the UI:

- `GET /health` → `200`, `models_loaded: true`; container `ats-system-triadrank-ats-1`
  healthy, up 9 h+.
- `GET /categories` → 24 categories.
- A 6-PDF mixed-category batch (IT sysadmin JD, category `INFORMATION-TECHNOLOGY`)
  ranked through the proxy in ~11 s. Ranking order matched an independent
  human ground-truth prediction; category predicted correctly for all 6
  (confidence ≥ 0.9997); category-match `✓/✗` flags correct.
- Proxy scores identical to direct backend scores (to 4 decimals) — the
  `next.config.ts` rewrite reaches the container server-side.
- `DetailModal` renders a 5-axis radar per candidate from real backend data.
- GLiNER confirmed live via `POST /extract` (returns `job_title` spans).
- The weighted-blend formula reproduces the live sysadmin score to 4 decimals.

---

## Docker image status

**Image:** `ats-system-triadrank-ats:latest` (id `dca8240`, 3.34 GB), built
**2026-07-24 13:53 UTC**.

**Is it up to date? Functionally yes — but not git-traceable.**

The image was built *before* the three Tier-3 commits landed
(`6657a64` 17:27 UTC, `44c62f8` 17:31 UTC, `f4211fd` 19:38 UTC — all the same
day). By wall-clock that looks stale. But the Dockerfile's `COPY . .` baked in
the **uncommitted working tree**, which already contained the Tier-3 code; the
commits only recorded it to git afterward. Verified by exec-ing into the running
container — all three Tier-3 sentinels are present in the image's files:

- SkillTrie word-boundary guard (`models/skill_trie.py` `_is_word_boundary_match`)
- GLiNER title labels (`models/extractor.py` `_GLINER_TITLE_LABELS = ["job title","position"]`)
- regex education split (`_extract_education` `re.split(r'\.\s+', text)`)

`.git` is absent from the image, so `dca8240` corresponds to **no git ref** — it
cannot be reproduced by `git checkout <commit> && docker build`.

**Conclusion for a real deploy:** rebuild from a clean checkout of a tagged
commit so the image is traceable to a ref (see [Next steps](#next-steps)). For
day-to-day local use the running image is fine.

---

## Should we deploy?

**Short answer:** deployable today for a **single-host pilot / demo / internal
tool**. **Not** yet production-hardened for multi-tenant or internet-facing use.

### Yes — it works, and it's self-contained
- The full chain is verified end-to-end (see [Verified state](#verified-state-as-of-2026-07-25)).
- One `docker compose up -d --build` brings up the backend; `npm run dev` (or a
  built `the-lab`) the frontend. No external model server to operate.
- CPU-only, ~2–3 GB RAM, single worker — fits a small VM or a single container
  slot. No GPU required for inference.

### Not yet — gaps before real production
- **No auth / no rate limiting** on the API. Put it behind a reverse proxy
  (nginx/Caddy/Traefik) with auth + rate limits + TLS before exposing it.
- **Single worker, in-memory models.** Horizontal scaling needs a shared Model
  server or `2–N` replicas each loading the weights (watch RAM). There is no
  request queueing/backpressure.
- **HF token security.** `HF_TOKEN` is read from `.env` (gitignored). If it has
  ever been leaked — including into a chat transcript — **rotate it now** and
  recheck the checkpoint repos' access list.
- **Image not git-traceable** (see [Docker image status](#docker-image-status)).
  Rebuild from a tagged commit before shipping.
- **No telemetry / no SLOs.** `/health` is the only signal; add structured
  logging + metrics + alerting for p50/p95 latency and error rate.
- **Open correctness findings** (see [Known limitations](#known-limitations-honest))
  — none block a pilot, but they affect result interpretation.

### How to deploy (single-host pilot)
```bash
# 1. Fresh, traceable image from a tagged commit
git checkout <tag>             # e.g. a fresh release tag
docker compose build           # --build from this clean tree
docker compose up -d

# 2. Frontend: build and serve statically, or run the Next server
cd the-lab && npm install && npm run build
# serve .next/ or the static export behind the same reverse proxy

# 3. Put nginx/Caddy in front: TLS, auth, rate-limit, /api → backend, / → frontend
# 4. curl http://localhost:8000/health  # confirm healthy + models_loaded
```

---

## Next steps

Ordered by impact-to-effort.

1. **Rebuild the Docker image from a tagged commit.** Makes the image
   git-traceable (`dca8240` currently isn't). Tag a release commit, `docker
   compose build`, swap the running container. Low effort, high hygiene payoff.
2. **Rotate `HF_TOKEN`.** If it has ever been pasted into a transcript or
   committed, rotate it and audit the checkpoint repos' access. Per prior
   flag — still owed.
3. **Add the PowerShell alias.** `data/skill_db.json` only has
   `("Windows PowerShell", ["windows powershell"])`; résumés that write
   "PowerShell" standalone are missed (confirmed on the sysadmin fixture — the
   JD says "PowerShell", the résumé says "PowerShell" 3×, neither matches).
   One-alias add (`"powershell"`). Proposed, not applied. Small data fix, real
   recall gain.
4. **Reproduce the category-encoder ~18% error rate.** An all-PDF eval reports
   ~96% but is train-contaminated. Split `merged_resumes.csv`, intersect the
   test split with the PDF set, remeasure. Establish the honest number before
   any model/data change.
5. **Production hardening** (only if deploying beyond a pilot): reverse proxy
   (TLS + auth + rate limits), structured logging + metrics + alerting, a
   request queue, and a decision on horizontal scaling (shared model server or
   N replicas).
6. **Cross-encoder label de-conservatism** (optional, larger effort): the
   regression head compresses strong matches to ~0.5–0.56 because training had
   no hard negatives. Adding hard negatives (the extractor already has a
   `HardNegativeMiner`) and retraining would widen the dynamic range and make
   "Good Fit" mean what it says.

---

## Known limitations (honest)

- **Cross-encoder saturation.** The regression head was trained without hard
  negatives, so strong matches land at "Potential Fit" (~0.5–0.56) rather than
  a confident "Good Fit". Ranking order is still correct (content overlap
  dominates the blend); only the absolute label is conservative. Audit the per-
  component breakdown before dismissing a candidate.
- **Category encoder ~18% honest error.** ~82% accuracy on a non-contaminated
  split, not ~96%. Category mismatch is penalized softly (not zeroed), so a
  misprediction costs ranking signal but rarely flips the order.
- **Education segment contamination on messy résumés.** `education[0]` can
  occasionally be a cert / job-duty sentence that precedes the "Education"
  header. Degrees are still captured; this is pre-existing, not a regression.
- **Skill-db alias variant maintenance.** The SkillTrie only matches what
  `data/skill_db.json` lists. Standalone-variant gaps (PowerShell today, others
  possible) silently cut recall. The alias set is the maintenance surface.

---

## License

MIT License.
