# TriadRank ATS — Project Structure

```
ATS-System/
├── api/
│   ├── __init__.py
│   └── main.py                 # FastAPI app, Pydantic schemas, rate/upload guards
├── config.py                   # YAML config loader + category key normalization
├── config.yaml                 # Models, scoring weights, similarity matrix, 24 categories
├── data/
│   ├── __init__.py             # Lazy package exports (PEP 562)
│   ├── loaders.py              # Training/inference dataset loaders + text cleaning
│   ├── pdf_processing.py       # pdfplumber / pypdf text extraction + caching
│   └── skill_db.json           # Generated skill taxonomy (scripts/build_skill_db.py)
├── models/
│   ├── __init__.py             # Lazy package exports (PEP 562)
│   ├── category_encoder.py     # Tier 2: DistilBERT 24-class category classifier
│   ├── cross_encoder.py        # Tier 1: BERT multi-head (regression + 3-class fit)
│   ├── extractor.py            # Tier 3: SkillTrie + GLiNER titles + regex education/years
│   └── skill_trie.py           # Aho-Corasick matcher (word-boundary + alias stoplist)
├── pipeline/
│   ├── __init__.py             # Lazy package exports (PEP 562)
│   └── inference.py            # TriadRankPipeline (Tier 3 → Tier 2 → Tier 1 → weighted blend)
├── scripts/
│   ├── build_florex_data.py    # Build Florex category CSV (drops ambiguous PM & conflicts by default)
│   ├── build_skill_db.py       # Generate data/skill_db.json from SkillNer + curated aliases
│   ├── eval_baselines.py       # Reproducible BM25Okapi + TF-IDF lexical baselines
│   ├── eval_rank_pdfs.py       # End-to-end PDF ranking benchmark (binary GT NDCG)
│   ├── eval_within_category_ranking.py  # Within-category role ordering AUC eval
│   ├── gates.py                # Quality gate checker for evaluation CSVs
│   ├── mlflow_tracking.py      # MLflow experiment tracking helpers
│   ├── model_eval.py           # Component eval (CategoryEncoder + CrossEncoder + SkillTrie)
│   ├── train_category.py       # Train Tier 2 CategoryEncoder (selects best val_loss by default)
│   ├── train_cross_encoder.py  # Train Tier 1 MultiHeadCrossEncoder (FP16/FP32 class_weights)
│   ├── train_extractor.py      # Optional spaCy NER trainer
│   └── probes/                 # Ad-hoc smoke & diagnostic scripts (moved from the-lab/)
├── tests/
│   ├── conftest.py             # Shared pytest fixtures
│   ├── backend/                # Unit, API, eval, and audit regression tests
│   └── e2e/                    # End-to-end real-resume ranking tests
├── the-lab/                    # Next.js 16 / React 19 frontend
│   ├── app/                    # /, /sandbox, /results, /methodology
│   ├── components/             # Detail modal, score radar, terminal, UI primitives
│   ├── lib/                    # API client & view-model mapper
│   └── tests/                  # Vitest unit tests + Playwright E2E specs
├── jds/                        # Sample per-category job descriptions (.txt)
├── datasets/                   # Gitignored training/eval datasets + resume_pdfs/
├── checkpoints/                # Gitignored trained .pt checkpoints
├── reports/                    # Gitignored evaluation outputs
├── run.py                      # Interactive CLI ranker
├── Dockerfile                  # CPU inference image (fetches trained .pt from HF Hub)
├── docker-compose.yml          # Local single-container service
├── requirements.txt            # Full dev/training dependencies
├── requirements-prod.txt       # Runtime-only image dependencies
└── requirements-dev.txt        # Dev/test dependencies
```

## Notes

- `datasets/` and `checkpoints/` are intentionally gitignored and never baked into the Docker image.
- `api/main.py` expects JSON request bodies for `/rank`, `/rank/single`, and `/extract`, and multipart form-data for `/rank/pdf`.
- `models/__init__.py`, `data/__init__.py`, and `pipeline/__init__.py` use lazy exports (`__getattr__`) so lightweight utilities like `SkillTrie` and `PDFTextExtractor` import cleanly without loading `transformers` or `spacy`.
