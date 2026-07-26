# TriadRank ATS — CPU inference server
#
# Single-stage build. Trained checkpoints (cross-encoder + category encoder) are
# NOT baked into the image; they are fetched at runtime from HuggingFace Hub into
# a persistent HF_HOME volume (see docker-compose.yml + CHECKPOINT_REPO_* env).
# The same cache holds the base transformers tokenizers/models used at startup.
#
# Fail-fast contract (pipeline/inference.py:_load_checkpoint):
#   - missing checkpoint + repo env set   → fetch from HF, load trained weights
#   - missing checkpoint + no repo env   → RAISE (container exits, restarts)
#   - ALLOW_RANDOM_FALLBACK=1            → random untrained weights, /health → 503
# So a broken container can no longer silently serve noise. See backend-verified-usable.

FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf-cache \
    HF_HUB_DOWNLOAD_TIMEOUT=30

# System deps: build-essential for C-extension wheels (pyahocorasick), git for
# huggingface_hub parity. Kept in-image; slim size penalty only.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU torch FIRST so requirements-prod's `torch>=2.0.0` resolves to this already-
# installed CPU wheel instead of pulling the CUDA-bundled one from PyPI (~600MB saved).
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision

COPY requirements-prod.txt .
RUN pip install -r requirements-prod.txt \
    && python -m spacy download en_core_web_sm

# GLiNER zero-shot NER for experience job-title spans (opt-in: config.yaml ->
# inference.tier3.use_gliner). Installed AFTER requirements-prod.txt so
# transformers is already pinned at 5.14.1. Install --no-deps because gliner's
# setup pins transformers<5.7.0 (would downgrade 5.14.1 and break the proven
# Tier-1/2 path); its real runtime deps -- transformers>=4.51.3 (satisfied by
# 5.14.1), huggingface_hub, tqdm, onnxruntime, sentencepiece -- are all in place
# from the requirements install above. On any load failure the extractor
# silently falls back to the regex title path, so this never breaks the build.
RUN pip install --no-deps gliner

# Non-root runtime user + HF cache mount-point, created BEFORE the bake so the
# bake runs as appuser and writes appuser-owned files directly into /opt/hf-cache.
# This avoids a later `chown -R /opt/hf-cache` which on OverlayFS copy-ups the
# entire multi-GB cache into a duplicate layer (~3.5 GB of pure waste). Chowning
# the empty dir here is trivial; the cache contents are owned at write time.
# /app is chowned here too (non-recursive, empty at this point): WORKDIR created
# it root:root, and `COPY --chown` only chowns the copied CONTENTS, not the /app
# dir inode — so without this the appuser provenance write `echo > /app/VERSION`
# (and any runtime mkdir under /app) would hit Permission denied.
RUN groupadd -r appgroup && useradd -r -g appgroup appuser \
    && mkdir -p /opt/hf-cache && chown -R appuser:appgroup /opt/hf-cache \
    && chown appuser:appgroup /app
USER appuser

# Opt-in bake of the PUBLIC HF base models + GLiNER into the image HF_HOME cache
# so a cold start (fresh replica, no persistent volume) doesn't re-download ~1.5 GB
# of base weights on every wake. Local dev leaves this off (default 0) and reuses
# the persistent hf-cache volume instead, keeping the local image lean.
# Trained checkpoints are never baked: they're PRIVATE, runtime-fetched via
# HF_TOKEN, so the image carries no secret weights. Bake build: --build-arg BAKE_MODELS=1
ARG BAKE_MODELS=0
# HF_HUB_DISABLE_XET=1: Xet's read-token endpoint 404s on unauthenticated public reads (no HF_TOKEN at build) — force classic LFS for the bake only; runtime keeps Xet (it has HF_TOKEN).
RUN if [ "$BAKE_MODELS" = "1" ]; then \
        HF_HUB_DISABLE_XET=1 python -c "from huggingface_hub import snapshot_download as s; \
            p=['*.json','*.txt','*.bin','*.safetensors','vocab*','merges*','tokenizer*']; \
            [s(r, allow_patterns=p) for r in \
             ['bert-base-uncased','distilbert-base-uncased','urchade/gliner_medium-v2.1']]"; \
    fi

# App source: models/ (NOTE: the .pt weights are git/docker-ignored; this brings
# the Python package only), pipeline/, api/, config.yaml, data/skill_db.json.
# --chown so /app is appuser-owned in the COPY layer itself (no later chown -R);
# the provenance write + runtime both run as appuser.
COPY --chown=appuser:appgroup . .

# Fail-loud guard. Tier-3's skill trie (models/skill_trie.py) loads data/skill_db.json.
# If it's absent the extractor degrades to skill_overlap=0 for every candidate — a
# *silent* ranking signal loss, not a crash. A fresh-clone build that forgot to
# regenerate it stops here with a clear message, not in production.
RUN test -f data/skill_db.json \
    || (echo "data/skill_db.json missing — run: python scripts/build_skill_db.py" && exit 1)

# Git provenance — bake the build ref into the image (OCI labels + /app/VERSION)
# via GIT_SHA=$(git rev-parse HEAD) GIT_TAG=<tag> docker compose build (compose
# also reads GIT_SHA/GIT_TAG from the env; see docker-compose.yml build.args).
# Placed AFTER the expensive install layers so changing the ref only busts the
# cheap tail layers, not torch/requirements/requirements. Defaults of "unknown"
# keep a plain `docker compose up --build` working without provenance.
ARG GIT_SHA=unknown
ARG GIT_TAG=unknown
LABEL org.opencontainers.image.title="TriadRank ATS" \
      org.opencontainers.image.source="https://github.com/Uzumaki-na/ATS-System" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.version="${GIT_TAG}"
RUN echo "tag=${GIT_TAG} sha=${GIT_SHA}" > /app/VERSION

EXPOSE 8000

# Runtime config (override per `docker run -e` or compose). MODEL_DEVICE is now
# honored by api/main.py lifespan (previously a no-op in config.py).
ENV API_HOST=0.0.0.0 \
    API_PORT=8000 \
    MODEL_DEVICE=cpu \
    UVICORN_WORKERS=1

# /health now returns 503 when the pipeline is degraded (not ready, or running
# random fallback weights), so this healthcheck actually notices a broken server.
# start-period=120s grants time for first-start HF downloads (~1.4GB into the volume).
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://localhost:%s/health' % os.environ.get('API_PORT','8000'), timeout=5).read()" || exit 1

CMD ["sh", "-c", "uvicorn api.main:app --host ${API_HOST} --port ${API_PORT} --workers ${UVICORN_WORKERS}"]
