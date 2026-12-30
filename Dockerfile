# TriadRank ATS — CPU inference server (Python 3.11)
#
# Multi-stage build aligned with Python 3.11 CI.
#
# Security & non-publishing policy:
#   - Private trained checkpoints (checkpoints/**/*.pt) are NOT baked into the image.
#   - Private skill dictionary (data/skill_db.json) is NOT baked into the image.
#     Provision it out-of-band with digest verification (scripts/build_skill_db.py)
#     and mount read-only at runtime (/app/data/skill_db.json:ro).
#   - Root /app/VERSION (2.0.0) is preserved verbatim; build provenance is written
#     to /app/BUILD_INFO.
#
# Build profiles:
#   - production (default): expects runtime-mounted skill_db.json + checkpoints
#     (or private HF_TOKEN + CHECKPOINT_REPO_*), verified via scripts/phase5/verify_assets.py.
#   - synthetic-smoke: CI-only offline smoke image; contains zero private weights
#     or skill dictionary and is NOT production-ready.
#
# Optional extras (both default to 0):
#   - INSTALL_GLINER=1: installs optional GLiNER (--no-deps) + leaf deps.
#     When 0 or offline, extractor records gliner_status="fallback_regex".
#   - INSTALL_OBSERVABILITY=1: installs requirements-observability.txt (OTel SDK).

FROM python:3.11-slim AS builder

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && python -m venv /opt/venv

# Install CPU PyTorch wheel first so requirements-prod.txt resolves torch==2.9.1
# without downloading CUDA libraries (~600MB saved).
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1

COPY requirements-prod.txt requirements-observability.txt ./
RUN pip install -r requirements-prod.txt \
    && pip install --no-deps \
       https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl

ARG INSTALL_OBSERVABILITY=0
RUN if [ "$INSTALL_OBSERVABILITY" = "1" ]; then \
        pip install -r requirements-observability.txt; \
    fi

# GLiNER zero-shot NER for experience job-title spans (optional).
# gliner pins transformers<5.7.0, so install --no-deps alongside leaf deps only
# when explicitly requested. Absent or offline => gliner_status="fallback_regex".
ARG INSTALL_GLINER=0
RUN if [ "$INSTALL_GLINER" = "1" ]; then \
        pip install "onnxruntime>=1.16.0,<2.0.0" "sentencepiece>=0.1.99,<1.0.0" \
        && pip install --no-deps "gliner>=0.2.13,<0.3.0"; \
    fi


FROM python:3.11-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/opt/hf-cache \
    HF_HUB_DOWNLOAD_TIMEOUT=30 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

# Non-root runtime user + writable HF cache dir created before optional base bake
# to avoid a duplicate OverlayFS chown copy-up layer.
RUN groupadd -r appgroup && useradd -r -g appgroup appuser \
    && mkdir -p /opt/hf-cache /app/data /app/checkpoints \
    && chown -R appuser:appgroup /opt/hf-cache /app

USER appuser

# Opt-in bake of PUBLIC base models only (never private checkpoints or skill_db).
ARG BAKE_MODELS=0
ARG INSTALL_GLINER=0
RUN if [ "$BAKE_MODELS" = "1" ]; then \
        HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_DISABLE_XET=1 python -c "\
from huggingface_hub import snapshot_download as s; \
p=['*.json','*.txt','*.bin','*.safetensors','vocab*','merges*','tokenizer*']; \
repos=['bert-base-uncased','distilbert-base-uncased']; \
install_gliner='${INSTALL_GLINER}'=='1'; \
repos += ['urchade/gliner_medium-v2.1'] if install_gliner else []; \
[s(r, allow_patterns=p) for r in repos]"; \
    fi

# App source only (.dockerignore excludes data/skill_db.json, checkpoints/, .env*,
# tests/, frontend, docs/DEPLOYGUIDE.md, and agent artifacts).
COPY --chown=appuser:appgroup . .

ARG BUILD_PROFILE=production
ARG GIT_SHA=unknown
ARG GIT_TAG=unknown

# Fail-closed check: never allow invalid BUILD_PROFILE, and ensure synthetic-smoke
# images never accidentally carry private skill_db.json or checkpoint weights.
RUN python -c "\
import pathlib, sys; \
profile='${BUILD_PROFILE}'; \
assert profile in ('production','synthetic-smoke'), f'Invalid BUILD_PROFILE={profile!r}'; \
ver=pathlib.Path('/app/VERSION').read_text(encoding='utf-8').strip(); \
assert ver and ' ' not in ver, f'Invalid /app/VERSION={ver!r}'; \
sdb=pathlib.Path('/app/data/skill_db.json'); \
ckpts=list(pathlib.Path('/app/checkpoints').rglob('*.pt')); \
assert not sdb.exists(), 'Refusing to bake private data/skill_db.json into image; mount it read-only at runtime.'; \
assert not ckpts, 'Refusing to bake private checkpoint weights into image; mount or fetch at runtime.'; \
print(f'Verified image layout: profile={profile} version={ver}')"

LABEL org.opencontainers.image.title="TriadRank ATS" \
      org.opencontainers.image.source="https://github.com/Uzumaki-na/ATS-System" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.version="${GIT_TAG}" \
      io.triadrank.build_profile="${BUILD_PROFILE}" \
      io.triadrank.install_gliner="${INSTALL_GLINER}"

# Preserve /app/VERSION (2.0.0) untouched; record build metadata separately.
RUN printf "tag=%s\nsha=%s\nprofile=%s\ninstall_gliner=%s\n" \
        "${GIT_TAG}" "${GIT_SHA}" "${BUILD_PROFILE}" "${INSTALL_GLINER}" > /app/BUILD_INFO

EXPOSE 8000

# Production container defaults fail closed when TRIADRANK_API_KEY is unset.
# Override TRIADRANK_ENV=development only for isolated local dev/smoke testing.
ENV API_HOST=0.0.0.0 \
    API_PORT=8000 \
    MODEL_DEVICE=cpu \
    UVICORN_WORKERS=1 \
    TRIADRANK_ENV=production \
    OTEL_EXPORTER_MODE=none

# /health returns HTTP 503 when pipeline is unready or running random fallback weights.
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('API_PORT','8000'), timeout=5).read()" || exit 1

CMD ["sh", "-c", "uvicorn api.main:app --host ${API_HOST} --port ${API_PORT} --workers ${UVICORN_WORKERS}"]
