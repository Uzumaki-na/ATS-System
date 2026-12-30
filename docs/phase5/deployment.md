# TriadRank ATS v2.0.0 — Deployment, Release & Rollback Runbook

> Scope: Phase 5 release engineering for the Python 3.11 CPU inference image,
> digest-verified private asset provisioning, fail-closed trusted release gates,
> authentication contract, and rollback rehearsal. No private dictionary or model
> weights are committed to git or published into container images.

## 1. Version & Line-Ending Normalization

- Root `VERSION` is the single source of truth (`2.0.0`) read by `api/version.py`
  and exposed via `GET /` and `GET /capabilities`.
- `Dockerfile` NEVER overwrites `/app/VERSION`. Build provenance (`tag`, `sha`,
  `profile`, `install_gliner`) is written separately to `/app/BUILD_INFO`.
- `.gitattributes` enforces LF endings across source, configs, JSON evidence
  artifacts, Dockerfiles, workflows, and docs; binary weights/PDFs are marked
  `binary`.
- Model registry `quality_evidence` entries bind text/JSON evidence artifacts
  using `source_sha256_mode: "lf_normalized"`, so Windows CRLF and Linux LF
  checkouts produce identical SHA-256 verification results without altering
  historical Phase 2/Phase 4 JSON files.
- `scripts/phase4/release_gate.py` normalizes relative POSIX paths and fails
  closed (`exit 4`) if an alternate `--eval-results` or `--profile` path is
  supplied that does not match the registry-bound evidence artifact.

## 2. Python 3.11 Runtime & Dependency Pins

- CI (`.github/workflows/ci.yml`), trusted release (`.github/workflows/release.yml`),
  and `Dockerfile` (multi-stage `builder` + `runtime`) are aligned on **Python 3.11**.
- `requirements-prod.txt` pins compatible CPU inference dependencies
  (`torch==2.9.1`, `transformers==4.57.6`, `spacy==3.7.5`, `numpy==1.26.4`,
  `pandas==2.3.3`). `mlflow` and `torchvision` are excluded from the inference
  runtime image.
- `requirements-prod.lock.txt` records the exact Python 3.11.15 CPU package
  snapshot verified offline.
- `requirements-ci.txt` constrains tests against `requirements-prod.txt` via
  `-c requirements-prod.txt` (adding only `httpx` and `pytest`).
- `requirements-observability.txt` remains optional; external OpenTelemetry
  exports stay disabled by default (`OTEL_EXPORTER_MODE=none`).
- **GLiNER is optional (`INSTALL_GLINER=0` by default).** When omitted or
  offline, `models/extractor.py` records `gliner_status="fallback_regex"` and
  falls back cleanly to regex job-title extraction without blocking startup.

## 3. Private Asset Provisioning (Never Publish Dictionary or Weights)

`.gitignore` and `.dockerignore` exclude both `data/skill_db.json` and
`checkpoints/` (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`, `*.onnx`, `*.bin`).
The `Dockerfile` explicitly fails the build if either `data/skill_db.json` or
`checkpoints/**/*.pt` is present inside the copied app tree.

### 3.1 Provisioning `data/skill_db.json`

`scripts/build_skill_db.py` no longer relies on an undeclared implicit
`skillNer` import. Provision using an explicit digest-verified private input:

```bash
# Build from a private SkillNer or {"skills": [...]} JSON export (mandatory digest)
python scripts/build_skill_db.py \
  --input-json /secure/path/skillner_export.json \
  --expected-sha256 <64-hex-sha256> \
  --out data/skill_db.json

# Verify an already-provisioned private dictionary
python scripts/build_skill_db.py \
  --verify-only \
  --out data/skill_db.json \
  --expected-sha256 <64-hex-sha256>
```

Outputs are written atomically with LF line endings and report SHA-256 and
skill/alias counts (no private entries logged). For non-production smoke tests,
`--curated-only --out <non-default-path>` builds a minimal fixture explicitly
marked `provenance.mode="curated_only_minimal"` and refuses to overwrite
`data/skill_db.json`.

Mount the verified private files read-only at runtime:

```yaml
volumes:
  - hf-cache:/opt/hf-cache
  - /srv/triadrank/skill_db.json:/app/data/skill_db.json:ro
  - /srv/triadrank/checkpoints:/app/checkpoints:ro
```

### 3.2 Pre-Start Asset & Auth Verification

```bash
# Clean CI synthetic-only check (fails if private skill_db.json leaked into image)
python scripts/phase5/verify_assets.py --mode synthetic-smoke

# Production / trusted release check (fails closed on missing/tampered assets or missing API key)
python scripts/phase5/verify_assets.py \
  --mode production \
  --expected-skill-db-sha256 "$EXPECTED_SKILL_DB_SHA256" \
  --registry docs/phase4/model_registry.json \
  --require-human-approval \
  --check-auth-env
```

Exit codes: `0` ok, `2` malformed args/JSON, `3` missing asset, `4` integrity /
digest / registry failure, `5` missing `TRIADRANK_API_KEY` in production mode.

## 4. Authentication Contract

| `TRIADRANK_ENV` | `TRIADRANK_API_KEY` | Behavior |
| :--- | :--- | :--- |
| `production` / `prod` (container default) | unset / blank | **Fail closed**: protected routes return `503` (`X-Error-Code: auth_not_configured`); `/capabilities.auth_required=true`. |
| `production` / `prod` | non-empty | Protected routes require exact `Authorization: Bearer <key>` (`401` on missing/wrong). |
| unset / `development` | unset | Auth optional; `/capabilities.auth_required=false`. |
| unset / `development` | non-empty | Protected routes require `Authorization: Bearer <key>`. |

Protected routes: `/rank`, `/rank/single`, `/rank/pdf`, `/extract`,
`/diagnostics/phase2`, `/diagnostics/phase4`, `/runtime/stats`.

## 5. Docker Build Profiles & CI Verification

### 5.1 Clean Synthetic-Only Image (CI)

Built by `.github/workflows/ci.yml` (`docker-smoke` job, `contents: read`,
`persist-credentials: false`, `provenance: false`, never pushed):

```bash
docker build \
  --build-arg BUILD_PROFILE=synthetic-smoke \
  --build-arg INSTALL_GLINER=0 \
  --build-arg INSTALL_OBSERVABILITY=0 \
  --build-arg BAKE_MODELS=0 \
  -t triadrank-ats:ci-smoke .

docker run --rm --network none \
  --security-opt no-new-privileges:true \
  --cap-drop ALL \
  --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=128m \
  -e TMPDIR=/tmp \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  triadrank-ats:ci-smoke \
  sh -eu -c 'test "$(id -u)" != "0" && python scripts/phase5/smoke_check.py --check-no-private-assets'
```

`scripts/phase5/smoke_check.py` uses pure stdlib ASGI calls (no `httpx`/`pytest`
in the runtime image) to verify version parity, dev vs production auth behavior,
GLiNER offline regex fallback, and absence of private `skill_db.json`.

### 5.2 Production Image (No Baked Private Assets)

```bash
cp .env.example .env  # set TRIADRANK_API_KEY, EXPECTED_SKILL_DB_SHA256, and host bind paths
GIT_SHA=$(git rev-parse HEAD) GIT_TAG=v2.0.0 BUILD_PROFILE=production \
  docker compose build
```

Production defaults in `docker-compose.yml`: non-root `appuser`,
`TRIADRANK_ENV=production`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
`OTEL_EXPORTER_MODE=none`, `UVICORN_WORKERS=1`, loopback bind
`BIND_ADDRESS=127.0.0.1` / `HOST_PORT=8000`, `read_only: true`,
`tmpfs /tmp`, `no-new-privileges:true`, `cap_drop: [ALL]`, explicit read-only
bind mounts with `create_host_path: false` (`TRIADRANK_SKILL_DB_PATH`,
`TRIADRANK_CHECKPOINTS_DIR`, `TRIADRANK_HF_CACHE_DIR`, and
`HF_HUB_CACHE_CONTAINER`), and a single `HEALTHCHECK` hitting `GET /health`
(`503` when unready or random fallback).

Companion runbooks (prepared separately):
- [`docs/phase5/docker-validation.md`](docker-validation.md) — Docker Compose & container smoke validation.
- [`docs/phase5/azure.md`](azure.md) — Azure Container Apps backend deployment guide.
- [`docs/phase5/vercel.md`](vercel.md) — Vercel frontend (`the-lab/`) deployment guide.
- [`docs/phase5/release-checklist.md`](release-checklist.md) — Pre-release checklist & approval status.
- [`CHANGELOG.md`](../../CHANGELOG.md) — `2.0.0` release notes vs `3012968`.

## 6. Trusted Release Gate (Fail-Closed)

`.github/workflows/release.yml` runs ONLY via manual `workflow_dispatch` with a
job-level `if:` guard (`github.event_name == 'workflow_dispatch'`,
`inputs.confirm_release == 'YES'`, `inputs.require_human_approval == true`, and
`github.ref` matching `refs/heads/master`, `refs/heads/main`, or
`refs/tags/v<release_version>`) evaluated **before** allocating the dedicated
protected self-hosted Linux runner (`[self-hosted, linux, x64, triadrank-release]`)
or entering the protected `production` GitHub Environment (enforcing required
human reviewers). It never runs on `ubuntu-latest` and is never triggered by
pull requests. `actions/checkout@v4` runs with `persist-credentials: false`,
and dispatch inputs are passed via `env:` (never interpolated directly into
shell commands).

### 6.1 Required Runner Configuration & Preprovisioned Assets

Configure on the protected `production` GitHub Environment (unused
`HF_TOKEN`, `CHECKPOINT_REPO_CROSS`, and `CHECKPOINT_REPO_CATEGORY` are NOT
required by the offline release workflow):

- **Secrets**: `EXPECTED_SKILL_DB_SHA256` (64-char hex digest of private
  `data/skill_db.json`) and `TRIADRANK_API_KEY` (production Bearer token).
- **Variables**: `TRIADRANK_RELEASE_ASSETS_DIR` (absolute POSIX read-only
  directory strictly outside `$GITHUB_WORKSPACE`, without `:`, newlines, or
  `..` segments) and optional `TRIADRANK_RELEASE_HF_CACHE_DIR` (defaults to
  `${TRIADRANK_RELEASE_ASSETS_DIR}/hf-cache`).
- **Linux permissions**: because the production smoke container runs as non-root
  `appuser` with read-only bind mounts, directories under
  `TRIADRANK_RELEASE_ASSETS_DIR` must be traversable (`0755`) and files
  world-readable (`0444`/`0644`).

Expected layout under `TRIADRANK_RELEASE_ASSETS_DIR` (no symlinks):

- `data/skill_db.json`
- `checkpoints/cross_encoder/best_model.pt`
- `checkpoints/category_encoder/best_model.pt`
- `checkpoints/category_encoder/training_summary.json`
- `datasets/category_resumes/Resume.csv`
- `datasets/score dataset/split_clean/test.csv`
- `hf-cache/` (or `TRIADRANK_RELEASE_HF_CACHE_DIR`) containing offline
  snapshots for `bert-base-uncased` and `distilbert-base-uncased` (both
  `<cache>/hub/models--*` and flat `<cache>/models--*` layouts supported)
- Optional `wheels/en_core_web_sm-3.7.1-py3-none-any.whl` for air-gapped spaCy
  installation

### 6.2 Gate Sequence

The workflow fails closed unless ALL of the following hold:

1. `github.event_name == "workflow_dispatch"`, `github.ref` is a trusted ref
   (`refs/heads/master`, `refs/heads/main`, or `refs/tags/v<release_version>`),
   `confirm_release == "YES"`, `require_human_approval == true`, and strict
   semver `release_version` equals root `VERSION`
   (`scripts/phase5/release_assets.py validate-dispatch`).
2. Required secrets/vars (`EXPECTED_SKILL_DB_SHA256`, `TRIADRANK_API_KEY`,
   `TRIADRANK_RELEASE_ASSETS_DIR`) are present, single-line/well-formed, free
   of `:` and `..` segments, and strictly disjoint from `$GITHUB_WORKSPACE`
   (values are never logged or passed via CLI argv).
3. `scripts/phase5/release_assets.py stage` verifies the offline HF cache and
   preprovisioned directory are disjoint from `$GITHUB_WORKSPACE`, rejects
   symlinks, copies required assets read-only (`0444`) into their expected
   workspace paths, verifies `data/skill_db.json` and `model_registry.json`
   digests BEFORE use, and records a cleanup manifest under `$RUNNER_TEMP`.
4. `scripts/phase5/verify_assets.py --mode production --require-human-approval --check-auth-env`
   passes with exit `0`.
5. `python -m scripts.phase4.registry validate --manifest "$MODEL_REGISTRY_PATH" --require-human-approval`
   passes (requires `approval_status="approved_human"`, non-bot `approved_by`,
   fresh timezone-aware `approved_at_utc`, and on-disk digest-verified human
   evidence).
6. `python -m scripts.phase4.release_gate --require-human-evidence --require-human-approval`
   passes with exit `0` (including `docs/phase4/load_test.json`, and rejecting
   alternate unbound eval/profile paths).
7. Real model integration suite (`pytest -q -m model --junitxml=... tests/backend`)
   passes against staged assets and offline `HF_HOME` / `HF_HUB_CACHE`, and
   `scripts/phase5/release_assets.py check-junit-no-skips --min-passed 1`
   confirms zero skips, zero failures, and zero errors.
8. Staged private files are removed from the checkout BEFORE `docker build`
   (`scripts/phase5/release_assets.py cleanup`).
9. Production image build completes via `docker/setup-buildx-action@v3` +
   `docker/build-push-action@v6` without baking dictionary or weights
   (`BUILD_PROFILE=production`, `BAKE_MODELS=0`, `load: true`, `push: false`,
   `provenance: false`).
10. Built production image passes two offline (`--network none`, `--read-only`,
    `--cap-drop ALL`, `no-new-privileges:true`, no host ports published) smoke
    checks:
    - Without API key or private mounts: confirms non-root user, zero baked
      private assets, and fail-closed `503 auth_not_configured`.
    - With read-only private mounts (`skill_db.json`, `checkpoints`, `hf-cache`,
      `model_registry.json`) and `TRIADRANK_API_KEY` inherited via
      `-e TRIADRANK_API_KEY` (never in argv): runs `uvicorn` on internal
      loopback port `18080` and verifies via
      `scripts/phase5/smoke_check.py --mode production --check-pdf` that
      `/health` is `200` (`models_loaded=true`), `/capabilities` matches
      `VERSION` with `auth_required=true`, and `/rank/single`, `/rank/pdf`
      (synthetic PDF multipart ranking), `/runtime/stats`, and `/extract`
      enforce Bearer auth (`401` on missing/bad token, `200` on valid token).
11. Final `if: always()` cleanup removes any remaining staged workspace files and
    temporary manifest/JUnit files without touching the read-only source asset
    directory.

## 7. Rollback Runbook & Rehearsal

### 7.1 Live Rollback Procedure

1. **Freeze traffic / record incident state**: capture current image digest,
   `MODEL_REGISTRY_PATH`, `config.yaml` hash, and `/runtime/stats` snapshot (no
   private payloads).
2. **Restore previous immutable image digest & config**:
   - Point deployment manifest / compose tag back to the last approved image
     digest (never a mutable `latest` tag).
   - Restore the matching previous `model_registry.json`, `config.yaml`, and
     read-only `data/skill_db.json` digest (`EXPECTED_SKILL_DB_SHA256`).
   - Keep `TRIADRANK_ENV=production` and rotate `TRIADRANK_API_KEY` only if
     compromise is suspected.
3. **Verify before restoring full traffic**:
   - `python scripts/phase5/verify_assets.py --mode production --expected-skill-db-sha256 <prev_sha> --registry <prev_registry> --check-auth-env`
   - `GET /health` returns HTTP `200` with `models_loaded: true`.
   - `GET /capabilities` reports expected `version` and `auth_required: true`.
   - Authenticated `POST /rank/single` synthetic probe returns HTTP `200` and
     matches expected scoring mode and category count.
   - `GET /runtime/stats` shows expected `registry.model_fingerprints` and
     `config_fingerprint_short`.
4. **Post-rollback**: open an incident record noting rollback target digest,
   triggering symptom, and required re-validation before promoting a new release.

### 7.2 Offline Rollback Rehearsal

Rehearsed deterministically in `tests/backend/test_phase5_release.py`
(`test_offline_rollback_rehearsal_restores_previous_registry_and_assets`):
copies a candidate v2.0.0 release state and a previous release snapshot inside
a temp directory, validates the candidate, switches back to the previous
registry + `skill_db.json` digest, verifies `validate_registry_manifest` and
`verify_assets` both pass for the restored state, and verifies mismatched
cross-version digests fail closed (`exit 4`).

## 8. Honest Limitations

- **Docker daemon unavailable locally**: container build/run steps in CI and
  production could not be executed in this workspace; `Dockerfile`,
  `.dockerignore`, `docker-compose.yml`, and workflows were verified statically
  and runtime smoke behavior was executed directly via Python 3.11.
- **No human release approval currently recorded**: `docs/phase4/model_registry.json`
  remains `approval_status: "pending_human_review"` with synthetic/measured
  evidence only (`docs/phase2/results.json`, `docs/phase4/after.json`). Trusted
  release gates intentionally fail closed until human adjudication and reviewer
  approval are recorded.
- **Historical Phase 2 / Phase 4 results preserved verbatim**: this run does
  not alter `docs/phase2/results.json`, `docs/phase4/after.json`,
  `docs/phase4/baseline.json`, `docs/phase4/load_test.json`,
  `docs/phase4/results.json`, datasets, or model weights.
- **Quality v2 unpromoted**: `docs/phase5/quality_v2_report.md` evaluates
  opt-in `candidate_v2` on synthetic suites only (`promotion_approved: false`)
  and does not alter live scoring.
- **Audit notes on files outside release-cleanup ownership**: the secret/PII
  scan found zero real credentials or private keys. One Windows user path
  pattern exists in `docs/phase3/README.md:59`, and local temp Python venv
  references appear in several phase docs/scripts (see
  [`release-checklist.md`](release-checklist.md)).
- **Air-gapped spaCy wheel fallback**: if `wheels/en_core_web_sm-3.7.1-py3-none-any.whl`
  is absent under `TRIADRANK_RELEASE_ASSETS_DIR`, `release.yml` fetches the
  wheel from GitHub Releases; preprovision it for fully air-gapped runners.
