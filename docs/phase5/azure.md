# TriadRank ATS v2.0.0 — Azure Container Apps Release & Rollback Runbook

> Scope: Local, offline-validated Azure Container Apps (`Microsoft.App/containerApps`)
> release and rollback tooling for `triadrank-ats` in `rg-ats-system`.
> No remote writes, secret reads, image pushes, or live Azure mutations were performed.

## 1. Current State vs v2.0.0 Target

| Setting | Existing Production (`v1.1.1`) | Target Release (`v2.0.0`) |
| :--- | :--- | :--- |
| App / Resource Group | `triadrank-ats` / `rg-ats-system` | `triadrank-ats` / `rg-ats-system` |
| Revision Mode | `Single` | `Multiple` (pinned explicit `revisionName`s, no `latestRevision: true`) |
| Active Revision | `triadrank-ats--v111-12272341` | Staging: `triadrank-ats--v200-<sha>` at `0%` traffic; baseline stays `100%` until approved |
| Image | `kamida777/ats_system:v1.1.1` (tag) | Private registry image pinned by immutable `@sha256:<64-hex>` (no baked private assets) |
| Compute / Scale | `2.0` CPU, `4Gi`, `maxReplicas: 1` | `2.0` CPU, `4Gi`, `minReplicas: 1`, `maxReplicas: 1` |
| Workers | — | `UVICORN_WORKERS=1` (`exec uvicorn ... --workers 1`) |
| Volumes | None | Read-only `AzureFile` share (`--access-mode ReadOnly` + `mountOptions: ro,nobrl,dir_mode=0555,file_mode=0444`) |
| Assets | Fetched via `HF_TOKEN`, `CHECKPOINT_REPO_CROSS`, `CHECKPOINT_REPO_CATEGORY` | Offline local read-only mounts (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`); legacy HF env vars omitted from v2.0.0 revision |
| Auth & CORS | Unconfigured / legacy | `TRIADRANK_ENV=production`, `TRIADRANK_API_KEY` via Key Vault `secretRef`, `TRIADRANK_CORS_ORIGINS` explicit HTTPS Vercel origin(s) |
| Probes | Default | `Startup` (`GET /health`), `Readiness` (`GET /health`), `Liveness` (`GET /capabilities`) |

## 2. Mount Strategy (Avoiding `/app/data` Source Shadowing)

The repository's `/app/data/` directory contains Python source modules required at import time:
- `/app/data/__init__.py`
- `/app/data/loaders.py`
- `/app/data/pdf_processing.py`

`models/extractor.py` resolves `data/skill_db.json` relative to `/app`, and there is currently no env var override. Mounting an Azure Files share directly at `/app/data` shadows the Python modules and breaks startup.

In addition, Azure Container Apps REST/YAML schemas (`Microsoft.App/containerApps`):
1. Support `volumeMounts[].subPath` for subdirectories, while single-file `subPath` mounts over SMB Azure Files have documented caveats (`microsoft/azure-container-apps#772`).
2. Do **not** expose a `readOnly` field inside `VolumeMount`; read-only access is enforced at the environment storage link (`--access-mode ReadOnly`) and volume `mountOptions` (`ro,nobrl,dir_mode=0555,file_mode=0444`).

### Supported Solution Used Here

1. Mount three **directory** `subPath`s from a single read-only `AzureFile` environment storage link (`triadrank-assets-ro`):
   - `subPath: data` → `mountPath: /mnt/triadrank-data`
   - `subPath: checkpoints` → `mountPath: /app/checkpoints` (no source code inside image dir)
   - `subPath: hf-cache` → `mountPath: /opt/hf-cache` (no source code inside image dir)
2. Use a fail-closed startup wrapper (`command: ["sh", "-eu", "-c"]`) running as non-root `appuser` (which owns `/app` in `Dockerfile`):
   - Verifies non-root (`id -u != 0`), required env vars, and presence of mounted assets.
   - Verifies `SHA-256` of `/mnt/triadrank-data/skill_db.json` against `EXPECTED_SKILL_DB_SHA256` using stdlib `hashlib` (never prints secret values or dictionary contents).
   - Verifies `/app/VERSION` equals `2.0.0`.
   - Links `ln -sfn /mnt/triadrank-data/skill_db.json /app/data/skill_db.json` without touching `/app/data/__init__.py`, `loaders.py`, or `pdf_processing.py`.
   - Confirms `import data.loaders` succeeds and `/app/data/skill_db.json` is readable.
   - Runs `exec uvicorn api.main:app --host "${API_HOST:-0.0.0.0}" --port "${API_PORT:-8000}" --workers 1`.

`docs/phase4/model_registry.json` is already copied into the image (not excluded by `.dockerignore`), so `MODEL_REGISTRY_PATH=docs/phase4/model_registry.json` resolves inside `/app`.

## 3. Health Probes (Verified Against `ContainerAppProbe` Bounds)

Microsoft Learn `ContainerAppProbe` schema limits require `initialDelaySeconds` in `[1, 60]`, `periodSeconds` in `[1, 240]`, `timeoutSeconds` in `[1, 240]`, `failureThreshold` in `[1, 10]`, and `successThreshold == 1` for `Startup` and `Liveness`:

| Probe | Endpoint | Port | Initial Delay | Period | Timeout | Failure Threshold | Behavior |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Startup` | `GET /health` | `8000` | `10s` | `20s` | `10s` | `10` | Up to `210s` for SMB asset mount + BERT/DistilBERT/spaCy/trie load; requires `models_loaded=true` (`HTTP 200`). |
| `Readiness` | `GET /health` | `8000` | `1s` | `10s` | `5s` | `3` | Keeps revision out of ingress if pipeline is degraded (`HTTP 503`). |
| `Liveness` | `GET /capabilities` | `8000` | `5s` | `30s` | `10s` | `3` | Restarts hung event loop without restart-looping on degraded pipeline state. |

## 4. Prerequisites (Operator-Executed; Not Performed Here)

1. **Human release approval & trusted release gate**: Complete the Phase 5 trusted release checks in [deployment.md](deployment.md) (including recording human evaluation/approval in `docs/phase4/model_registry.json`, which is currently `pending_human_review`).
2. **Private Container Registry (e.g., ACR)**:
   - Build the production image with `BUILD_PROFILE=production`, `BAKE_MODELS=0`, `INSTALL_GLINER=0` (zero baked private `skill_db.json` or `checkpoints/`).
   - Push to the private registry and record its immutable `@sha256:<64-hex>` digest.
   - Grant the Container App's managed identity `AcrPull` (or create a Key Vault secret for `passwordSecretRef`).
3. **Azure Files Share (Read-Only Environment Storage)**:
   - Create share with directory layout matching the release asset bundle:
     ```text
     data/skill_db.json
     checkpoints/cross_encoder/best_model.pt
     checkpoints/category_encoder/best_model.pt
     hf-cache/hub/models--bert-base-uncased/...       (or flat hf-cache/models--* matching HF_HUB_CACHE)
     hf-cache/hub/models--distilbert-base-uncased/...
     ```
   - Register it on the Container Apps Managed Environment with `--access-mode ReadOnly`:
     ```bash
     az containerapp env storage set \
       --name <ENV_NAME> \
       --resource-group rg-ats-system \
       --storage-name triadrank-assets-ro \
       --storage-type AzureFile \
       --azure-file-account-name <STORAGE_ACCOUNT> \
       --azure-file-account-key <STORAGE_ACCOUNT_KEY_OR_USE_IDENTITY> \
       --azure-file-share-name <SHARE_NAME> \
       --access-mode ReadOnly
     ```
4. **Azure Key Vault Secrets (Zero Plaintext in YAML/Git)**:
   - Store `triadrank-api-key` and `expected-skill-db-sha256` (64-char hex digest of `data/skill_db.json`) in Key Vault.
   - Grant the Container App managed identity **Key Vault Secrets User** role on the vault.
   - Use versioned Key Vault URLs (`https://<vault>.vault.azure.net/secrets/<name>/<version>`).
   - Keep existing `v1.1.1` secrets (`HF_TOKEN`, etc.) untouched until the rollback bake window closes so `triadrank-ats--v111-12272341` stays runnable.
5. **Vercel Direct Multipart CORS**:
   - Set `cors_origins` in your release config to the exact HTTPS Vercel origin(s) (no wildcard `*`, no `http://`, no trailing slash, no path/query).
   - For direct browser multipart uploads to `POST /rank/pdf`, confirm `TRIADRANK_API_KEY` handling matches your frontend auth model (see [frontend.md](frontend.md) — avoid embedding long-lived admin keys in public client bundles).
6. **Tooling Config**:
   - Copy [release_config.example.json](../../deploy/azure/release_config.example.json) to a local gitignored file (e.g., `release_config.json`) and fill real ARM IDs, registry digest, Key Vault secret URLs, and Vercel HTTPS origins.

## 5. Offline Tooling & Commands

Offline tool: [render_and_validate.py](../../deploy/azure/render_and_validate.py) (uses stdlib + `PyYAML` only; zero network or Azure calls).

### 5.1 Run Offline Unit Tests

```powershell
& "$env:TEMP\triadrank-phase1-py311\Scripts\python.exe" -m pytest -q tests/backend/test_phase5_release_azure.py
```

### 5.2 Inspect Dry-Run Operator Plan

```powershell
& "$env:TEMP\triadrank-phase1-py311\Scripts\python.exe" deploy/azure/render_and_validate.py plan --config release_config.json
```

### 5.3 Stage 1 — Switch to Multiple Mode & Deploy Isolated Staging (`0%` Traffic)

```bash
# Snapshot current app state and pin 100% traffic to v1.1.1 before creating any new revision
az containerapp show --name triadrank-ats --resource-group rg-ats-system > triadrank-pre-release.json
az containerapp revision set-mode --name triadrank-ats --resource-group rg-ats-system --mode multiple
az containerapp ingress traffic set \
  --name triadrank-ats \
  --resource-group rg-ats-system \
  --revision-weight triadrank-ats--v111-12272341=100

# Render & validate staging YAML offline (traffic stays 100% on baseline)
python deploy/azure/render_and_validate.py render \
  --config release_config.json \
  --stage staging \
  --output staging.yaml
python deploy/azure/render_and_validate.py validate \
  --spec staging.yaml \
  --stage staging \
  --baseline-revision triadrank-ats--v111-12272341

# Create isolated staging revision (0% production traffic) and attach staging label
az containerapp update \
  --name triadrank-ats \
  --resource-group rg-ats-system \
  --yaml staging.yaml
az containerapp revision label add \
  --name triadrank-ats \
  --resource-group rg-ats-system \
  --revision triadrank-ats--<CANDIDATE_SUFFIX> \
  --label staging
```

### 5.4 Verify Isolated Staging Before Approval

```bash
STAGING_FQDN=$(az containerapp show --name triadrank-ats --resource-group rg-ats-system \
  --query "properties.configuration.ingress.traffic[?label=='staging'].fqdn | [0]" -o tsv)

# Public checks
curl -sfS "https://${STAGING_FQDN}/health"
curl -sfS "https://${STAGING_FQDN}/capabilities"

# Verify fail-closed Bearer auth (401 without token)
test "$(curl -s -o /dev/null -w '%{http_code}' -X POST "https://${STAGING_FQDN}/extract" \
  -H 'Content-Type: application/json' -d '{"resume_text":"Python engineer"}')" = "401"

# Verify explicit CORS preflight for the Vercel HTTPS origin
curl -i -sfS -X OPTIONS "https://${STAGING_FQDN}/rank/pdf" \
  -H "Origin: https://<YOUR-VERCEL-APP>.vercel.app" \
  -H "Access-Control-Request-Method: POST" \
  -H "Access-Control-Request-Headers: authorization,content-type"
```

Run an authenticated synthetic `POST /rank/pdf` multipart upload and verify `GET /runtime/stats` (`models_loaded: true`, `contains_private_data: false`) using your secret manager without putting the API key on logged CLI argv.

### 5.5 Stage 2 — Protected Human Approval Gate (Required Before Any Traffic Shift)

Create an approval record JSON from a protected human approval gate (e.g., GitHub `production` Environment approval or change ticket). `render` and `validate` both fail closed for `canary` and `promote` if the record is missing, stale (`> 24h`), from a bot, or mismatched on revision/image digest/version:

```json
{
  "environment": "production",
  "target_stage": "canary",
  "candidate_revision": "triadrank-ats--v200-<sha>",
  "image_digest": "<acr>.azurecr.io/triadrank-ats@sha256:<64-hex>",
  "expected_version": "2.0.0",
  "skill_db_sha256": "<64-hex-sha256>",
  "staging_smoke_passed": true,
  "approved_by": "alice.reviewer@example.org",
  "approved_at_utc": "2026-12-30T15:00:00+00:00",
  "protected_gate_ref": "https://github.com/Uzumaki-na/ATS-System/actions/runs/<RUN_ID>",
  "confirmation": "APPROVE_TRAFFIC_SHIFT"
}
```

### 5.6 Stage 3 — Canary (`10%` Default) & Stage 4 — Promote (`100%`)

```bash
# Canary (validates approval record + traffic weights sum to 100)
python deploy/azure/render_and_validate.py render \
  --config release_config.json \
  --stage canary \
  --approval-file canary_approval.json \
  --output canary.yaml
python deploy/azure/render_and_validate.py validate \
  --spec canary.yaml \
  --stage canary \
  --baseline-revision triadrank-ats--v111-12272341 \
  --approval-file canary_approval.json
az containerapp ingress traffic set \
  --name triadrank-ats \
  --resource-group rg-ats-system \
  --revision-weight triadrank-ats--v111-12272341=90 triadrank-ats--<CANDIDATE_SUFFIX>=10

# After canary bake + separate approval file with target_stage="promote":
python deploy/azure/render_and_validate.py render \
  --config release_config.json \
  --stage promote \
  --approval-file promote_approval.json \
  --output promote.yaml
az containerapp ingress traffic set \
  --name triadrank-ats \
  --resource-group rg-ats-system \
  --revision-weight triadrank-ats--<CANDIDATE_SUFFIX>=100 triadrank-ats--v111-12272341=0
```

Keep `Multiple` revision mode and `triadrank-ats--v111-12272341` active (at `0%` weight) during the rollback bake window. Only deactivate old revisions and retire legacy `HF_TOKEN`/`CHECKPOINT_REPO_*` secrets after sign-off.

## 6. Instant Rollback

Rollback intentionally does **not** require a candidate approval file:

```bash
python deploy/azure/render_and_validate.py render \
  --config release_config.json \
  --stage rollback \
  --output rollback.yaml
az containerapp ingress traffic set \
  --name triadrank-ats \
  --resource-group rg-ats-system \
  --revision-weight triadrank-ats--v111-12272341=100 triadrank-ats--<CANDIDATE_SUFFIX>=0
```

Confirm baseline health:

```bash
PROD_FQDN=$(az containerapp show --name triadrank-ats --resource-group rg-ats-system \
  --query properties.configuration.ingress.fqdn -o tsv)
curl -sfS "https://${PROD_FQDN}/health"
```

When rolling back between two `v2.0.x` revisions later, pin both the previous revision name and its matching Azure Files asset bundle / `expected-skill-db-sha256` secret version (or use versioned asset subdirectories per release so rollbacks never mix incompatible `skill_db.json` and checkpoints).

## 7. Honest Limitations

- **No live Azure validation or deployment performed**: Azure CLI was not executed against `rg-ats-system` / `triadrank-ats`, and no Key Vault secrets, ACR repos, or Azure Files shares were created or read.
- **No Docker daemon execution here**: Container image build, SMB mount behavior, and startup script execution against a live Azure Files share must be verified in staging before approval.
- **Startup symlink workaround**: Because `models/extractor.py` defaults to `/app/data/skill_db.json` with no env var override, the startup wrapper creates a symlink from `/mnt/triadrank-data/skill_db.json`. A future small backend improvement (out of scope here) is adding `SKILL_DB_PATH` support in `models/extractor.py` to remove the symlink step.
- **Direct browser CORS + API key boundary**: Allowing explicit Vercel HTTPS origins enables direct multipart `POST /rank/pdf`, but browser callers must still satisfy `Authorization: Bearer <TRIADRANK_API_KEY>` in `production` mode. Use ephemeral/user-supplied keys or a backend proxy if the Vercel frontend is publicly accessible.
- **Legacy `v1.1.1` rollback dependency**: Rolling back to `triadrank-ats--v111-12272341` requires preserving its revision snapshot, existing `HF_TOKEN`/`CHECKPOINT_REPO_*` secrets, and pull access to `kamida777/ats_system:v1.1.1` until the bake window ends.
- **Registry approval pending**: `docs/phase4/model_registry.json` remains `pending_human_review`; this tooling does not bypass the Phase 5 release gate.
