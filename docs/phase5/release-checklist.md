# TriadRank ATS v2.0.0 — Release Checklist

> Release baseline: `VERSION` (`2.0.0`) vs `3012968` (`v1.1.1`).
> **Current release gate status: BLOCKED (pending human approval & Docker/Linux verification).**
> Never push a production container image or deploy until every item below is checked.

## 1. Repository Hygiene & Exclusions

- [x] Root `VERSION` equals `2.0.0` with LF ending (no CRLF).
- [x] `.gitattributes` enforces LF across source, configs, workflows, docs, and JSON evidence artifacts; binaries marked `binary`.
- [x] `.gitignore` excludes `.claude/`, `DEPLOYGUIDE.md`, `.env`, `.env.*` (except `.env.example`), `.vercel/`, `hf-cache/`, `checkpoints/`, `datasets/`, `data/skill_db.json`, `mlflow.db`, `mlruns/`, `reports/`, `*.pt`/`*.safetensors`/`*.onnx`/`*.bin`/`*.sqlite*`, and local test/build caches while keeping `the-lab/lib/` tracked.
- [x] User files preserved untouched on disk (`.claude/`, `DEPLOYGUIDE.md`, `.env`, local datasets/checkpoints).
- [x] Zero unintended binary/model/cache files in tracked or candidate untracked release files.
- [ ] Optional cleanup (outside release-cleanup ownership): scrub Windows user path at `docs/phase3/README.md:59` and replace local temp venv paths in phase docs/scripts with generic Python 3.11 instructions before tagging.
- [ ] Confirm CRLF working-copy files normalize cleanly to LF on commit (per `.gitattributes`).

## 2. Secret, PII & Artifact Audit

- [x] Zero `hf_*`, GitHub, OpenAI/`sk-*`, AWS, Azure Storage, or PEM private key literals in 155 intended release files.
- [x] Zero tracked `.env`, `.vercel/`, `.claude/`, `DEPLOYGUIDE.md`, `checkpoints/`, `datasets/`, `data/skill_db.json`, or `*.pt`/`*.pdf`/`*.csv`/`*.db` files.
- [ ] Reviewer spot-check of synthetic test fixtures flagged by automated regex scan (no real consumer email domains or credentials found; verify dummy strings before public release):
  - Email-shaped strings: `benchmarks/phase2/synthetic_benchmark.json`, `scripts/phase5_quality/mitigation.py`, `scripts/phase5_quality/probes_v2.py`, and backend test files.
  - Phone-shaped strings: `tests/backend/test_phase2_counterfactuals.py` (non-555 synthetic), `tests/backend/test_phase3_evidence.py`, `tests/backend/test_ranking_contract.py`.
  - Dummy Bearer literals: `scripts/phase5/smoke_check.py`, `tests/backend/test_phase5_release.py`, `the-lab/tests/unit/proxy.test.ts`.
- [ ] Verify `docs/phase5/quality_results.json` (221 KB) and `docs/phase5/quality_v2_results.json` (382 KB) are intentionally committed as synthetic evidence artifacts (`contains_private_data: false`).

## 3. Clean-Clone CI Verification (`.github/workflows/ci.yml`)

- [x] `permissions: contents: read` and `persist-credentials: false` on all checkouts.
- [x] `ranking` job runs Python 3.11 `compileall` and offline `pytest -m "not model"` including `test_phase5_release*.py` (`test_phase5_release.py` and `test_phase5_release_docker.py`) and `test_phase5_quality*.py`.
- [x] `docker-smoke` job builds `BUILD_PROFILE=synthetic-smoke`, `INSTALL_GLINER=0`, `BAKE_MODELS=0`, `load: true`, `push: false`, `provenance: false` and runs hardened `--network none --read-only --cap-drop ALL --security-opt no-new-privileges:true` smoke check.
- [x] `web` job runs Node 24 `npm ci`, `npm run lint -- --max-warnings=0`, `npm run typecheck`, `npm test`, `npm run build`, and deterministic Playwright offline specs (`ranking-contract.spec.ts`, `phase3-evidence.spec.ts`, `phase4-performance.spec.ts`, `phase5-frontend.spec.ts`).
- [ ] Confirm all three `ci.yml` jobs pass on GitHub Actions Linux runners after committing the release files.

## 4. Trusted Release Gate (`.github/workflows/release.yml`)

- [x] Triggered ONLY by `workflow_dispatch` (no `pull_request`, no `push`, no `ubuntu-latest`).
- [x] Job-level `if:` rejects untrusted refs, `confirm_release != 'YES'`, and `require_human_approval != true` **before** allocating the self-hosted Linux runner or entering `production` environment.
- [x] Validates `TRIADRANK_RELEASE_ASSETS_DIR` / `TRIADRANK_RELEASE_HF_CACHE_DIR` are absolute POSIX paths without `:`, newlines, or `..`, strictly outside `$GITHUB_WORKSPACE`.
- [x] Unused secrets (`HF_TOKEN`, `CHECKPOINT_REPO_CROSS`, `CHECKPOINT_REPO_CATEGORY`) removed.
- [x] Pre-build cleanup removes staged private files before `docker build`; `if: always()` cleans up remaining staged/temp files.
- [x] `push: false`, `load: true`, `provenance: false`; smoke check includes `--check-pdf` inside `--network none --read-only --cap-drop ALL --security-opt no-new-privileges:true` container with read-only mounts and Bearer auth.
- [ ] Confirm Linux host permissions on `TRIADRANK_RELEASE_ASSETS_DIR` (`0755` dirs, `0444`/`0644` files) so non-root `appuser` can read mounted assets.
- [ ] Confirm `wheels/en_core_web_sm-3.7.1-py3-none-any.whl` is preprovisioned if the self-hosted runner is strictly air-gapped.
- [ ] Run `release.yml` on the protected `[self-hosted, linux, x64, triadrank-release]` runner after human approval is recorded.

## 5. Strict Evidence & Human Approval (**BLOCKING**)

- [ ] **Human quality adjudication completed** (do NOT substitute synthetic benchmarks in `docs/phase2/results.json`, `docs/phase5/quality_report.md`, or `docs/phase5/quality_v2_report.md`).
- [ ] `docs/phase4/model_registry.json` updated to `approval_status: "approved_human"` with non-bot `approved_by`, fresh timezone-aware `approved_at_utc`, and digest-verified human evidence artifact.
- [ ] `python -m scripts.phase4.registry validate --manifest docs/phase4/model_registry.json --require-human-approval` exits `0`.
- [ ] `python -m scripts.phase4.release_gate --require-human-evidence --require-human-approval` exits `0` (including `docs/phase4/load_test.json`).
- [ ] Real model integration suite (`pytest -q -m model tests/backend`) passes with zero skips (`release_assets.py check-junit-no-skips --min-passed 1`).
- [ ] Decision recorded on `candidate_v2` (remains **opt-in / not promoted** per `docs/phase5/quality_v2_report.md`).

## 6. Operational Runbooks & Deployment Sign-off

- [ ] [`CHANGELOG.md`](../../CHANGELOG.md) reviewed for `2.0.0` accuracy.
- [ ] [`docs/phase5/deployment.md`](deployment.md) reviewed (runtime, provisioning, auth, rollback).
- [ ] Companion [`docs/phase5/docker-validation.md`](docker-validation.md) completed on a host with Docker daemon.
- [ ] Companion [`docs/phase5/azure.md`](azure.md) verified (Container Apps secrets, read-only assets, ingress limits, auth fail-closed, rollback digest).
- [ ] Companion [`docs/phase5/vercel.md`](vercel.md) verified (`BACKEND_URL`, streaming proxy limits, zero persisted secrets/PII).
- [ ] Previous immutable image digest, `model_registry.json`, `config.yaml`, and `EXPECTED_SKILL_DB_SHA256` recorded for rollback per [`deployment.md` §7](deployment.md#7-rollback-runbook--rehearsal).
- [ ] Human release approver signs off before tagging `v2.0.0`, pushing any image, or deploying to production.
