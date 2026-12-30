# Changelog

All notable changes to TriadRank ATS are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - 2026-12-30

Major hardening, release-engineering, evidence, performance, and frontend
architecture release compared to `3012968` (`v1.1.1`).

> **Release approval status:** `docs/phase4/model_registry.json` currently
> records `approval_status: "pending_human_review"` with synthetic and measured
> evidence only (`is_human_judgment: false`). Trusted release gates fail closed
> until human adjudication and approval are recorded. No production image push
> or deployment is authorized by this changelog.

### Added
- **Single version source of truth:** root `VERSION` (`2.0.0`) read by
  `api/version.py` and exposed on `GET /` and `GET /capabilities`.
- **Cross-platform EOL reproducibility:** `.gitattributes` enforces LF line
  endings for code, configs, workflows, docs, and JSON evidence artifacts while
  marking binary weights, PDFs, archives, and databases as `binary`.
- **API hardening & observability (`api/`):**
  - Public `GET /capabilities` reporting version, upload/JD caps, and
    `auth_required` (`Cache-Control: no-store`).
  - `api/security.py` with fail-closed production Bearer auth
    (`TRIADRANK_ENV=production` returns `503 auth_not_configured` when
    `TRIADRANK_API_KEY` is unset; `401` on invalid/missing token),
    `BodySizeLimitMiddleware` (aggregate byte caps enforced before parsing),
    explicit CORS allowlist resolution, `SecurityHeadersMiddleware`, and
    `SecretRedactionFilter`.
  - `api/rate_limit.py` bounded sliding-window rate limiter with trusted-proxy
    IP resolution (`TRUSTED_PROXIES`).
  - `api/concurrency.py` bounded admission queue with retryable `503` overload
    responses and `GET /runtime/stats`.
  - `api/observability.py` optional OpenTelemetry hooks (`OTEL_EXPORTER_MODE=none`
    by default; `requirements-observability.txt`).
  - Aggregate diagnostics endpoints: `GET /diagnostics/phase2` and
    `GET /diagnostics/phase4`.
- **Evidence, scoring & model registry (`pipeline/`):**
  - `pipeline/scoring.py` shared scoring breakdown across API, CLI, and evals
    (`weighted`, experimental `coverage`, and `legacy` modes).
  - `pipeline/evidence.py` structured JD-requirement, matched/unmatched skill,
    and snippet evidence.
  - `pipeline/registry.py` versioned model registry manifest with config
    fingerprinting, `lf_normalized` SHA-256 verification, and fail-closed human
    approval checks.
- **Reproducible Python 3.11 dependency & CI files:**
  - `requirements-prod.lock.txt`, `requirements-ci.txt` (`-c requirements-prod.txt`),
    and `requirements-observability.txt`.
  - `.github/workflows/ci.yml` (`ranking`, `docker-smoke`, and `web` jobs on
    clean checkouts, `contents: read`, `persist-credentials: false`, no push).
  - `.github/workflows/release.yml` (`workflow_dispatch` only, job-level
    trusted-ref & approval `if:` gate before allocating self-hosted Linux runner,
    protected `production` environment, zero unused secrets, staged asset
    verification, zero-skip model tests, production image smoke incl.
    `--check-pdf`, no push).
- **Release & evaluation tooling (`scripts/phase2/`, `scripts/phase4/`, `scripts/phase5/`, `scripts/phase5_capacity/`, `scripts/phase5_quality/`):**
  - `scripts/phase5/release_assets.py` (dispatch validation, safe staging &
    rollback, JUnit zero-skip gate), `verify_assets.py`, and stdlib
    `smoke_check.py` (incl. synthetic PDF `/rank/pdf` verification).
  - Synthetic Phase 2 benchmark suite (`benchmarks/phase2/`), Phase 4 CPU
    profiling / load-test / release gate, Phase 5 bounded local capacity check,
    and Phase 5 offline quality v1/v2 evaluation suites (`candidate_v2` kept
    opt-in and **not promoted**).
- **Frontend (`the-lab/`):**
  - Streaming App Router API proxy at `the-lab/app/api/[...path]/route.ts` and
    `the-lab/lib/proxy.ts` replacing Next.js `rewrites()` (fixes ~10 MiB
    truncation, adds SSRF-safe origin validation, strict route/method allowlist,
    bounded streaming byte cap, and safe header allowlist).
  - `the-lab/lib/contracts.ts`, `the-lab/lib/evidence.ts`, `/performance` route,
    in-memory API key / run / activity-log state (`components/app-state.tsx`),
    settings dialog, score breakdown, candidate compare, JD requirements,
    reliability panel, upload issue diagnostics, and `<VersionBadge />`.
- **Tests:** added offline backend suites (`test_phase2_*`, `test_phase3_evidence`,
  `test_phase4*`, `test_phase5_api`, `test_phase5_capacity`,
  `test_phase5_quality*`, `test_phase5_release`, `test_phase5_release_docker`,
  `test_ranking_contract`, `test_upload_contract`) and frontend unit/E2E suites
  (`contracts`, `evidence`, `performance`, `proxy`, `phase3-evidence`,
  `phase4-performance`, `phase5-frontend`, `ranking-contract`).
- **Operational documentation:** `docs/phase2/`–`docs/phase5/` reports,
  [`docs/phase5/deployment.md`](docs/phase5/deployment.md), and
  [`docs/phase5/release-checklist.md`](docs/phase5/release-checklist.md) (with
  companion runbooks [`docker-validation.md`](docs/phase5/docker-validation.md),
  [`azure.md`](docs/phase5/azure.md), and [`vercel.md`](docs/phase5/vercel.md)
  prepared separately).

### Changed
- **Docker & Compose hardening:** multi-stage Python 3.11 CPU `Dockerfile`
  preserves `/app/VERSION` verbatim (records build metadata in `/app/BUILD_INFO`),
  sets `INSTALL_GLINER=0` and `BAKE_MODELS=0` defaults, runs as non-root
  `appuser`, fails the build if `data/skill_db.json` or `checkpoints/**/*.pt`
  are present in the image, and defaults to `TRIADRANK_ENV=production` with
  offline HF flags. `docker-compose.yml` uses explicit `:ro` bind mounts with
  `create_host_path: false`, loopback `127.0.0.1:8000` bind, `read_only: true`,
  `tmpfs /tmp`, `no-new-privileges:true`, and `cap_drop: [ALL]`.
- **`scripts/build_skill_db.py`:** removed implicit `skillNer` dependency;
  requires `--input-json` + `--expected-sha256` (or `--verify-only`) and guards
  `--curated-only` against overwriting default `data/skill_db.json`.
- **`.gitignore` & `.dockerignore`:** hardened to exclude `.claude/`,
  `DEPLOYGUIDE.md`, `.env.*` (except `.env.example`), `.vercel/`, `hf-cache/`,
  private data/weights, local DBs, build caches, and test artifacts while
  preserving all local user files and `the-lab/lib/`.
- **Frontend state & A11y:** removed `sessionStorage["sandbox_results"]`
  persistence, removed obsolete `the-lab/components/score-radar.tsx`, replaced
  hardcoded UI version strings with `<VersionBadge />`, and resolved
  accessibility/mobile-overflow issues across `/sandbox`, `/results`, and
  `/methodology`.

### Security
- Enforced job-level `if:` trusted-ref and approval checks in
  `.github/workflows/release.yml` **before** allocating the self-hosted runner
  or entering the `production` GitHub Environment.
- Added `:` and `..` and in-workspace path rejection for `TRIADRANK_RELEASE_ASSETS_DIR`
  and `TRIADRANK_RELEASE_HF_CACHE_DIR` in `release.yml`.
- Enabled `persist-credentials: false` across all `actions/checkout@v4` steps
  and `provenance: false` plus read-only/dropped-cap container smoke execution
  in `ci.yml`.
- Extended `release.yml` production Docker smoke with `--check-pdf` to verify
  authenticated synthetic `/rank/pdf` ranking inside the read-only container.

### Known Limitations
- **Human approval not recorded:** `docs/phase4/model_registry.json` remains
  `pending_human_review`; trusted release gates intentionally fail closed.
- **Quality v2 opt-in only:** `docs/phase5/quality_v2_report.md` is synthetic
  and unpromoted (`promotion_approved: false`); CrossEncoder `Good Fit`
  precision/recall limitations remain unmitigated.
- **Local Docker unavailable during prep:** container image builds/runs are
  verified statically and via Python/offline checks here; execute full Docker
  validation on a Linux/Docker runner per `docs/phase5/docker-validation.md`.
- **In-memory rate limiting:** `BoundedRateLimiter` tracks quotas per process;
  use ingress/gateway limits for multi-worker or multi-replica deployments.
- **Historical Phase 2–4 artifacts preserved verbatim:** `docs/phase2/results.json`
  and `docs/phase4/{after,baseline,load_test,results}.json` were not rewritten.

## [1.1.1] - 2026-12-27 (`3012968`)
- Fixed Tier-3 extractor to merge categorized and `ner_skills` instead of
  dropping categorized skills.

## [1.1.0] - 2026-12-27 (`216eed4`)
- Audit cleanup, bug fixes, zero-leakage retrain, and verified benchmarks.
