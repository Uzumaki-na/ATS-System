# Phase 5 Frontend Summary

Scope: `the-lab/` and `docs/phase5/frontend.md` only. No commits, publishing, deployment, real data, or edits to ports `3000` / `8000`.

## Changes Delivered

### 1. Safe Streaming API Proxy (fixes Next 16 ~10 MiB rewrite truncation)
- Replaced `rewrites()` with the Node.js streaming App Router handler at `the-lab/app/api/[...path]/route.ts` backed by `the-lab/lib/proxy.ts`.
- Enforces:
  - Fixed SSRF-safe backend origin via `BACKEND_URL` (`http:`/`https:` only, no embedded credentials, query, hash, or path prefix; `redirect: "manual"`).
  - Strict method + path allowlist (`GET`/`HEAD`: `health`, `capabilities`, `categories`, `categories/{id}/name`, `runtime/stats`, `diagnostics/phase2`, `diagnostics/phase4`; `POST`: `rank/pdf`, `rank`, `rank/single`, `extract`). Rejects traversal, control chars, and double-encoded path segments with `404`.
  - Bounded streaming body limit (`MAX_PROXY_BODY_BYTES` or `MAX_BATCH_BYTES + 3 MiB` overhead, default `28 MiB`, hard cap `64 MiB`), enforcing both `Content-Length` preflight rejection and chunk-by-chunk byte counting with immediate abort (`413 payload_too_large`).
  - Upstream timeout (`10s` reads, `180s` ranking configurable via `PROXY_RANK_TIMEOUT_MS`) and client-disconnect cancellation (`499` / `504` / `502`).
  - Safe header allowlist: forwards only well-formed `Authorization: Bearer <token>` and drops `Cookie`, `Host`, `Origin`, `Referer`, `X-Forwarded-For`, `X-Real-IP`, `Forwarded`.
  - Response hardening: preserves `Content-Type`, validated `Retry-After` (delta-seconds or HTTP-date), `X-Error-Code`, `X-Request-ID`, and `WWW-Authenticate`; forces `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`.
  - Optional `NEXT_DIST_DIR` support in `the-lab/next.config.ts` so isolated verification builds do not disturb a running dev server on `.next` / port `3000`.
  - Added `.next-*/**` to `the-lab/eslint.config.mjs` ignores.

### 2. Public `/capabilities` Contract & Dynamic Validation
- Matches backend public contract: `{ version: "2.0.0", max_pdf_files: 20, max_pdf_bytes: 10485760, max_batch_bytes: 26214400, max_job_description_chars: 30000, auth_required: boolean }`.
- `the-lab/lib/contracts.ts` validates `/capabilities`, `/rank/pdf`, `/runtime/stats`, and legacy session runs, and provides shared `countCodePoints()` (Unicode code-point count matching Python `len(str)`) and `validateBatchUpload()` (file count, `.pdf` extension, empty files, per-file `max_pdf_bytes`, aggregate **SUM** `max_batch_bytes`, JD length, and `auth_required`).
- `fetchCapabilities()` falls back honestly to defaults marked `"fallback"` with a visible warning when the endpoint is missing, unreachable, or drifted.

### 3. In-Memory Auth & Zero Persistence of Raw Evidence
- `the-lab/components/app-state.tsx` holds `apiKey`, `currentRun`, and sanitized operational `logs` strictly in React memory. Never writes to `sessionStorage`, `localStorage`, or cookies, and clears any legacy `sandbox_results` entry on save or reset.
- `the-lab/app/sandbox/page.tsx` no longer writes `sandbox_results`; `the-lab/app/results/page.tsx` reads `currentRun` from memory and only inspects pre-existing legacy `sandbox_results` read-only with a clear banner and removal action.
- In-memory Bearer token is passed through to `/categories`, `/rank/pdf`, `/runtime/stats`, `/diagnostics/phase4`, and `/diagnostics/phase2`.

### 4. UX, Retry/Cancel/Progress, Version Display, A11y & Mobile Polish
- **Sandbox** (`the-lab/app/sandbox/page.tsx`): dynamic limit counters, live batch size `<progress>` bar, per-file size badges highlighting oversized/empty/invalid files, `auth_required` banner with Settings shortcut, native `<progress>` upload/analysis indicator, `AbortController` **Cancel** button, actionable error alert with `formatApiErrorGuidance()`, request ID, **Retry** (honoring `Retry-After` countdown), **Open Settings** for `401`/`403`, and **Activity Log** button. Removed `"port 8000"` error text.
- **Version & Navigation**: replaced hardcoded `v1.0.1` UI labels in `app/page.tsx` and `app/methodology/page.tsx` metadata with `<VersionBadge />`; added `/performance` link to footer; navbar Settings and Activity Log controls are wired and keyboard/Escape accessible.
- **Copy & A11y Fixes**: fixed `"threely"` → `"three independently"` typo, nested `<main>` → `<article aria-labelledby="methodology-heading" min-w-0>`, and added an accessible top-level `<h1 id="methodology-heading">Methodology</h1>` matching the existing dashboard heading style on `app/methodology/page.tsx`; aligned `components/mobile-toc.tsx` section 7 label (`"7. Review and limitations"`) with `aria-expanded`/`aria-controls`; made `components/code-block.tsx` copy button keyboard/touch accessible; fixed mobile horizontal overflow on `/methodology` (was `470px` at `390x844`, now `<= 2px`).
- **Results** (`the-lab/app/results/page.tsx`): added in-memory status badge, Clear button, roving `tabIndex` + focus transfer for keyboard tab navigation.

### 5. Contract & Browser Tests
- Unit/contract suites (Vitest, `@` alias configured in `the-lab/vitest.config.ts`):
  - `the-lab/tests/unit/proxy.test.ts` (18 tests)
  - `the-lab/tests/unit/contracts.test.ts` (9 tests)
  - `the-lab/tests/unit/api.test.ts` (expanded to 19 tests)
- Offline Playwright suite: `the-lab/tests/e2e/phase5-frontend.spec.ts` (5 tests); updated `ranking-contract.spec.ts` for client-side navigation and zero storage persistence; mocked `/api/capabilities` in `phase3-evidence.spec.ts` and `phase4-performance.spec.ts`.
- Full-stack Playwright suite (`the-lab/tests/e2e/sandbox.spec.ts`):
  - Replaced stale `sessionStorage["sandbox_results"]` reads with observed `POST /api/rank/pdf` network responses + rendered table/Detail Modal consistency checks + zero browser persistence assertions (filtering only Next.js dev-server internal `__next_debug_channel:` keys).
  - Added an in-memory synthetic PDF full-stack exercise (`synthetic-backend-engineer.pdf`, zero real applicant data, zero external calls) covering live `/api/categories` (24 real categories, no dead mock names), `/api/rank/pdf` bounds, rendered UI parity, and reload clearing.
  - Kept the existing local dataset fixture case (`datasets/resume_pdfs/INFORMATION-TECHNOLOGY/10089434.pdf`) optional behind `existsSync(FIXTURE)` and unaccessed during review.
- `the-lab/playwright.config.ts`:
  - Replaced obsolete `rewrites()` proxy comments with the streaming App Router proxy (`app/api/[...path]/route.ts` + `lib/proxy.ts`).
  - Added `PLAYWRIGHT_BASE_URL`, `PLAYWRIGHT_SKIP_WEBSERVER`, and `PLAYWRIGHT_USE_START` env overrides so CI and isolated verification runs can target a production `next start` server without touching port `3000`.
- Navigation readiness across offline specs (`phase3-evidence`, `phase4-performance`, `phase5-frontend`, `ranking-contract`):
  - Switched `page.goto()` calls to `waitUntil: "domcontentloaded"` paired with deterministic hydration/UI readiness checks (`API v2.0.0 · Live limits` and controlled input value checks on `/sandbox`; visible accessible headings via `getByRole("heading")` per route on mobile overflow checks).
- `.github/workflows/ci.yml`:
  - Backend `ranking` job now runs `test_phase5_api.py`, `test_phase5_capacity.py`, `test_phase5_quality*.py` (covering both `test_phase5_quality.py` and `test_phase5_quality_v2.py`), and `test_phase5_release*.py` (`-m "not model"`, offline).
  - Frontend `web` job now includes `phase5-frontend.spec.ts` and runs Playwright with `PLAYWRIGHT_USE_START=1`, `BACKEND_URL=http://127.0.0.1:19999`, and `--retries=0` against the production build.

## Verification Results

- `npx eslint --max-warnings=0`: **PASS** (exit 0)
- `npm run typecheck` (`tsc --noEmit`): **PASS** (exit 0)
- `npm test` (Vitest): **PASS** — 6 files, 75/75 tests passed
- Isolated production build (`NEXT_DIST_DIR=.next-phase5-review npm run build`): **PASS** (exit 0; `.next-phase5-review` removed afterward, `tsconfig.json` and `next-env.d.ts` restored unchanged)
- Backend Phase 5 offline suite (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest -q -m "not model" tests/backend/test_phase5_api.py tests/backend/test_phase5_capacity.py tests/backend/test_phase5_quality.py tests/backend/test_phase5_release.py`): **PASS** — 63/63 passed (36.89s); `test_phase5_release.py` re-run after CI update: **17/17 passed**
- 12 MiB+ multipart streaming proxy check (earlier pass, isolated `next start` on port `3105` vs synthetic mock upstream on ephemeral port): **ALL 6 PASS**
  - `GET /api/capabilities` returns `200` with `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`
  - `503` forwards `Retry-After: 7`, `X-Error-Code`, `X-Request-ID`, drops `Set-Cookie`, enforces `no-store`
  - Allowlist blocks `/api/admin/secret` with `404 route_not_allowed`
  - `12,583,398` byte multipart upload streams intact with matching SHA-256, `Authorization: Bearer` forwarded, `Cookie`/`X-Forwarded-For`/`X-Real-IP` stripped
  - Oversized `Content-Length` (`30 MiB`) rejected with `413 payload_too_large`
  - Oversized chunked stream (`29 MiB`, no `Content-Length`) rejected with `413 payload_too_large`
- CI-like offline Playwright browser tests (`PLAYWRIGHT_USE_START=1 CI=1 BACKEND_URL=http://127.0.0.1:19999 npx playwright test --retries=0 --timeout=45000 ranking-contract.spec.ts phase3-evidence.spec.ts phase4-performance.spec.ts phase5-frontend.spec.ts` on port `3108`): **PASS — 12/12 passed in one pass (50.5s, 0 retries)**.
- Synthetic PDF full-stack E2E (`sandbox.spec.ts -g "synthetic PDF resume"` against healthy loopback `http://127.0.0.1:3000` → `:8000`, zero external calls): **PASS — 1/1 passed (8.2s)**.
- Follow-up verification (after CI quality glob + `/methodology` `<h1>`):
  - Targeted ESLint (`eslint --max-warnings=0 app/methodology/page.tsx tests/e2e/phase5-frontend.spec.ts`): **PASS** (exit 0)
  - `npm run typecheck` (`tsc --noEmit`): **PASS** (exit 0)
  - Isolated production build (`NEXT_DIST_DIR=.next-phase5-tiny`) + offline `phase5-frontend.spec.ts` (`PLAYWRIGHT_USE_START=1`, port `3109`, `BACKEND_URL=http://127.0.0.1:19999`, `--retries=0`): **PASS — 5/5 passed (19.8s)**; `.next-phase5-tiny` removed and `tsconfig.json`/`next-env.d.ts` restored.
  - CI YAML + glob expansion check: **PASS** — `tests/backend/test_phase5_quality*.py` selects both `test_phase5_quality.py` and `test_phase5_quality_v2.py`; `tests/backend/test_phase5_release*.py` selects `test_phase5_release.py`.
  - Backend `pytest -q -m "not model"` on expanded `test_phase5_quality*.py` + `test_phase5_release*.py` *(historical pre-fix run, superseded below)*: `test_phase5_quality.py` **13/13 PASS**, `test_phase5_release.py` **17/17 PASS**, `test_phase5_quality_v2.py` **7 passed / 3 failed** (superseded; see final combined verification below).
- Final combined offline backend CI verification (after concurrent workers finished; `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2`, `$env:TEMP\triadrank-phase1-py311\Scripts\python.exe`, globs from `.github/workflows/ci.yml` expanded via Python on Windows to 17 files):
  - `python -m compileall -q api data models pipeline scripts run.py`: **PASS** (exit 0)
  - `python -m pytest -q -m "not model"` (all 17 selected files incl. `test_phase5_api.py`, `test_phase5_capacity.py`, `test_phase5_quality.py`, `test_phase5_quality_v2.py`, `test_phase5_release.py`): **PASS** — **289 passed, 1 skipped, 1 deselected, 2 warnings in 58.18s** (`test_phase5_quality_v2.py`: **10/10 PASS**; `test_phase5_quality.py`: **13/13 PASS**; `test_phase5_release.py`: **17/17 PASS**; `test_phase5_api.py`: **22/22 PASS**; `test_phase5_capacity.py`: **11/11 PASS**).
  - Environment caveat: `$env:TEMP\triadrank-ci-oxkc9r9h\venv` was missing `uvicorn` (listed in `requirements-ci.txt`), so `$env:TEMP\triadrank-phase1-py311\Scripts\python.exe` was used; it satisfies all `requirements-ci.txt` version constraints and also has `opentelemetry-api==1.46.2` installed (not in `requirements-ci.txt`).
- Ports `3000` and `8000` were not modified or restarted.

## Known Gaps
- **Optional private fixture E2E (`sandbox.spec.ts` IT sysadmin test)**: kept optional behind `existsSync(FIXTURE)` and intentionally not executed during review to avoid accessing private fixture data.
- **Unisolated Windows `next start` wrapper stall**: one earlier run launched via a `cmd.exe` background wrapper on port `3107` stalled before completing test 1; running via Playwright's native `webServer` (`PLAYWRIGHT_USE_START=1` on port `3108`) completed 12/12 in 50.5s, though `phase3-evidence.spec.ts` test 2 still took 15.1s on Windows loopback.
- **v2 quality tests (resolved — historical 7/10 superseded)**: an earlier run of `tests/backend/test_phase5_quality_v2.py` recorded 7 passed / 3 failed (`test_jd_guided_extraction_is_general_and_rejects_prose_filler`, `test_compound_skill_overlap_suppressed_generically`, `test_negation_evaluation_separates_extraction_coverage_from_negation_accuracy`). Following the v2 compound-skill fixes, the final combined offline CI verification passed **10/10** in `test_phase5_quality_v2.py` (**289 passed, 1 skipped, 1 deselected** overall).
- **CI `test_phase5_quality.py` artifact dependency**: `tests/backend/test_phase5_quality.py` reads `docs/phase2/results.json` (`contains_private_data: false`), which is currently untracked in this working tree and must be committed alongside the test file for CI checkouts.
- **Historical model note**: `the-lab/app/methodology/page.tsx` retains the historical `"v1.0.1 cross-encoder"` training calibration sentence while page/API version badges dynamically reflect `/capabilities`.
- **Client refresh clears results**: by design, in-memory runs do not survive full page reloads so raw JDs and evidence are never persisted in browser storage.
