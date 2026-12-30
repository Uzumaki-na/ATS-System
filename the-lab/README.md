# The Lab — TriadRank ATS v2.0.0 Frontend

Next.js 16 (App Router) showcase and interactive sandbox for the **TriadRank** three-tier resume scoring pipeline (`Extractor` → `Category Encoder` → `Cross-Encoder`). Styled with `Crimson Pro` and `IBM Plex Mono`.

## Routes

- `/` — Pipeline overview and illustrative weighted score breakdown
- `/sandbox` — Interactive PDF resume upload & scoring (dynamic `/capabilities` limits, in-memory Bearer auth, retry/cancel, upload progress)
- `/results` — In-memory ranking table, side-by-side compare, scoring lab, evidence excerpts, and reliability panel (clears on reload; never persisted to browser storage)
- `/performance` — Live aggregate `/runtime/stats` telemetry and saved Phase 4 CPU benchmark artifact
- `/methodology` — Architecture, scoring equations, calibration notes, and limitations

## Local Development

```bash
npm ci
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). By default, `/api/*` requests stream through the Node.js Route Handler at [`app/api/[...path]/route.ts`](app/api/[...path]/route.ts) to `BACKEND_URL` (default `http://127.0.0.1:8000` locally only).

## Environment Variables

See [`.env.example`](.env.example). Never place API keys or secrets in `NEXT_PUBLIC_*` variables.

| Variable | Scope | Purpose |
| :--- | :--- | :--- |
| `BACKEND_URL` | Server-only | Fixed origin for `/api/*` proxy. **Fail-closed in Vercel/production**: must be set to an exact `https://` origin (no `localhost`/loopback, path, query, hash, or credentials). |
| `TRIADRANK_ENV` | Server-only | Optional; `production`/`prod` enforces strict HTTPS `BACKEND_URL` even outside Vercel. |
| `NEXT_PUBLIC_UPLOAD_ORIGIN` | Public (opt-in) | Optional exact trusted `https://` backend origin for direct browser `POST /rank/pdf` uploads (bypasses Vercel's 4.5 MB Function cap). Unset keeps same-origin `/api/rank/pdf`. Invalid values fail closed. |
| `MAX_PROXY_BODY_BYTES` | Server-only | Optional proxy body ceiling (default `28 MiB`, hard cap `64 MiB`; auto-clamped to `4.0 MiB` on Vercel). |
| `PROXY_RANK_TIMEOUT_MS` | Server-only | Optional ranking proxy timeout in ms (default `180000`). |

## Vercel Deployment (`triadrank`, root `the-lab`)

Vercel Functions cap request bodies at **4.5 MB**. Without `NEXT_PUBLIC_UPLOAD_ORIGIN`, the frontend enforces a conservative `3.5 MiB` safe batch cap (`4.0 MiB` raw proxy cap) with an actionable notice. To enable full `25 MiB` PDF batches on Vercel, set `NEXT_PUBLIC_UPLOAD_ORIGIN` to your HTTPS Azure API origin and configure explicit `TRIADRANK_CORS_ORIGINS` on the backend.

See [`../docs/phase5/vercel.md`](../docs/phase5/vercel.md) for the full Vercel deployment, CORS, security, and verification runbook.

## Scripts & Verification

```bash
npm run lint          # ESLint (use npx eslint --max-warnings=0 for strict check)
npm run typecheck     # tsc --noEmit
npm test              # Vitest unit/contract tests
npm run build         # Next.js production build (supports NEXT_DIST_DIR for isolated builds)
npm run test:e2e      # Playwright E2E suite (supports PLAYWRIGHT_BASE_URL / PLAYWRIGHT_USE_START=1)
```
