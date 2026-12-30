# TriadRank ATS v2.0.0 — Vercel Deployment & Security Runbook

> Project: `triadrank` · Root Directory: `the-lab` · Scope: `the-lab/` source, tests, and `docs/phase5/vercel.md`.
> No `.vercel` files modified, no remote env pulled, no commits/pushes/deploys performed during prep.

## 1. Why Direct Upload Exists (Vercel 4.5 MB Limit)

The local streaming App Router proxy (`the-lab/app/api/[...path]/route.ts` backed by `the-lab/lib/proxy.ts`) handles 12 MiB–28 MiB multipart uploads on self-hosted Node.js servers. However, **Vercel Functions enforce a 4.5 MB (decimal) request body limit** on standard deployments.

TriadRank v2.0.0 handles this with two explicit modes:

| Mode | When active | `POST /rank/pdf` route | Other `/api/*` routes | Effective batch cap |
| :--- | :--- | :--- | :--- | :--- |
| **Same-origin proxy (default locally)** | `NEXT_PUBLIC_UPLOAD_ORIGIN` unset/empty, non-Vercel | `/api/rank/pdf` (XHR with byte progress) | `/api/*` streaming proxy | `capabilities.max_batch_bytes` (default `25 MiB`) |
| **Vercel proxy fallback** | `NEXT_PUBLIC_UPLOAD_ORIGIN` unset/empty, `VERCEL=1` | `/api/rank/pdf` (clamped safe proxy) | `/api/*` streaming proxy | **`3.5 MiB` batch** (`4.0 MiB` raw proxy cap, below 4.5 MB) |
| **Direct HTTPS upload (opt-in)** | `NEXT_PUBLIC_UPLOAD_ORIGIN=https://<api-origin>` | `${origin}/rank/pdf` (`fetch`, no redirects) | `/api/*` streaming proxy (small JSON) | `capabilities.max_batch_bytes` (default `25 MiB`) |
| **Invalid config (fail closed)** | `NEXT_PUBLIC_UPLOAD_ORIGIN` malformed / unsafe | **Blocked** (never falls back silently) | `/api/*` streaming proxy | Uploads disabled until fixed |

> Note: Vercel also offers an opt-in Pro/Enterprise beta (`VERCEL_SUPPORT_LARGE_REQUEST_BODY=1` up to 20 MiB with Fluid Compute + 4 GB memory), which still does not cover Hobby plans or the backend's 25 MiB + multipart overhead default (28 MiB). Direct HTTPS upload via `NEXT_PUBLIC_UPLOAD_ORIGIN` works across all Vercel plans without routing raw PDFs through a serverless function.

## 2. Environment Variables (Vercel Project `triadrank`)

Configure in **Vercel Project Settings → Environment Variables** (Production & Preview). Never put secrets or `TRIADRANK_API_KEY` in `NEXT_PUBLIC_*`.

| Variable | Required | Public / Secret | Value & Rules |
| :--- | :--- | :--- | :--- |
| `BACKEND_URL` | **Yes** | Server-only | Exact trusted `https://` origin of your Azure API (e.g. `https://<app>.azurecontainerapps.io`). **Fail-closed on Vercel (`VERCEL=1` / `VERCEL_ENV`) and `TRIADRANK_ENV=production`**: missing/blank, `http:`, `localhost`/`127.0.0.1`/`::1`, paths, queries, fragments, and embedded credentials are rejected with HTTP `500 proxy_config_error`. |
| `TRIADRANK_ENV` | Recommended | Server-only | `production` (matches backend policy and enforces strict HTTPS `BACKEND_URL` even outside Vercel). |
| `NEXT_PUBLIC_UPLOAD_ORIGIN` | Optional (needed for >3.5 MiB PDFs) | Public URL (non-secret) | Exact trusted `https://` origin of your Azure API (same origin as `BACKEND_URL`). Must be exact origin only: rejects `http:`, wildcards (`*`), paths, queries, fragments, credentials, control chars, and loopback/localhost hosts. |
| `MAX_PROXY_BODY_BYTES` | Optional | Server-only | Ignored above `4.0 MiB` when `VERCEL=1`. |
| `PROXY_RANK_TIMEOUT_MS` | Optional | Server-only | Default `180000` (ms), range `1000..300000`. Matches `maxDuration = 300` on `app/api/[...path]/route.ts` (Vercel Fluid Compute default/max on Hobby; up to 800s on Pro). |

`NEXT_PUBLIC_VERCEL_PLATFORM` is injected automatically at build time in `the-lab/next.config.ts` as a non-secret `"1"` / `"0"` boolean from `process.env.VERCEL === "1"`.

## 3. Required Backend CORS Configuration (Direct Upload Mode)

When `NEXT_PUBLIC_UPLOAD_ORIGIN` is enabled on Vercel, the browser sends `POST ${origin}/rank/pdf` cross-origin directly to the Azure API. The backend (`api/security.py`) already implements exact-origin CORS with `allow_credentials=False`.

Set on the Azure API container/service:

```env
TRIADRANK_ENV=production
TRIADRANK_API_KEY=<strong-random-bearer-token>
TRIADRANK_CORS_ORIGINS=https://<your-production-triadrank-domain>
```

Multiple exact origins (e.g. custom domain + specific preview domain) can be comma-separated — **never use `*`** (production strips wildcards automatically in `api/security.py`):

- `allow_credentials`: `False` (frontend sends `credentials: "omit"`, never cookies)
- `allow_methods`: `["GET", "POST", "OPTIONS"]`
- `allow_headers`: `["Authorization", "Content-Type"]`
- `expose_headers`: `["Retry-After", "X-Error-Code", "X-Request-ID", "WWW-Authenticate"]`
- `OPTIONS` preflight bypasses Bearer auth and rate limiting on the backend.

## 4. Security & Privacy Guarantees

- **Exact HTTPS origin pinning**: `resolveDirectUploadOrigin()` (`the-lab/lib/upload.ts`) enforces `https:` only, exact origin (no path/query/hash/credentials/wildcard/control chars), and rejects loopback hosts. `buildDirectUploadUrl()` asserts the resolved URL stays on `${origin}/rank/pdf`.
- **No untrusted redirects**:
  - Direct browser uploads use `fetch()` (NOT `XMLHttpRequest`, which follows HTTP redirects automatically) with `redirect: "error"`, `credentials: "omit"`, `mode: "cors"`, `referrerPolicy: "no-referrer"`, and `cache: "no-store"`. Any 3xx response fails immediately without sending the body or `Authorization` header to a redirect target.
  - Server-side proxy (`the-lab/app/api/[...path]/route.ts`) uses `redirect: "manual"` and converts any upstream `3xx` into `502 upstream_redirect_blocked` (never forwards `Location`).
- **Strict Bearer handling**:
  - Held strictly in React memory (`the-lab/components/app-state.tsx`). Never stored in `localStorage`, `sessionStorage`, cookies, logs, or `NEXT_PUBLIC_*`.
  - Validated with `isValidBearerToken()` (`^[A-Za-z0-9._~+/=-]+$`, no control chars/whitespace) before attaching `Authorization: Bearer <token>` on client requests, Settings Apply, and the server proxy.
- **No implicit public key & no secrets bundled**: `BACKEND_URL` and `TRIADRANK_API_KEY` are never imported or referenced in client components.
- **In-memory evidence privacy**: Raw JDs, resumes, candidate evidence excerpts, and ranking runs stay strictly in memory and clear on page reload.
- **Vercel-safe `maxDuration`**: `export const maxDuration = 300;` matches Vercel Fluid Compute default & Hobby max (`300s`).

## 5. Dependencies & Production Audit

- `next` and `eslint-config-next`: upgraded from `16.2.10` → `16.5.3` (resolves critical Next.js advisories plus transitive `postcss` and `sharp` findings).
- `shadcn`: moved from `dependencies` to `devDependencies` (only used at build time via `@import "shadcn/tailwind.css";` in `app/globals.css`) and upgraded `4.13.0` → `4.24.1` (removes `@modelcontextprotocol/sdk`, `@hono/node-server`, `hono`, `ts-morph`, `zod`, `cross-spawn`, `proxy-addr`, etc. from production dependencies).

## 6. Verification & Honest Limitations

*(To be updated with exact run outputs after isolated build/audit/test verification completes.)*

### Limitations
- **Live dev server on port 3000**: `the-lab/node_modules` on disk is intentionally left undisturbed so the running `next dev` server (port `3000`) and `uvicorn` server (port `8000`) are not disrupted. After stopping the dev server, run `npm ci` inside `the-lab/` to sync local `node_modules` with the updated `package-lock.json`.
- **Direct upload byte-level progress**: Because browsers do not expose upload byte-progress events on `fetch()` request bodies and `XMLHttpRequest` automatically follows redirects, direct HTTPS uploads intentionally show an honest indeterminate progress bar (`Uploading <size> directly over HTTPS...`) to guarantee redirects are blocked before Bearer/body forwarding.
- **Dynamic Vercel preview URLs**: Backend `TRIADRANK_CORS_ORIGINS` requires exact origins (no wildcards in production), so each preview domain using direct upload must be explicitly listed or tested with the 3.5 MiB proxy fallback.
- **Backend per-worker rate limits**: Rate-limit buckets on the FastAPI backend remain in-memory per process; multi-replica production deployments should enforce shared quotas at an upstream gateway/reverse proxy.
- **Not deployed**: No Vercel deploy, remote env pull, git commit, or push was executed.
