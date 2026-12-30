# Phase 5 Backend API Contract & Hardening

## Version & Capabilities

- **Single source of truth:** `api/version.py` reads the repository root `VERSION` file (`2.0.0`) with fallback `"2.0.0"` on missing/invalid content.
- **`GET /capabilities`** is **public** (exempt from auth and rate limiting) and returns `Cache-Control: no-store`:

```json
{
  "version": "2.0.0",
  "max_pdf_files": 20,
  "max_pdf_bytes": 10485760,
  "max_batch_bytes": 26214400,
  "max_job_description_chars": 30000,
  "auth_required": false
}
```

`max_batch_bytes` enforces the **sum** of uploaded file sizes in bytes (default 25 MiB). `max_pdf_bytes` enforces the per-file limit (default 10 MiB).

## Authentication

- Controlled by `TRIADRANK_ENV` and `TRIADRANK_API_KEY`:
  - **Local / non-production without key:** Auth is optional (`auth_required: false`).
  - **Local / non-production with key:** Protected routes require `Authorization: Bearer <TRIADRANK_API_KEY>` (`auth_required: true`).
  - **Production (`TRIADRANK_ENV=production` or `prod`) without key:** **Fail-closed** — protected routes return HTTP `503` with `X-Error-Code: auth_not_configured` (`auth_required: true`).
  - **Production with key:** Protected routes require exact constant-time Bearer token match; duplicate/malformed headers return HTTP `401` with `WWW-Authenticate: Bearer` and `X-Error-Code: unauthorized`.
- **Protected paths:** `/rank`, `/rank/single`, `/rank/pdf`, `/extract`, `/diagnostics/phase2`, `/diagnostics/phase4`, `/runtime/stats`.
- **Public paths:** `/`, `/health`, `/capabilities`, `/categories`, `/categories/{category_id}/name`.
- `OPTIONS` preflight requests bypass auth and rate limiting.

## Rate Limiting & Trusted Proxies

- `api/rate_limit.py` provides `BoundedRateLimiter` (thread-safe sliding window backed by an `OrderedDict` with expired-entry cleanup and hard LRU `max_keys` eviction; default `RATE_LIMIT_MAX_KEYS=10000`).
- Default rate limit is `100` req/min from `config.yaml` (`api.rate_limit`), overridable with `RATE_LIMIT_PER_MINUTE` (`0` disables).
- Forwarding headers (`X-Forwarded-For`, `X-Real-IP`) are ignored unless the immediate TCP peer IP matches an IP/CIDR listed in `TRUSTED_PROXIES`. When trusted, `X-Forwarded-For` is walked right-to-left to select the rightmost untrusted hop.
- Applies to `/rank`, `/rank/single`, `/rank/pdf`, and `/extract`. Excess requests return HTTP `429` with `Retry-After` and `X-Error-Code: rate_limit_exceeded`.
- **Limitation:** Rate-limit buckets are stored strictly in process memory. Multi-worker/multi-replica deployments enforce independent per-process quotas and should enforce shared global quotas at an upstream reverse proxy or API gateway.

## Body Limits & Multipart Intake

- `BodySizeLimitMiddleware` (pure ASGI) enforces raw aggregate byte caps **before** JSON or multipart parsing for both declared `Content-Length` and chunked/streaming bodies without buffering the full body in middleware memory:
  - `/rank/pdf`: `MAX_BATCH_BYTES + MAX_MULTIPART_OVERHEAD_BYTES` (default 25 MiB + 1 MiB)
  - `/rank`, `/rank/single`, `/extract`: `MAX_JSON_BODY_BYTES` (default 5 MiB)
- Invalid, conflicting, or non-ASCII `Content-Length` values return HTTP `400` (`X-Error-Code: invalid_content_length`).
- Oversized bodies return HTTP `413` (`X-Error-Code: payload_too_large`).
- `/rank/pdf` validates exact `multipart/form-data` media type, enforces `max_files=MAX_PDF_FILES` (20), `max_fields=MAX_FORM_FIELDS` (10), `max_part_size=MAX_FORM_PART_BYTES` (max 128 KiB or `MAX_JOB_DESCRIPTION_CHARS * 4 + 4096`), rejects unexpected form fields (`extra_forbidden`), requires `files` entries to be real uploads, enforces aggregate `MAX_BATCH_BYTES` before admission/extraction, and checks per-file `MAX_PDF_BYTES` inside `api/uploads.py`.
- Filenames are sanitized (path segments and control chars stripped, bounded to 255 chars preserving extension).

## CORS, Security Headers & Redaction

- `resolve_cors_origins()` priority: `TRIADRANK_CORS_ORIGINS` env var (wildcard `*` stripped in production) -> `[]` (same-origin only) in production when unset -> `config.yaml` `api.cors_origins` (`localhost:3000`, `127.0.0.1:3000`) -> dev defaults.
- `CORSMiddleware` runs with `allow_credentials=False`, `allow_methods=["GET", "POST", "OPTIONS"]`, `allow_headers=["Authorization", "Content-Type"]`, and `expose_headers=["Retry-After", "X-Error-Code", "X-Request-ID", "WWW-Authenticate"]`.
- `SecurityHeadersMiddleware` sets `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `X-Frame-Options: DENY`, and forces `Cache-Control: no-store` / `Pragma: no-cache` on all dynamic/protected paths, `/health`, `/capabilities`, and all `>=400` responses.
- `SecretRedactionFilter` on the `api` logger scrubs Bearer tokens, `hf_*` tokens, configured `TRIADRANK_API_KEY`, and email addresses.

## `/rank/single` Schema Alignment

- `SingleRankResponse` preserves all legacy fields (`label_probabilities` with `"Good Fit"` / `"Potential Fit"` / `"Bad Fit"`, `category_match`, `category_predicted`, `processing_time_seconds`, etc.) and additively includes `normalized_label_probabilities` (`good_fit`, `potential_fit`, `bad_fit`) and `category` (`predicted`, `match`, `confidence`) aligned with `CandidateOutput`.
- Dead `t_inf` is absent from `api/`.

## Verification

Run offline without loading model weights:

```powershell
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
& "$env:TEMP\triadrank-phase1-py311\Scripts\python.exe" -m pytest tests/backend/test_phase5_api.py tests/backend/test_upload_contract.py tests/backend/test_phase4.py tests/backend/test_phase4_regressions.py tests/backend/test_config.py tests/backend/test_ranking_contract.py -q
```
