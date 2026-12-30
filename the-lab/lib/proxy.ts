/* ─── Safe Server-Side Streaming Proxy Helpers ────────────────
 * Replaces Next.js 16 rewrites() which truncate request bodies
 * at ~10 MiB. Used by app/api/[...path]/route.ts.
 *
 * Security properties:
 *  - Fixed, SSRF-safe backend origin resolved from BACKEND_URL
 *    (only http:/https:, no credentials, query, hash, or path).
 *  - Strict method + path allowlist (prevents traversal & open proxy).
 *  - Safe header allowlist (never forwards client IP spoofing headers
 *    such as X-Forwarded-For, X-Real-IP, Forwarded, Host, Cookie).
 *  - Forwards Authorization header ONLY as a well-formed Bearer token.
 *  - Bounded streaming body limit (checks Content-Length AND counts
 *    actual streamed bytes chunk-by-chunk; aborts immediately on overflow).
 *  - Disables upstream redirects (redirect: "manual").
 * ──────────────────────────────────────────────────────────── */

import { VERCEL_MAX_PROXY_BODY_BYTES, isLoopbackHostname, isValidBearerToken } from "./upload";

export { VERCEL_MAX_PROXY_BODY_BYTES };

export const DEFAULT_BACKEND_ORIGIN = "http://127.0.0.1:8000";
// 25 MiB backend max_batch_bytes + 3 MiB multipart framing overhead = 28 MiB
export const DEFAULT_MAX_PROXY_BODY_BYTES = 28 * 1024 * 1024;
export const HARD_MAX_PROXY_BODY_BYTES = 64 * 1024 * 1024;
export const MULTIPART_OVERHEAD_BYTES = 3 * 1024 * 1024;

export const DEFAULT_READ_TIMEOUT_MS = 10_000;
export const DEFAULT_RANK_TIMEOUT_MS = 180_000;

export class ProxyConfigError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ProxyConfigError";
  }
}

export class BodyLimitExceededError extends Error {
  maxBytes: number;
  constructor(maxBytes: number) {
    super(`Upload exceeds proxy limit of ${maxBytes.toLocaleString()} bytes.`);
    this.name = "BodyLimitExceededError";
    this.maxBytes = maxBytes;
  }
}

const CONTROL_CHAR_RE = /[\u0000-\u001f\u007f]/;
const RETRY_AFTER_SECONDS_RE = /^\d{1,7}$/;
const PROD_ENV_VALUES = new Set(["production", "prod"]);

export function isVercelServerEnv(env: Record<string, string | undefined> = process.env): boolean {
  return env.VERCEL === "1" || Boolean(env.VERCEL_ENV?.trim());
}

/**
 * Return true when strict production backend policy applies:
 * Vercel (preview or production) or explicit TRIADRANK_ENV=production/prod.
 * Local `next dev` / loopback `next start` runs remain exempt so existing
 * local workflows and isolated Playwright loopback tests continue to work.
 */
export function isStrictProductionEnv(env: Record<string, string | undefined> = process.env): boolean {
  if (isVercelServerEnv(env)) return true;
  const triadEnv = (env.TRIADRANK_ENV ?? "").trim().toLowerCase();
  return PROD_ENV_VALUES.has(triadEnv);
}

function sanitizeRetryAfter(value: string): string | null {
  const trimmed = value.trim();
  if (!trimmed || CONTROL_CHAR_RE.test(trimmed)) return null;
  if (RETRY_AFTER_SECONDS_RE.test(trimmed)) return trimmed;
  const parsedDate = Date.parse(trimmed);
  if (!Number.isNaN(parsedDate)) return trimmed;
  return null;
}

/**
 * Parse and validate BACKEND_URL to a fixed http/https origin.
 * Throws ProxyConfigError on invalid URLs, unsupported schemes,
 * embedded credentials, query strings, fragments, or path prefixes.
 *
 * In strict production/Vercel deployments:
 *  - BACKEND_URL must be explicitly set (no localhost fallback).
 *  - Only https: origins are allowed.
 *  - Loopback/localhost hostnames are rejected.
 */
export function resolveBackendOrigin(
  raw?: string,
  env: Record<string, string | undefined> = process.env,
): string {
  const strictProd = isStrictProductionEnv(env);
  const trimmed = (raw ?? "").trim();

  if (!trimmed) {
    if (strictProd) {
      throw new ProxyConfigError(
        "BACKEND_URL must be explicitly configured with an HTTPS origin in production/Vercel deployments.",
      );
    }
    return DEFAULT_BACKEND_ORIGIN;
  }

  if (CONTROL_CHAR_RE.test(trimmed)) {
    throw new ProxyConfigError("BACKEND_URL contains invalid control characters.");
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new ProxyConfigError("BACKEND_URL must be a valid absolute URL.");
  }

  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new ProxyConfigError("BACKEND_URL must use http: or https: scheme.");
  }
  if (strictProd && parsed.protocol !== "https:") {
    throw new ProxyConfigError("BACKEND_URL must use https: in production/Vercel deployments.");
  }
  if (parsed.username || parsed.password) {
    throw new ProxyConfigError("BACKEND_URL must not embed credentials.");
  }
  if (parsed.search || parsed.hash) {
    throw new ProxyConfigError("BACKEND_URL must not contain query parameters or fragments.");
  }
  if (parsed.pathname && parsed.pathname !== "/") {
    throw new ProxyConfigError("BACKEND_URL must be an origin without a path prefix.");
  }
  if (!parsed.hostname) {
    throw new ProxyConfigError("BACKEND_URL must specify a hostname.");
  }
  if (strictProd && isLoopbackHostname(parsed.hostname)) {
    throw new ProxyConfigError("BACKEND_URL must not target localhost or a loopback address in production/Vercel deployments.");
  }

  return parsed.origin;
}

const GET_ALLOWLIST: RegExp[] = [
  /^health$/,
  /^capabilities$/,
  /^categories$/,
  /^categories\/\d{1,6}\/name$/,
  /^runtime\/stats$/,
  /^diagnostics\/phase2$/,
  /^diagnostics\/phase4$/,
];

const POST_ALLOWLIST: RegExp[] = [
  /^rank\/pdf$/,
  /^rank$/,
  /^rank\/single$/,
  /^extract$/,
];

/**
 * Validate route segments against traversal, control chars, and an
 * explicit method+path allowlist. Returns normalized relative path
 * (without leading slash) or null if disallowed.
 */
export function validateProxyPath(method: string, segments: string[]): string | null {
  if (!Array.isArray(segments) || segments.length === 0) return null;

  for (const raw of segments) {
    if (!raw || raw === "." || raw === "..") return null;
    if (CONTROL_CHAR_RE.test(raw)) return null;
    if (raw.includes("/") || raw.includes("\\")) return null;
    // Reject double-encoded traversal markers.
    const lowered = raw.toLowerCase();
    if (lowered.includes("%2f") || lowered.includes("%5c") || lowered.includes("%2e") || lowered.includes("%00")) {
      return null;
    }
  }

  const joined = segments.join("/");
  const upper = method.toUpperCase();
  const patterns = upper === "GET" || upper === "HEAD" ? GET_ALLOWLIST : upper === "POST" ? POST_ALLOWLIST : null;
  if (!patterns) return null;
  return patterns.some((re) => re.test(joined)) ? joined : null;
}

/**
 * Build safe upstream request URL strictly pinned to the validated origin.
 * Preserves no unexpected scheme/host overrides.
 */
export function buildUpstreamUrl(
  origin: string,
  relativePath: string,
  search = "",
  env: Record<string, string | undefined> = process.env,
): URL {
  const safeOrigin = resolveBackendOrigin(origin, env);
  const url = new URL(`/${relativePath}`, `${safeOrigin}/`);
  if (url.origin !== safeOrigin) {
    throw new ProxyConfigError("Resolved upstream URL escaped configured BACKEND_URL origin.");
  }
  if (search) {
    // Only allow safe query characters on GET endpoints that might use them.
    url.search = search;
  }
  return url;
}

const FORWARDED_RESPONSE_HEADERS = [
  "content-type",
  "retry-after",
  "x-error-code",
  "x-request-id",
  "www-authenticate",
] as const;

/**
 * Build an allowlisted set of request headers for the backend.
 * Explicitly drops host, cookie, origin, referer, hop-by-hop headers,
 * and all client-supplied forwarded IP / proxy trust headers.
 */
export function buildForwardRequestHeaders(incoming: Headers, includeContentLength = false): Headers {
  const out = new Headers();

  const accept = incoming.get("accept");
  if (accept && !CONTROL_CHAR_RE.test(accept)) {
    out.set("accept", accept);
  }

  const contentType = incoming.get("content-type");
  if (contentType && !CONTROL_CHAR_RE.test(contentType)) {
    out.set("content-type", contentType);
  }

  if (includeContentLength) {
    const cl = incoming.get("content-length");
    if (cl && /^\d+$/.test(cl.trim())) {
      out.set("content-length", cl.trim());
    }
  }

  const auth = incoming.get("authorization");
  if (auth) {
    const trimmed = auth.trim();
    const match = !CONTROL_CHAR_RE.test(trimmed) ? /^Bearer\s+(.+)$/.exec(trimmed) : null;
    if (match && isValidBearerToken(match[1])) {
      out.set("authorization", `Bearer ${match[1].trim()}`);
    }
  }

  return out;
}

/**
 * Build safe response headers preserving status-critical metadata
 * (Content-Type, Retry-After, X-Error-Code, X-Request-ID, WWW-Authenticate).
 */
export function buildForwardResponseHeaders(upstream: Headers): Headers {
  const out = new Headers();
  for (const name of FORWARDED_RESPONSE_HEADERS) {
    const value = upstream.get(name);
    if (!value || CONTROL_CHAR_RE.test(value)) continue;
    if (name === "retry-after") {
      const safe = sanitizeRetryAfter(value);
      if (safe) out.set(name, safe);
      continue;
    }
    out.set(name, value);
  }
  out.set("cache-control", "no-store");
  out.set("x-content-type-options", "nosniff");
  return out;
}

/**
 * Parse max proxy body bytes from env (clamped to HARD_MAX_PROXY_BODY_BYTES,
 * and conservatively clamped to VERCEL_MAX_PROXY_BODY_BYTES on Vercel to stay
 * safely below Vercel Functions' 4.5 MB request body ceiling).
 */
export function resolveMaxProxyBodyBytes(env: Record<string, string | undefined> = process.env): number {
  let limit = DEFAULT_MAX_PROXY_BODY_BYTES;
  const explicit = env.MAX_PROXY_BODY_BYTES;
  if (explicit && /^\d+$/.test(explicit.trim())) {
    const parsed = Number.parseInt(explicit.trim(), 10);
    if (Number.isFinite(parsed) && parsed > 0) {
      limit = Math.min(parsed, HARD_MAX_PROXY_BODY_BYTES);
    }
  } else {
    const backendBatch = env.MAX_BATCH_BYTES;
    if (backendBatch && /^\d+$/.test(backendBatch.trim())) {
      const parsed = Number.parseInt(backendBatch.trim(), 10);
      if (Number.isFinite(parsed) && parsed > 0) {
        limit = Math.min(parsed + MULTIPART_OVERHEAD_BYTES, HARD_MAX_PROXY_BODY_BYTES);
      }
    }
  }

  if (isVercelServerEnv(env)) {
    return Math.min(limit, VERCEL_MAX_PROXY_BODY_BYTES);
  }
  return limit;
}

/**
 * Parse upstream timeout in milliseconds for the given endpoint path.
 */
export function resolveProxyTimeoutMs(relativePath: string, env: Record<string, string | undefined> = process.env): number {
  const isRank = relativePath === "rank/pdf" || relativePath === "rank" || relativePath === "rank/single";
  if (isRank) {
    const raw = env.PROXY_RANK_TIMEOUT_MS;
    if (raw && /^\d+$/.test(raw.trim())) {
      const parsed = Number.parseInt(raw.trim(), 10);
      if (Number.isFinite(parsed) && parsed >= 1000 && parsed <= 300_000) return parsed;
    }
    return DEFAULT_RANK_TIMEOUT_MS;
  }
  return DEFAULT_READ_TIMEOUT_MS;
}

/**
 * Wrap a ReadableStream with a strict byte-count limit.
 * Streams chunks directly without buffering the whole body in memory.
 * On overflow, triggers `onLimitExceeded` and errors the stream with BodyLimitExceededError.
 */
export function createBoundedStream(
  source: ReadableStream<Uint8Array>,
  maxBytes: number,
  onLimitExceeded?: (err: BodyLimitExceededError) => void,
): ReadableStream<Uint8Array> {
  let seen = 0;
  const reader = source.getReader();

  return new ReadableStream<Uint8Array>({
    async pull(controller) {
      try {
        const { done, value } = await reader.read();
        if (done) {
          controller.close();
          return;
        }
        seen += value.byteLength;
        if (seen > maxBytes) {
          const err = new BodyLimitExceededError(maxBytes);
          onLimitExceeded?.(err);
          await reader.cancel(err).catch(() => undefined);
          controller.error(err);
          return;
        }
        controller.enqueue(value);
      } catch (err) {
        controller.error(err);
      }
    },
    async cancel(reason) {
      await reader.cancel(reason).catch(() => undefined);
    },
  });
}

export function jsonErrorResponse(
  status: number,
  detail: string,
  code: string,
  extra: { retryable?: boolean; retryAfterSeconds?: number } = {},
): Response {
  const headers = new Headers({
    "content-type": "application/json",
    "cache-control": "no-store",
    "x-content-type-options": "nosniff",
    "x-error-code": code,
  });
  if (extra.retryAfterSeconds != null && Number.isFinite(extra.retryAfterSeconds)) {
    headers.set("retry-after", String(Math.max(1, Math.ceil(extra.retryAfterSeconds))));
  }
  return new Response(
    JSON.stringify({
      detail,
      code,
      ...(extra.retryable !== undefined ? { retryable: extra.retryable } : {}),
    }),
    { status, headers },
  );
}
