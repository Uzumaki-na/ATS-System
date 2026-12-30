/* ─── Direct Upload & Platform Cap Helpers ────────────────────
 * Pure, dependency-free helpers shared by the browser API client,
 * Sandbox/Settings UI, and Node.js server proxy.
 *
 * Vercel Functions enforce a 4.5 MB (decimal) request body ceiling.
 * To support full multi-PDF batches (up to 25 MiB) on Vercel without
 * routing raw files through a serverless function, deployments can
 * opt into an explicit trusted HTTPS backend origin via:
 *   NEXT_PUBLIC_UPLOAD_ORIGIN=https://api.example.com
 *
 * Security invariants:
 *  - Opt-in only: unset/empty keeps the same-origin /api/rank/pdf proxy.
 *  - Exact HTTPS origin only (no http:, credentials, query, hash, path,
 *    wildcards, control chars, or loopback hosts).
 *  - Invalid configuration fails closed (never falls back silently).
 *  - Zero secrets ever read from NEXT_PUBLIC_*.
 * ──────────────────────────────────────────────────────────── */

import type { ApiCapabilities } from "@/lib/api";

export const DIRECT_UPLOAD_PATH = "/rank/pdf";

// Conservative caps strictly below Vercel Functions' 4.5 MB (4,500,000 byte) limit.
export const VERCEL_MAX_PROXY_BODY_BYTES = 4 * 1024 * 1024; // 4.0 MiB raw request cap
export const VERCEL_SAFE_BATCH_BYTES = 3.5 * 1024 * 1024; // 3.5 MiB PDF batch cap (leaves 0.5 MiB framing + JD headroom)

const CONTROL_CHAR_RE = /[\u0000-\u001f\u007f]/;
const BEARER_TOKEN_VALUE_RE = /^[A-Za-z0-9._~+/=-]+$/;

export class UploadConfigError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "UploadConfigError";
  }
}

/**
 * Validate a raw Bearer token value (without the "Bearer " prefix).
 * Matches the server proxy's strict header allowlist.
 */
export function isValidBearerToken(token: string): boolean {
  const trimmed = token.trim();
  if (!trimmed || CONTROL_CHAR_RE.test(trimmed)) return false;
  return BEARER_TOKEN_VALUE_RE.test(trimmed);
}

/**
 * Return true if hostname refers to a local loopback interface or wildcard bind address.
 */
export function isLoopbackHostname(hostname: string): boolean {
  const lower = hostname.trim().toLowerCase().replace(/^\[|\]$/g, "");
  if (!lower) return false;
  if (lower === "localhost" || lower.endsWith(".localhost")) return true;
  if (lower === "0.0.0.0" || lower === "::1" || lower === "::") return true;
  if (/^127(?:\.\d{1,3}){3}$/.test(lower)) return true;
  return false;
}

/**
 * Validate an explicit opt-in NEXT_PUBLIC_UPLOAD_ORIGIN value.
 * Returns null when unset/empty (same-origin proxy default).
 * Returns exact normalized https:// origin when valid.
 * Throws UploadConfigError on any unsafe or malformed value.
 */
export function resolveDirectUploadOrigin(raw?: string | null): string | null {
  const candidate = (raw ?? "").trim();
  if (!candidate) return null;

  if (CONTROL_CHAR_RE.test(candidate)) {
    throw new UploadConfigError("NEXT_PUBLIC_UPLOAD_ORIGIN contains invalid control characters.");
  }
  if (candidate.includes("*")) {
    throw new UploadConfigError("NEXT_PUBLIC_UPLOAD_ORIGIN must be an exact origin without wildcards.");
  }

  let parsed: URL;
  try {
    parsed = new URL(candidate);
  } catch {
    throw new UploadConfigError("NEXT_PUBLIC_UPLOAD_ORIGIN must be a valid absolute HTTPS origin.");
  }

  if (parsed.protocol !== "https:") {
    throw new UploadConfigError("NEXT_PUBLIC_UPLOAD_ORIGIN must use the https: scheme.");
  }
  if (parsed.username || parsed.password) {
    throw new UploadConfigError("NEXT_PUBLIC_UPLOAD_ORIGIN must not embed credentials.");
  }
  if (parsed.search || parsed.hash) {
    throw new UploadConfigError("NEXT_PUBLIC_UPLOAD_ORIGIN must not contain query parameters or fragments.");
  }
  if (parsed.pathname && parsed.pathname !== "/") {
    throw new UploadConfigError("NEXT_PUBLIC_UPLOAD_ORIGIN must be an exact origin without a path prefix.");
  }
  if (!parsed.hostname) {
    throw new UploadConfigError("NEXT_PUBLIC_UPLOAD_ORIGIN must specify a hostname.");
  }
  if (isLoopbackHostname(parsed.hostname)) {
    throw new UploadConfigError("NEXT_PUBLIC_UPLOAD_ORIGIN must not target a loopback or localhost address.");
  }

  return parsed.origin;
}

/**
 * Construct the exact direct upload URL for POST /rank/pdf,
 * verifying it cannot escape the validated HTTPS origin or path.
 */
export function buildDirectUploadUrl(rawOrigin: string): URL {
  const safeOrigin = resolveDirectUploadOrigin(rawOrigin);
  if (!safeOrigin) {
    throw new UploadConfigError("NEXT_PUBLIC_UPLOAD_ORIGIN is not configured.");
  }
  const url = new URL(DIRECT_UPLOAD_PATH, `${safeOrigin}/`);
  if (url.origin !== safeOrigin || url.pathname !== DIRECT_UPLOAD_PATH || url.search || url.hash) {
    throw new UploadConfigError("Resolved direct upload URL escaped the configured origin.");
  }
  return url;
}

export type UploadTransportMode = "proxy" | "direct" | "invalid";

export interface UploadTransport {
  mode: UploadTransportMode;
  origin: string | null;
  error: string | null;
  isVercel: boolean;
  safeBatchBytes: number | null;
  safeFileBytes: number | null;
}

export function resolveUploadTransport(options: {
  rawOrigin?: string | null;
  isVercel?: boolean;
} = {}): UploadTransport {
  const isVercel = Boolean(options.isVercel);
  const raw = options.rawOrigin;

  try {
    const origin = resolveDirectUploadOrigin(raw);
    if (origin) {
      return {
        mode: "direct",
        origin,
        error: null,
        isVercel,
        safeBatchBytes: null,
        safeFileBytes: null,
      };
    }
    return {
      mode: "proxy",
      origin: null,
      error: null,
      isVercel,
      safeBatchBytes: isVercel ? VERCEL_SAFE_BATCH_BYTES : null,
      safeFileBytes: isVercel ? VERCEL_SAFE_BATCH_BYTES : null,
    };
  } catch (err) {
    return {
      mode: "invalid",
      origin: null,
      error: err instanceof UploadConfigError ? err.message : "Invalid NEXT_PUBLIC_UPLOAD_ORIGIN configuration.",
      isVercel,
      safeBatchBytes: null,
      safeFileBytes: null,
    };
  }
}

/**
 * Clamp displayed/validated upload limits when running on Vercel without
 * an opt-in direct HTTPS upload origin (staying safely under 4.5 MB).
 */
export function getEffectiveUploadCapabilities(
  capabilities: ApiCapabilities,
  transport: UploadTransport,
): ApiCapabilities {
  if (transport.mode !== "proxy" || !transport.isVercel || transport.safeBatchBytes == null) {
    return capabilities;
  }
  const safeMaxBatch = Math.min(capabilities.max_batch_bytes, transport.safeBatchBytes);
  const safeMaxFile = Math.min(capabilities.max_pdf_bytes, transport.safeFileBytes ?? safeMaxBatch);
  return {
    ...capabilities,
    max_batch_bytes: safeMaxBatch,
    max_pdf_bytes: safeMaxFile,
  };
}
