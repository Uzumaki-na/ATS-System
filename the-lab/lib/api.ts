/* ─── API Client for TriadRank Backend ─────────────────────── */

import {
  checkCapabilitiesContract,
  checkRankResponseContract,
  parseDocumentStatuses,
} from "@/lib/contracts";
import {
  buildDirectUploadUrl,
  isValidBearerToken,
  resolveUploadTransport,
  type UploadTransport,
} from "@/lib/upload";

// Same-origin /api/* is served by the streaming App Router Route Handler
// at app/api/[...path]/route.ts (so the backend URL never ships to the browser
// and large multipart PDF uploads never hit Next 16's 10 MiB rewrite limit).
// On Vercel, POST /rank/pdf may optionally bypass the 4.5 MB Function cap via
// an explicit trusted HTTPS NEXT_PUBLIC_UPLOAD_ORIGIN.
const API_BASE = "/api";

/**
 * Resolve the active PDF upload transport from public runtime configuration.
 * Reads exact NEXT_PUBLIC_* keys so Next.js statically inlines them in client bundles.
 * Never reads any secret from NEXT_PUBLIC_*.
 */
export function getUploadTransport(): UploadTransport {
  return resolveUploadTransport({
    rawOrigin: process.env.NEXT_PUBLIC_UPLOAD_ORIGIN,
    isVercel: process.env.NEXT_PUBLIC_VERCEL_PLATFORM === "1",
  });
}

/* ─── API response types (snake_case, matches backend) ────── */

export interface ApiCapabilities {
  version: string;
  max_pdf_files: number;
  max_pdf_bytes: number;
  max_batch_bytes: number;
  max_job_description_chars: number;
  auth_required: boolean;
  ranking_version?: string;
}

export const DEFAULT_CAPABILITIES: ApiCapabilities = {
  version: "2.1.0",
  max_pdf_files: 20,
  max_pdf_bytes: 10 * 1024 * 1024, // 10 MiB per file
  max_batch_bytes: 25 * 1024 * 1024, // 25 MiB aggregate (26,214,400 bytes)
  max_job_description_chars: 30_000,
  auth_required: false,
  ranking_version: "v2",
};

export interface CapabilitiesResult {
  capabilities: ApiCapabilities;
  source: "live" | "fallback";
  warning: string | null;
}

export interface ApiRequestOptions {
  signal?: AbortSignal;
  /** Optional Bearer API key held in memory only. Never persisted or read from NEXT_PUBLIC_*. */
  apiKey?: string;
  timeoutMs?: number;
}

export interface UploadProgress {
  phase: "uploading" | "analyzing";
  loadedBytes: number;
  totalBytes: number;
  percent: number | null;
}

export interface RankRequestOptions extends ApiRequestOptions {
  onProgress?: (progress: UploadProgress) => void;
  /** Optional explicit transport override (primarily for deterministic tests). */
  uploadTransport?: UploadTransport;
}

export interface ApiLabelProbability {
  good_fit: number;
  potential_fit: number;
  bad_fit: number;
}

export interface ApiCategoryResult {
  predicted: string;
  match: boolean;
  confidence: number;
}

export type ScoreMode = "weighted" | "coverage" | "legacy";
export type ScoreSignal = "skill_overlap" | "skill_coverage" | "keyword_overlap" | "category" | "cross_encoder";

export interface ApiScoreBreakdown {
  mode: ScoreMode;
  components: Array<{
    signal: ScoreSignal;
    value: number;
    weight: number;
    contribution: number;
  }>;
}

export type RequirementPriority = "required" | "preferred" | "unspecified";
export type RequirementPriorityBasis = "section_header" | "inline_cue" | "none";
export type RequirementKind = "skill" | "experience_years" | "education";
export type EvidenceStatus = "demonstrated" | "mentioned" | "negated" | "unknown";
export type MatchType = "exact" | "alias" | "none";
export type ContextKind = "demonstrated" | "mentioned" | "negated";

export interface ApiJobRequirementOccurrence {
  start: number;
  end: number;
  exact_text: string;
  snippet: string;
  snippet_start: number;
  snippet_end: number;
  priority: RequirementPriority;
  priority_basis: RequirementPriorityBasis;
}

export interface ApiJobRequirement {
  id: string;
  kind: RequirementKind;
  label: string;
  canonical: string;
  aliases: string[];
  priority: RequirementPriority;
  priority_basis: RequirementPriorityBasis;
  source: "jd";
  start: number | null;
  end: number | null;
  exact_text: string;
  snippet: string;
  snippet_start: number;
  snippet_end: number;
  occurrences: ApiJobRequirementOccurrence[];
  scoring_linked: boolean;
  scoring_signals: string[];
  min_years: number | null;
  degree_type: string | null;
  note: string | null;
}

export interface ApiJobDescriptionEvidence {
  source_text: string;
  encoding: "unicode_codepoints";
  truncated: boolean;
  redacted: boolean;
  requirements: ApiJobRequirement[];
  skill_count: number;
  required_count: number;
  preferred_count: number;
  unspecified_count: number;
  limitations: string;
}

export interface ApiEvidenceExcerpt {
  snippet: string;
  snippet_start: number;
  snippet_end: number;
  match_text: string;
  page: number | null;
  page_available: boolean;
  context_kind: ContextKind;
  match_type: MatchType;
}

export interface ApiRequirementEvidence {
  requirement_id: string;
  kind: RequirementKind;
  label: string;
  priority: RequirementPriority;
  status: EvidenceStatus;
  match_type: MatchType;
  matched_surface: string | null;
  scoring_linked: boolean;
  scoring_signals: string[];
  excerpts: ApiEvidenceExcerpt[];
  note: string | null;
  score_caveat: string | null;
}

export interface ApiComponentEvidenceLink {
  signal: ScoreSignal;
  value: number;
  weight: number;
  contribution: number;
  linked_requirement_ids: string[];
  matched_keywords_sample: string[];
  evidence_summary: string;
}

export interface ApiCandidateEvidence {
  encoding: "unicode_codepoints";
  source_available: boolean;
  page_numbers_available: boolean;
  page_count: number | null;
  redacted: boolean;
  requirements: ApiRequirementEvidence[];
  component_links: ApiComponentEvidenceLink[];
  limitations: string;
}

export interface ApiPhase2Diagnostics {
  source_artifact: string;
  generated_at_utc: string | null;
  git_sha: string | null;
  device: string | null;
  benchmark_id: string | null;
  benchmark_source: string | null;
  is_human_judgment: boolean;
  gliner_status: string | null;
  active_scoring_mode: string | null;
  explicit_top_k: number | null;
  benchmark_summary: {
    n_queries?: number;
    n_categories?: number;
    total_pairs?: number;
    hard_negative_pool_count?: number;
  } | null;
  macro_metrics: {
    ndcg_at_5?: number;
    recall_at_5?: number;
    pairwise_accuracy?: number;
    hard_negative_topk_rate?: number;
  } | null;
  ablations_macro: Record<
    string,
    {
      description: string | null;
      mode: string | null;
      n_queries: number | null;
      ndcg_at_k: number | null;
      ndcg_tie_aware_at_k: number | null;
      pairwise_accuracy: number | null;
      recall_at_k: number | null;
    }
  >;
  counterfactuals: {
    disclaimer: string | null;
    queries_tested: string[];
    top_k: number | null;
    perturbations: Record<
      string,
      {
        n_queries: number | null;
        total_pairs_tested: number | null;
        score_delta_abs_mean: number | null;
        score_delta_abs_max: number | null;
        rank_shift_abs_mean: number | null;
        rank_shift_abs_max: number | null;
        pct_rank_changed: number | null;
        spearman_rho_mean: number | null;
        top_k_churn_rate: number | null;
        label_flip_rate: number | null;
        category_flip_rate: number | null;
      }
    >;
  };
  calibration: {
    category_encoder: ApiPhase2CalibrationSection;
    cross_encoder: ApiPhase2CalibrationSection;
  };
  contains_private_data: boolean;
}

export interface ApiPhase2CalibrationSection {
  available: boolean;
  n_evaluated: number | null;
  full_test_rows: number | null;
  stratified_sample: boolean | null;
  probability_source: string | null;
  accuracy: number | null;
  avg_confidence: number | null;
  ece_10bin: number | null;
  mce_10bin: number | null;
  brier_multiclass_sum: number | null;
  nll_log_loss: number | null;
  macro_f1: number | null;
  weighted_f1: number | null;
  limitations: string[];
}

export interface ApiDocumentStatus {
  index: number;
  document_id: string;
  filename: string;
  candidate_id: string | null;
  status: "ranked" | "not_returned" | "skipped";
  code: string | null;
  message: string | null;
}

export interface ApiCandidateOutput {
  rank: number;
  candidate_id: string;
  final_score: number;
  raw_score: number;
  label: string;
  label_probabilities: ApiLabelProbability;
  category: ApiCategoryResult;
  penalty_factor?: number;
  skill_overlap: number;
  keyword_overlap: number;
  skills: string[];
  experience_years: number;
  education: string[];
  processing_time: number;
  document_id?: string | null;
  score_breakdown?: ApiScoreBreakdown | null;
  skill_coverage?: number | null;
  matched_job_skills?: string[];
  unmatched_job_skills?: string[];
  evidence?: ApiCandidateEvidence | null;
  evidence_tier?: string | null;
  evidence_factor?: number | null;
  keyword_dump_detected?: boolean | null;
  negated_skills_filtered?: string[];
  augmented_skills?: string[];
}

export interface ApiRankResponse {
  job_id: string;
  job_category: string;
  total_candidates: number;
  returned_candidates: number;
  processing_time_seconds: number;
  results: ApiCandidateOutput[];
  scoring_mode?: ScoreMode | null;
  ranking_version?: string | null;
  retrieval_k?: number | null;
  scored_candidates?: number;
  documents?: ApiDocumentStatus[];
  jd_evidence?: ApiJobDescriptionEvidence | null;
}

/* ─── Errors & Guidance ─────────────────────────────────────── */

export type ApiErrorKind =
  | "aborted"
  | "timeout"
  | "network"
  | "auth"
  | "payload"
  | "overload"
  | "validation"
  | "config"
  | "server";

export interface ApiErrorMeta {
  code?: string | null;
  retryable?: boolean;
  retryAfterSeconds?: number | null;
  requestId?: string | null;
  kind?: ApiErrorKind;
  transport?: "proxy" | "direct";
}

export class ApiError extends Error {
  status: number;
  detail: string;
  documents: ApiDocumentStatus[];
  code: string | null;
  retryable: boolean;
  retryAfterSeconds: number | null;
  requestId: string | null;
  kind: ApiErrorKind;
  transport: "proxy" | "direct" | null;

  constructor(
    status: number,
    detail: string,
    documents: ApiDocumentStatus[] = [],
    meta: ApiErrorMeta = {},
  ) {
    super(`API error ${status}: ${detail}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.documents = documents;
    this.code = meta.code ?? null;
    this.retryAfterSeconds = meta.retryAfterSeconds ?? null;
    this.requestId = meta.requestId ?? null;
    this.kind = meta.kind ?? inferErrorKind(status, meta.code ?? null);
    this.transport = meta.transport ?? null;
    this.retryable =
      meta.retryable ??
      (status === 429 || status === 502 || status === 503 || status === 504);
  }
}

function inferErrorKind(status: number, code: string | null): ApiErrorKind {
  if (status === 499 || code === "client_cancelled") return "aborted";
  if (status === 504 || code === "upstream_timeout") return "timeout";
  if (code === "direct_upload_config_error" || code === "proxy_config_error") return "config";
  if (status === 0 || status === 502 || code === "upstream_unreachable" || code === "direct_upload_network_error") return "network";
  if (status === 401 || status === 403) return "auth";
  if (status === 413 || code === "payload_too_large") return "payload";
  if (status === 429 || status === 503) return "overload";
  if (status === 400 || status === 422) return "validation";
  return "server";
}

/** Parse HTTP Retry-After header (delta-seconds or HTTP-date) to positive integer seconds. */
export function parseRetryAfterSeconds(raw: string | null | undefined): number | null {
  if (!raw) return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  if (/^\d+$/.test(trimmed)) {
    const secs = Number.parseInt(trimmed, 10);
    return Number.isFinite(secs) && secs >= 0 ? secs : null;
  }
  const parsedDate = Date.parse(trimmed);
  if (!Number.isNaN(parsedDate)) {
    const diff = Math.ceil((parsedDate - Date.now()) / 1000);
    return diff > 0 ? diff : 0;
  }
  return null;
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
}

export function formatApiErrorGuidance(error: ApiError): string {
  switch (error.kind) {
    case "aborted":
      return "Request cancelled. You can adjust your inputs and run again.";
    case "config":
      return error.transport === "direct"
        ? "Check NEXT_PUBLIC_UPLOAD_ORIGIN: it must be an exact trusted HTTPS origin with no path, query, credentials, wildcard, or localhost host."
        : "Check server BACKEND_URL configuration and redeploy or restart the frontend.";
    case "auth":
      return "Open Settings and enter a valid Bearer API key (held in memory only).";
    case "payload":
      if (error.transport === "proxy" && process.env.NEXT_PUBLIC_VERCEL_PLATFORM === "1") {
        return "Reduce or compress PDFs below Vercel's 4.5 MB proxy cap, or configure NEXT_PUBLIC_UPLOAD_ORIGIN for direct HTTPS uploads.";
      }
      return "Remove or compress PDFs so each file and the total batch stay within the server limits.";
    case "overload": {
      if (error.retryAfterSeconds != null && error.retryAfterSeconds > 0) {
        return `Server is busy. Wait ${error.retryAfterSeconds}s and retry.`;
      }
      return "Server is temporarily busy or rate-limited. Wait a moment and retry.";
    }
    case "timeout":
      return "The request timed out before finishing. Try fewer or smaller PDFs, then retry.";
    case "network":
      if (error.transport === "direct") {
        return "Could not complete direct HTTPS upload. Verify the API origin is reachable, allows this frontend origin via CORS (TRIADRANK_CORS_ORIGINS), and does not return HTTP redirects.";
      }
      return "Could not reach the backend API through the same-origin proxy. Check that the API server is running and retry.";
    case "validation":
      return "Review the job description, selected category, and uploaded PDF files before retrying.";
    default:
      return error.requestId
        ? `Unexpected server error (ref ${error.requestId}). Retry or inspect server logs.`
        : "Unexpected server error. Retry shortly.";
  }
}

/* ─── Internal Request Helpers ──────────────────────────────── */

function buildHeaders(apiKey?: string, extra?: Record<string, string>): Headers {
  const headers = new Headers(extra);
  const trimmed = apiKey?.trim();
  if (trimmed && isValidBearerToken(trimmed)) {
    headers.set("Authorization", `Bearer ${trimmed}`);
  }
  return headers;
}

function combineSignals(
  external: AbortSignal | undefined,
  timeoutMs: number | undefined,
): { signal: AbortSignal | undefined; cleanup: () => void } {
  if (!timeoutMs && !external) {
    return { signal: undefined, cleanup: () => undefined };
  }
  const controller = new AbortController();
  let timer: ReturnType<typeof setTimeout> | undefined;

  const onExternalAbort = () => {
    controller.abort(external?.reason ?? new DOMException("Cancelled", "AbortError"));
  };

  if (external) {
    if (external.aborted) {
      controller.abort(external.reason ?? new DOMException("Cancelled", "AbortError"));
      return { signal: controller.signal, cleanup: () => undefined };
    }
    external.addEventListener("abort", onExternalAbort, { once: true });
  }

  if (timeoutMs && timeoutMs > 0) {
    timer = setTimeout(() => {
      controller.abort(new DOMException("Request timed out", "TimeoutError"));
    }, timeoutMs);
  }

  return {
    signal: controller.signal,
    cleanup: () => {
      if (timer) clearTimeout(timer);
      external?.removeEventListener("abort", onExternalAbort);
    },
  };
}

function parseErrorPayload(
  status: number,
  rawText: string,
  getHeader: (name: string) => string | null,
  transport?: "proxy" | "direct",
): ApiError {
  let detail = `HTTP ${status}`;
  let documents: ApiDocumentStatus[] = [];
  let code = getHeader("x-error-code");
  let retryable: boolean | undefined;
  const retryAfterSeconds = parseRetryAfterSeconds(getHeader("retry-after"));
  const requestId = getHeader("x-request-id");

  if (rawText) {
    try {
      const body = JSON.parse(rawText) as {
        detail?: unknown;
        code?: unknown;
        retryable?: unknown;
      };
      if (typeof body?.code === "string" && !code) code = body.code;
      if (typeof body?.retryable === "boolean") retryable = body.retryable;

      const info = body?.detail;
      if (typeof info === "string" && info.trim()) {
        detail = info;
      } else if (Array.isArray(info)) {
        const joined = info
          .map((e) => (typeof e === "object" && e && "msg" in e ? String((e as { msg: unknown }).msg) : ""))
          .filter(Boolean)
          .join(". ");
        if (joined) detail = joined;
      } else if (info && typeof info === "object" && "message" in info) {
        const msg = (info as { message?: unknown; documents?: unknown }).message;
        if (typeof msg === "string" && msg.trim()) detail = msg;
        documents = parseDocumentStatuses((info as { documents?: unknown }).documents);
      }
    } catch {
      /* unable to parse body — use default */
    }
  }

  return new ApiError(status, detail, documents, {
    code,
    retryable,
    retryAfterSeconds,
    requestId,
    transport,
  });
}

function mapFetchException(
  err: unknown,
  externalSignal?: AbortSignal,
  transport?: "proxy" | "direct",
): ApiError {
  if (err instanceof ApiError) return err;
  if (externalSignal?.aborted) {
    return new ApiError(499, "Request cancelled.", [], {
      code: "client_cancelled",
      retryable: false,
      kind: "aborted",
      transport,
    });
  }
  if (err instanceof Error && err.name === "TimeoutError") {
    return new ApiError(504, "Request timed out.", [], {
      code: "upstream_timeout",
      retryable: true,
      kind: "timeout",
      transport,
    });
  }
  if (err instanceof Error && err.name === "AbortError") {
    return new ApiError(499, "Request cancelled.", [], {
      code: "client_cancelled",
      retryable: false,
      kind: "aborted",
      transport,
    });
  }
  if (transport === "direct") {
    return new ApiError(
      0,
      "Direct HTTPS upload failed or was blocked (CORS, network, or untrusted redirect).",
      [],
      {
        code: "direct_upload_network_error",
        retryable: true,
        kind: "network",
        transport: "direct",
      },
    );
  }
  return new ApiError(0, "Network error while contacting the backend API.", [], {
    code: "network_error",
    retryable: true,
    kind: "network",
    transport,
  });
}

/* ─── Endpoints ─────────────────────────────────────────────── */

/** Quick connectivity check — returns false instead of throwing. */
export async function healthCheck(options: ApiRequestOptions = {}): Promise<boolean> {
  const { signal, cleanup } = combineSignals(options.signal, options.timeoutMs ?? 5000);
  try {
    const res = await fetch(`${API_BASE}/health`, {
      signal,
      headers: buildHeaders(options.apiKey),
      cache: "no-store",
    });
    return res.ok;
  } catch {
    return false;
  } finally {
    cleanup();
  }
}

/**
 * GET /capabilities — public effective backend limits & API version.
 * Falls back gracefully to DEFAULT_CAPABILITIES when talking to older APIs
 * returning 404/405, and marks `source: "fallback"` honestly.
 */
export async function fetchCapabilities(options: ApiRequestOptions = {}): Promise<CapabilitiesResult> {
  const { signal, cleanup } = combineSignals(options.signal, options.timeoutMs ?? 5000);
  try {
    const res = await fetch(`${API_BASE}/capabilities`, {
      signal,
      cache: "no-store",
    });
    if (res.status === 404 || res.status === 405) {
      return {
        capabilities: DEFAULT_CAPABILITIES,
        source: "fallback",
        warning: "Connected API does not expose /capabilities yet; using default limits.",
      };
    }
    if (!res.ok) {
      return {
        capabilities: DEFAULT_CAPABILITIES,
        source: "fallback",
        warning: `Could not read /capabilities (HTTP ${res.status}); using default limits.`,
      };
    }
    const data: unknown = await res.json();
    const check = checkCapabilitiesContract(data);
    if (!check.ok) {
      return {
        capabilities: DEFAULT_CAPABILITIES,
        source: "fallback",
        warning: `Capabilities response drifted from contract (${check.errors[0]}); using default limits.`,
      };
    }
    return {
      capabilities: data as ApiCapabilities,
      source: "live",
      warning: null,
    };
  } catch {
    return {
      capabilities: DEFAULT_CAPABILITIES,
      source: "fallback",
      warning: "Backend capabilities unreachable; showing default limits until connected.",
    };
  } finally {
    cleanup();
  }
}

function rankPdfsViaXhr(
  formData: FormData,
  options: RankRequestOptions,
  totalBytes: number,
): Promise<ApiRankResponse> {
  return new Promise<ApiRankResponse>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE}/rank/pdf`);
    if (options.timeoutMs && options.timeoutMs > 0) {
      xhr.timeout = options.timeoutMs;
    }
    const trimmedKey = options.apiKey?.trim();
    if (trimmedKey && isValidBearerToken(trimmedKey)) {
      xhr.setRequestHeader("Authorization", `Bearer ${trimmedKey}`);
    }

    const onAbort = () => {
      xhr.abort();
    };
    const cleanup = () => {
      options.signal?.removeEventListener("abort", onAbort);
    };

    if (options.signal) {
      if (options.signal.aborted) {
        reject(new ApiError(499, "Request cancelled.", [], {
          code: "client_cancelled",
          retryable: false,
          kind: "aborted",
        }));
        return;
      }
      options.signal.addEventListener("abort", onAbort, { once: true });
    }

    xhr.upload.onprogress = (event) => {
      const total = event.lengthComputable && event.total > 0 ? event.total : totalBytes;
      const loaded = event.loaded;
      const percent = total > 0 ? Math.min(100, Math.round((loaded / total) * 100)) : null;
      options.onProgress?.({ phase: "uploading", loadedBytes: loaded, totalBytes: total, percent });
    };

    xhr.upload.onload = () => {
      options.onProgress?.({
        phase: "analyzing",
        loadedBytes: totalBytes,
        totalBytes,
        percent: 100,
      });
    };

    xhr.onload = () => {
      cleanup();
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          const data: unknown = JSON.parse(xhr.responseText);
          const check = checkRankResponseContract(data);
          if (!check.ok) {
            reject(new ApiError(502, `Unexpected API response format: ${check.errors[0]}`, [], {
              code: "contract_mismatch",
              retryable: false,
              kind: "server",
            }));
            return;
          }
          resolve(data as ApiRankResponse);
        } catch {
          reject(new ApiError(502, "Backend returned invalid JSON.", [], {
            code: "invalid_json",
            retryable: true,
            kind: "server",
          }));
        }
        return;
      }
      reject(parseErrorPayload(xhr.status, xhr.responseText, (name) => xhr.getResponseHeader(name), "proxy"));
    };

    xhr.onerror = () => {
      cleanup();
      reject(new ApiError(0, "Network error while uploading resumes.", [], {
        code: "network_error",
        retryable: true,
        kind: "network",
        transport: "proxy",
      }));
    };

    xhr.ontimeout = () => {
      cleanup();
      reject(new ApiError(504, "Request timed out before scoring finished.", [], {
        code: "upstream_timeout",
        retryable: true,
        kind: "timeout",
        transport: "proxy",
      }));
    };

    xhr.onabort = () => {
      cleanup();
      reject(new ApiError(499, "Request cancelled.", [], {
        code: "client_cancelled",
        retryable: false,
        kind: "aborted",
        transport: "proxy",
      }));
    };

    xhr.send(formData);
  });
}

/**
 * POST /rank/pdf — upload PDF resumes and run the pipeline.
 *
 * Uses the same-origin `/api/rank/pdf` streaming proxy by default.
 * When `NEXT_PUBLIC_UPLOAD_ORIGIN` is explicitly set to a trusted HTTPS
 * origin, posts directly to `${origin}/rank/pdf` via `fetch()` with
 * `redirect: "error"`, `credentials: "omit"`, and `referrerPolicy: "no-referrer"`
 * so redirects can never be chased and Bearer tokens cannot leak.
 * Invalid `NEXT_PUBLIC_UPLOAD_ORIGIN` fails closed without falling back.
 */
export async function rankPdfs(
  jobDescription: string,
  jobCategory: string,
  files: File[],
  options: RankRequestOptions = {},
): Promise<ApiRankResponse> {
  const transport = options.uploadTransport ?? getUploadTransport();

  if (transport.mode === "invalid") {
    throw new ApiError(
      500,
      transport.error ?? "Invalid NEXT_PUBLIC_UPLOAD_ORIGIN configuration.",
      [],
      {
        code: "direct_upload_config_error",
        retryable: false,
        kind: "config",
        transport: "direct",
      },
    );
  }

  const formData = new FormData();
  formData.append("job_description", jobDescription);
  formData.append("job_category", jobCategory);

  let totalBytes = 0;
  for (const file of files) {
    formData.append("files", file);
    totalBytes += file.size;
  }

  const isDirect = transport.mode === "direct";

  // Same-origin proxy supports byte-level XHR upload progress.
  // Direct cross-origin uploads MUST use fetch() with redirect: "error" because
  // XMLHttpRequest automatically follows HTTP redirects.
  if (!isDirect && options.onProgress && typeof XMLHttpRequest !== "undefined") {
    return rankPdfsViaXhr(formData, options, totalBytes);
  }

  let targetUrl = `${API_BASE}/rank/pdf`;
  if (isDirect) {
    try {
      targetUrl = buildDirectUploadUrl(transport.origin ?? "").href;
    } catch (err) {
      throw new ApiError(
        500,
        err instanceof Error ? err.message : "Invalid NEXT_PUBLIC_UPLOAD_ORIGIN configuration.",
        [],
        {
          code: "direct_upload_config_error",
          retryable: false,
          kind: "config",
          transport: "direct",
        },
      );
    }
    // Honest indeterminate progress for direct fetch uploads (no byte-level progress API on Request body).
    options.onProgress?.({
      phase: "uploading",
      loadedBytes: 0,
      totalBytes,
      percent: null,
    });
  }

  const transportKind = isDirect ? "direct" : "proxy";
  const { signal, cleanup } = combineSignals(options.signal, options.timeoutMs);
  let res: Response;
  try {
    res = await fetch(targetUrl, {
      method: "POST",
      body: formData,
      headers: buildHeaders(options.apiKey),
      signal,
      cache: "no-store",
      ...(isDirect
        ? {
            mode: "cors" as const,
            credentials: "omit" as const,
            redirect: "error" as const,
            referrerPolicy: "no-referrer" as const,
          }
        : {}),
    });
  } catch (err) {
    cleanup();
    throw mapFetchException(err, options.signal, transportKind);
  }

  if (isDirect) {
    options.onProgress?.({
      phase: "analyzing",
      loadedBytes: totalBytes,
      totalBytes,
      percent: 100,
    });
  }

  try {
    if (res.status >= 300 && res.status < 400) {
      throw new ApiError(
        502,
        "Upload endpoint returned an unexpected redirect, which was blocked for security.",
        [],
        {
          code: "redirect_blocked",
          retryable: false,
          kind: "network",
          transport: transportKind,
        },
      );
    }

    if (!res.ok) {
      const rawText = await res.text().catch(() => "");
      throw parseErrorPayload(res.status, rawText, (name) => res.headers.get(name), transportKind);
    }

    const data: unknown = await res.json();
    const check = checkRankResponseContract(data);
    if (!check.ok) {
      throw new ApiError(502, `Unexpected API response format: ${check.errors[0]}`, [], {
        code: "contract_mismatch",
        retryable: false,
        kind: "server",
        transport: transportKind,
      });
    }
    return data as ApiRankResponse;
  } finally {
    cleanup();
  }
}

/** GET /categories — list all supported categories. */
export async function fetchCategories(options: ApiRequestOptions = {}): Promise<string[]> {
  const { signal, cleanup } = combineSignals(options.signal, options.timeoutMs ?? 8000);
  try {
    const res = await fetch(`${API_BASE}/categories`, {
      signal,
      headers: buildHeaders(options.apiKey),
      cache: "no-store",
    });
    if (!res.ok) {
      const rawText = await res.text().catch(() => "");
      const parsed = parseErrorPayload(res.status, rawText, (name) => res.headers.get(name));
      throw new ApiError(
        res.status,
        res.status === 401 || res.status === 403 ? parsed.detail : "Failed to fetch categories",
        [],
        {
          code: parsed.code,
          retryable: parsed.retryable,
          retryAfterSeconds: parsed.retryAfterSeconds,
          requestId: parsed.requestId,
        },
      );
    }
    const data = await res.json();
    return Array.isArray(data?.categories) ? data.categories : [];
  } catch (err) {
    throw mapFetchException(err, options.signal);
  } finally {
    cleanup();
  }
}

export interface ApiRuntimeTiming {
  count: number;
  sample_count: number;
  sum_ms: number;
  mean_ms: number;
  p50_ms: number;
  p95_ms: number;
  p99_ms: number;
  min_ms: number;
  max_ms: number;
  outcomes: Record<string, number>;
}

export interface ApiRuntimeStats {
  source: "live_runtime";
  timestamp_utc: string;
  service_name: string;
  version: string;
  uptime_seconds: number;
  total_requests: number;
  status_counts: Record<string, number>;
  routes: Record<string, ApiRuntimeTiming>;
  stages: Record<string, ApiRuntimeTiming>;
  sample_window_max: number;
  concurrency: {
    max_concurrency: number;
    max_queue: number;
    queue_timeout_seconds: number;
    retry_after_seconds: number;
    active: number;
    queued: number;
    shutting_down: boolean;
    peak_active: number;
    peak_queued: number;
    accepted_total: number;
    completed_total: number;
    rejected_full_total: number;
    rejected_shutdown_total: number;
    queue_timeout_total: number;
    cancelled_total: number;
    error_total: number;
  };
  otel: {
    enabled: boolean;
    sdk_available: boolean;
    active: boolean;
    exporter_mode: string;
    external_export_enabled: boolean;
  };
  pipeline_ready: boolean;
  models_loaded: boolean;
  gliner_status: string | null;
  registry: {
    registry_id: string | null;
    schema_version: string | null;
    generated_at_utc: string | null;
    config_fingerprint_short: string;
    approval_status: string;
    model_fingerprints: Array<{
      role: string | null;
      version: string | null;
      partial_sha256_16: string | null;
      size_bytes: number | null;
    }>;
  } | null;
  contains_private_data: boolean;
}

export interface ApiPhase4SummaryStats {
  n: number;
  total_ms?: number;
  mean_ms: number;
  p50_ms: number;
  p95_ms: number;
  p99_ms: number;
  min_ms: number;
  max_ms: number;
}

export interface ApiPhase4Diagnostics {
  source_artifact: string;
  schema_version: string | null;
  generated_at_utc: string | null;
  scope: string | null;
  environment: {
    python_version?: string;
    platform?: string;
    processor?: string;
    cpu_count_logical?: number;
    torch_version?: string;
    torch_num_threads?: number;
    transformers_version?: string;
    git_sha?: string;
  } | null;
  models: Record<
    string,
    {
      path?: string;
      size_bytes?: number;
      partial_sha256_16?: string;
      sha256_short?: string;
    }
  >;
  comparison: {
    pdf_synthetic_before_mean_ms?: number | null;
    pdf_synthetic_after_mean_ms?: number | null;
    pdf_synthetic_delta_pct?: number | null;
    pdf_real_before_mean_ms?: number | null;
    pdf_real_after_mean_ms?: number | null;
    pdf_real_delta_pct?: number | null;
    pipeline_before_mean_ms?: number | null;
    pipeline_after_mean_ms?: number | null;
    pipeline_delta_pct?: number | null;
    evidence_before_mean_ms?: number | null;
    evidence_after_mean_ms?: number | null;
    evidence_delta_pct?: number | null;
    parity_match?: boolean | null;
    pdf_synthetic_parity_match?: boolean | null;
  } | null;
  stages_after_ms: Record<string, ApiPhase4SummaryStats>;
  load_test: {
    endpoint?: string;
    scope?: string;
    fixture_type?: string;
    cold_summary?: {
      total_requests: number;
      success_count: number;
      overload_count: number;
      timeout_count: number;
      error_count: number;
      throughput_rps: number;
      latency_ms: ApiPhase4SummaryStats;
    };
    warm_summary?: {
      total_requests: number;
      success_count: number;
      overload_count: number;
      timeout_count: number;
      error_count: number;
      throughput_rps: number;
      latency_ms: ApiPhase4SummaryStats;
    };
    by_concurrency?: Array<{
      concurrency: number;
      total_requests: number;
      success_count: number;
      overload_count: number;
      timeout_count: number;
      error_count: number;
      throughput_rps: number;
      latency_ms: ApiPhase4SummaryStats;
    }>;
    health_during_load?: {
      probe_count: number;
      ok_count: number;
      availability_pct: number;
      latency_ms: ApiPhase4SummaryStats;
    };
  } | null;
  release_gate: {
    passed?: boolean;
    exit_code?: number;
    evidence_status?: string;
    approval_note?: string;
  } | null;
  limitations: string[];
  contains_private_data: boolean;
}

/** GET /runtime/stats — live aggregate backend runtime telemetry. */
export async function fetchRuntimeStats(options: ApiRequestOptions = {}): Promise<ApiRuntimeStats> {
  const { signal, cleanup } = combineSignals(options.signal, options.timeoutMs ?? 5000);
  try {
    const res = await fetch(`${API_BASE}/runtime/stats`, {
      signal,
      headers: buildHeaders(options.apiKey),
      cache: "no-store",
    });
    if (!res.ok) {
      const rawText = await res.text().catch(() => "");
      const parsed = parseErrorPayload(res.status, rawText, (name) => res.headers.get(name));
      throw new ApiError(
        res.status,
        res.status === 401 || res.status === 403
          ? parsed.detail
          : `Runtime stats unavailable (HTTP ${res.status})`,
        [],
        {
          code: parsed.code,
          retryable: parsed.retryable,
          retryAfterSeconds: parsed.retryAfterSeconds,
          requestId: parsed.requestId,
        },
      );
    }
    return res.json();
  } catch (err) {
    throw mapFetchException(err, options.signal);
  } finally {
    cleanup();
  }
}

/** GET /diagnostics/phase4 — saved Phase 4 benchmark artifact; returns null when unavailable. */
export async function fetchPhase4Diagnostics(
  options: ApiRequestOptions = {},
): Promise<ApiPhase4Diagnostics | null> {
  const { signal, cleanup } = combineSignals(options.signal, options.timeoutMs ?? 5000);
  try {
    const res = await fetch(`${API_BASE}/diagnostics/phase4`, {
      signal,
      headers: buildHeaders(options.apiKey),
      cache: "no-store",
    });
    if (!res.ok) return null;
    return res.json();
  } catch {
    return null;
  } finally {
    cleanup();
  }
}

/** GET /diagnostics/phase2 — aggregate Phase 2 report; returns null when unavailable. */
export async function fetchPhase2Diagnostics(
  options: ApiRequestOptions = {},
): Promise<ApiPhase2Diagnostics | null> {
  const { signal, cleanup } = combineSignals(options.signal, options.timeoutMs ?? 5000);
  try {
    const res = await fetch(`${API_BASE}/diagnostics/phase2`, {
      signal,
      headers: buildHeaders(options.apiKey),
      cache: "no-store",
    });
    if (!res.ok) return null;
    return res.json();
  } catch {
    return null;
  } finally {
    cleanup();
  }
}
