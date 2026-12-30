/* ─── Runtime API Contract Checks & Legacy Validators ─────────
 * Detects response shape / type drift between the FastAPI backend
 * and frontend TypeScript interfaces with zero runtime deps.
 * ──────────────────────────────────────────────────────────── */

import type {
  ApiCapabilities,
  ApiDocumentStatus,
  ApiRankResponse,
} from "@/lib/api";

export interface ContractResult {
  ok: boolean;
  errors: string[];
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isPositiveInt(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value) && value > 0;
}

function isString(value: unknown): value is string {
  return typeof value === "string";
}

function isBoolean(value: unknown): value is boolean {
  return typeof value === "boolean";
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === "string");
}

function finish(errors: string[]): ContractResult {
  return { ok: errors.length === 0, errors };
}

export function checkCapabilitiesContract(data: unknown): ContractResult {
  const errors: string[] = [];
  if (!isPlainObject(data)) return finish(["capabilities payload must be an object"]);

  if (!isString(data.version) || !data.version.trim()) {
    errors.push("capabilities.version must be a non-empty string");
  }
  if (!isPositiveInt(data.max_pdf_files)) {
    errors.push("capabilities.max_pdf_files must be a positive integer");
  }
  if (!isPositiveInt(data.max_pdf_bytes)) {
    errors.push("capabilities.max_pdf_bytes must be a positive integer");
  }
  if (!isPositiveInt(data.max_batch_bytes)) {
    errors.push("capabilities.max_batch_bytes must be a positive integer");
  }
  if (!isPositiveInt(data.max_job_description_chars)) {
    errors.push("capabilities.max_job_description_chars must be a positive integer");
  }
  if (!isBoolean(data.auth_required)) {
    errors.push("capabilities.auth_required must be a boolean");
  }
  return finish(errors);
}

export function checkCategoriesContract(data: unknown): ContractResult {
  const errors: string[] = [];
  if (!isPlainObject(data)) return finish(["categories payload must be an object"]);
  if (data.categories !== undefined && !isStringArray(data.categories)) {
    errors.push("categories.categories must be a string array");
  }
  if (data.count !== undefined && !isFiniteNumber(data.count)) {
    errors.push("categories.count must be a finite number");
  }
  return finish(errors);
}

export function checkDocumentStatusContract(doc: unknown, idx: number): string[] {
  const prefix = `documents[${idx}]`;
  if (!isPlainObject(doc)) return [`${prefix} must be an object`];
  const errors: string[] = [];
  if (!isFiniteNumber(doc.index)) errors.push(`${prefix}.index must be a number`);
  if (!isString(doc.document_id)) errors.push(`${prefix}.document_id must be a string`);
  if (!isString(doc.filename)) errors.push(`${prefix}.filename must be a string`);
  if (doc.status !== "ranked" && doc.status !== "not_returned" && doc.status !== "skipped") {
    errors.push(`${prefix}.status must be ranked | not_returned | skipped`);
  }
  if (doc.candidate_id !== undefined && doc.candidate_id !== null && !isString(doc.candidate_id)) {
    errors.push(`${prefix}.candidate_id must be string | null`);
  }
  if (doc.code !== undefined && doc.code !== null && !isString(doc.code)) {
    errors.push(`${prefix}.code must be string | null`);
  }
  if (doc.message !== undefined && doc.message !== null && !isString(doc.message)) {
    errors.push(`${prefix}.message must be string | null`);
  }
  return errors;
}

export function checkCandidateOutputContract(cand: unknown, idx: number): string[] {
  const prefix = `results[${idx}]`;
  if (!isPlainObject(cand)) return [`${prefix} must be an object`];
  const errors: string[] = [];

  if (!isFiniteNumber(cand.rank)) errors.push(`${prefix}.rank must be a number`);
  if (!isString(cand.candidate_id)) errors.push(`${prefix}.candidate_id must be a string`);
  if (!isFiniteNumber(cand.final_score)) errors.push(`${prefix}.final_score must be a number`);
  if (!isFiniteNumber(cand.raw_score)) errors.push(`${prefix}.raw_score must be a number`);
  if (!isString(cand.label)) errors.push(`${prefix}.label must be a string`);

  if (!isPlainObject(cand.label_probabilities)) {
    errors.push(`${prefix}.label_probabilities must be an object`);
  } else {
    for (const key of ["good_fit", "potential_fit", "bad_fit"]) {
      if (!isFiniteNumber(cand.label_probabilities[key])) {
        errors.push(`${prefix}.label_probabilities.${key} must be a number`);
      }
    }
  }

  if (!isPlainObject(cand.category)) {
    errors.push(`${prefix}.category must be an object`);
  } else {
    if (!isString(cand.category.predicted)) errors.push(`${prefix}.category.predicted must be a string`);
    if (!isBoolean(cand.category.match)) errors.push(`${prefix}.category.match must be a boolean`);
    if (!isFiniteNumber(cand.category.confidence)) errors.push(`${prefix}.category.confidence must be a number`);
  }

  if (!isFiniteNumber(cand.skill_overlap)) errors.push(`${prefix}.skill_overlap must be a number`);
  if (!isFiniteNumber(cand.keyword_overlap)) errors.push(`${prefix}.keyword_overlap must be a number`);
  if (!isStringArray(cand.skills)) errors.push(`${prefix}.skills must be a string array`);
  if (!isFiniteNumber(cand.experience_years)) errors.push(`${prefix}.experience_years must be a number`);
  if (!isStringArray(cand.education)) errors.push(`${prefix}.education must be a string array`);
  if (!isFiniteNumber(cand.processing_time)) errors.push(`${prefix}.processing_time must be a number`);

  if (cand.score_breakdown !== undefined && cand.score_breakdown !== null) {
    if (!isPlainObject(cand.score_breakdown)) {
      errors.push(`${prefix}.score_breakdown must be object | null`);
    } else {
      const mode = cand.score_breakdown.mode;
      if (mode !== "weighted" && mode !== "coverage" && mode !== "legacy") {
        errors.push(`${prefix}.score_breakdown.mode must be weighted | coverage | legacy`);
      }
      if (!Array.isArray(cand.score_breakdown.components)) {
        errors.push(`${prefix}.score_breakdown.components must be an array`);
      }
    }
  }

  return errors;
}

export function checkRankResponseContract(data: unknown): ContractResult {
  const errors: string[] = [];
  if (!isPlainObject(data)) return finish(["rank response must be an object"]);

  if (!isString(data.job_id)) errors.push("job_id must be a string");
  if (!isString(data.job_category)) errors.push("job_category must be a string");
  if (!isFiniteNumber(data.total_candidates)) errors.push("total_candidates must be a number");
  if (!isFiniteNumber(data.returned_candidates)) errors.push("returned_candidates must be a number");
  if (!isFiniteNumber(data.processing_time_seconds)) errors.push("processing_time_seconds must be a number");

  if (!Array.isArray(data.results)) {
    errors.push("results must be an array");
  } else {
    data.results.forEach((cand, idx) => {
      errors.push(...checkCandidateOutputContract(cand, idx));
    });
  }

  if (data.documents !== undefined) {
    if (!Array.isArray(data.documents)) {
      errors.push("documents must be an array");
    } else {
      data.documents.forEach((doc, idx) => {
        errors.push(...checkDocumentStatusContract(doc, idx));
      });
    }
  }

  return finish(errors);
}

export function checkRuntimeStatsContract(data: unknown): ContractResult {
  const errors: string[] = [];
  if (!isPlainObject(data)) return finish(["runtime stats payload must be an object"]);

  if (data.source !== "live_runtime") errors.push("runtime.source must be 'live_runtime'");
  if (!isString(data.service_name)) errors.push("runtime.service_name must be a string");
  if (!isString(data.version)) errors.push("runtime.version must be a string");
  if (!isFiniteNumber(data.uptime_seconds)) errors.push("runtime.uptime_seconds must be a number");
  if (!isFiniteNumber(data.total_requests)) errors.push("runtime.total_requests must be a number");
  if (!isBoolean(data.pipeline_ready)) errors.push("runtime.pipeline_ready must be a boolean");
  if (!isBoolean(data.models_loaded)) errors.push("runtime.models_loaded must be a boolean");
  if (!isPlainObject(data.concurrency)) {
    errors.push("runtime.concurrency must be an object");
  } else {
    for (const key of ["max_concurrency", "max_queue", "active", "queued", "retry_after_seconds"]) {
      if (!isFiniteNumber(data.concurrency[key])) {
        errors.push(`runtime.concurrency.${key} must be a number`);
      }
    }
  }
  if (!isPlainObject(data.otel)) {
    errors.push("runtime.otel must be an object");
  } else if (!isBoolean(data.otel.external_export_enabled)) {
    errors.push("runtime.otel.external_export_enabled must be a boolean");
  }
  return finish(errors);
}

/**
 * Safely parse and validate a capabilities payload, rejecting invalid fields.
 */
export function parseCapabilities(data: unknown): ApiCapabilities | null {
  const check = checkCapabilitiesContract(data);
  if (!check.ok) return null;
  return data as ApiCapabilities;
}

/**
 * Safely parse and validate an old-session sandbox_results JSON string.
 * Returns null if missing, malformed, or failing contract validation.
 */
export function parseLegacyStoredRun(
  raw: string | null | undefined,
): { response: ApiRankResponse; submittedJd: string } | null {
  if (!raw || typeof raw !== "string") return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return null;
  }
  if (!checkRankResponseContract(parsed).ok) return null;
  const obj = parsed as ApiRankResponse & { submitted_jd?: unknown };
  const submittedJd = typeof obj.submitted_jd === "string" ? obj.submitted_jd : "";
  return { response: obj, submittedJd };
}

/**
 * Safely filter per-document statuses returned in error responses.
 */
export function parseDocumentStatuses(raw: unknown): ApiDocumentStatus[] {
  if (!Array.isArray(raw)) return [];
  return raw.filter((doc, idx) => checkDocumentStatusContract(doc, idx).length === 0) as ApiDocumentStatus[];
}

export interface BatchFileLike {
  name: string;
  size: number;
}

export interface UploadValidationResult {
  ok: boolean;
  totalBytes: number;
  jdChars: number;
  oversizedFileIndices: number[];
  emptyFileIndices: number[];
  nonPdfFileIndices: number[];
  issues: string[];
  needsAuth: boolean;
}

/** Count Unicode code points to align with Python's `len(str)`. */
export function countCodePoints(text: string): number {
  let count = 0;
  for (const _ of text) {
    void _;
    count += 1;
  }
  return count;
}

function formatMiBCompact(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
}

/**
 * Validate a ranking submission dynamically against backend `/capabilities`.
 * Enforces file count, per-file size, aggregate batch SUM(file.size),
 * job description code-point length, PDF extension, and optional auth gate.
 */
export function validateBatchUpload(
  jobDescription: string,
  files: BatchFileLike[],
  capabilities: ApiCapabilities,
  options: { apiKey?: string; requireFiles?: boolean } = {},
): UploadValidationResult {
  const issues: string[] = [];
  const jdChars = countCodePoints(jobDescription);
  const trimmedJd = jobDescription.trim();
  const totalBytes = files.reduce((sum, f) => sum + (Number.isFinite(f.size) ? f.size : 0), 0);
  const oversizedFileIndices: number[] = [];
  const emptyFileIndices: number[] = [];
  const nonPdfFileIndices: number[] = [];
  const needsAuth = capabilities.auth_required && !(options.apiKey?.trim());

  if (!trimmedJd) {
    issues.push("Provide a job description.");
  } else if (jdChars > capabilities.max_job_description_chars) {
    issues.push(
      `Job description (${jdChars.toLocaleString()} chars) exceeds the limit of ${capabilities.max_job_description_chars.toLocaleString()} chars.`,
    );
  }

  const requireFiles = options.requireFiles ?? true;
  if (requireFiles && files.length === 0) {
    issues.push("Upload at least one PDF resume to rank.");
  }

  if (files.length > capabilities.max_pdf_files) {
    issues.push(
      `Too many files (${files.length}). Maximum allowed is ${capabilities.max_pdf_files}.`,
    );
  }

  files.forEach((file, idx) => {
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      nonPdfFileIndices.push(idx);
    }
    if (file.size === 0) {
      emptyFileIndices.push(idx);
    }
    if (file.size > capabilities.max_pdf_bytes) {
      oversizedFileIndices.push(idx);
    }
  });

  if (nonPdfFileIndices.length > 0) {
    issues.push(
      `Only .pdf files are accepted (${nonPdfFileIndices.length} unsupported).`,
    );
  }

  if (emptyFileIndices.length > 0) {
    issues.push(
      `${emptyFileIndices.length} empty PDF ${emptyFileIndices.length === 1 ? "file is" : "files are"} selected (0 bytes).`,
    );
  }

  if (oversizedFileIndices.length > 0) {
    issues.push(
      `${oversizedFileIndices.length} ${oversizedFileIndices.length === 1 ? "file exceeds" : "files exceed"} the per-file limit of ${formatMiBCompact(capabilities.max_pdf_bytes)}.`,
    );
  }

  if (totalBytes > capabilities.max_batch_bytes) {
    issues.push(
      `Combined batch size (${formatMiBCompact(totalBytes)}) exceeds the batch limit of ${formatMiBCompact(capabilities.max_batch_bytes)}.`,
    );
  }

  if (needsAuth) {
    issues.push("API Bearer key required. Open Settings to enter a key (held in memory only).");
  }

  return {
    ok: issues.length === 0,
    totalBytes,
    jdChars,
    oversizedFileIndices,
    emptyFileIndices,
    nonPdfFileIndices,
    issues,
    needsAuth,
  };
}
