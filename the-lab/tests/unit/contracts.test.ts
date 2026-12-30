import { describe, it, expect } from "vitest";
import {
  checkCapabilitiesContract,
  checkRankResponseContract,
  checkRuntimeStatsContract,
  countCodePoints,
  parseCapabilities,
  parseLegacyStoredRun,
  validateBatchUpload,
} from "../../lib/contracts";
import { DEFAULT_CAPABILITIES } from "../../lib/api";

describe("checkCapabilitiesContract", () => {
  it("accepts the exact public GET /capabilities shape", () => {
    expect(checkCapabilitiesContract({
      version: "2.0.0",
      max_pdf_files: 20,
      max_pdf_bytes: 10485760,
      max_batch_bytes: 26214400,
      max_job_description_chars: 30000,
      auth_required: false,
    })).toEqual({ ok: true, errors: [] });

    expect(parseCapabilities(DEFAULT_CAPABILITIES)).toEqual(DEFAULT_CAPABILITIES);
  });

  it("rejects missing, non-positive, or wrong-typed fields", () => {
    const bad = checkCapabilitiesContract({
      version: "",
      max_pdf_files: 0,
      max_pdf_bytes: -1,
      max_batch_bytes: "26214400",
      max_job_description_chars: 12.5,
      auth_required: "false",
    });
    expect(bad.ok).toBe(false);
    expect(bad.errors).toHaveLength(6);
    expect(parseCapabilities(null)).toBeNull();
  });
});

describe("validateBatchUpload", () => {
  const tightCaps = {
    version: "2.0.0",
    max_pdf_files: 2,
    max_pdf_bytes: 100,
    max_batch_bytes: 150,
    max_job_description_chars: 20,
    auth_required: true,
  };

  it("accepts valid batch within all dynamic limits and with Bearer key", () => {
    const res = validateBatchUpload(
      "Python engineer",
      [
        { name: "a.pdf", size: 70 },
        { name: "b.pdf", size: 80 },
      ],
      tightCaps,
      { apiKey: "secret-key" },
    );
    expect(res.ok).toBe(true);
    expect(res.totalBytes).toBe(150);
    expect(res.issues).toEqual([]);
  });

  it("catches batch SUM overflow even when each individual file fits max_pdf_bytes", () => {
    const res = validateBatchUpload(
      "Python engineer",
      [
        { name: "a.pdf", size: 90 },
        { name: "b.pdf", size: 90 },
      ],
      tightCaps,
      { apiKey: "secret-key" },
    );
    expect(res.ok).toBe(false);
    expect(res.oversizedFileIndices).toEqual([]);
    expect(res.totalBytes).toBe(180);
    expect(res.issues.some((msg) => msg.includes("Combined batch size"))).toBe(true);
  });

  it("catches per-file overflow, file count overflow, non-PDF, empty file, JD length, and missing auth", () => {
    const res = validateBatchUpload(
      "A".repeat(25),
      [
        { name: "huge.pdf", size: 120 },
        { name: "empty.pdf", size: 0 },
        { name: "notes.txt", size: 10 },
      ],
      tightCaps,
    );
    expect(res.ok).toBe(false);
    expect(res.oversizedFileIndices).toEqual([0]);
    expect(res.emptyFileIndices).toEqual([1]);
    expect(res.nonPdfFileIndices).toEqual([2]);
    expect(res.needsAuth).toBe(true);
    expect(res.issues.length).toBeGreaterThanOrEqual(5);
  });

  it("counts Unicode code points to match Python len(str)", () => {
    expect(countCodePoints("a🚀b")).toBe(3);
    expect("a🚀b".length).toBe(4);
  });
});

describe("checkRankResponseContract & parseLegacyStoredRun", () => {
  const validRun = {
    job_id: "j1",
    job_category: "ENGINEERING",
    total_candidates: 1,
    returned_candidates: 1,
    processing_time_seconds: 0.4,
    results: [
      {
        rank: 1,
        candidate_id: "r1.pdf",
        final_score: 0.7,
        raw_score: 0.65,
        label: "Good Fit",
        label_probabilities: { good_fit: 0.7, potential_fit: 0.2, bad_fit: 0.1 },
        category: { predicted: "ENGINEERING", match: true, confidence: 0.9 },
        skill_overlap: 0.5,
        keyword_overlap: 0.4,
        skills: ["Python"],
        experience_years: 5,
        education: ["B.S. CS"],
        processing_time: 0.4,
      },
    ],
    submitted_jd: "Senior Python Engineer",
  };

  it("validates well-formed rank responses and parses legacy stored runs", () => {
    expect(checkRankResponseContract(validRun).ok).toBe(true);
    const parsed = parseLegacyStoredRun(JSON.stringify(validRun));
    expect(parsed?.submittedJd).toBe("Senior Python Engineer");
    expect(parsed?.response.results).toHaveLength(1);
  });

  it("rejects malformed or drifted legacy payloads", () => {
    expect(parseLegacyStoredRun("{bad")).toBeNull();
    expect(parseLegacyStoredRun(JSON.stringify({ results: "nope" }))).toBeNull();
  });
});

describe("checkRuntimeStatsContract", () => {
  it("validates expected live runtime shape and rejects drift", () => {
    expect(checkRuntimeStatsContract({
      source: "live_runtime",
      service_name: "triadrank-ats-api",
      version: "2.0.0",
      uptime_seconds: 5,
      total_requests: 1,
      pipeline_ready: true,
      models_loaded: true,
      concurrency: {
        max_concurrency: 1,
        max_queue: 4,
        active: 0,
        queued: 0,
        retry_after_seconds: 1,
      },
      otel: { external_export_enabled: false },
    }).ok).toBe(true);

    expect(checkRuntimeStatsContract({ source: "cached" }).ok).toBe(false);
  });
});
