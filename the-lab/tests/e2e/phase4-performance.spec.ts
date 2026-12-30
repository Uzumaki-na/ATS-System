import { test, expect } from "@playwright/test";
import type { ApiPhase4Diagnostics, ApiRuntimeStats } from "../../lib/api";

const runtimeMock: ApiRuntimeStats = {
  source: "live_runtime",
  timestamp_utc: "2026-12-30T10:30:00Z",
  service_name: "triadrank-ats-api",
  version: "1.1.1",
  uptime_seconds: 125.4,
  total_requests: 14,
  status_counts: { "2xx": 12, "5xx": 2 },
  sample_window_max: 512,
  routes: {
    "GET /health": {
      count: 6,
      sample_count: 6,
      sum_ms: 12.0,
      mean_ms: 2.0,
      p50_ms: 1.8,
      p95_ms: 3.1,
      p99_ms: 3.4,
      min_ms: 1.1,
      max_ms: 3.5,
      outcomes: { ok: 6 },
    },
    "POST /rank/pdf": {
      count: 8,
      sample_count: 8,
      sum_ms: 18400.0,
      mean_ms: 2300.0,
      p50_ms: 2250.0,
      p95_ms: 2600.0,
      p99_ms: 2700.0,
      min_ms: 2050.0,
      max_ms: 2720.0,
      outcomes: { ok: 6, overloaded: 2 },
    },
  },
  stages: {
    pdf_parse: {
      count: 6,
      sample_count: 6,
      sum_ms: 600.0,
      mean_ms: 100.0,
      p50_ms: 95.0,
      p95_ms: 120.0,
      p99_ms: 125.0,
      min_ms: 88.0,
      max_ms: 128.0,
      outcomes: { ok: 6 },
    },
  },
  concurrency: {
    max_concurrency: 1,
    max_queue: 4,
    queue_timeout_seconds: 15,
    retry_after_seconds: 1,
    active: 0,
    queued: 0,
    shutting_down: false,
    peak_active: 1,
    peak_queued: 2,
    accepted_total: 6,
    completed_total: 6,
    rejected_full_total: 2,
    rejected_shutdown_total: 0,
    queue_timeout_total: 0,
    cancelled_total: 0,
    error_total: 0,
  },
  otel: {
    enabled: false,
    sdk_available: false,
    active: false,
    exporter_mode: "none",
    external_export_enabled: false,
  },
  pipeline_ready: true,
  models_loaded: true,
  gliner_status: "fallback_regex",
  registry: {
    registry_id: "triadrank-local-1.1.1",
    schema_version: "1.0.0",
    generated_at_utc: "2026-12-30T10:20:00Z",
    config_fingerprint_short: "abcd1234ef567890",
    approval_status: "pending_human_review",
    model_fingerprints: [],
  },
  contains_private_data: false,
};

const savedMock: ApiPhase4Diagnostics = {
  source_artifact: "docs/phase4/results.json",
  schema_version: "1.0.0",
  generated_at_utc: "2026-12-30T10:25:00Z",
  scope: "local_cpu_only",
  environment: {
    python_version: "3.11.15",
    torch_version: "2.9.1+cpu",
    torch_num_threads: 4,
    cpu_count_logical: 16,
    git_sha: "3012968",
  },
  models: {},
  comparison: {
    pdf_synthetic_before_mean_ms: 746.3,
    pdf_synthetic_after_mean_ms: 375.0,
    pdf_synthetic_delta_pct: -49.8,
    pdf_real_before_mean_ms: 2920.4,
    pdf_real_after_mean_ms: 1480.0,
    pdf_real_delta_pct: -49.3,
    pipeline_before_mean_ms: 2151.6,
    pipeline_after_mean_ms: 2120.0,
    pipeline_delta_pct: -1.5,
    parity_match: true,
    pdf_synthetic_parity_match: true,
  },
  stages_after_ms: {
    total_ms: { n: 12, mean_ms: 2120.0, p50_ms: 2100.0, p95_ms: 2400.0, p99_ms: 2450.0, min_ms: 1850.0, max_ms: 2460.0 },
  },
  load_test: {
    endpoint: "/rank/single",
    by_concurrency: [
      {
        concurrency: 1,
        total_requests: 6,
        success_count: 6,
        overload_count: 0,
        timeout_count: 0,
        error_count: 0,
        throughput_rps: 2.1,
        latency_ms: { n: 6, mean_ms: 470, p50_ms: 460, p95_ms: 510, p99_ms: 515, min_ms: 420, max_ms: 520 },
      },
    ],
    health_during_load: {
      probe_count: 10,
      ok_count: 10,
      availability_pct: 100,
      latency_ms: { n: 10, mean_ms: 2.1, p50_ms: 1.9, p95_ms: 3.5, p99_ms: 3.8, min_ms: 1.2, max_ms: 3.9 },
    },
  },
  release_gate: {
    passed: true,
    exit_code: 0,
    evidence_status: "synthetic_and_measured_only",
    approval_note: "Automated gate result only; does not grant human release approval.",
  },
  limitations: ["Local single-host CPU benchmark only."],
  contains_private_data: false,
};

test.beforeEach(async ({ page }) => {
  await page.route("**/api/capabilities", (route) =>
    route.fulfill({
      json: {
        version: "2.0.0",
        max_pdf_files: 20,
        max_pdf_bytes: 10_485_760,
        max_batch_bytes: 26_214_400,
        max_job_description_chars: 30_000,
        auth_required: false,
      },
    }),
  );
});

test("renders live runtime and saved benchmark sections distinctly with refresh", async ({ page }) => {
  let hits = 0;
  await page.route("**/api/runtime/stats", (route) => {
    hits += 1;
    return route.fulfill({ json: { ...runtimeMock, total_requests: 14 + hits } });
  });
  await page.route("**/api/diagnostics/phase4", (route) => route.fulfill({ json: savedMock }));

  await page.goto("/performance", { waitUntil: "domcontentloaded" });
  await expect(page.getByRole("heading", { name: /Performance & Reliability Dashboard/i })).toBeVisible();
  await expect(page.getByText("Live Backend Runtime")).toBeVisible();
  await expect(page.getByText("Saved CPU Benchmark & Load Test")).toBeVisible();
  await expect(page.getByText("READY")).toBeVisible();
  await expect(page.getByText("POST /rank/pdf")).toBeVisible();
  await expect(page.getByText("pdf_parse")).toBeVisible();
  await expect(page.getByText("EXACT")).toBeVisible();
  await expect(page.getByText(/100% \(10\/10 probes/)).toBeVisible();
  await expect(page.getByText(/Automated gate result only/i)).toBeVisible();

  await page.getByRole("button", { name: /Refresh/i }).click();
  await expect.poll(() => hits).toBeGreaterThanOrEqual(2);
});

test("handles offline runtime and missing saved benchmark honestly without fake data", async ({ page }) => {
  await page.route("**/api/runtime/stats", (route) => route.fulfill({ status: 503, json: { detail: "down" } }));
  await page.route("**/api/diagnostics/phase4", (route) => route.fulfill({ status: 404, json: { detail: "missing" } }));

  await page.goto("/performance", { waitUntil: "domcontentloaded" });
  await expect(page.getByRole("alert").filter({ hasText: /unreachable/i })).toBeVisible();
  await expect(page.getByText(/No saved Phase 4 benchmark artifact/i)).toBeVisible();
});

test("handles empty live runtime tables cleanly", async ({ page }) => {
  await page.route("**/api/runtime/stats", (route) =>
    route.fulfill({ json: { ...runtimeMock, total_requests: 0, routes: {}, stages: {}, registry: null } }),
  );
  await page.route("**/api/diagnostics/phase4", (route) => route.fulfill({ status: 404, json: {} }));

  await page.goto("/performance", { waitUntil: "domcontentloaded" });
  await expect(page.getByText(/No HTTP requests recorded yet/i)).toBeVisible();
  await expect(page.getByText(/No inference stages recorded yet/i)).toBeVisible();
  await expect(page.getByText(/unregistered dev mode/i)).toBeVisible();
});
