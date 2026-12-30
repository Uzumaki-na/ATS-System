import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { fetchRuntimeStats, fetchPhase4Diagnostics, ApiError } from "../../lib/api";

function jsonRes(body: unknown, init: { status?: number } = {}): Response {
  return new Response(JSON.stringify(body), {
    status: init.status ?? 200,
    headers: { "content-type": "application/json" },
  });
}

describe("Phase 4 telemetry API helpers", () => {
  beforeEach(() => vi.stubGlobal("fetch", vi.fn()));
  afterEach(() => vi.unstubAllGlobals());

  it("fetchRuntimeStats returns live runtime payload", async () => {
    const payload = {
      source: "live_runtime",
      timestamp_utc: "2026-12-30T10:00:00Z",
      service_name: "triadrank-ats-api",
      version: "1.1.1",
      uptime_seconds: 12.3,
      total_requests: 5,
      status_counts: { "2xx": 5 },
      routes: {},
      stages: {},
      sample_window_max: 512,
      concurrency: {
        max_concurrency: 1,
        max_queue: 4,
        queue_timeout_seconds: 15,
        retry_after_seconds: 1,
        active: 0,
        queued: 0,
        shutting_down: false,
        peak_active: 1,
        peak_queued: 1,
        accepted_total: 2,
        completed_total: 2,
        rejected_full_total: 0,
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
      registry: null,
      contains_private_data: false,
    };
    vi.mocked(globalThis.fetch).mockResolvedValueOnce(jsonRes(payload));
    const res = await fetchRuntimeStats();
    expect(res.source).toBe("live_runtime");
    expect(res.concurrency.max_concurrency).toBe(1);
    expect(res.otel.external_export_enabled).toBe(false);
  });

  it("fetchRuntimeStats throws ApiError on failure", async () => {
    vi.mocked(globalThis.fetch).mockResolvedValueOnce(jsonRes({}, { status: 503 }));
    await expect(fetchRuntimeStats()).rejects.toBeInstanceOf(ApiError);
  });

  it("fetchPhase4Diagnostics returns null on 404 or network error", async () => {
    vi.mocked(globalThis.fetch).mockResolvedValueOnce(jsonRes({}, { status: 404 }));
    expect(await fetchPhase4Diagnostics()).toBeNull();
    vi.mocked(globalThis.fetch).mockRejectedValueOnce(new Error("offline"));
    expect(await fetchPhase4Diagnostics()).toBeNull();
  });
});
