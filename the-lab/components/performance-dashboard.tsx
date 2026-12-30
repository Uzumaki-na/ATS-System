"use client";

import { useCallback, useEffect, useState } from "react";
import { RefreshCw, Activity, Gauge, Server, ShieldCheck } from "lucide-react";
import {
  ApiError,
  fetchPhase4Diagnostics,
  fetchRuntimeStats,
  type ApiPhase4Diagnostics,
  type ApiRuntimeStats,
} from "@/lib/api";
import { useAppState } from "@/components/app-state";

function fmtMs(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return `${value.toFixed(value >= 100 ? 1 : 2)} ms`;
}

function fmtPct(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  const sign = value > 0 ? "+" : "";
  return `${sign}${value.toFixed(1)}%`;
}

function fmtUptime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "—";
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  if (seconds < 3600) return `${(seconds / 60).toFixed(1)} min`;
  return `${(seconds / 3600).toFixed(1)} hr`;
}

function fmtTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  try {
    return new Date(iso).toLocaleString();
  } catch {
    return iso;
  }
}

export default function PerformanceDashboard() {
  const { apiKey, setSettingsOpen } = useAppState();
  const [runtime, setRuntime] = useState<ApiRuntimeStats | null>(null);
  const [runtimeError, setRuntimeError] = useState<string>("");
  const [runtimeAuthError, setRuntimeAuthError] = useState<boolean>(false);
  const [runtimeLoading, setRuntimeLoading] = useState<boolean>(true);

  const [saved, setSaved] = useState<ApiPhase4Diagnostics | null>(null);
  const [savedLoading, setSavedLoading] = useState<boolean>(true);
  const [savedUnavailable, setSavedUnavailable] = useState<boolean>(false);

  const [autoRefresh, setAutoRefresh] = useState<boolean>(false);
  const [lastRefreshed, setLastRefreshed] = useState<string>("");

  const loadAll = useCallback(async () => {
    setRuntimeLoading(true);
    setSavedLoading(true);
    const [rtResult, p4Result] = await Promise.allSettled([
      fetchRuntimeStats({ apiKey }),
      fetchPhase4Diagnostics({ apiKey }),
    ]);

    if (rtResult.status === "fulfilled") {
      setRuntime(rtResult.value);
      setRuntimeError("");
      setRuntimeAuthError(false);
    } else {
      const reason = rtResult.reason;
      const isAuth = reason instanceof ApiError && reason.kind === "auth";
      setRuntime(null);
      setRuntimeAuthError(isAuth);
      setRuntimeError(
        reason instanceof ApiError
          ? reason.detail
          : reason instanceof Error
            ? reason.message
            : "Could not reach backend runtime stats endpoint.",
      );
    }
    setRuntimeLoading(false);

    if (p4Result.status === "fulfilled" && p4Result.value) {
      setSaved(p4Result.value);
      setSavedUnavailable(false);
    } else {
      setSaved(null);
      setSavedUnavailable(true);
    }
    setSavedLoading(false);
    setLastRefreshed(new Date().toLocaleTimeString());
  }, [apiKey]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void loadAll();
    }, 0);
    return () => window.clearTimeout(timer);
  }, [loadAll]);

  useEffect(() => {
    if (!autoRefresh) return;
    const id = window.setInterval(() => {
      void loadAll();
    }, 5000);
    return () => window.clearInterval(id);
  }, [autoRefresh, loadAll]);

  const routeRows = runtime ? Object.entries(runtime.routes) : [];
  const stageRows = runtime ? Object.entries(runtime.stages) : [];
  const savedStageRows = saved ? Object.entries(saved.stages_after_ms ?? {}) : [];

  return (
    <div className="mx-auto w-full max-w-7xl px-4 py-8 sm:px-6 lg:px-8 space-y-8">
      {/* Header */}
      <header className="flex flex-col gap-4 border-b-2 border-[#111] pb-5 md:flex-row md:items-end md:justify-between">
        <div>
          <p className="font-mono text-[11px] font-semibold uppercase tracking-[0.14em] text-[#0000FF]">
            Phase 4 · Operations &amp; Telemetry
          </p>
          <h1 className="mt-1 font-heading text-3xl font-bold tracking-tight text-[#111] sm:text-4xl">
            Performance &amp; Reliability Dashboard
          </h1>
          <p className="mt-1 max-w-2xl font-mono text-xs text-[#444]">
            Aggregate low-cardinality backend stats only. Zero raw resume/JD text, filenames, or candidate IDs.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="flex cursor-pointer items-center gap-2 border border-[#111] bg-white px-3 py-2 font-mono text-[11px] uppercase tracking-wider">
            <input
              type="checkbox"
              checked={autoRefresh}
              onChange={(e) => setAutoRefresh(e.target.checked)}
              className="size-4 accent-[#0000FF]"
            />
            <span>Auto-refresh (5 s)</span>
          </label>
          <button
            type="button"
            onClick={() => void loadAll()}
            disabled={runtimeLoading && savedLoading}
            className="inline-flex cursor-pointer items-center gap-2 border border-[#111] bg-[#111] px-4 py-2 font-mono text-xs font-semibold uppercase tracking-wider text-white shadow-[4px_4px_0px_0px_#0000FF] transition-transform hover:-translate-x-0.5 hover:-translate-y-0.5 disabled:opacity-60"
          >
            <RefreshCw className={`size-3.5 ${runtimeLoading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
      </header>

      {/* ── V1 → V2 Ranking Upgrade (Synthetic Benchmark) ── */}
      <section aria-labelledby="v2-benchmark-heading" className="border-2 border-[#111] bg-white shadow-[4px_4px_0px_#111]">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#111] bg-[#f0f0ee] px-4 py-3 font-mono text-[11px]">
          <h2 id="v2-benchmark-heading" className="font-semibold uppercase tracking-wider text-[#111]">
            Ranker V2 Active · Synthetic Benchmark (V1 Baseline vs. V2 Default)
          </h2>
          <span className="border border-[#111] bg-[#0000FF] px-2 py-0.5 text-[10px] font-semibold uppercase text-white">
            Default in API v2.1.0
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[540px] text-left font-mono text-[12px]">
            <thead>
              <tr className="border-b border-[#111] bg-[#F9F9F6] text-[10px] uppercase tracking-wider text-[#555]">
                <th scope="col" className="px-4 py-2">Metric</th>
                <th scope="col" className="px-4 py-2 text-right">V1 Original</th>
                <th scope="col" className="px-4 py-2 text-right">V2 Default</th>
                <th scope="col" className="px-4 py-2 text-right">Delta</th>
              </tr>
            </thead>
            <tbody>
              {[
                ["NDCG@5", "0.8909", "0.9733", "+0.0824"],
                ["Recall@5", "76.7%", "93.3%", "+16.6%"],
                ["Pairwise accuracy", "81.5%", "89.6%", "+8.1%"],
                ["Irrelevant in top 5", "7 / 30", "1 / 30", "-6"],
                ["Keyword-stuffed in top 5", "5", "0", "-5"],
                ["Accounting NDCG@5", "0.9159", "1.0000", "+0.0841"],
              ].map(([metric, v1, v2, delta]) => (
                <tr key={metric} className="border-b border-[#eee]">
                  <td className="px-4 py-2 font-semibold text-[#111]">{metric}</td>
                  <td className="px-4 py-2 text-right tabular-nums text-[#555]">{v1}</td>
                  <td className="px-4 py-2 text-right font-semibold tabular-nums text-[#0000FF]">{v2}</td>
                  <td className="px-4 py-2 text-right font-semibold tabular-nums text-[#007a00]">{delta}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="border-t border-[#ddd] bg-[#FFF8E1] px-4 py-2 font-mono text-[10px] text-[#555]">
          Source: <code>docs/phase5/quality_v2_results.json</code> (synthetic benchmark, fixed a priori constants, no benchmark tuning). V2 enables identity/contact stripping, formatting canonicalization, negation filtering, JD-guided extraction augmentation, and 3-tier keyword-stuffing mitigation. Set <code>TRIADRANK_RANKING_VERSION=v1</code> to roll back.
        </p>
      </section>

      {/* Live status announcement */}
      <div aria-live="polite" className="font-mono text-[11px] text-[#555]">
        {lastRefreshed ? `Last updated: ${lastRefreshed}` : "Loading telemetry…"}
      </div>

      {/* Provenance legend */}
      <section aria-label="Telemetry provenance legend" className="grid gap-3 md:grid-cols-3 font-mono text-[11px]">
        <div className="border border-[#111] bg-white p-3">
          <span className="inline-block bg-[#007a00] px-1.5 py-0.5 text-[10px] font-semibold uppercase text-white">
            Live runtime
          </span>
          <p className="mt-2 text-[#444]">
            Direct in-process counters from <code>GET /runtime/stats</code> since server startup. Resets on restart.
          </p>
        </div>
        <div className="border border-[#111] bg-white p-3">
          <span className="inline-block bg-[#0000CC] px-1.5 py-0.5 text-[10px] font-semibold uppercase text-white">
            Saved benchmark
          </span>
          <p className="mt-2 text-[#444]">
            Historical reproducible CPU benchmark artifact (<code>docs/phase4/results.json</code>). Not live traffic.
          </p>
        </div>
        <div className="border border-[#111] bg-white p-3">
          <span className="inline-block bg-[#FF8800] px-1.5 py-0.5 text-[10px] font-semibold uppercase text-white">
            Local vs. deployment
          </span>
          <p className="mt-2 text-[#444]">
            Saved measurements are single-host loopback CPU runs, not multi-replica production SLAs or cloud GPU throughput.
          </p>
        </div>
      </section>

      {/* ─── SECTION 1: LIVE RUNTIME ───────────────────────────── */}
      <section aria-labelledby="live-runtime-heading" className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#111] pb-2">
          <h2 id="live-runtime-heading" className="flex items-center gap-2 font-heading text-2xl font-semibold text-[#111]">
            <Activity className="size-5 text-[#007a00]" />
            Live Backend Runtime
            <span className="bg-[#007a00] px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase text-white">
              Live
            </span>
          </h2>
          {runtime && (
            <span className="font-mono text-[11px] text-[#555]">
              {runtime.service_name} v{runtime.version} · uptime {fmtUptime(runtime.uptime_seconds)}
            </span>
          )}
        </div>

        {runtimeLoading && !runtime ? (
          <div className="border border-[#111] bg-white p-6 font-mono text-xs text-[#555]">
            Loading live runtime metrics…
          </div>
        ) : runtimeError ? (
          <div role="alert" className="border-2 border-[#c9002b] bg-[#FFE5EA] p-5 font-mono text-xs text-[#111]">
            <p className="font-semibold uppercase text-[#c9002b]">
              {runtimeAuthError ? "API authentication required" : "Live runtime endpoint unreachable"}
            </p>
            <p className="mt-1">{runtimeError}</p>
            <div className="mt-3 flex flex-wrap items-center gap-3">
              {runtimeAuthError ? (
                <button
                  type="button"
                  onClick={() => setSettingsOpen(true)}
                  className="cursor-pointer border border-[#111] bg-[#111] px-3 py-1.5 font-mono text-[11px] uppercase tracking-wider text-white hover:bg-[#0000FF]"
                >
                  Open Settings
                </button>
              ) : (
                <p className="text-[#444]">
                  Confirm the backend API is running and click Refresh. No placeholder live metrics are displayed.
                </p>
              )}
            </div>
          </div>
        ) : runtime ? (
          <div className="space-y-5">
            {/* Summary cards */}
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="border border-[#111] bg-white p-4 shadow-[4px_4px_0px_0px_#111]">
                <p className="font-mono text-[10px] uppercase tracking-wider text-[#666]">Pipeline status</p>
                <p className={`mt-1 font-mono text-xl font-semibold ${runtime.pipeline_ready && runtime.models_loaded ? "text-[#007a00]" : "text-[#c9002b]"}`}>
                  {runtime.pipeline_ready && runtime.models_loaded ? "READY" : "DEGRADED"}
                </p>
                <p className="mt-1 font-mono text-[10px] text-[#555]">
                  GLiNER: {runtime.gliner_status ?? "unknown"}
                </p>
              </div>
              <div className="border border-[#111] bg-white p-4 shadow-[4px_4px_0px_0px_#111]">
                <p className="font-mono text-[10px] uppercase tracking-wider text-[#666]">In-flight / Queue</p>
                <p className="mt-1 font-mono text-xl font-semibold tabular-nums text-[#111]">
                  {runtime.concurrency.active}/{runtime.concurrency.max_concurrency}{" "}
                  <span className="text-sm text-[#555]">
                    · Q {runtime.concurrency.queued}/{runtime.concurrency.max_queue}
                  </span>
                </p>
                <p className="mt-1 font-mono text-[10px] text-[#555]">
                  Peak: {runtime.concurrency.peak_active} active · {runtime.concurrency.peak_queued} queued
                </p>
              </div>
              <div className="border border-[#111] bg-white p-4 shadow-[4px_4px_0px_0px_#111]">
                <p className="font-mono text-[10px] uppercase tracking-wider text-[#666]">Requests (n)</p>
                <p className="mt-1 font-mono text-xl font-semibold tabular-nums text-[#111]">
                  {runtime.total_requests}
                </p>
                <p className="mt-1 font-mono text-[10px] text-[#555]">
                  2xx: {runtime.status_counts["2xx"] ?? 0} · 4xx: {runtime.status_counts["4xx"] ?? 0} · 5xx: {runtime.status_counts["5xx"] ?? 0}
                </p>
              </div>
              <div className="border border-[#111] bg-white p-4 shadow-[4px_4px_0px_0px_#111]">
                <p className="font-mono text-[10px] uppercase tracking-wider text-[#666]">Rejections / Timeouts</p>
                <p className="mt-1 font-mono text-xl font-semibold tabular-nums text-[#111]">
                  {runtime.concurrency.rejected_full_total + runtime.concurrency.rejected_shutdown_total}{" "}
                  <span className="text-sm text-[#555]">/ {runtime.concurrency.queue_timeout_total}</span>
                </p>
                <p className="mt-1 font-mono text-[10px] text-[#555]">
                  Cancelled: {runtime.concurrency.cancelled_total} · Errors: {runtime.concurrency.error_total}
                </p>
              </div>
            </div>

            {/* Route latencies */}
            <div className="overflow-x-auto border border-[#111] bg-white">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#111] bg-[#f0f0ee] px-4 py-2.5 font-mono text-[11px]">
                <span className="font-semibold uppercase tracking-wider">Live route latency (ms)</span>
                <span className="text-[#555]">Rolling window max {runtime.sample_window_max} samples/route</span>
              </div>
              {routeRows.length === 0 ? (
                <p className="p-5 font-mono text-xs text-[#555]">
                  No HTTP requests recorded yet since server startup.
                </p>
              ) : (
                <table className="w-full min-w-[620px] text-left font-mono text-xs">
                  <caption className="sr-only">Live HTTP route latency percentiles in milliseconds</caption>
                  <thead>
                    <tr className="border-b border-[#111] bg-[#F9F9F6] text-[10px] uppercase tracking-wider text-[#555]">
                      <th scope="col" className="px-4 py-2">Route</th>
                      <th scope="col" className="px-3 py-2 text-right">Count (n)</th>
                      <th scope="col" className="px-3 py-2 text-right">p50</th>
                      <th scope="col" className="px-3 py-2 text-right">p95</th>
                      <th scope="col" className="px-3 py-2 text-right">p99</th>
                      <th scope="col" className="px-3 py-2 text-right">Mean</th>
                      <th scope="col" className="px-3 py-2 text-right">Max</th>
                    </tr>
                  </thead>
                  <tbody>
                    {routeRows.map(([route, s]) => (
                      <tr key={route} className="border-b border-[#eee]">
                        <td className="px-4 py-2 font-semibold">{route}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{s.count}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{fmtMs(s.p50_ms)}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{fmtMs(s.p95_ms)}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{fmtMs(s.p99_ms)}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{fmtMs(s.mean_ms)}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{fmtMs(s.max_ms)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>

            {/* Stage latencies + OTel metadata */}
            <div className="grid gap-4 lg:grid-cols-3">
              <div className="overflow-x-auto border border-[#111] bg-white lg:col-span-2">
                <div className="border-b border-[#111] bg-[#f0f0ee] px-4 py-2.5 font-mono text-[11px] font-semibold uppercase tracking-wider">
                  Live pipeline stage timing (ms)
                </div>
                {stageRows.length === 0 ? (
                  <p className="p-5 font-mono text-xs text-[#555]">
                    No inference stages recorded yet. Run a ranking request to populate live stage timings.
                  </p>
                ) : (
                  <table className="w-full min-w-[480px] text-left font-mono text-xs">
                    <caption className="sr-only">Live pipeline stage durations in milliseconds</caption>
                    <thead>
                      <tr className="border-b border-[#111] bg-[#F9F9F6] text-[10px] uppercase tracking-wider text-[#555]">
                        <th scope="col" className="px-4 py-2">Stage</th>
                        <th scope="col" className="px-3 py-2 text-right">n</th>
                        <th scope="col" className="px-3 py-2 text-right">p50</th>
                        <th scope="col" className="px-3 py-2 text-right">p95</th>
                        <th scope="col" className="px-3 py-2 text-right">Mean</th>
                      </tr>
                    </thead>
                    <tbody>
                      {stageRows.map(([stage, s]) => (
                        <tr key={stage} className="border-b border-[#eee]">
                          <td className="px-4 py-2 font-semibold">{stage}</td>
                          <td className="px-3 py-2 text-right tabular-nums">{s.count}</td>
                          <td className="px-3 py-2 text-right tabular-nums">{fmtMs(s.p50_ms)}</td>
                          <td className="px-3 py-2 text-right tabular-nums">{fmtMs(s.p95_ms)}</td>
                          <td className="px-3 py-2 text-right tabular-nums">{fmtMs(s.mean_ms)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>

              <div className="border border-[#111] bg-white p-4 font-mono text-xs space-y-3">
                <div className="flex items-center gap-2 border-b border-[#111] pb-2 text-[11px] font-semibold uppercase tracking-wider">
                  <Server className="size-4" />
                  Telemetry &amp; Registry
                </div>
                <dl className="space-y-1.5 text-[11px]">
                  <div className="flex justify-between gap-2">
                    <dt className="text-[#555]">OTel enabled</dt>
                    <dd>{runtime.otel.enabled ? "yes" : "no"}</dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-[#555]">Exporter mode</dt>
                    <dd>{runtime.otel.exporter_mode}</dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-[#555]">External export</dt>
                    <dd className="font-semibold text-[#007a00]">
                      {runtime.otel.external_export_enabled ? "enabled" : "disabled"}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-[#555]">Queue timeout</dt>
                    <dd>{runtime.concurrency.queue_timeout_seconds} s</dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-[#555]">Retry-After</dt>
                    <dd>{runtime.concurrency.retry_after_seconds} s</dd>
                  </div>
                </dl>
                {runtime.registry ? (
                  <div className="border-t border-[#ddd] pt-2 text-[10px] space-y-1">
                    <p className="font-semibold uppercase text-[#111]">Registry: {runtime.registry.registry_id}</p>
                    <p className="text-[#555]">Config FP: <code>{runtime.registry.config_fingerprint_short}</code></p>
                    <p className="text-[#555]">Approval: <code>{runtime.registry.approval_status}</code></p>
                  </div>
                ) : (
                  <p className="border-t border-[#ddd] pt-2 text-[10px] text-[#555]">
                    No local registry manifest attached (unregistered dev mode).
                  </p>
                )}
              </div>
            </div>
          </div>
        ) : null}
      </section>

      {/* ─── SECTION 2: SAVED BENCHMARK ────────────────────────── */}
      <section aria-labelledby="saved-benchmark-heading" className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#111] pb-2">
          <h2 id="saved-benchmark-heading" className="flex items-center gap-2 font-heading text-2xl font-semibold text-[#111]">
            <Gauge className="size-5 text-[#0000CC]" />
            Saved CPU Benchmark &amp; Load Test
            <span className="bg-[#0000CC] px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase text-white">
              Saved
            </span>
          </h2>
          {saved?.generated_at_utc && (
            <span className="font-mono text-[11px] text-[#555]">
              Recorded: {fmtTime(saved.generated_at_utc)}
            </span>
          )}
        </div>

        {savedLoading && !saved ? (
          <div className="border border-[#111] bg-white p-6 font-mono text-xs text-[#555]">
            Loading saved Phase 4 benchmark artifact…
          </div>
        ) : savedUnavailable || !saved ? (
          <div className="border border-[#111] bg-[#F9F9F6] p-5 font-mono text-xs text-[#555]">
            No saved Phase 4 benchmark artifact (<code>docs/phase4/results.json</code>) is available from this backend.
          </div>
        ) : (
          <div className="space-y-5">
            {/* Before / After Comparison Cards */}
            {saved.comparison && (
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <div className="border border-[#111] bg-white p-4">
                  <p className="font-mono text-[10px] uppercase text-[#666]">PDF batch (synthetic)</p>
                  <p className="mt-1 font-mono text-lg font-semibold tabular-nums">
                    {fmtMs(saved.comparison.pdf_synthetic_after_mean_ms)}
                  </p>
                  <p className="mt-1 font-mono text-[10px] text-[#555]">
                    Before: {fmtMs(saved.comparison.pdf_synthetic_before_mean_ms)} ({fmtPct(saved.comparison.pdf_synthetic_delta_pct)})
                  </p>
                </div>
                <div className="border border-[#111] bg-white p-4">
                  <p className="font-mono text-[10px] uppercase text-[#666]">PDF batch (real local agg.)</p>
                  <p className="mt-1 font-mono text-lg font-semibold tabular-nums">
                    {fmtMs(saved.comparison.pdf_real_after_mean_ms)}
                  </p>
                  <p className="mt-1 font-mono text-[10px] text-[#555]">
                    Before: {fmtMs(saved.comparison.pdf_real_before_mean_ms)} ({fmtPct(saved.comparison.pdf_real_delta_pct)})
                  </p>
                </div>
                <div className="border border-[#111] bg-white p-4">
                  <p className="font-mono text-[10px] uppercase text-[#666]">Pipeline + evidence mean</p>
                  <p className="mt-1 font-mono text-lg font-semibold tabular-nums">
                    {fmtMs(saved.comparison.pipeline_after_mean_ms)}
                  </p>
                  <p className="mt-1 font-mono text-[10px] text-[#555]">
                    Before: {fmtMs(saved.comparison.pipeline_before_mean_ms)} ({fmtPct(saved.comparison.pipeline_delta_pct)})
                  </p>
                </div>
                <div className="border border-[#111] bg-white p-4">
                  <p className="font-mono text-[10px] uppercase text-[#666]">Parity &amp; gate</p>
                  <p className={`mt-1 flex items-center gap-1.5 font-mono text-lg font-semibold ${saved.comparison.parity_match && saved.release_gate?.passed ? "text-[#007a00]" : "text-[#FF8800]"}`}>
                    <ShieldCheck className="size-4" />
                    {saved.comparison.parity_match ? "EXACT" : "DIFF"}
                  </p>
                  <p className="mt-1 font-mono text-[10px] text-[#555]">
                    Gate: {saved.release_gate?.passed ? "PASS" : "FAIL"} (code {saved.release_gate?.exit_code ?? "—"})
                  </p>
                </div>
              </div>
            )}

            {/* Saved CPU stage profile */}
            {savedStageRows.length > 0 && (
              <div className="overflow-x-auto border border-[#111] bg-white">
                <div className="border-b border-[#111] bg-[#f0f0ee] px-4 py-2.5 font-mono text-[11px] font-semibold uppercase tracking-wider">
                  Saved CPU stage latency profile (after optimization, ms)
                </div>
                <table className="w-full min-w-[600px] text-left font-mono text-xs">
                  <caption className="sr-only">Saved CPU benchmark stage latencies in milliseconds</caption>
                  <thead>
                    <tr className="border-b border-[#111] bg-[#F9F9F6] text-[10px] uppercase tracking-wider text-[#555]">
                      <th scope="col" className="px-4 py-2">Stage</th>
                      <th scope="col" className="px-3 py-2 text-right">n</th>
                      <th scope="col" className="px-3 py-2 text-right">p50</th>
                      <th scope="col" className="px-3 py-2 text-right">p95</th>
                      <th scope="col" className="px-3 py-2 text-right">Mean</th>
                      <th scope="col" className="px-3 py-2 text-right">Max</th>
                    </tr>
                  </thead>
                  <tbody>
                    {savedStageRows.map(([stage, s]) => (
                      <tr key={stage} className="border-b border-[#eee]">
                        <td className="px-4 py-2 font-semibold">{stage}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{s.n}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{fmtMs(s.p50_ms)}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{fmtMs(s.p95_ms)}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{fmtMs(s.mean_ms)}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{fmtMs(s.max_ms)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {/* Saved local load test breakdown */}
            {saved.load_test?.by_concurrency && saved.load_test.by_concurrency.length > 0 && (
              <div className="overflow-x-auto border border-[#111] bg-white">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#111] bg-[#f0f0ee] px-4 py-2.5 font-mono text-[11px]">
                  <span className="font-semibold uppercase tracking-wider">
                    Saved loopback load test ({saved.load_test.endpoint ?? "/rank/single"})
                  </span>
                  <span className="text-[#555]">
                    Health during load:{" "}
                    {saved.load_test.health_during_load
                      ? `${saved.load_test.health_during_load.availability_pct}% (${saved.load_test.health_during_load.ok_count}/${saved.load_test.health_during_load.probe_count} probes, p95 ${fmtMs(saved.load_test.health_during_load.latency_ms?.p95_ms)})`
                      : "—"}
                  </span>
                </div>
                <table className="w-full min-w-[660px] text-left font-mono text-xs">
                  <caption className="sr-only">Saved bounded loopback load test results by concurrency level</caption>
                  <thead>
                    <tr className="border-b border-[#111] bg-[#F9F9F6] text-[10px] uppercase tracking-wider text-[#555]">
                      <th scope="col" className="px-4 py-2">Concurrency</th>
                      <th scope="col" className="px-3 py-2 text-right">n</th>
                      <th scope="col" className="px-3 py-2 text-right">OK</th>
                      <th scope="col" className="px-3 py-2 text-right">Overload</th>
                      <th scope="col" className="px-3 py-2 text-right">Timeout/Err</th>
                      <th scope="col" className="px-3 py-2 text-right">Throughput</th>
                      <th scope="col" className="px-3 py-2 text-right">p50</th>
                      <th scope="col" className="px-3 py-2 text-right">p95</th>
                      <th scope="col" className="px-3 py-2 text-right">p99</th>
                    </tr>
                  </thead>
                  <tbody>
                    {saved.load_test.by_concurrency.map((row) => (
                      <tr key={row.concurrency} className="border-b border-[#eee]">
                        <td className="px-4 py-2 font-semibold tabular-nums">c={row.concurrency}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{row.total_requests}</td>
                        <td className="px-3 py-2 text-right tabular-nums text-[#007a00]">{row.success_count}</td>
                        <td className="px-3 py-2 text-right tabular-nums text-[#FF8800]">{row.overload_count}</td>
                        <td className="px-3 py-2 text-right tabular-nums text-[#c9002b]">
                          {row.timeout_count + row.error_count}
                        </td>
                        <td className="px-3 py-2 text-right tabular-nums">{row.throughput_rps.toFixed(2)} req/s</td>
                        <td className="px-3 py-2 text-right tabular-nums">{fmtMs(row.latency_ms?.p50_ms)}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{fmtMs(row.latency_ms?.p95_ms)}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{fmtMs(row.latency_ms?.p99_ms)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {/* Environment & limitations */}
            <div className="grid gap-4 md:grid-cols-2 font-mono text-[11px]">
              <div className="border border-[#111] bg-white p-4 space-y-2">
                <h3 className="font-semibold uppercase tracking-wider text-[#111]">Benchmark Environment</h3>
                <dl className="grid grid-cols-2 gap-y-1 text-[#444]">
                  <dt>Python</dt><dd>{saved.environment?.python_version ?? "—"}</dd>
                  <dt>PyTorch</dt><dd>{saved.environment?.torch_version ?? "—"}</dd>
                  <dt>Threads</dt><dd>{saved.environment?.torch_num_threads ?? "—"}</dd>
                  <dt>Logical CPUs</dt><dd>{saved.environment?.cpu_count_logical ?? "—"}</dd>
                  <dt>Git SHA</dt><dd>{saved.environment?.git_sha ?? "—"}</dd>
                  <dt>Scope</dt><dd>{saved.scope ?? "local_cpu_only"}</dd>
                </dl>
              </div>
              <div className="border border-[#111] bg-[#FFF8E1] p-4 space-y-2">
                <h3 className="font-semibold uppercase tracking-wider text-[#111]">Scope &amp; Caveats</h3>
                <ul className="list-disc pl-4 space-y-1 text-[#333]">
                  {(saved.limitations ?? []).map((item, idx) => (
                    <li key={idx}>{item}</li>
                  ))}
                  {saved.release_gate?.approval_note && <li>{saved.release_gate.approval_note}</li>}
                </ul>
              </div>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
