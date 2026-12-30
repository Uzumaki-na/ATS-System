"use client";

import { useEffect, useMemo, useState } from "react";
import { fetchPhase2Diagnostics, type ApiPhase2Diagnostics } from "@/lib/api";
import { useAppState } from "@/components/app-state";
import type { Candidate } from "@/lib/view-models";
import { computeLiveSensitivity, SIGNAL_LABELS } from "@/lib/evidence";

interface ReliabilityPanelProps {
  candidates: Candidate[];
  scoringMode: string | null | undefined;
}

export default function ReliabilityPanel({ candidates, scoringMode }: ReliabilityPanelProps) {
  const { apiKey } = useAppState();
  const [delta, setDelta] = useState(0.2);
  const [phase2, setPhase2] = useState<ApiPhase2Diagnostics | null | "loading">("loading");

  useEffect(() => {
    let active = true;
    fetchPhase2Diagnostics({ apiKey }).then((data) => {
      if (active) setPhase2(data);
    });
    return () => {
      active = false;
    };
  }, [apiKey]);

  const sensitivity = useMemo(
    () => computeLiveSensitivity(candidates, delta),
    [candidates, delta],
  );

  return (
    <section aria-label="Model reliability and diagnostics" className="mx-4 mt-6 space-y-6 sm:mx-8 animate-fade-in-up">
      {/* ── Provenance key ── */}
      <div className="border border-[#111] bg-white p-4">
        <h2 className="font-mono text-xs font-semibold uppercase tracking-wider text-[#111]">
          Evidence provenance guide
        </h2>
        <div className="mt-3 grid gap-3 sm:grid-cols-3 font-mono text-[11px]">
          <div className="border border-[#111] bg-[#F9F9F6] p-3">
            <span className="inline-block bg-[#007a00] px-1.5 py-0.5 text-[10px] font-semibold uppercase text-white">
              Actual predictions
            </span>
            <p className="mt-2 text-[#444]">
              Current run outputs from Tier 3 SkillTrie, Tier 2 CategoryEncoder softmax, and Tier 1 CrossEncoder.
              Ranking scores are <strong>not</strong> calibrated probabilities.
            </p>
          </div>
          <div className="border border-[#111] bg-[#F9F9F6] p-3">
            <span className="inline-block bg-[#0000CC] px-1.5 py-0.5 text-[10px] font-semibold uppercase text-white">
              Live simulation
            </span>
            <p className="mt-2 text-[#444]">
              Weight perturbation sweep computed in-browser on the returned scored candidates only. No models are re-run.
            </p>
          </div>
          <div className="border border-[#111] bg-[#F9F9F6] p-3">
            <span className="inline-block bg-[#FF8800] px-1.5 py-0.5 text-[10px] font-semibold uppercase text-white">
              Synthetic evaluation
            </span>
            <p className="mt-2 text-[#444]">
              Aggregate Phase 2 benchmark diagnostics (<code className="text-[#111]">is_human_judgment: false</code>).
              Not fairness, bias, or hiring-outcome claims.
            </p>
          </div>
        </div>
      </div>

      {/* ── 1. Live rank sensitivity ── */}
      <div className="border border-[#111] bg-white">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#111] bg-[#f0f0ee] px-4 py-3">
          <div>
            <span className="mr-2 inline-block bg-[#0000CC] px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase text-white">
              Live simulation
            </span>
            <span className="font-mono text-xs font-semibold uppercase tracking-wider">
              Weight perturbation sensitivity ({scoringMode ?? "unknown"} mode)
            </span>
          </div>
          <div className="flex items-center gap-2 font-mono text-[11px]">
            <span>Sweep ±</span>
            {[0.1, 0.2, 0.5].map((val) => (
              <button
                key={val}
                type="button"
                aria-pressed={delta === val}
                onClick={() => setDelta(val)}
                className={`cursor-pointer border border-[#111] px-2 py-0.5 ${
                  delta === val ? "bg-[#111] text-white" : "bg-white hover:bg-[#E5E5FF]"
                }`}
              >
                {Math.round(val * 100)}%
              </button>
            ))}
          </div>
        </div>

        <div className="p-4">
          {!sensitivity.available ? (
            <p className="font-mono text-[12px] text-[#555]">{sensitivity.reason}</p>
          ) : (
            <div className="overflow-x-auto">
              {sensitivity.excludedCount > 0 && (
                <p className="mb-2 font-mono text-[10px] text-[#555]">
                  Partial cohort: {sensitivity.candidateCount} simulated · {sensitivity.excludedCount} excluded (missing/incomplete breakdown).
                </p>
              )}
              <table className="w-full min-w-[480px] text-left font-mono text-[12px]">
                <thead>
                  <tr className="border-b border-[#111] text-[11px] uppercase tracking-wider text-[#555]">
                    <th className="px-3 py-2">Signal</th>
                    <th className="px-3 py-2 text-right">Perturbation</th>
                    <th className="px-3 py-2 text-right">Candidates shifted</th>
                    <th className="px-3 py-2 text-right">Max |Δ rank|</th>
                    <th className="px-3 py-2 text-right">Spearman ρ</th>
                  </tr>
                </thead>
                <tbody>
                  {sensitivity.sweeps.map((s) => (
                    <tr key={`${s.signal}-${s.perturbation}`} className="border-b border-[#eee]">
                      <td className="px-3 py-2 font-semibold">{SIGNAL_LABELS[s.signal]}</td>
                      <td className="px-3 py-2 text-right tabular-nums">{s.perturbation}</td>
                      <td className="px-3 py-2 text-right tabular-nums">
                        {s.changedRanks} / {sensitivity.candidateCount}
                      </td>
                      <td className="px-3 py-2 text-right tabular-nums">{s.maxRankShift}</td>
                      <td className="px-3 py-2 text-right tabular-nums">
                        {s.spearmanRho == null ? "—" : s.spearmanRho.toFixed(4)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      {/* ── 2. Source-linked Phase 2 diagnostics ── */}
      <div className="border border-[#111] bg-white">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#111] bg-[#f0f0ee] px-4 py-3">
          <div>
            <span className="mr-2 inline-block bg-[#FF8800] px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase text-white">
              Synthetic evaluation
            </span>
            <span className="font-mono text-xs font-semibold uppercase tracking-wider">
              Phase 2 aggregate diagnostics
            </span>
          </div>
          {phase2 && phase2 !== "loading" && (
            <span className="font-mono text-[10px] text-[#555]">
              {phase2.source_artifact} · git {phase2.git_sha ?? "n/a"} · gliner: {phase2.gliner_status ?? "n/a"}
            </span>
          )}
        </div>

        <div className="p-4 space-y-5 font-mono text-[12px]">
          {phase2 === "loading" ? (
            <p className="text-[#555]">Loading Phase 2 diagnostics…</p>
          ) : phase2 === null ? (
            <p className="text-[#555]">
              Phase 2 diagnostics artifact (<code className="text-[#111]">docs/phase2/results.json</code>) is unavailable
              from the API in this environment.
            </p>
          ) : (
            <>
              <p className="border border-[#FF8800] bg-[#FFF8E1] p-3 text-[11px] text-[#111]">
                Benchmark: <strong>{phase2.benchmark_id}</strong> ({phase2.benchmark_source},{" "}
                {phase2.benchmark_summary?.n_queries ?? "?"} queries, {phase2.benchmark_summary?.total_pairs ?? "?"} pairs,{" "}
                <strong>is_human_judgment: {String(phase2.is_human_judgment)}</strong>).{" "}
                {phase2.counterfactuals.disclaimer}
              </p>

              {/* Scoring mode & ablation summary */}
              {Object.keys(phase2.ablations_macro).length > 0 && (
                <div className="overflow-x-auto">
                  <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-[#555]">
                    Shared-pool scoring ablations
                  </h3>
                  <table className="w-full min-w-[480px] text-left text-[12px]">
                    <thead>
                      <tr className="border-b border-[#111] text-[10px] uppercase text-[#555]">
                        <th className="px-3 py-2">Variant</th>
                        <th className="px-3 py-2 text-right">NDCG@5</th>
                        <th className="px-3 py-2 text-right">Pairwise Acc</th>
                        <th className="px-3 py-2 text-right">Recall@5</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(phase2.ablations_macro).map(([name, m]) => (
                        <tr key={name} className="border-b border-[#eee]">
                          <td className="px-3 py-1.5 font-semibold">{name}</td>
                          <td className="px-3 py-1.5 text-right tabular-nums">{m.ndcg_at_k?.toFixed(4) ?? "—"}</td>
                          <td className="px-3 py-1.5 text-right tabular-nums">{m.pairwise_accuracy?.toFixed(4) ?? "—"}</td>
                          <td className="px-3 py-1.5 text-right tabular-nums">{m.recall_at_k?.toFixed(4) ?? "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {/* Counterfactual surface-edit invariance */}
              {Object.keys(phase2.counterfactuals.perturbations).length > 0 && (
                <div className="overflow-x-auto">
                  <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-[#555]">
                    Surface-edit counterfactual sensitivity (synthetic only — not fairness)
                  </h3>
                  <table className="w-full min-w-[540px] text-left text-[12px]">
                    <thead>
                      <tr className="border-b border-[#111] text-[10px] uppercase text-[#555]">
                        <th className="px-3 py-2">Perturbation</th>
                        <th className="px-3 py-2 text-right">Mean |Δ score|</th>
                        <th className="px-3 py-2 text-right">Max |Δ rank|</th>
                        <th className="px-3 py-2 text-right">% Rank changed</th>
                        <th className="px-3 py-2 text-right">Label flip</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(phase2.counterfactuals.perturbations).map(([name, p]) => (
                        <tr key={name} className="border-b border-[#eee]">
                          <td className="px-3 py-1.5 font-semibold">{name}</td>
                          <td className="px-3 py-1.5 text-right tabular-nums">{p.score_delta_abs_mean?.toFixed(5) ?? "—"}</td>
                          <td className="px-3 py-1.5 text-right tabular-nums">{p.rank_shift_abs_max ?? "—"}</td>
                          <td className="px-3 py-1.5 text-right tabular-nums">
                            {p.pct_rank_changed != null ? `${(p.pct_rank_changed * 100).toFixed(1)}%` : "—"}
                          </td>
                          <td className="px-3 py-1.5 text-right tabular-nums">
                            {p.label_flip_rate != null ? `${(p.label_flip_rate * 100).toFixed(1)}%` : "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {/* Calibration snapshots */}
              <div className="grid gap-4 md:grid-cols-2">
                {[
                  { title: "CategoryEncoder (24-class softmax)", data: phase2.calibration.category_encoder },
                  { title: "CrossEncoder (3-class softmax head only)", data: phase2.calibration.cross_encoder },
                ].map(({ title, data }) => (
                  <div key={title} className="border border-[#111] bg-[#F9F9F6] p-3 space-y-1">
                    <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#111]">{title}</h3>
                    {data.available ? (
                      <div className="space-y-0.5 text-[11px] tabular-nums">
                        <p>
                          Evaluated: {data.n_evaluated ?? "—"}
                          {data.full_test_rows ? ` / ${data.full_test_rows}` : ""}
                          {data.stratified_sample ? " (stratified sample)" : ""}
                        </p>
                        <p>
                          Accuracy: {data.accuracy?.toFixed(4) ?? "—"} · Macro F1: {data.macro_f1?.toFixed(4) ?? "—"}
                        </p>
                        <p>
                          ECE (10-bin): {data.ece_10bin?.toFixed(4) ?? "—"} · Brier: {data.brier_multiclass_sum?.toFixed(4) ?? "—"}
                        </p>
                      </div>
                    ) : (
                      <p className="text-[11px] text-[#555]">Calibration data unavailable.</p>
                    )}
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      </div>
    </section>
  );
}
