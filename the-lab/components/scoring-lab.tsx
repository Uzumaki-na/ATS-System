"use client";

import { useMemo, useState } from "react";
import type { ScoreSignal } from "@/lib/api";
import type { Candidate } from "@/lib/view-models";
import {
  detectSimulationConfig,
  runSimulation,
  SIGNAL_LABELS,
  type SimulationWeights,
} from "@/lib/evidence";

interface ScoringLabProps {
  candidates: Candidate[];
}

export default function ScoringLab({ candidates }: ScoringLabProps) {
  const config = useMemo(() => detectSimulationConfig(candidates), [candidates]);
  const [weights, setWeights] = useState<SimulationWeights>(() => ({ ...config.defaultWeights }));
  const [normalize, setNormalize] = useState(true);

  const sim = useMemo(
    () => runSimulation(candidates, weights, { normalize }),
    [candidates, weights, normalize],
  );

  const resetWeights = () => {
    setWeights({ ...config.defaultWeights });
    setNormalize(true);
  };

  if (config.mode === "unavailable") {
    return (
      <section className="mx-4 mt-6 border border-[#111] bg-white p-8 sm:mx-8">
        <h2 className="font-heading text-xl font-semibold text-[#111]">Scoring Laboratory</h2>
        <p className="mt-2 font-mono text-[12px] text-[#555]">
          Simulation unavailable: this run does not include per-signal <code className="text-[#111]">score_breakdown</code> data
          (for example, an older saved response). No proxy metrics or fabricated weights are shown.
        </p>
      </section>
    );
  }

  return (
    <section aria-label="Interactive scoring laboratory" className="mx-4 mt-6 space-y-5 sm:mx-8 animate-fade-in-up">
      <div className="border-2 border-[#111] bg-[#FFF8E1] px-4 py-3 font-mono text-[12px] text-[#111]">
        <strong>SIMULATION ONLY:</strong> Adjusts weights strictly across the{" "}
        <strong>{candidates.length} returned scored candidate(s)</strong> using returned feature values.
        Official pipeline ranking is preserved, and models are not re-run.
        {sim.legacyNote && <p className="mt-1 text-[#555]">{sim.legacyNote}</p>}
      </div>

      <div className="grid gap-5 lg:grid-cols-[340px_1fr]">
        <div className="border border-[#111] bg-white p-4 space-y-4">
          <div className="flex items-center justify-between border-b border-[#111] pb-2">
            <h2 className="font-mono text-xs font-semibold uppercase tracking-wider">Weights ({config.mode})</h2>
            <button
              type="button"
              onClick={resetWeights}
              className="cursor-pointer border border-[#111] bg-white px-2.5 py-1 font-mono text-[11px] uppercase hover:bg-[#E5E5FF]"
            >
              Reset
            </button>
          </div>

          <div className="space-y-4">
            {config.signals.map((signal: ScoreSignal) => {
              const rawVal = Number(weights[signal] ?? config.defaultWeights[signal] ?? 0);
              const effVal = sim.effectiveWeights[signal] ?? 0;
              const sliderId = `lab-weight-${signal}`;
              return (
                <div key={signal} className="space-y-1">
                  <div className="flex items-baseline justify-between gap-2 font-mono text-[11px]">
                    <label htmlFor={sliderId} className="font-semibold text-[#111]">
                      {SIGNAL_LABELS[signal]}
                    </label>
                    <span className="tabular-nums text-[#0000CC]">
                      {(effVal * 100).toFixed(1)}%
                    </span>
                  </div>
                  <input
                    id={sliderId}
                    type="range"
                    min={0}
                    max={1}
                    step={0.01}
                    value={rawVal}
                    onChange={(e) => setWeights((prev) => ({ ...prev, [signal]: parseFloat(e.target.value) }))}
                    className="w-full accent-[#0000FF] cursor-pointer"
                  />
                  <div className="flex justify-between font-mono text-[10px] text-[#666] tabular-nums">
                    <span>Raw: {rawVal.toFixed(2)}</span>
                    <span>Official: {config.defaultWeights[signal].toFixed(2)}</span>
                  </div>
                </div>
              );
            })}
          </div>

          <label className="flex cursor-pointer items-center gap-2 border-t border-[#ddd] pt-3 font-mono text-[12px]">
            <input
              type="checkbox"
              checked={normalize}
              onChange={(e) => setNormalize(e.target.checked)}
              className="size-4 accent-[#0000FF]"
            />
            <span>Normalize weights to 100%</span>
          </label>

          {!normalize && Math.abs(sim.rawWeightSum - 1) > 0.001 && (
            <p className="border border-[#FF8800] bg-[#FFF8E1] p-2 font-mono text-[11px] text-[#111]">
              Weight sum is {sim.rawWeightSum.toFixed(2)} (not normalized to 1.00).
            </p>
          )}
          {normalize && sim.rawWeightSum === 0 && (
            <p className="border border-[#c9002b] bg-[#FFE5EA] p-2 font-mono text-[11px] text-[#111]">
              All weights are zero; simulated scores cannot be normalized.
            </p>
          )}
        </div>

        <div className="overflow-x-auto border border-[#111] bg-white">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#111] bg-[#f0f0ee] px-4 py-3 font-mono text-[11px]">
            <span className="font-semibold uppercase tracking-wider">Original vs. simulated ranks</span>
            <span className="text-[#555]">
              {sim.eligibleCount} simulated
              {sim.excludedCount > 0 ? ` · ${sim.excludedCount} excluded (missing breakdown)` : ""}
            </span>
          </div>
          {sim.excludedCount > 0 && (
            <p className="border-b border-[#ddd] bg-[#F9F9F6] px-4 py-2 font-mono text-[10px] text-[#555]">
              Simulated ranks and Δ Rank are computed within the {sim.eligibleCount} candidate(s) that have complete breakdowns; excluded rows do not shift Δ Rank.
            </p>
          )}
          <table className="w-full min-w-[540px] text-left font-mono text-[12px]">
            <thead>
              <tr className="border-b border-[#111] bg-[#F9F9F6] text-[11px] uppercase tracking-wider text-[#555]">
                <th className="px-4 py-2.5">Candidate</th>
                <th className="px-4 py-2.5 text-right">Orig. Rank</th>
                <th className="px-4 py-2.5 text-right">Sim. Rank</th>
                <th className="px-4 py-2.5 text-right">Δ Rank</th>
                <th className="px-4 py-2.5 text-right">Orig. Score</th>
                <th className="px-4 py-2.5 text-right">Sim. Score</th>
                <th className="px-4 py-2.5 text-right">Δ Score</th>
              </tr>
            </thead>
            <tbody>
              {[...sim.rows]
                .sort((a, b) => (a.simulatedRank ?? Infinity) - (b.simulatedRank ?? Infinity) || a.originalRank - b.originalRank)
                .map((row) => {
                  const delta = row.rankDelta ?? 0;
                  const deltaColor =
                    row.rankDelta == null
                      ? "text-[#666]"
                      : delta > 0
                        ? "text-[#007a00] font-semibold"
                        : delta < 0
                          ? "text-[#c9002b] font-semibold"
                          : "text-[#555]";
                  return (
                    <tr key={row.id} className="border-b border-[#eee]">
                      <td className="px-4 py-2.5 font-semibold">
                        <div>{row.name}</div>
                        {!row.eligible && row.reason && (
                          <div className="text-[10px] font-normal text-[#c9002b]">{row.reason}</div>
                        )}
                      </td>
                      <td className="px-4 py-2.5 text-right tabular-nums">#{row.originalRank}</td>
                      <td className="px-4 py-2.5 text-right tabular-nums">
                        {row.simulatedRank == null ? "—" : `#${row.simulatedRank}`}
                      </td>
                      <td className={`px-4 py-2.5 text-right tabular-nums ${deltaColor}`}>
                        {row.rankDelta == null
                          ? "—"
                          : delta > 0
                            ? `↑ +${delta}`
                            : delta < 0
                              ? `↓ ${delta}`
                              : "= 0"}
                      </td>
                      <td className="px-4 py-2.5 text-right tabular-nums">{row.originalScore.toFixed(4)}</td>
                      <td className="px-4 py-2.5 text-right tabular-nums text-[#0000FF]">
                        {row.simulatedScore == null ? "—" : row.simulatedScore.toFixed(4)}
                      </td>
                      <td className="px-4 py-2.5 text-right tabular-nums text-[#555]">
                        {row.scoreDelta == null ? "—" : `${row.scoreDelta >= 0 ? "+" : ""}${row.scoreDelta.toFixed(4)}`}
                      </td>
                    </tr>
                  );
                })}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
