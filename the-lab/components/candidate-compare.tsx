"use client";

import { useMemo, useState } from "react";
import type { ApiJobDescriptionEvidence } from "@/lib/api";
import type { Candidate } from "@/lib/view-models";
import { buildSharedRequirements, findCandidateReqEvidence } from "@/lib/evidence";
import EvidenceSnippet, { EvidenceStatusBadge } from "@/components/evidence-snippet";

interface CandidateCompareProps {
  selectedCandidates: Candidate[];
  jdEvidence: ApiJobDescriptionEvidence | null | undefined;
  onRemove: (id: string) => void;
  onClear: () => void;
  onInspectCandidate: (candidate: Candidate) => void;
}

export default function CandidateCompare({
  selectedCandidates,
  jdEvidence,
  onRemove,
  onClear,
  onInspectCandidate,
}: CandidateCompareProps) {
  const [expandedKey, setExpandedKey] = useState<string | null>(null);

  const sharedRequirements = useMemo(
    () => buildSharedRequirements(selectedCandidates, jdEvidence),
    [selectedCandidates, jdEvidence],
  );

  if (selectedCandidates.length < 2) {
    return (
      <section className="mx-4 mt-6 border border-[#111] bg-white p-8 text-center sm:mx-8">
        <h2 className="font-heading text-xl font-semibold text-[#111]">
          Side-by-Side Comparison
        </h2>
        <p className="mx-auto mt-2 max-w-md font-mono text-[12px] text-[#555]">
          Select 2 or 3 candidates from the Rankings tab using their checkboxes to compare them
          by stable document ID on shared requirements with click-through evidence.
        </p>
        <p className="mt-3 font-mono text-xs text-[#0000CC]">
          Currently selected: {selectedCandidates.length} / 3
        </p>
      </section>
    );
  }

  return (
    <section
      aria-label="Side-by-side candidate comparison"
      className="mx-4 mt-6 space-y-4 sm:mx-8 animate-fade-in-up"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border border-[#111] bg-white px-4 py-3">
        <div>
          <h2 className="font-mono text-xs font-semibold uppercase tracking-wider text-[#111]">
            Comparing {selectedCandidates.length} candidates by stable ID
          </h2>
          <p className="mt-0.5 font-mono text-[11px] text-[#555]">
            Missing evidence is shown as Unknown (no auto-rejection). Click any evidence cell to inspect localized excerpts.
          </p>
        </div>
        <button
          type="button"
          onClick={onClear}
          className="cursor-pointer border border-[#111] bg-white px-3 py-1 font-mono text-[11px] uppercase tracking-wider hover:bg-[#E5E5FF]"
        >
          Clear selection
        </button>
      </div>

      <div className="overflow-x-auto border border-[#111] bg-white">
        <table className="w-full min-w-[640px] border-collapse text-left font-mono text-[12px]">
          <thead>
            <tr className="border-b border-[#111] bg-[#f0f0ee]">
              <th scope="col" className="sticky left-0 z-10 w-52 border-r border-[#111] bg-[#f0f0ee] px-4 py-3 text-[11px] uppercase tracking-wider text-[#555]">
                Criterion
              </th>
              {selectedCandidates.map((c) => (
                <th key={c.id} scope="col" className="border-r border-[#ddd] px-4 py-3 align-top last:border-r-0">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <button
                        type="button"
                        onClick={() => onInspectCandidate(c)}
                        className="cursor-pointer text-left font-semibold text-[#111] hover:text-[#0000FF] hover:underline"
                      >
                        {c.name}
                      </button>
                      <div className="mt-0.5 truncate text-[10px] font-normal text-[#666]" title={c.id}>
                        ID: {c.id}
                      </div>
                    </div>
                    <button
                      type="button"
                      aria-label={`Remove ${c.name} from comparison`}
                      onClick={() => onRemove(c.id)}
                      className="cursor-pointer px-1.5 py-0.5 text-[#666] hover:text-[#c9002b]"
                    >
                      ×
                    </button>
                  </div>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            <tr className="border-b border-[#eee]">
              <th scope="row" className="sticky left-0 z-10 border-r border-[#111] bg-[#F9F9F6] px-4 py-2.5 font-semibold">
                Official score
              </th>
              {selectedCandidates.map((c) => (
                <td key={c.id} className="border-r border-[#eee] px-4 py-2.5 tabular-nums last:border-r-0">
                  <span className="font-semibold text-[#0000FF]">{c.score.toFixed(4)}</span>
                  <span className="ml-2 text-[11px] text-[#555]">{c.label}</span>
                </td>
              ))}
            </tr>
            <tr className="border-b border-[#eee]">
              <th scope="row" className="sticky left-0 z-10 border-r border-[#111] bg-[#F9F9F6] px-4 py-2.5 font-semibold">
                Category
              </th>
              {selectedCandidates.map((c) => (
                <td key={c.id} className="border-r border-[#eee] px-4 py-2.5 last:border-r-0">
                  <span>{c.category}</span>
                  <span className="ml-2 text-[11px] text-[#555]">
                    {c.categoryMatch ? "✓ Match" : "✗ Mismatch"} ({Math.round(c.categoryConfidence * 100)}%)
                  </span>
                  {c.categoryFactor != null && (
                    <div className="text-[10px] text-[#555]">Factor: {c.categoryFactor.toFixed(4)}</div>
                  )}
                </td>
              ))}
            </tr>
            <tr className="border-b border-[#eee]">
              <th scope="row" className="sticky left-0 z-10 border-r border-[#111] bg-[#F9F9F6] px-4 py-2.5 font-semibold">
                Skill / keyword overlap
              </th>
              {selectedCandidates.map((c) => (
                <td key={c.id} className="border-r border-[#eee] px-4 py-2.5 tabular-nums last:border-r-0">
                  Skill {c.skillOverlap}% · Keyword {c.keywordOverlap}%
                  {c.skillCoverage != null && (
                    <div className="text-[10px] text-[#555]">Coverage {Math.round(c.skillCoverage * 100)}%</div>
                  )}
                </td>
              ))}
            </tr>
            <tr className="border-b border-[#111]">
              <th scope="row" className="sticky left-0 z-10 border-r border-[#111] bg-[#F9F9F6] px-4 py-2.5 font-semibold">
                Experience / education
                <div className="text-[10px] font-normal text-[#666]">Not separately weighted</div>
              </th>
              {selectedCandidates.map((c) => (
                <td key={c.id} className="border-r border-[#eee] px-4 py-2.5 last:border-r-0">
                  <div>{c.experienceYears == null ? "Unknown experience" : `${c.experienceYears} years`}</div>
                  <div className="mt-0.5 text-[11px] text-[#555]">
                    {c.education.length ? c.education[0] : "Unknown education"}
                  </div>
                </td>
              ))}
            </tr>

            {sharedRequirements.length === 0 ? (
              <tr>
                <td colSpan={selectedCandidates.length + 1} className="px-4 py-6 text-center text-[#555]">
                  No shared structured requirements available for this run.
                </td>
              </tr>
            ) : (
              sharedRequirements.map((req) => (
                <tr key={req.id} className="border-b border-[#eee] align-top">
                  <th scope="row" className="sticky left-0 z-10 border-r border-[#111] bg-white px-4 py-3">
                    <div className="font-semibold text-[#111]">{req.label}</div>
                    <div className="mt-1 flex flex-wrap gap-1 text-[9px] uppercase">
                      <span className="border border-[#111] bg-[#F9F9F6] px-1.5 py-0.5">{req.priority}</span>
                      <span className="border border-[#ddd] bg-[#F9F9F6] px-1.5 py-0.5 text-[#555]">
                        {req.scoringLinked ? "Scored" : "Review only"}
                      </span>
                    </div>
                  </th>
                  {selectedCandidates.map((c) => {
                    const ev = findCandidateReqEvidence(c, req);
                    const cellKey = `${req.id}::${c.id}`;
                    const isOpen = expandedKey === cellKey;
                    const status = ev?.status ?? "unknown";
                    const hasExcerpts = (ev?.excerpts?.length ?? 0) > 0;
                    return (
                      <td key={c.id} className="border-r border-[#eee] px-4 py-3 last:border-r-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <EvidenceStatusBadge status={status} />
                          {ev?.match_type === "alias" && (
                            <span className="border border-[#111] px-1 py-0.5 text-[9px] uppercase">
                              Alias: {ev.matched_surface}
                            </span>
                          )}
                        </div>
                        {ev?.score_caveat && (
                          <p className="mt-1 text-[10px] text-[#c9002b]">{ev.score_caveat}</p>
                        )}
                        {hasExcerpts || ev?.note ? (
                          <button
                            type="button"
                            aria-expanded={isOpen}
                            onClick={() => setExpandedKey(isOpen ? null : cellKey)}
                            className="mt-2 cursor-pointer font-mono text-[11px] text-[#0000CC] hover:underline"
                          >
                            {isOpen ? "Hide evidence" : hasExcerpts ? `View evidence (${ev!.excerpts.length})` : "View note"}
                          </button>
                        ) : null}
                        {isOpen && (
                          <div className="mt-2 space-y-2">
                            {ev?.excerpts.map((ex, i) => (
                              <EvidenceSnippet key={`${cellKey}-${i}`} excerpt={ex} />
                            ))}
                            {ev?.note && <p className="text-[11px] text-[#555]">{ev.note}</p>}
                          </div>
                        )}
                      </td>
                    );
                  })}
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
