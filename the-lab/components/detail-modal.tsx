"use client";

import { useState } from "react";
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import type { Candidate } from "@/lib/view-models";
import ScoreBreakdown from "@/components/score-breakdown";
import EvidenceSnippet, { EvidenceStatusBadge } from "@/components/evidence-snippet";
import { SIGNAL_LABELS } from "@/lib/evidence";

interface DetailModalProps {
  candidate: Candidate | null;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onSelectJdRequirement?: (requirementId: string) => void;
}

function LabelBadge({ label }: { label: string }) {
  const colors: Record<string, string> = {
    "Good Fit": "bg-[#00AA00] text-white",
    "Potential Fit": "bg-[#FF8800] text-white",
    "Bad Fit": "bg-[#FF0033] text-white",
  };

  return (
    <span
      className={`inline-block px-3 py-0.5 text-xs font-mono font-semibold ${colors[label] ?? "bg-[#999] text-white"}`}
    >
      {label}
    </span>
  );
}

function ScoreBar({
  value: rawValue,
  color,
  index,
}: {
  value: number;
  color: string;
  index: number;
}) {
  const value = Math.min(1, Math.max(0, rawValue));
  return (
    <div className="w-full h-4 bg-[#f0f0f0] border border-[#111] relative overflow-hidden">
      <div
        className="absolute inset-y-0 left-0 animate-modal-bar"
        style={{
          width: `${Math.round(value * 100)}%`,
          backgroundColor: color,
          animationDelay: `${0.15 + index * 0.12}s`,
        }}
      />
    </div>
  );
}

export default function DetailModal({
  candidate,
  open,
  onOpenChange,
  onSelectJdRequirement,
}: DetailModalProps) {
  const [openReqId, setOpenReqId] = useState<string | null>(null);
  if (!candidate) return null;
  const jobSkillCount = candidate.matchedJobSkills.length + candidate.unmatchedJobSkills.length;
  const evidence = candidate.evidence;
  const reqEvidence = evidence?.requirements ?? [];
  const componentLinks = evidence?.component_links ?? [];
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="w-[calc(100vw-2rem)] max-h-[90dvh] gap-0 overflow-y-auto rounded-none border border-[#111] p-0 shadow-[6px_6px_0px_#111] sm:max-w-5xl">
        <DialogTitle className="border-b border-[#111] px-6 py-3 font-mono text-xs uppercase tracking-widest text-[#555]">
          Candidate Detail
        </DialogTitle>
        {/* Body: two columns */}
        <div className="flex flex-col md:flex-row">
          {/* ── Left Column (60%) ── */}
          <div className="w-full min-w-0 space-y-6 border-b border-[#111] p-4 md:w-[60%] md:border-r md:border-b-0 md:p-6">
            {/* Score Summary */}
            <div>
              <h2
                className="break-words text-[1.5rem] font-semibold leading-tight"
                style={{ fontFamily: "var(--font-crimson-pro), Crimson Pro, serif" }}
              >
                {candidate.name}
              </h2>
              <div className="flex items-end gap-4 mt-1">
                <span
                  className="text-[2rem] leading-none font-mono font-semibold"
                  style={{ color: "#0000FF" }}
                >
                  {candidate.score.toFixed(4)}
                </span>
                <LabelBadge label={candidate.label} />
              </div>
            </div>

            {candidate.breakdown ? (
              <ScoreBreakdown breakdown={candidate.breakdown} />
            ) : (
              <div className="space-y-1 font-mono text-xs">
                <p>Score composition unavailable for this run.</p>
                <p>Skill overlap {candidate.skillOverlap}% · Keyword overlap {candidate.keywordOverlap}%</p>
                <p>Cross-encoder {candidate.rawScore.toFixed(4)}</p>
              </div>
            )}

            {componentLinks.length > 0 && (
              <section className="space-y-2 border-t border-[#ddd] pt-4 font-mono text-xs">
                <h3 className="uppercase tracking-wider text-[#555]">Evidence links per scoring component</h3>
                <ul className="space-y-2">
                  {componentLinks.map((link) => (
                    <li key={link.signal} className="border border-[#ddd] bg-[#F9F9F6] p-2.5">
                      <div className="flex flex-wrap items-baseline justify-between gap-2">
                        <strong className="text-[#111]">{SIGNAL_LABELS[link.signal]}</strong>
                        <span className="tabular-nums text-[#0000CC]">{link.contribution.toFixed(4)}</span>
                      </div>
                      <p className="mt-1 text-[11px] leading-relaxed text-[#555]">{link.evidence_summary}</p>
                      {link.matched_keywords_sample.length > 0 && (
                        <p className="mt-1 break-words text-[10px] text-[#333]">
                          Sample shared tokens: {link.matched_keywords_sample.join(", ")}
                        </p>
                      )}
                    </li>
                  ))}
                </ul>
              </section>
            )}

            <section className="space-y-3 text-sm leading-relaxed">
              <h3 className="font-mono text-xs uppercase tracking-wider">Skills in the job description</h3>
              {candidate.skillCoverage == null || !jobSkillCount ? (
                <p className="text-[#555]">No job skill comparison available.</p>
              ) : (
                <>
                  <p>
                    <strong>{candidate.matchedJobSkills.length} of {jobSkillCount}</strong> found in the résumé
                    {" "}({Math.round(candidate.skillCoverage * 100)}% coverage)
                  </p>
                  {candidate.matchedJobSkills.length > 0 && (
                    <p className="break-words"><strong>Found</strong> · {candidate.matchedJobSkills.join(", ")}</p>
                  )}
                  {candidate.unmatchedJobSkills.length > 0 && (
                    <p className="break-words"><strong>No evidence found</strong> · {candidate.unmatchedJobSkills.join(", ")}</p>
                  )}
                  <p className="text-xs text-[#555]">
                    Coverage counts distinct skills mentioned in the job description. Some may be optional.
                    A missing mention leaves the candidate’s experience with that skill unknown.
                  </p>
                </>
              )}
            </section>

            {/* Phase 3: Interactive localized evidence per requirement */}
            <section className="space-y-3 border-t border-[#ddd] pt-4 text-sm">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="font-mono text-xs uppercase tracking-wider">Evidence by requirement</h3>
                {evidence && (
                  <span className="font-mono text-[10px] text-[#555]">
                    {evidence.page_numbers_available && evidence.page_count
                      ? `Page-aware (${evidence.page_count}p)`
                      : "Page numbers unavailable"}
                    {evidence.redacted ? " · Contacts redacted" : ""}
                  </span>
                )}
              </div>

              {!evidence ? (
                <p className="font-mono text-xs text-[#555]">
                  Detailed excerpt evidence is unavailable for this older response.
                </p>
              ) : reqEvidence.length === 0 ? (
                <p className="font-mono text-xs text-[#555]">
                  No structured JD requirements were extracted for this run.
                </p>
              ) : (
                <ul className="space-y-2">
                  {reqEvidence.map((item) => {
                    const isOpen = openReqId === item.requirement_id;
                    return (
                      <li key={item.requirement_id} className="border border-[#111] bg-white">
                        <button
                          type="button"
                          aria-expanded={isOpen}
                          onClick={() => setOpenReqId(isOpen ? null : item.requirement_id)}
                          className="flex w-full cursor-pointer flex-wrap items-center justify-between gap-2 px-3 py-2 text-left font-mono text-xs hover:bg-[#E5E5FF]"
                        >
                          <span className="flex flex-wrap items-center gap-2">
                            <strong className="text-[#111]">{item.label}</strong>
                            <span className="border border-[#ddd] bg-[#F9F9F6] px-1.5 py-0.5 text-[9px] uppercase text-[#555]">
                              {item.priority}
                            </span>
                          </span>
                          <span className="flex items-center gap-2">
                            <EvidenceStatusBadge status={item.status} />
                            <span className="text-[10px] text-[#555]">{isOpen ? "Hide" : "Inspect"}</span>
                          </span>
                        </button>

                        {isOpen && (
                          <div className="space-y-2 border-t border-[#ddd] bg-[#F9F9F6] p-3 font-mono text-[11px]">
                            <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] text-[#555]">
                              <span>
                                Match type: <strong className="text-[#111]">{item.match_type}</strong>
                                {item.matched_surface ? ` (“${item.matched_surface}”)` : ""}
                              </span>
                              {onSelectJdRequirement && (
                                <button
                                  type="button"
                                  onClick={() => {
                                    onSelectJdRequirement(item.requirement_id);
                                    onOpenChange(false);
                                  }}
                                  className="cursor-pointer text-[#0000CC] hover:underline"
                                >
                                  Highlight in JD →
                                </button>
                              )}
                            </div>
                            {item.score_caveat && (
                              <p className="border border-[#c9002b] bg-[#FFE5EA] p-2 text-[#111]">
                                {item.score_caveat}
                              </p>
                            )}
                            {item.excerpts.length > 0 ? (
                              <div className="space-y-2">
                                {item.excerpts.map((ex, i) => (
                                  <EvidenceSnippet key={`${item.requirement_id}-${i}`} excerpt={ex} />
                                ))}
                              </div>
                            ) : (
                              <p className="text-[#555]">
                                {item.note ?? "No excerpt available. Status remains unknown (no auto-rejection)."}
                              </p>
                            )}
                            {item.excerpts.length > 0 && item.note && (
                              <p className="text-[#555]">{item.note}</p>
                            )}
                          </div>
                        )}
                      </li>
                    );
                  })}
                </ul>
              )}
              {evidence?.limitations && (
                <p className="font-mono text-[10px] leading-relaxed text-[#555]">{evidence.limitations}</p>
              )}
            </section>

            <section className="space-y-2 border-t border-[#ddd] pt-4 text-sm">
              <h3 className="font-mono text-xs uppercase tracking-wider">Résumé details</h3>
              <p>Estimated experience · {candidate.experienceYears == null ? "Unknown" : `${candidate.experienceYears} years`}</p>
              <p className="text-xs leading-relaxed text-[#555]">
                Based on stated durations and year ranges. Dates can include education or other activities.
              </p>
              <p className="break-words">Education · {candidate.education.join(" · ") || "Unknown"}</p>
              <p className="text-xs leading-relaxed text-[#555]">
                These details come from the résumé. The formula gives them no separate weight.
              </p>
            </section>
          </div>

          {/* ── Right Column (40%) ── */}
          <div className="w-full min-w-0 space-y-6 p-4 md:w-[40%] md:p-6">
            {/* Extracted Skills */}
            <div>
              <h3 className="font-mono text-[12px] uppercase tracking-wider text-[#666] mb-2">
                Extracted Skills ({candidate.skills.length})
              </h3>
              {!candidate.skills.length && <p className="text-sm text-[#555]">No extracted skills.</p>}
              <div className="flex max-h-52 flex-wrap gap-1.5 overflow-y-auto">
                {candidate.skills.map((skill) => (
                  <span
                    key={skill}
                    className="inline-block max-w-full break-words px-2 py-0.5 font-mono text-[11px] text-white bg-[#0000FF]"
                  >
                    {skill}
                  </span>
                ))}
              </div>
            </div>

            {/* Category Validation */}
            <div>
              <h3 className="font-mono text-[12px] uppercase tracking-wider text-[#666] mb-2">
                Category Validation
              </h3>
              <div className="font-mono text-[13px] space-y-1">
                <div>
                  <span className="text-[#666]">Predicted: </span>
                  <span>{candidate.category}</span>
                </div>
                <div>
                  {candidate.categoryMatch ? (
                    <span className="text-[#00AA00]">✓ Matched</span>
                  ) : (
                    <span className="text-[#FF0033]">✗ Mismatched</span>
                  )}
                </div>
                <div>
                  <span className="text-[#666]">Confidence: </span>
                  <span>{(candidate.categoryConfidence * 100).toFixed(0)}%</span>
                </div>
              </div>
            </div>

            {candidate.categoryFactor != null && (
              <p className="font-mono text-xs">Category factor · {candidate.categoryFactor.toFixed(4)}</p>
            )}

            {/* Label Probabilities */}
            <div>
              <h3 className="font-mono text-[12px] uppercase tracking-wider text-[#666] mb-2">
                Label Probabilities
              </h3>
              <p className="mb-3 text-xs leading-relaxed text-[#555]">
                The cross-encoder predicts the fit label separately from the ranking score.
              </p>
              <div className="space-y-2">
                <div>
                  <div className="flex justify-between font-mono text-[12px] mb-0.5">
                    <span>Good Fit</span>
                    <span>{(candidate.labelProbabilities.goodFit * 100).toFixed(1)}%</span>
                  </div>
                  <ScoreBar value={candidate.labelProbabilities.goodFit} color="#0000FF" index={0} />
                </div>
                <div>
                  <div className="flex justify-between font-mono text-[12px] mb-0.5">
                    <span>Potential Fit</span>
                    <span>{(candidate.labelProbabilities.potentialFit * 100).toFixed(1)}%</span>
                  </div>
                  <ScoreBar value={candidate.labelProbabilities.potentialFit} color="#FF8800" index={1} />
                </div>
                <div>
                  <div className="flex justify-between font-mono text-[12px] mb-0.5">
                    <span>Bad Fit</span>
                    <span>{(candidate.labelProbabilities.badFit * 100).toFixed(1)}%</span>
                  </div>
                  <ScoreBar value={candidate.labelProbabilities.badFit} color="#FF0033" index={2} />
                </div>
              </div>
            </div>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}
