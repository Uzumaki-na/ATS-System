"use client";

import { useMemo, useState, useRef, useEffect } from "react";
import type { ApiJobDescriptionEvidence, ApiJobRequirement, RequirementPriority } from "@/lib/api";
import { splitHighlight } from "@/lib/evidence";

const PRIORITY_STYLE: Record<RequirementPriority, string> = {
  required: "bg-[#111] text-white",
  preferred: "bg-[#0000CC] text-white",
  unspecified: "bg-[#EEEEEE] text-[#111] border border-[#111]",
};

const PRIORITY_LABEL: Record<RequirementPriority, string> = {
  required: "Required",
  preferred: "Preferred",
  unspecified: "Unspecified",
};

const BASIS_LABEL: Record<string, string> = {
  section_header: "Section header",
  inline_cue: "Inline wording",
  none: "Not specified",
};

interface JdRequirementsProps {
  jdEvidence: ApiJobDescriptionEvidence | null | undefined;
  fallbackText: string;
  activeRequirementId?: string | null;
  onSelectRequirement?: (id: string | null) => void;
}

export default function JdRequirements({
  jdEvidence,
  fallbackText,
  activeRequirementId: controlledId,
  onSelectRequirement,
}: JdRequirementsProps) {
  const [filter, setFilter] = useState<"all" | RequirementPriority>("all");
  const [internalId, setInternalId] = useState<string | null>(null);
  const [expanded, setExpanded] = useState(false);
  const activeMarkRef = useRef<HTMLElement | null>(null);

  const selectedId = controlledId !== undefined ? controlledId : internalId;
  const setSelectedId = (id: string | null) => {
    setInternalId(id);
    onSelectRequirement?.(id);
  };

  const requirements = useMemo(() => jdEvidence?.requirements ?? [], [jdEvidence]);
  const filtered = useMemo(() => {
    if (filter === "all") return requirements;
    return requirements.filter((r) => r.priority === filter);
  }, [requirements, filter]);

  const activeReq: ApiJobRequirement | null = useMemo(
    () => requirements.find((r) => r.id === selectedId) ?? null,
    [requirements, selectedId],
  );

  const sourceText = jdEvidence?.source_text ?? fallbackText;
  const highlightedParts = useMemo(() => {
    if (!activeReq || activeReq.start == null || activeReq.end == null) return null;
    const parts = splitHighlight(sourceText, activeReq.start, activeReq.end, activeReq.exact_text);
    return parts.valid ? parts : null;
  }, [sourceText, activeReq]);

  useEffect(() => {
    if (highlightedParts && activeMarkRef.current) {
      activeMarkRef.current.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [highlightedParts, activeReq?.id]);

  if (!jdEvidence && !fallbackText) return null;

  return (
    <section
      aria-label="Job description requirements and source passage"
      className="mx-4 mt-6 border border-[#111] bg-white sm:mx-8 animate-fade-in-up"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#111] bg-[#f0f0ee] px-4 py-3">
        <div>
          <h2 className="font-mono text-xs font-semibold uppercase tracking-wider text-[#111]">
            Job description &amp; structured requirements
          </h2>
          {jdEvidence ? (
            <p className="mt-0.5 font-mono text-[11px] text-[#555]">
              {jdEvidence.requirements.length} extracted ({jdEvidence.required_count} required ·{" "}
              {jdEvidence.preferred_count} preferred · {jdEvidence.unspecified_count} unspecified)
              {jdEvidence.redacted ? " · Contacts redacted" : ""}
              {jdEvidence.truncated ? " · Source truncated for display" : ""}
            </p>
          ) : (
            <p className="mt-0.5 font-mono text-[11px] text-[#555]">
              Structured requirements unavailable for this older response.
            </p>
          )}
        </div>

        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="cursor-pointer border border-[#111] bg-white px-2.5 py-1 font-mono text-[11px] uppercase tracking-wider hover:bg-[#E5E5FF]"
        >
          {expanded ? "Collapse JD" : "Expand JD"}
        </button>
      </div>

      {jdEvidence && requirements.length > 0 && (
        <div className="border-b border-[#ddd] p-4 space-y-3">
          <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Filter requirements by priority">
            {(["all", "required", "preferred", "unspecified"] as const).map((key) => {
              const count =
                key === "all"
                  ? requirements.length
                  : requirements.filter((r) => r.priority === key).length;
              const active = filter === key;
              return (
                <button
                  key={key}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setFilter(key)}
                  className={`cursor-pointer px-2.5 py-1 font-mono text-[11px] uppercase tracking-wider border border-[#111] transition-colors ${
                    active ? "bg-[#111] text-white" : "bg-white text-[#111] hover:bg-[#E5E5FF]"
                  }`}
                >
                  {key} ({count})
                </button>
              );
            })}
            {selectedId && (
              <button
                type="button"
                onClick={() => setSelectedId(null)}
                className="ml-auto cursor-pointer font-mono text-[11px] text-[#0000CC] hover:underline"
              >
                Clear highlight
              </button>
            )}
          </div>

          <div className="flex flex-wrap gap-2">
            {filtered.map((req) => {
              const isActive = req.id === selectedId;
              return (
                <button
                  key={req.id}
                  type="button"
                  aria-pressed={isActive}
                  onClick={() => setSelectedId(isActive ? null : req.id)}
                  className={`cursor-pointer border border-[#111] px-2.5 py-1.5 text-left font-mono text-[11px] transition-all ${
                    isActive
                      ? "bg-[#FFE566] shadow-[2px_2px_0px_#111]"
                      : "bg-[#F9F9F6] hover:bg-[#E5E5FF]"
                  }`}
                >
                  <span className="font-semibold text-[#111]">{req.label}</span>{" "}
                  <span className={`ml-1 inline-block px-1.5 py-0.5 text-[9px] uppercase ${PRIORITY_STYLE[req.priority]}`}>
                    {PRIORITY_LABEL[req.priority]}
                  </span>
                </button>
              );
            })}
            {filtered.length === 0 && (
              <p className="font-mono text-xs text-[#555]">No requirements with priority “{filter}”.</p>
            )}
          </div>

          {activeReq && (
            <div className="border border-[#111] bg-[#F9F9F6] p-3 font-mono text-[12px] space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <strong className="text-[#111]">{activeReq.label}</strong>
                <span className={`px-1.5 py-0.5 text-[10px] uppercase ${PRIORITY_STYLE[activeReq.priority]}`}>
                  {PRIORITY_LABEL[activeReq.priority]}
                </span>
                <span className="border border-[#111] bg-white px-1.5 py-0.5 text-[10px] uppercase text-[#555]">
                  Basis: {BASIS_LABEL[activeReq.priority_basis] ?? activeReq.priority_basis}
                </span>
                <span className="border border-[#111] bg-white px-1.5 py-0.5 text-[10px] uppercase text-[#0000CC]">
                  {activeReq.scoring_linked
                    ? `Scored: ${activeReq.scoring_signals.join(", ")}`
                    : "Not separately weighted"}
                </span>
              </div>
              <p className="text-[#555]">
                Source wording: <span className="text-[#111]">“{activeReq.exact_text}”</span>
                {activeReq.occurrences.length > 1 ? ` (${activeReq.occurrences.length} occurrences in JD)` : ""}
              </p>
              {activeReq.aliases.length > 0 && (
                <p className="text-[#555]">Known aliases: {activeReq.aliases.join(", ")}</p>
              )}
              {activeReq.note && <p className="text-[11px] text-[#555]">{activeReq.note}</p>}
            </div>
          )}
        </div>
      )}

      {sourceText && (
        <div
          className={`overflow-y-auto p-4 font-mono text-[13px] leading-relaxed whitespace-pre-wrap text-[#333] ${
            expanded || highlightedParts ? "max-h-96" : "max-h-32"
          }`}
        >
          {highlightedParts ? (
            <>
              {highlightedParts.before}
              <mark
                ref={activeMarkRef}
                aria-current="true"
                className="bg-[#FFE566] px-0.5 text-[#111] outline outline-2 outline-[#111]"
              >
                {highlightedParts.match}
              </mark>
              {highlightedParts.after}
            </>
          ) : (
            sourceText
          )}
        </div>
      )}

      {jdEvidence?.limitations && (
        <p className="border-t border-[#ddd] bg-[#F9F9F6] px-4 py-2 font-mono text-[11px] text-[#555]">
          {jdEvidence.limitations}
        </p>
      )}
    </section>
  );
}
