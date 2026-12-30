"use client";

import type { ApiEvidenceExcerpt, EvidenceStatus, MatchType } from "@/lib/api";
import { splitExcerptHighlight } from "@/lib/evidence";

export const STATUS_META: Record<EvidenceStatus, { label: string; className: string }> = {
  demonstrated: { label: "Demonstrated", className: "bg-[#007a00] text-white" },
  mentioned: { label: "Mentioned", className: "bg-[#0000CC] text-white" },
  negated: { label: "Negated", className: "bg-[#c9002b] text-white" },
  unknown: { label: "Unknown", className: "bg-[#666] text-white" },
};

export const MATCH_TYPE_META: Record<MatchType, string> = {
  exact: "Exact match",
  alias: "Alias match",
  none: "No match",
};

export function EvidenceStatusBadge({ status }: { status: EvidenceStatus }) {
  const meta = STATUS_META[status] ?? STATUS_META.unknown;
  return (
    <span className={`inline-block px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider ${meta.className}`}>
      {meta.label}
    </span>
  );
}

export default function EvidenceSnippet({ excerpt }: { excerpt: ApiEvidenceExcerpt }) {
  const parts = splitExcerptHighlight(excerpt);

  return (
    <div className="border border-[#111] bg-[#F9F9F6] p-3 font-mono text-[12px] leading-relaxed">
      <div className="mb-2 flex flex-wrap items-center gap-2 text-[10px] uppercase tracking-wider text-[#555]">
        <EvidenceStatusBadge status={excerpt.context_kind} />
        <span className="border border-[#111] bg-white px-1.5 py-0.5">
          {MATCH_TYPE_META[excerpt.match_type] ?? excerpt.match_type}
        </span>
        <span className="border border-[#111] bg-white px-1.5 py-0.5">
          {excerpt.page_available && excerpt.page != null ? `Page ${excerpt.page}` : "Page unavailable"}
        </span>
      </div>

      {!excerpt.snippet ? (
        <p className="text-[#555]">Excerpt unavailable.</p>
      ) : parts.valid ? (
        <p className="break-words text-[#111]">
          {parts.before}
          <mark className="bg-[#FFE566] px-0.5 text-[#111] outline outline-1 outline-[#111]">
            {parts.match}
          </mark>
          {parts.after}
        </p>
      ) : (
        <>
          <p className="break-words text-[#111]">{excerpt.snippet}</p>
          <p className="mt-1 text-[10px] text-[#666]">
            Highlight offsets unavailable for this excerpt; showing plain redacted text.
          </p>
        </>
      )}
    </div>
  );
}
