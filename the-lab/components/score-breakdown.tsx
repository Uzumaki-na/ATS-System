import type { ApiScoreBreakdown } from "@/lib/api";

const labels = {
  skill_overlap: "Skill overlap",
  skill_coverage: "Job skill coverage",
  keyword_overlap: "Keyword overlap",
  category: "Category factor",
  cross_encoder: "Cross-encoder",
};

export default function ScoreBreakdown({ breakdown }: { breakdown: ApiScoreBreakdown }) {
  const legacy = breakdown.mode === "legacy";
  return (
    <div className="space-y-3">
      <div className="flex items-baseline justify-between gap-2 border-b border-[#111] pb-2">
        <h3 className="font-mono text-xs uppercase tracking-wider">Score contributions</h3>
        <span className="font-mono text-xs text-[#0000cc]">
          {breakdown.mode === "coverage" ? "Experimental coverage" : legacy ? "Legacy" : "Weighted"}
        </span>
      </div>
      <div className="space-y-4 font-mono text-xs tabular-nums">
        {breakdown.components.map(({ signal, value, weight, contribution }) => (
          <div key={signal}>
            <div className="mb-1 flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
              <span>{labels[signal]}</span>
              <span className="whitespace-nowrap text-[#555]">
                {value.toFixed(4)} × {weight.toFixed(4)} ={" "}
                <strong className="text-[#0000cc]">{contribution.toFixed(4)}</strong>
              </span>
            </div>
            <div aria-hidden className="h-2 bg-[#eeeee9]">
              <div className="h-full bg-[#0000ff]" style={{ width: `${contribution * 100}%` }} />
            </div>
          </div>
        ))}
      </div>
      <p className="text-xs leading-relaxed text-[#555]">
        {legacy
          ? "The category factor multiplies the cross-encoder score."
          : "Each row shows the input multiplied by its share of the final score. The engine adds the contributions before rounding."}
      </p>
    </div>
  );
}
