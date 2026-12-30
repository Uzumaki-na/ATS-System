"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState, Suspense, type KeyboardEvent } from "react";
import { Trash2 } from "lucide-react";
import { useAppState, type StoredRun } from "@/components/app-state";
import UploadIssues from "@/components/upload-issues";
import { apiCandidateToView, type Candidate } from "@/lib/view-models";
import { Badge } from "@/components/ui/badge";
import { Skeleton } from "@/components/ui/skeleton";
import DetailModal from "@/components/detail-modal";
import JdRequirements from "@/components/jd-requirements";
import CandidateCompare from "@/components/candidate-compare";
import ScoringLab from "@/components/scoring-lab";
import ReliabilityPanel from "@/components/reliability-panel";

type SortKey = "score" | "name" | "category" | "skillOverlap";
type SortDir = "asc" | "desc";
type ResultsTab = "rankings" | "compare" | "lab" | "reliability";

const TABS: Array<{ id: ResultsTab; label: string }> = [
  { id: "rankings", label: "Rankings" },
  { id: "compare", label: "Compare" },
  { id: "lab", label: "Scoring Lab" },
  { id: "reliability", label: "Reliability" },
];

const labelColors: Record<string, string> = {
  "Good Fit": "bg-[#00AA00] text-white",
  "Potential Fit": "bg-[#FF8800] text-white",
  "Bad Fit": "bg-[#FF0033] text-white",
};

function ResultsInner() {
  const { currentRun, clearCurrentRun, loadLegacySessionRun } = useAppState();
  const [legacyRun, setLegacyRun] = useState<StoredRun | null>(null);
  const [checkedLegacy, setCheckedLegacy] = useState(false);

  // Check read-only legacy sessionStorage once if no in-memory run is active.
  // New runs are never written to sessionStorage/localStorage.
  useEffect(() => {
    if (currentRun) return;
    const timer = window.setTimeout(() => {
      const found = loadLegacySessionRun();
      setLegacyRun(found);
      setCheckedLegacy(true);
    }, 0);
    return () => window.clearTimeout(timer);
  }, [currentRun, loadLegacySessionRun]);

  const activeRun = currentRun ?? legacyRun;
  const run = activeRun?.response ?? null;
  const jd = activeRun?.submittedJd ?? "";
  const candidates = useMemo(
    () => (run ? run.results.map(apiCandidateToView) : []),
    [run],
  );

  const error = !activeRun
    ? "No ranking results in memory. Upload resumes from the sandbox first."
    : candidates.length === 0
      ? "The pipeline returned no candidates."
      : "";

  const [activeTab, setActiveTab] = useState<ResultsTab>("rankings");
  const [activeJdReqId, setActiveJdReqId] = useState<string | null>(null);
  const [sortKey, setSortKey] = useState<SortKey>("score");
  const [sortDir, setSortDir] = useState<SortDir>("desc");
  const [selected, setSelected] = useState<Candidate | null>(null);
  const [modalOpen, setModalOpen] = useState(false);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [compareNotice, setCompareNotice] = useState("");
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const sorted = useMemo(() => {
    const copy = [...candidates];
    copy.sort((a, b) => {
      const mul = sortDir === "asc" ? 1 : -1;
      if (sortKey === "name") return mul * a.name.localeCompare(b.name);
      if (sortKey === "category") return mul * a.category.localeCompare(b.category);
      if (sortKey === "skillOverlap") return mul * ((a.skillOverlap ?? 0) - (b.skillOverlap ?? 0));
      return mul * (a.score - b.score);
    });
    return copy;
  }, [candidates, sortKey, sortDir]);

  const compareCandidates = useMemo(() => {
    const byId = new Map(candidates.map((c) => [c.id, c]));
    return compareIds.map((id) => byId.get(id)).filter((c): c is Candidate => Boolean(c));
  }, [candidates, compareIds]);

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    else {
      setSortKey(key);
      setSortDir("desc");
    }
  };

  const toggleCompareId = (id: string) => {
    setCompareNotice("");
    setCompareIds((prev) => {
      if (prev.includes(id)) return prev.filter((item) => item !== id);
      if (prev.length >= 3) {
        setCompareNotice("You can compare up to 3 candidates at a time.");
        return prev;
      }
      return [...prev, id];
    });
  };

  const selectTabByIndex = (idx: number) => {
    const clamped = (idx + TABS.length) % TABS.length;
    setActiveTab(TABS[clamped].id);
    tabRefs.current[clamped]?.focus();
  };

  const handleTabKeyDown = (e: KeyboardEvent<HTMLButtonElement>, idx: number) => {
    if (e.key === "ArrowRight") {
      e.preventDefault();
      selectTabByIndex(idx + 1);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      selectTabByIndex(idx - 1);
    } else if (e.key === "Home") {
      e.preventDefault();
      selectTabByIndex(0);
    } else if (e.key === "End") {
      e.preventDefault();
      selectTabByIndex(TABS.length - 1);
    }
  };

  const handleClearResults = () => {
    clearCurrentRun();
    setLegacyRun(null);
    setCompareIds([]);
    setSelected(null);
    setModalOpen(false);
  };

  const sortableHeader = (key: SortKey, label: string) => (
    <th
      scope="col"
      aria-sort={sortKey !== key ? "none" : sortDir === "asc" ? "ascending" : "descending"}
      className="whitespace-nowrap px-4 py-3 text-xs tracking-wider text-muted-foreground"
    >
      <button type="button" className="cursor-pointer uppercase hover:text-[#111]" onClick={() => toggleSort(key)}>
        {label}
        {sortKey === key && <span aria-hidden="true">{sortDir === "asc" ? " ↑" : " ↓"}</span>}
      </button>
    </th>
  );

  const openDetail = (c: Candidate) => {
    setSelected(c);
    setModalOpen(true);
  };

  const handleJumpToJdRequirement = (reqId: string) => {
    setActiveJdReqId(reqId);
    setActiveTab("rankings");
  };

  /* ─── Loading state while checking legacy sessionStorage ── */
  if (!currentRun && !checkedLegacy) {
    return (
      <div className="flex min-h-full flex-col bg-[#F9F9F6]">
        <div className="animate-fade-in-up border-b border-[#111] bg-white px-4 py-4 sm:px-8">
          <Skeleton className="h-8 w-48" />
          <Skeleton className="mt-2 h-4 w-64" />
        </div>
        <div className="p-4 sm:p-8">
          <div className="border border-[#111] bg-white">
            <div className="border-b border-[#111] bg-[#f0f0ee] px-4 py-3">
              <Skeleton className="h-4 w-48" />
            </div>
            {Array.from({ length: 6 }).map((_, i) => (
              <div
                key={i}
                className="flex animate-skeleton items-center gap-4 border-b border-[#eee] px-4 py-4"
                style={{ animationDelay: `${i * 60}ms` }}
              >
                <Skeleton className="h-4 w-32" />
                <Skeleton className="h-4 w-16" />
                <Skeleton className="h-4 w-20" />
                <Skeleton className="h-4 w-28" />
                <Skeleton className="h-4 w-12" />
                <Skeleton className="h-4 w-12" />
                <Skeleton className="h-4 w-8" />
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  }

  /* ─── Error / empty state ── */
  if (error || !run || !activeRun) {
    return (
      <div className="flex min-h-full flex-col bg-[#F9F9F6]">
        <div className="animate-fade-in-up border-b border-[#111] bg-white px-4 py-4 sm:px-8">
          <h1 className="font-heading text-[1.5rem] font-semibold">Results</h1>
        </div>
        <div className="flex-1 px-4 pb-8 sm:px-8">
          <div className="relative mt-6 animate-fade-in-up overflow-hidden border border-[#111] bg-white">
            <div
              className="pointer-events-none absolute inset-0 opacity-[0.03]"
              style={{
                backgroundImage:
                  "linear-gradient(rgba(0,0,0,.1) 1px, transparent 1px), linear-gradient(90deg, rgba(0,0,0,.1) 1px, transparent 1px)",
                backgroundSize: "24px 24px",
              }}
            />
            <div className="relative px-6 py-16 text-center sm:px-8">
              <div className="mx-auto mb-6 flex max-w-[360px] items-center gap-2">
                {["Extractor", "Category", "Cross-Enc"].map((name, i) => (
                  <div key={name} className="flex flex-1 items-center gap-2">
                    <div className="flex-1 border border-[#ddd] bg-[#f9f9f6] px-2 py-2">
                      <div className="font-mono text-[9px] uppercase tracking-wider text-[#999]">{name}</div>
                      <div className="mt-0.5 h-1 w-full bg-[#eee]" />
                    </div>
                    {i < 2 && <span className="text-xs text-[#999]" aria-hidden="true">→</span>}
                  </div>
                ))}
              </div>

              <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center border-2 border-[#111] bg-[#f0f0ee] shadow-[3px_3px_0px_#111]">
                <span className="font-mono text-xl font-bold text-[#666]">0</span>
              </div>

              <h2 className="font-heading text-lg font-semibold text-[#111]">
                {error || "No candidates"}
              </h2>
              <p className="mx-auto mt-2 max-w-sm font-mono text-[13px] leading-relaxed text-muted-foreground">
                Upload PDF resumes from the sandbox and run the pipeline to inspect results here.
                For privacy, new runs stay strictly in memory and clear on page refresh.
              </p>
              <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
                <Link
                  href="/sandbox"
                  className="inline-flex h-10 items-center border border-[#111] bg-[#111] px-5 font-mono text-[12px] text-white transition-all duration-200 hover:-translate-x-0.5 hover:-translate-y-0.5 hover:shadow-[3px_3px_0px_#111] active:translate-x-0 active:translate-y-0"
                >
                  Go to Sandbox
                </Link>
              </div>
            </div>
          </div>
        </div>
      </div>
    );
  }

  /* ─── Normal results view ── */
  return (
    <div className="flex min-h-full flex-col bg-[#F9F9F6] pb-12">
      <div className="animate-fade-in-up border-b border-[#111] bg-white px-4 py-4 sm:px-8">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="font-heading text-[1.5rem] font-semibold">Results</h1>
              <span className="border border-[#111] bg-[#0000FF] px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-white">
                Ranker {(run.ranking_version ?? "v2").toUpperCase()}
              </span>
              <span className="border border-[#111] bg-[#F9F9F6] px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider text-[#444]">
                {activeRun.source === "memory" ? "In-memory run · not persisted" : "Legacy session run"}
              </span>
            </div>
            <p className="mt-1 font-mono text-sm text-muted-foreground">
              {run.job_category} &middot; {candidates.length} returned
              {run.scored_candidates != null && ` of ${run.scored_candidates} scored`}
              {" · "}Batch time {run.processing_time_seconds.toFixed(2)}s
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div role="tablist" aria-label="Results views" className="flex flex-wrap gap-2">
              {TABS.map((tab, idx) => {
                const isActive = activeTab === tab.id;
                const label = tab.id === "compare" ? `Compare (${compareCandidates.length})` : tab.label;
                return (
                  <button
                    key={tab.id}
                    ref={(el) => {
                      tabRefs.current[idx] = el;
                    }}
                    id={`tab-${tab.id}`}
                    role="tab"
                    type="button"
                    tabIndex={isActive ? 0 : -1}
                    aria-selected={isActive}
                    aria-controls={`panel-${tab.id}`}
                    onKeyDown={(e) => handleTabKeyDown(e, idx)}
                    onClick={() => setActiveTab(tab.id)}
                    className={`min-h-9 cursor-pointer border border-[#111] px-3 py-1.5 font-mono text-[11px] uppercase tracking-wider transition-all ${
                      isActive
                        ? "bg-[#111] text-white shadow-[3px_3px_0px_#0000FF]"
                        : "bg-white text-[#111] hover:bg-[#E5E5FF]"
                    }`}
                  >
                    {label}
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              onClick={handleClearResults}
              className="inline-flex min-h-9 cursor-pointer items-center gap-1.5 border border-[#c9002b] bg-white px-3 py-1.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-[#c9002b] hover:bg-[#FFE5EA]"
            >
              <Trash2 className="size-3.5" aria-hidden="true" />
              Clear
            </button>
          </div>
        </div>
      </div>

      {activeRun.source === "legacy_session" && (
        <div
          role="status"
          className="mx-4 mt-4 flex flex-wrap items-center justify-between gap-2 border-l-4 border-[#a35400] bg-[#fff4df] px-4 py-2.5 font-mono text-[11px] text-[#5a3000] sm:mx-8"
        >
          <span>
            Loaded read-only from legacy browser session storage. New runs are kept strictly in memory and never persisted.
          </span>
          <button
            type="button"
            onClick={handleClearResults}
            className="cursor-pointer border border-[#5a3000] bg-white px-2.5 py-1 text-[10px] font-semibold uppercase hover:bg-[#ffe8b8]"
          >
            Clear legacy data
          </button>
        </div>
      )}

      {run.documents?.some((doc) => doc.status !== "ranked") && (
        <div className="mx-4 mt-5 sm:mx-8"><UploadIssues documents={run.documents} /></div>
      )}

      {activeTab === "rankings" && (
        <div id="panel-rankings" role="tabpanel" aria-labelledby="tab-rankings">
          <JdRequirements
            jdEvidence={run.jd_evidence}
            fallbackText={jd}
            activeRequirementId={activeJdReqId}
            onSelectRequirement={setActiveJdReqId}
          />

          <div className="animate-fade-in-up flex-1 px-4 pb-8 sm:px-8" style={{ animationDelay: "80ms" }}>
            <div className="mt-6 flex flex-wrap items-center justify-between gap-2 font-mono text-[12px]">
              <span className="text-[#555]">
                Select 2–3 candidates to compare side by side.
                {compareNotice && <span role="alert" className="ml-2 text-[#c9002b]">{compareNotice}</span>}
              </span>
              {compareCandidates.length >= 2 && (
                <button
                  type="button"
                  onClick={() => setActiveTab("compare")}
                  className="cursor-pointer border border-[#111] bg-[#0000FF] px-3 py-1 text-[11px] uppercase tracking-wider text-white shadow-[3px_3px_0px_#111] hover:translate-x-[1px] hover:translate-y-[1px] hover:shadow-[2px_2px_0px_#111]"
                >
                  Compare selected ({compareCandidates.length})
                </button>
              )}
            </div>

            <div className="mt-3 overflow-x-auto border border-[#111] bg-white">
              <table className="w-full text-left font-mono text-[13px]">
                <thead>
                  <tr className="border-b border-[#111] bg-[#f0f0ee]">
                    <th scope="col" className="w-12 px-3 py-3 text-[11px] uppercase tracking-wider text-muted-foreground">
                      <span className="sr-only">Compare</span>Cmp
                    </th>
                    {sortableHeader("name", "Name")}
                    {sortableHeader("score", "Score")}
                    <th scope="col" className="px-4 py-3 text-[12px] uppercase tracking-wider text-muted-foreground">Label</th>
                    {sortableHeader("category", "Category")}
                    <th scope="col" className="px-4 py-3 text-[12px] uppercase tracking-wider text-muted-foreground">Match</th>
                    {sortableHeader("skillOverlap", "Skill overlap")}
                    <th scope="col" className="px-4 py-3 text-[12px] uppercase tracking-wider text-muted-foreground">Est. experience</th>
                  </tr>
                </thead>
                <tbody className="row-stagger">
                  {sorted.map((c) => {
                    const checked = compareIds.includes(c.id);
                    const disabled = !checked && compareIds.length >= 3;
                    return (
                      <tr
                        key={c.id}
                        onClick={() => openDetail(c)}
                        className="animate-row-reveal cursor-pointer border-b border-[#eee] transition-all duration-200 hover:-translate-y-[1px] hover:bg-[#E5E5FF] hover:shadow-[0_2px_0px_#111]"
                      >
                        <td className="px-3 py-3" onClick={(e) => e.stopPropagation()}>
                          <input
                            type="checkbox"
                            checked={checked}
                            disabled={disabled}
                            onChange={() => toggleCompareId(c.id)}
                            aria-label={`Select ${c.name} for comparison`}
                            className="size-4 cursor-pointer accent-[#0000FF] disabled:cursor-not-allowed disabled:opacity-40"
                          />
                        </td>
                        <td className="px-4 py-3 font-semibold">
                          <button type="button" className="text-left hover:underline" aria-label={`View details for ${c.name}`}>
                            {c.name}
                          </button>
                          {(c.keywordDumpDetected || (c.evidenceTier && c.evidenceTier !== "baseline" && c.evidenceTier !== "no_jd_skill_match")) && (
                            <div className="mt-1 flex flex-wrap gap-1 font-mono text-[9px] font-semibold uppercase tracking-wider">
                              {c.keywordDumpDetected && (
                                <span className="border border-[#c9002b] bg-[#FFE5EA] px-1.5 py-0.5 text-[#8c001e]">
                                  Keyword dump
                                </span>
                              )}
                              {c.evidenceTier && (
                                <span className="border border-[#111] bg-[#F9F9F6] px-1.5 py-0.5 text-[#333]">
                                  {c.evidenceTier.replace(/_/g, " ")}
                                  {c.evidenceFactor != null ? ` ×${c.evidenceFactor.toFixed(2)}` : ""}
                                </span>
                              )}
                              {Boolean(c.negatedSkillsFiltered?.length) && (
                                <span className="border border-[#a35400] bg-[#fff4df] px-1.5 py-0.5 text-[#5a3000]">
                                  -{c.negatedSkillsFiltered!.length} negated
                                </span>
                              )}
                            </div>
                          )}
                        </td>
                        <td className="px-4 py-3"><span className="tabular-nums text-[#0000FF]">{c.score.toFixed(4)}</span></td>
                        <td className="px-4 py-3"><Badge className={labelColors[c.label] ?? "bg-[#999] text-white"}>{c.label}</Badge></td>
                        <td className="px-4 py-3"><span className="text-muted-foreground">{c.category}</span></td>
                        <td className="px-4 py-3">
                          {c.categoryMatch ? (
                            <span aria-label="Matched" className="text-[#007a00]">&#10003;</span>
                          ) : (
                            <span aria-label="Mismatched" className="text-[#c9002b]">&#10007;</span>
                          )}
                        </td>
                        <td className="px-4 py-3"><span className="tabular-nums">{c.skillOverlap}%</span></td>
                        <td className="px-4 py-3 tabular-nums">{c.experienceYears == null ? "Unknown" : `${c.experienceYears}y`}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <p className="mt-4 text-center font-mono text-[12px] text-muted-foreground">
              Select a candidate to inspect the score, evidence excerpts, and extracted details.
            </p>
          </div>
        </div>
      )}

      {activeTab === "compare" && (
        <div id="panel-compare" role="tabpanel" aria-labelledby="tab-compare">
          <CandidateCompare
            selectedCandidates={compareCandidates}
            jdEvidence={run.jd_evidence}
            onRemove={(id) => setCompareIds((prev) => prev.filter((item) => item !== id))}
            onClear={() => setCompareIds([])}
            onInspectCandidate={openDetail}
          />
        </div>
      )}

      {activeTab === "lab" && (
        <div id="panel-lab" role="tabpanel" aria-labelledby="tab-lab">
          <ScoringLab candidates={candidates} />
        </div>
      )}

      {activeTab === "reliability" && (
        <div id="panel-reliability" role="tabpanel" aria-labelledby="tab-reliability">
          <ReliabilityPanel candidates={candidates} scoringMode={run.scoring_mode} />
        </div>
      )}

      <DetailModal
        candidate={selected}
        open={modalOpen}
        onOpenChange={setModalOpen}
        onSelectJdRequirement={run.jd_evidence ? handleJumpToJdRequirement : undefined}
      />
    </div>
  );
}

export default function ResultsPage() {
  return (
    <Suspense
      fallback={
        <div className="space-y-4 bg-[#F9F9F6] p-8">
          <Skeleton className="h-8 w-48" />
          <Skeleton className="h-4 w-64" />
          <Skeleton className="mt-6 h-96 w-full" />
        </div>
      }
    >
      <ResultsInner />
    </Suspense>
  );
}
