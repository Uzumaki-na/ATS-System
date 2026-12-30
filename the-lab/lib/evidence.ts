import type {
  ApiCandidateEvidence,
  ApiEvidenceExcerpt,
  ApiJobDescriptionEvidence,
  ApiRequirementEvidence,
  ScoreSignal,
} from "@/lib/api";
import type { Candidate } from "@/lib/view-models";

/* ─── Unicode code-point slicing (matches Python str indices) ── */

export function splitHighlight(
  text: string,
  start: number | null | undefined,
  end: number | null | undefined,
  expectedMatch?: string,
): { before: string; match: string; after: string; valid: boolean } {
  if (!text) return { before: "", match: "", after: "", valid: false };
  if (typeof start !== "number" || typeof end !== "number" || !Number.isInteger(start) || !Number.isInteger(end)) {
    return { before: text, match: "", after: "", valid: false };
  }
  const cps = Array.from(text);
  if (start < 0 || end <= start || end > cps.length) {
    return { before: text, match: "", after: "", valid: false };
  }
  const match = cps.slice(start, end).join("");
  if (expectedMatch && match.toLowerCase() !== expectedMatch.toLowerCase()) {
    return { before: text, match: "", after: "", valid: false };
  }
  return {
    before: cps.slice(0, start).join(""),
    match,
    after: cps.slice(end).join(""),
    valid: true,
  };
}

export function splitExcerptHighlight(excerpt: ApiEvidenceExcerpt) {
  return splitHighlight(excerpt.snippet, excerpt.snippet_start, excerpt.snippet_end, excerpt.match_text);
}

/* ─── Shared requirements for comparison (handles old responses) ── */

export interface SharedRequirementRow {
  id: string;
  label: string;
  kind: "skill" | "experience_years" | "education";
  priority: "required" | "preferred" | "unspecified";
  scoringLinked: boolean;
  aliases: string[];
}

export function buildSharedRequirements(
  candidates: Candidate[],
  jdEvidence: ApiJobDescriptionEvidence | null | undefined,
): SharedRequirementRow[] {
  if (jdEvidence?.requirements?.length) {
    return jdEvidence.requirements.map((r) => ({
      id: r.id,
      label: r.label,
      kind: r.kind,
      priority: r.priority,
      scoringLinked: r.scoring_linked,
      aliases: r.aliases ?? [],
    }));
  }
  // Fallback for old responses lacking jd_evidence: union of reported matched/unmatched skills.
  const seen = new Set<string>();
  const rows: SharedRequirementRow[] = [];
  for (const c of candidates) {
    for (const skill of [...c.matchedJobSkills, ...c.unmatchedJobSkills]) {
      const key = skill.trim().toLowerCase();
      if (!key || seen.has(key)) continue;
      seen.add(key);
      rows.push({
        id: `legacy_skill_${key.replace(/[^a-z0-9]+/g, "_")}`,
        label: skill,
        kind: "skill",
        priority: "unspecified",
        scoringLinked: c.breakdown?.mode !== "legacy" && Boolean(c.breakdown),
        aliases: [],
      });
    }
  }
  return rows;
}

export function findCandidateReqEvidence(
  candidate: Candidate,
  row: SharedRequirementRow,
): ApiRequirementEvidence | null {
  const ev: ApiCandidateEvidence | null | undefined = candidate.evidence;
  if (ev?.requirements?.length) {
    const exact = ev.requirements.find((r) => r.requirement_id === row.id);
    if (exact) return exact;
    const byLabel = ev.requirements.find(
      (r) => r.kind === row.kind && r.label.toLowerCase() === row.label.toLowerCase(),
    );
    if (byLabel) return byLabel;
  }
  // Legacy fallback: map matchedJobSkills / unmatchedJobSkills without inventing excerpts.
  if (row.kind === "skill") {
    const key = row.label.trim().toLowerCase();
    const matched = candidate.matchedJobSkills.some((s) => s.trim().toLowerCase() === key);
    const unmatched = candidate.unmatchedJobSkills.some((s) => s.trim().toLowerCase() === key);
    if (matched) {
      return {
        requirement_id: row.id,
        kind: "skill",
        label: row.label,
        priority: row.priority,
        status: "mentioned",
        match_type: "none",
        matched_surface: null,
        scoring_linked: row.scoringLinked,
        scoring_signals: [],
        excerpts: [],
        note: "Older response: skill was listed as matched without excerpt or context classification.",
        score_caveat: null,
      };
    }
    if (unmatched) {
      return {
        requirement_id: row.id,
        kind: "skill",
        label: row.label,
        priority: row.priority,
        status: "unknown",
        match_type: "none",
        matched_surface: null,
        scoring_linked: row.scoringLinked,
        scoring_signals: [],
        excerpts: [],
        note: "No evidence found in this older response. Status remains unknown.",
        score_caveat: null,
      };
    }
  }
  return null;
}

/* ─── Scoring Laboratory (real returned features only) ──── */

export type SimulationWeights = Partial<Record<ScoreSignal, number>>;

export interface SimulationConfig {
  mode: "weighted" | "coverage" | "legacy" | "unavailable";
  signals: ScoreSignal[];
  defaultWeights: Record<ScoreSignal, number>;
}

export interface SimulationRow {
  id: string;
  name: string;
  originalRank: number;
  cohortRank: number | null;
  simulatedRank: number | null;
  rankDelta: number | null; // positive = moved up within simulated cohort
  originalScore: number;
  simulatedScore: number | null;
  scoreDelta: number | null;
  eligible: boolean;
  reason: string | null;
}

export interface SimulationResult {
  config: SimulationConfig;
  rawWeightSum: number;
  effectiveWeights: Record<string, number>;
  normalized: boolean;
  legacyNote: string | null;
  eligibleCount: number;
  excludedCount: number;
  rows: SimulationRow[];
}

export function detectSimulationConfig(candidates: Candidate[]): SimulationConfig {
  const withBreakdown = candidates.filter((c) => c.breakdown && c.breakdown.components.length > 0);
  if (withBreakdown.length === 0) {
    return {
      mode: "unavailable",
      signals: [],
      defaultWeights: {
        skill_overlap: 0,
        skill_coverage: 0,
        keyword_overlap: 0,
        category: 0,
        cross_encoder: 0,
      },
    };
  }
  const first = withBreakdown[0].breakdown!;
  const signals = first.components.map((c) => c.signal);
  const defaults: Record<ScoreSignal, number> = {
    skill_overlap: 0,
    skill_coverage: 0,
    keyword_overlap: 0,
    category: 0,
    cross_encoder: 0,
  };
  for (const comp of first.components) {
    defaults[comp.signal] = first.mode === "legacy" ? 1 : comp.weight;
  }
  return {
    mode: first.mode,
    signals,
    defaultWeights: defaults,
  };
}

export function runSimulation(
  candidates: Candidate[],
  weights: SimulationWeights,
  options: { normalize: boolean } = { normalize: true },
): SimulationResult {
  const config = detectSimulationConfig(candidates);
  const signals = config.signals;

  if (config.mode === "unavailable" || signals.length === 0) {
    return {
      config,
      rawWeightSum: 0,
      effectiveWeights: {},
      normalized: options.normalize,
      legacyNote: null,
      eligibleCount: 0,
      excludedCount: candidates.length,
      rows: candidates.map((c, idx) => ({
        id: c.id,
        name: c.name,
        originalRank: idx + 1,
        cohortRank: null,
        simulatedRank: null,
        rankDelta: null,
        originalScore: c.score,
        simulatedScore: null,
        scoreDelta: null,
        eligible: false,
        reason: "Missing score_breakdown",
      })),
    };
  }

  const isLegacy = config.mode === "legacy";
  const rawWeightSum = signals.reduce((acc, s) => acc + Math.max(0, Number(weights[s] ?? config.defaultWeights[s] ?? 0)), 0);
  const isDefaultWeights =
    options.normalize &&
    signals.every((s) => {
      const raw = Math.max(0, Number(weights[s] ?? config.defaultWeights[s] ?? 0));
      return Math.abs(raw - (config.defaultWeights[s] ?? 0)) <= 1e-9;
    });

  const effectiveWeights: Record<string, number> = {};
  for (const s of signals) {
    const raw = Math.max(0, Number(weights[s] ?? config.defaultWeights[s] ?? 0));
    if (options.normalize && rawWeightSum > 0) {
      effectiveWeights[s] = raw / rawWeightSum;
    } else {
      effectiveWeights[s] = raw;
    }
  }

  // JS Array.prototype.sort is stable, preserving official API tie order.
  const ordered = [...candidates].sort((a, b) => b.score - a.score);
  const rawScores = new Map<string, number>();
  let nextCohortRank = 1;
  const rows: SimulationRow[] = ordered.map((c, idx) => {
    const originalRank = idx + 1;
    if (!c.breakdown || c.breakdown.components.length === 0) {
      return {
        id: c.id,
        name: c.name,
        originalRank,
        cohortRank: null,
        simulatedRank: null,
        rankDelta: null,
        originalScore: c.score,
        simulatedScore: null,
        scoreDelta: null,
        eligible: false,
        reason: "Missing score_breakdown",
      };
    }
    const compMap = new Map(c.breakdown.components.map((comp) => [comp.signal, comp.value]));
    if (signals.some((s) => !compMap.has(s))) {
      return {
        id: c.id,
        name: c.name,
        originalRank,
        cohortRank: null,
        simulatedRank: null,
        rankDelta: null,
        originalScore: c.score,
        simulatedScore: null,
        scoreDelta: null,
        eligible: false,
        reason: "Incomplete breakdown signals",
      };
    }
    if (options.normalize && rawWeightSum === 0) {
      return {
        id: c.id,
        name: c.name,
        originalRank,
        cohortRank: null,
        simulatedRank: null,
        rankDelta: null,
        originalScore: c.score,
        simulatedScore: null,
        scoreDelta: null,
        eligible: false,
        reason: "All weights set to zero",
      };
    }

    const cohortRank = nextCohortRank++;
    if (isDefaultWeights) {
      // Preserve official ranking and scores verbatim at default / Reset weights
      // (avoids rounding drift from 4-decimal serialized breakdown components).
      rawScores.set(c.id, c.score);
      return {
        id: c.id,
        name: c.name,
        originalRank,
        cohortRank,
        simulatedRank: cohortRank,
        rankDelta: 0,
        originalScore: c.score,
        simulatedScore: Math.round(c.score * 10000) / 10000,
        scoreDelta: 0,
        eligible: true,
        reason: null,
      };
    }

    let simScore = 0;
    if (isLegacy) {
      const ceVal = compMap.get("cross_encoder") ?? 0;
      const catFactor = c.categoryFactor ?? c.breakdown.components[0]?.weight ?? 1;
      const ceWeight = effectiveWeights.cross_encoder ?? 1;
      simScore = ceVal * catFactor * ceWeight;
    } else {
      for (const s of signals) {
        simScore += (compMap.get(s) ?? 0) * (effectiveWeights[s] ?? 0);
      }
    }

    rawScores.set(c.id, simScore);
    return {
      id: c.id,
      name: c.name,
      originalRank,
      cohortRank,
      simulatedRank: null,
      rankDelta: null,
      originalScore: c.score,
      simulatedScore: null,
      scoreDelta: null,
      eligible: true,
      reason: null,
    };
  });

  const eligible = rows.filter((r) => r.eligible && rawScores.has(r.id));
  if (!isDefaultWeights) {
    // Order by UNROUNDED simulated score before display rounding.
    eligible.sort((a, b) => {
      const diff = (rawScores.get(b.id) ?? 0) - (rawScores.get(a.id) ?? 0);
      if (Math.abs(diff) > 1e-12) return diff;
      return a.originalRank - b.originalRank;
    });

    eligible.forEach((row, idx) => {
      const rawSim = rawScores.get(row.id) ?? 0;
      row.simulatedRank = idx + 1;
      row.rankDelta = (row.cohortRank ?? row.simulatedRank) - row.simulatedRank;
      row.simulatedScore = Math.round(rawSim * 10000) / 10000;
      row.scoreDelta = Math.round((rawSim - row.originalScore) * 10000) / 10000;
    });
  }

  const legacyNote = isLegacy
    ? "Legacy mode multiplies cross_encoder × category_factor. Only the returned cross-encoder multiplier can be simulated without rerunning models."
    : null;

  return {
    config,
    rawWeightSum: Math.round(rawWeightSum * 10000) / 10000,
    effectiveWeights,
    normalized: options.normalize,
    legacyNote,
    eligibleCount: eligible.length,
    excludedCount: rows.length - eligible.length,
    rows,
  };
}

/* ─── Live rank sensitivity sweep (Objective 6) ──────────── */

export interface SignalSensitivity {
  signal: ScoreSignal;
  perturbation: string;
  changedRanks: number;
  maxRankShift: number;
  spearmanRho: number | null;
}

function toFractionalRanks(values: number[]): number[] {
  const indexed = values.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
  const ranks = new Array<number>(values.length);
  let pos = 0;
  while (pos < indexed.length) {
    let end = pos + 1;
    while (end < indexed.length && indexed[end].v === indexed[pos].v) end++;
    const avgRank = (pos + 1 + end) / 2;
    for (let k = pos; k < end; k++) {
      ranks[indexed[k].i] = avgRank;
    }
    pos = end;
  }
  return ranks;
}

export function computeSpearman(pairs: Array<[number, number]>): number | null {
  const n = pairs.length;
  if (n < 2) return null;
  // Re-rank both vectors to handle partial/non-contiguous cohorts and ties accurately.
  const rx = toFractionalRanks(pairs.map((p) => p[0]));
  const ry = toFractionalRanks(pairs.map((p) => p[1]));
  const meanX = rx.reduce((a, b) => a + b, 0) / n;
  const meanY = ry.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let denX = 0;
  let denY = 0;
  for (let i = 0; i < n; i++) {
    const dx = rx[i] - meanX;
    const dy = ry[i] - meanY;
    num += dx * dy;
    denX += dx * dx;
    denY += dy * dy;
  }
  if (denX === 0 || denY === 0) return null;
  const rho = num / Math.sqrt(denX * denY);
  return Math.round(rho * 10000) / 10000;
}

export function computeLiveSensitivity(candidates: Candidate[], delta = 0.2): {
  available: boolean;
  reason: string | null;
  candidateCount: number;
  excludedCount: number;
  sweeps: SignalSensitivity[];
} {
  const config = detectSimulationConfig(candidates);
  if (config.mode === "unavailable") {
    return {
      available: false,
      reason: "Score breakdown unavailable for this run.",
      candidateCount: 0,
      excludedCount: candidates.length,
      sweeps: [],
    };
  }
  if (config.mode === "legacy") {
    return {
      available: false,
      reason: "Legacy multiplicative mode has only one linear term; weight perturbation is not applicable.",
      candidateCount: candidates.length,
      excludedCount: 0,
      sweeps: [],
    };
  }
  const eligibleCandidates = candidates.filter((c) => {
    if (!c.breakdown || c.breakdown.components.length === 0) return false;
    const present = new Set(c.breakdown.components.map((comp) => comp.signal));
    return config.signals.every((s) => present.has(s));
  });
  const excludedCount = candidates.length - eligibleCandidates.length;
  if (eligibleCandidates.length < 2) {
    return {
      available: false,
      reason: "Need at least 2 scored candidates with complete breakdowns to compute rank sensitivity.",
      candidateCount: eligibleCandidates.length,
      excludedCount,
      sweeps: [],
    };
  }

  const sweeps: SignalSensitivity[] = [];
  for (const signal of config.signals) {
    for (const mult of [1 - delta, 1 + delta]) {
      const weights: SimulationWeights = { ...config.defaultWeights, [signal]: config.defaultWeights[signal] * mult };
      const sim = runSimulation(eligibleCandidates, weights, { normalize: true });
      const activeRows = sim.rows.filter((r) => r.eligible && r.cohortRank !== null && r.simulatedRank !== null);
      const changedRanks = activeRows.filter((r) => (r.rankDelta ?? 0) !== 0).length;
      const maxRankShift = activeRows.reduce((m, r) => Math.max(m, Math.abs(r.rankDelta ?? 0)), 0);
      const rho = computeSpearman(activeRows.map((r) => [r.cohortRank!, r.simulatedRank!]));
      sweeps.push({
        signal,
        perturbation: `${mult < 1 ? "-" : "+"}${Math.round(delta * 100)}%`,
        changedRanks,
        maxRankShift,
        spearmanRho: rho,
      });
    }
  }
  return { available: true, reason: null, candidateCount: eligibleCandidates.length, excludedCount, sweeps };
}

export const SIGNAL_LABELS: Record<ScoreSignal, string> = {
  skill_overlap: "Skill overlap (Jaccard)",
  skill_coverage: "Job skill coverage",
  keyword_overlap: "Keyword overlap",
  category: "Category factor",
  cross_encoder: "Cross-encoder",
};
