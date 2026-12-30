import { describe, it, expect } from "vitest";
import {
  splitHighlight,
  buildSharedRequirements,
  findCandidateReqEvidence,
  runSimulation,
  computeLiveSensitivity,
  computeSpearman,
} from "../../lib/evidence";
import type { Candidate } from "../../lib/view-models";

function makeCandidate(overrides: Partial<Candidate> & { id: string; score: number }): Candidate {
  return {
    name: overrides.id,
    rawScore: 0.5,
    label: "Potential Fit",
    category: "ENGINEERING",
    categoryMatch: true,
    categoryConfidence: 0.9,
    skills: ["Python"],
    skillOverlap: 50,
    keywordOverlap: 50,
    experienceYears: 5,
    education: [],
    categoryFactor: 1,
    skillCoverage: 0.5,
    matchedJobSkills: ["Python"],
    unmatchedJobSkills: ["SQL"],
    breakdown: {
      mode: "weighted",
      components: [
        { signal: "skill_overlap", value: 0.5, weight: 0.35, contribution: 0.175 },
        { signal: "keyword_overlap", value: 0.5, weight: 0.15, contribution: 0.075 },
        { signal: "category", value: 1.0, weight: 0.3, contribution: 0.3 },
        { signal: "cross_encoder", value: 0.5, weight: 0.2, contribution: 0.1 },
      ],
    },
    labelProbabilities: { goodFit: 0.2, potentialFit: 0.7, badFit: 0.1 },
    evidence: null,
    ...overrides,
  };
}

describe("splitHighlight — Unicode code-point safety", () => {
  it("slices accurately across surrogate-pair emojis", () => {
    const text = "🚀 Built with Python today";
    const start = Array.from("🚀 Built with ").length;
    const end = start + "Python".length;
    const res = splitHighlight(text, start, end, "Python");
    expect(res.valid).toBe(true);
    expect(res.match).toBe("Python");
    expect(res.before).toBe("🚀 Built with ");
    expect(res.after).toBe(" today");
  });

  it("falls back cleanly on mismatched or out-of-bounds offsets", () => {
    expect(splitHighlight("hello", 0, 10, "hello").valid).toBe(false);
    expect(splitHighlight("hello world", 0, 5, "world").valid).toBe(false);
    expect(splitHighlight("hello", null, null).valid).toBe(false);
  });
});

describe("shared requirements & legacy fallback", () => {
  it("falls back to matched/unmatched skills for old responses without jd_evidence", () => {
    const c1 = makeCandidate({ id: "a", score: 0.7, matchedJobSkills: ["Python"], unmatchedJobSkills: ["SQL"] });
    const rows = buildSharedRequirements([c1], null);
    expect(rows.map((r) => r.label)).toEqual(["Python", "SQL"]);
    expect(findCandidateReqEvidence(c1, rows[0])?.status).toBe("mentioned");
    expect(findCandidateReqEvidence(c1, rows[1])?.status).toBe("unknown");
  });
});

describe("runSimulation — interactive scoring lab", () => {
  const c1 = makeCandidate({
    id: "c1",
    score: 0.65,
    breakdown: {
      mode: "weighted",
      components: [
        { signal: "skill_overlap", value: 0.2, weight: 0.35, contribution: 0.07 },
        { signal: "keyword_overlap", value: 0.4, weight: 0.15, contribution: 0.06 },
        { signal: "category", value: 1.0, weight: 0.3, contribution: 0.3 },
        { signal: "cross_encoder", value: 0.9, weight: 0.2, contribution: 0.18 },
      ],
    },
  });
  const c2 = makeCandidate({
    id: "c2",
    score: 0.61,
    breakdown: {
      mode: "weighted",
      components: [
        { signal: "skill_overlap", value: 0.9, weight: 0.35, contribution: 0.315 },
        { signal: "keyword_overlap", value: 0.6, weight: 0.15, contribution: 0.09 },
        { signal: "category", value: 0.5, weight: 0.3, contribution: 0.15 },
        { signal: "cross_encoder", value: 0.3, weight: 0.2, contribution: 0.06 },
      ],
    },
  });

  it("re-ranks candidates deterministically when weights shift and computes rank deltas", () => {
    const sim = runSimulation(
      [c1, c2],
      { skill_overlap: 1.0, keyword_overlap: 0.0, category: 0.0, cross_encoder: 0.0 },
      { normalize: true },
    );
    const r2 = sim.rows.find((r) => r.id === "c2")!;
    const r1 = sim.rows.find((r) => r.id === "c1")!;
    expect(r2.simulatedRank).toBe(1);
    expect(r2.rankDelta).toBe(1);
    expect(r1.simulatedRank).toBe(2);
    expect(r1.rankDelta).toBe(-1);
    expect(r2.simulatedScore).toBe(0.9);
  });

  it("preserves raw unnormalized weights when normalize is false", () => {
    const sim = runSimulation(
      [c1],
      { skill_overlap: 0.5, keyword_overlap: 0.5, category: 0.5, cross_encoder: 0.5 },
      { normalize: false },
    );
    expect(sim.rawWeightSum).toBe(2);
    expect(sim.effectiveWeights.skill_overlap).toBe(0.5);
  });

  it("excludes candidates missing score_breakdown instead of inventing proxies", () => {
    const missing = makeCandidate({ id: "old", score: 0.5, breakdown: null });
    const sim = runSimulation([c1, missing], {}, { normalize: true });
    expect(sim.eligibleCount).toBe(1);
    expect(sim.excludedCount).toBe(1);
    expect(sim.rows.find((r) => r.id === "old")?.reason).toBe("Missing score_breakdown");
  });

  it("handles zero total weights cleanly under normalization", () => {
    const sim = runSimulation(
      [c1, c2],
      { skill_overlap: 0, keyword_overlap: 0, category: 0, cross_encoder: 0 },
      { normalize: true },
    );
    expect(sim.eligibleCount).toBe(0);
    expect(sim.rows[0].reason).toBe("All weights set to zero");
  });

  it("handles legacy multiplicative mode honestly", () => {
    const leg = makeCandidate({
      id: "leg",
      score: 0.48,
      categoryFactor: 0.8,
      breakdown: {
        mode: "legacy",
        components: [{ signal: "cross_encoder", value: 0.6, weight: 0.8, contribution: 0.48 }],
      },
    });
    const sim = runSimulation([leg], { cross_encoder: 1 }, { normalize: true });
    expect(sim.legacyNote).toContain("Legacy mode");
    expect(sim.rows[0].simulatedScore).toBe(0.48);
  });

  it("computes Spearman rho and live perturbation sensitivity", () => {
    expect(computeSpearman([[1, 1], [2, 2], [3, 3]])).toBe(1);
    expect(computeSpearman([[1, 3], [2, 2], [3, 1]])).toBe(-1);
    const sens = computeLiveSensitivity([c1, c2], 0.2);
    expect(sens.available).toBe(true);
    expect(sens.excludedCount).toBe(0);
    expect(sens.sweeps.length).toBe(8);
  });

  it("orders by unrounded simulated score before display rounding", () => {
    // Under skill_overlap=1.0:
    //   a = 0.50004 (rounds to 0.5000), b = 0.50001 (rounds to 0.5000)
    // b has higher official score, so rounding before sort would wrongly keep b above a.
    const a = makeCandidate({
      id: "a",
      score: 0.4,
      breakdown: {
        mode: "weighted",
        components: [
          { signal: "skill_overlap", value: 0.50004, weight: 0.35, contribution: 0.175 },
          { signal: "keyword_overlap", value: 0.4, weight: 0.15, contribution: 0.06 },
          { signal: "category", value: 0.4, weight: 0.3, contribution: 0.12 },
          { signal: "cross_encoder", value: 0.4, weight: 0.2, contribution: 0.08 },
        ],
      },
    });
    const b = makeCandidate({
      id: "b",
      score: 0.6,
      breakdown: {
        mode: "weighted",
        components: [
          { signal: "skill_overlap", value: 0.50001, weight: 0.35, contribution: 0.175 },
          { signal: "keyword_overlap", value: 0.6, weight: 0.15, contribution: 0.09 },
          { signal: "category", value: 0.6, weight: 0.3, contribution: 0.18 },
          { signal: "cross_encoder", value: 0.6, weight: 0.2, contribution: 0.12 },
        ],
      },
    });
    const sim = runSimulation(
      [b, a],
      { skill_overlap: 1, keyword_overlap: 0, category: 0, cross_encoder: 0 },
      { normalize: true },
    );
    const ra = sim.rows.find((r) => r.id === "a")!;
    const rb = sim.rows.find((r) => r.id === "b")!;
    expect(ra.simulatedScore).toBe(0.5);
    expect(rb.simulatedScore).toBe(0.5);
    expect(ra.simulatedRank).toBe(1);
    expect(rb.simulatedRank).toBe(2);
    expect(ra.rankDelta).toBe(1);
    expect(rb.rankDelta).toBe(-1);
  });

  it("excludes missing-breakdown candidates without creating fake rank shifts or broken Spearman", () => {
    const top = makeCandidate({ id: "top", score: 0.9, breakdown: c1.breakdown });
    const missing = makeCandidate({ id: "missing", score: 0.8, breakdown: null });
    const low = makeCandidate({ id: "low", score: 0.7, breakdown: c2.breakdown });

    // At default/Reset weights, official ranking is preserved and missing row causes zero fake shifts.
    const resetSim = runSimulation([top, missing, low], {}, { normalize: true });
    expect(resetSim.eligibleCount).toBe(2);
    expect(resetSim.excludedCount).toBe(1);
    const rTop = resetSim.rows.find((r) => r.id === "top")!;
    const rMissing = resetSim.rows.find((r) => r.id === "missing")!;
    const rLow = resetSim.rows.find((r) => r.id === "low")!;
    expect(rTop.originalRank).toBe(1);
    expect(rTop.cohortRank).toBe(1);
    expect(rTop.simulatedRank).toBe(1);
    expect(rTop.rankDelta).toBe(0);
    expect(rMissing.simulatedRank).toBeNull();
    expect(rMissing.rankDelta).toBeNull();
    expect(rLow.originalRank).toBe(3);
    expect(rLow.cohortRank).toBe(2);
    expect(rLow.simulatedRank).toBe(2);
    expect(rLow.rankDelta).toBe(0);

    // Partial/non-contiguous ranks must still yield exact Spearman rho.
    expect(computeSpearman([[1, 1], [3, 2]])).toBe(1);
    expect(computeSpearman([[1, 2], [3, 1]])).toBe(-1);
    expect(computeSpearman([[1, 1], [1, 1]])).toBeNull();

    const wrongSignals = makeCandidate({
      id: "wrong",
      score: 0.75,
      breakdown: {
        mode: "weighted",
        components: [
          { signal: "skill_coverage", value: 0.5, weight: 0.35, contribution: 0.175 },
          { signal: "keyword_overlap", value: 0.5, weight: 0.15, contribution: 0.075 },
          { signal: "category", value: 1.0, weight: 0.3, contribution: 0.3 },
          { signal: "cross_encoder", value: 0.5, weight: 0.2, contribution: 0.1 },
        ],
      },
    });
    const topDom = makeCandidate({
      id: "topDom",
      score: 0.9,
      breakdown: {
        mode: "weighted",
        components: [
          { signal: "skill_overlap", value: 0.95, weight: 0.35, contribution: 0.3325 },
          { signal: "keyword_overlap", value: 0.9, weight: 0.15, contribution: 0.135 },
          { signal: "category", value: 1.0, weight: 0.3, contribution: 0.3 },
          { signal: "cross_encoder", value: 0.9, weight: 0.2, contribution: 0.18 },
        ],
      },
    });
    const lowDom = makeCandidate({
      id: "lowDom",
      score: 0.3,
      breakdown: {
        mode: "weighted",
        components: [
          { signal: "skill_overlap", value: 0.2, weight: 0.35, contribution: 0.07 },
          { signal: "keyword_overlap", value: 0.2, weight: 0.15, contribution: 0.03 },
          { signal: "category", value: 0.5, weight: 0.3, contribution: 0.15 },
          { signal: "cross_encoder", value: 0.25, weight: 0.2, contribution: 0.05 },
        ],
      },
    });
    const sens = computeLiveSensitivity([topDom, missing, wrongSignals, lowDom], 0.2);
    expect(sens.available).toBe(true);
    expect(sens.candidateCount).toBe(2);
    expect(sens.excludedCount).toBe(2);
    for (const s of sens.sweeps) {
      expect(s.spearmanRho).toBe(1);
    }
  });

  it("preserves official ranking and scores on Reset even with rounded component drift", () => {
    // 4-decimal component products sum to 0.5999 for first and 0.6001 for second,
    // which would flip the official order if Reset recomputed from rounded components.
    const first = makeCandidate({
      id: "first",
      score: 0.6,
      breakdown: {
        mode: "weighted",
        components: [
          { signal: "skill_overlap", value: 0.6, weight: 0.35, contribution: 0.21 },
          { signal: "keyword_overlap", value: 0.6, weight: 0.15, contribution: 0.09 },
          { signal: "category", value: 0.5997, weight: 0.3, contribution: 0.1799 },
          { signal: "cross_encoder", value: 0.6, weight: 0.2, contribution: 0.12 },
        ],
      },
    });
    const second = makeCandidate({
      id: "second",
      score: 0.5999,
      breakdown: {
        mode: "weighted",
        components: [
          { signal: "skill_overlap", value: 0.6, weight: 0.35, contribution: 0.21 },
          { signal: "keyword_overlap", value: 0.6, weight: 0.15, contribution: 0.09 },
          { signal: "category", value: 0.6003, weight: 0.3, contribution: 0.1801 },
          { signal: "cross_encoder", value: 0.6, weight: 0.2, contribution: 0.12 },
        ],
      },
    });
    const sim = runSimulation(
      [first, second],
      { skill_overlap: 0.35, keyword_overlap: 0.15, category: 0.3, cross_encoder: 0.2 },
      { normalize: true },
    );
    const rFirst = sim.rows.find((r) => r.id === "first")!;
    const rSecond = sim.rows.find((r) => r.id === "second")!;
    expect(rFirst.simulatedRank).toBe(1);
    expect(rFirst.rankDelta).toBe(0);
    expect(rFirst.simulatedScore).toBe(0.6);
    expect(rFirst.scoreDelta).toBe(0);
    expect(rSecond.simulatedRank).toBe(2);
    expect(rSecond.rankDelta).toBe(0);
    expect(rSecond.simulatedScore).toBe(0.5999);
    expect(rSecond.scoreDelta).toBe(0);
  });
});
