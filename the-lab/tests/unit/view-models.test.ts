import { describe, it, expect } from "vitest";
import { apiCandidateToView } from "../../lib/view-models";
import type { ApiCandidateOutput } from "../../lib/api";

/* Realistic snake_case candidate (mirrors the accountant live-proof:
   raw 0.618 Good Fit, skill_overlap 0.571, category match). */
const baseApi: ApiCandidateOutput = {
  rank: 1,
  candidate_id: "resume_jane_smith.pdf",
  final_score: 0.618,
  raw_score: 0.618,
  label: "Good Fit",
  label_probabilities: { good_fit: 0.91, potential_fit: 0.06, bad_fit: 0.03 },
  category: { predicted: "ACCOUNTANT", match: true, confidence: 0.88 },
  skill_overlap: 0.571,
  keyword_overlap: 0.419,
  skills: ["Excel", "QuickBooks", "GAAP", "Reconciliation"],
  experience_years: 7,
  education: ["Bachelor of Science in Accounting"],
  processing_time: 0.42,
};

describe("apiCandidateToView — core mapping (snake → camel)", () => {
  it("copies identifiable + label fields verbatim", () => {
    const v = apiCandidateToView(baseApi);
    expect(v.id).toBe("resume_jane_smith.pdf");
    expect(v.label).toBe("Good Fit");
    expect(v.category).toBe("ACCOUNTANT");
    expect(v.categoryMatch).toBe(true);
    expect(v.skills).toEqual(["Excel", "QuickBooks", "GAAP", "Reconciliation"]);
  });

  it("rounds scores to 4 decimals", () => {
    const v = apiCandidateToView({ ...baseApi, final_score: 0.618123, raw_score: 0.555999 });
    expect(v.score).toBe(0.6181);
    expect(v.rawScore).toBe(0.556);
  });

  it("preserves fractional years and treats missing experience as unknown", () => {
    expect(apiCandidateToView({ ...baseApi, experience_years: 7.6 }).experienceYears).toBe(7.6);
    expect(apiCandidateToView({ ...baseApi, experience_years: 0 }).experienceYears).toBeNull();
  });

  it("renames label_probabilities → labelProbabilities", () => {
    expect(apiCandidateToView(baseApi).labelProbabilities).toEqual({
      goodFit: 0.91,
      potentialFit: 0.06,
      badFit: 0.03,
    });
  });
});

describe("evidence and scoring", () => {
  it("retains extracted education without inferring a degree", () => {
    expect(apiCandidateToView(baseApi).education).toEqual(baseApi.education);
    expect(apiCandidateToView({ ...baseApi, education: ["Short course"] }).education).toEqual(["Short course"]);
    expect(apiCandidateToView({ ...baseApi, education: ["  "] }).education).toEqual([]);
  });

  it("does not manufacture requirements or weights for older responses", () => {
    const v = apiCandidateToView(baseApi);
    expect(v.breakdown).toBeNull();
    expect(v.categoryFactor).toBeNull();
    expect(v.skillCoverage).toBeNull();
    expect(v.matchedJobSkills).toEqual([]);
    expect(v.unmatchedJobSkills).toEqual([]);
    expect(v).not.toHaveProperty("entityExtractionChain");
    expect(v).not.toHaveProperty("processingTimeMs");
  });

  it("keeps coverage, Jaccard, and classification probability separate", () => {
    const v = apiCandidateToView({
      ...baseApi, skill_coverage: 0.5, matched_job_skills: ["Excel"],
      unmatched_job_skills: ["Python"], penalty_factor: 0.85,
      score_breakdown: {
        mode: "coverage",
        components: [{ signal: "skill_coverage", value: 0.5, weight: 0.35, contribution: 0.175 }],
      },
    });
    expect(v.skillOverlap).toBe(57);
    expect(v.skillCoverage).toBe(0.5);
    expect(v.categoryFactor).toBe(0.85);
    expect(v.matchedJobSkills).toEqual(["Excel"]);
    expect(v.unmatchedJobSkills).toEqual(["Python"]);
    expect(v.breakdown?.components[0].contribution).toBe(0.175);
    expect(v.labelProbabilities.goodFit).toBe(0.91);
  });

  it("retains zero when the job has skills but none were matched", () => {
    expect(apiCandidateToView({ ...baseApi, skill_coverage: 0 }).skillCoverage).toBe(0);
  });

  it("keeps document identity independent of repeated filenames", () => {
    const v = apiCandidateToView({ ...baseApi, candidate_id: "cv.pdf#2", document_id: "doc-2" });
    expect(v.id).toBe("doc-2");
    expect(v.name).toBe("Cv (file 2)");
  });

  it("clamps overlap percentages for display", () => {
    const v = apiCandidateToView({ ...baseApi, skill_overlap: 1.5, keyword_overlap: -0.3 });
    expect(v.skillOverlap).toBe(100);
    expect(v.keywordOverlap).toBe(0);
  });
});

describe("apiCandidateToView — candidate-name cleaning (via candidate_id)", () => {
  it("resume_john_doe.pdf → 'Resume John Doe'", () => {
    expect(apiCandidateToView({ ...baseApi, candidate_id: "resume_john_doe.pdf" }).name).toBe("Resume John Doe");
  });
  it("strips .txt extension + titlecases word-initial letters", () => {
    expect(apiCandidateToView({ ...baseApi, candidate_id: "cv_jane_smith.txt" }).name).toBe("Cv Jane Smith");
  });
  it("keeps digits in candidate IDs", () => {
    expect(apiCandidateToView({ ...baseApi, candidate_id: "CAND-001" }).name).toBe("CAND 001");
  });
  it("pure-alpha uppercase id reaches the 'Candidate …' branch", () => {
    expect(apiCandidateToView({ ...baseApi, candidate_id: "ABC-DEF" }).name).toBe("Candidate ABC DEF");
  });
});
