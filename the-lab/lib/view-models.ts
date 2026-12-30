import type { ApiCandidateEvidence, ApiCandidateOutput, ApiScoreBreakdown } from "@/lib/api";

export interface LabelProbabilities {
  goodFit: number;
  potentialFit: number;
  badFit: number;
}

export interface Candidate {
  id: string;
  name: string;
  score: number;
  rawScore: number;
  label: "Good Fit" | "Potential Fit" | "Bad Fit";
  category: string;
  categoryMatch: boolean;
  categoryConfidence: number;
  skills: string[];
  skillOverlap: number;
  keywordOverlap: number;
  experienceYears: number | null;
  education: string[];
  categoryFactor: number | null;
  skillCoverage: number | null;
  matchedJobSkills: string[];
  unmatchedJobSkills: string[];
  breakdown: ApiScoreBreakdown | null;
  labelProbabilities: LabelProbabilities;
  evidence: ApiCandidateEvidence | null;
  evidenceTier?: string | null;
  evidenceFactor?: number | null;
  keywordDumpDetected?: boolean | null;
  negatedSkillsFiltered?: string[];
  augmentedSkills?: string[];
}

/* ─── API Response → View Model Mapper ──────────────────── */

function _cleanCandidateId(id: string): string {
  // Strip .pdf/.txt → spaces for _/- → titlecase WORD-INITIAL letters only
  // (internal letters keep their case, never lowercased). If the result is
  // still all-caps with NO digits, prefix "Candidate …"; digits defeat the
  // all-caps check. Examples (asserted in tests/unit/view-models.test.ts):
  //   "resume_john_doe.pdf" → "Resume John Doe"
  //   "CAND-001"            → "CAND 001"
  //   "ABC-DEF"             → "Candidate ABC DEF"
  const stripped = id.replace(/\.(pdf|txt)$/i, "");
  const cleaned = stripped
    .replace(/[_-]+/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase())
    .trim();
  if (/^[A-Z\s]+$/.test(cleaned)) return `Candidate ${cleaned.replace(/\s+/g, " ")}`;
  return cleaned;
}

/** Display only evidence and contributions returned by the ranking engine. */
export function apiCandidateToView(api: ApiCandidateOutput): Candidate {
  const percentage = (value: number) => Math.round(Math.min(1, Math.max(0, value)) * 100);
  const duplicate = api.candidate_id.match(/^(.+\.pdf)#(\d+)$/i);
  const name = duplicate
    ? `${_cleanCandidateId(duplicate[1])} (file ${duplicate[2]})`
    : _cleanCandidateId(api.candidate_id);

  return {
    id: api.document_id ?? api.candidate_id,
    name,
    score: Math.round(api.final_score * 10000) / 10000,
    rawScore: Math.round(api.raw_score * 10000) / 10000,
    label: api.label as Candidate["label"],
    category: api.category.predicted,
    categoryMatch: api.category.match,
    categoryConfidence: Math.round(api.category.confidence * 10000) / 10000,
    skills: api.skills,
    skillOverlap: percentage(api.skill_overlap),
    keywordOverlap: percentage(api.keyword_overlap),
    experienceYears: api.experience_years > 0 ? api.experience_years : null,
    education: api.education.filter((entry) => entry.trim()),
    categoryFactor: api.penalty_factor ?? null,
    skillCoverage: api.skill_coverage ?? null,
    matchedJobSkills: api.matched_job_skills ?? [],
    unmatchedJobSkills: api.unmatched_job_skills ?? [],
    breakdown: api.score_breakdown ?? null,
    evidence: api.evidence ?? null,
    evidenceTier: api.evidence_tier ?? null,
    evidenceFactor: api.evidence_factor ?? null,
    keywordDumpDetected: api.keyword_dump_detected ?? null,
    negatedSkillsFiltered: api.negated_skills_filtered ?? [],
    augmentedSkills: api.augmented_skills ?? [],
    labelProbabilities: {
      goodFit: api.label_probabilities.good_fit,
      potentialFit: api.label_probabilities.potential_fit,
      badFit: api.label_probabilities.bad_fit,
    },
  };
}
