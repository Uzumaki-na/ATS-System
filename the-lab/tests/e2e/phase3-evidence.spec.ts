import { test, expect } from "@playwright/test";
import type { ApiRankResponse, ApiPhase2Diagnostics } from "../../lib/api";

const jdText = "Requirements:\n- Python\n- PostgreSQL\nNice to Have:\n- k8s\nEducation:\n- Master's degree";

const makeOccurrence = (target: string, priority: "required" | "preferred" | "unspecified") => {
  const start = jdText.indexOf(target);
  const end = start + target.length;
  return {
    start,
    end,
    exact_text: target,
    snippet: target,
    snippet_start: 0,
    snippet_end: target.length,
    priority,
    priority_basis: "section_header" as const,
  };
};

const phase3Response: ApiRankResponse = {
  job_id: "p3-job",
  job_category: "ENGINEERING",
  total_candidates: 2,
  returned_candidates: 2,
  scored_candidates: 2,
  processing_time_seconds: 0.85,
  scoring_mode: "weighted",
  retrieval_k: 100,
  documents: [
    { index: 1, document_id: "doc-1", filename: "resume.pdf", candidate_id: "resume.pdf#1", status: "ranked", code: null, message: null },
    { index: 2, document_id: "doc-2", filename: "resume.pdf", candidate_id: "resume.pdf#2", status: "ranked", code: null, message: null },
  ],
  jd_evidence: {
    source_text: jdText,
    encoding: "unicode_codepoints",
    truncated: false,
    redacted: false,
    skill_count: 3,
    required_count: 2,
    preferred_count: 1,
    unspecified_count: 1,
    limitations: "Deterministic extraction; no invented requirements.",
    requirements: [
      {
        id: "req_skill_python",
        kind: "skill",
        label: "Python",
        canonical: "Python",
        aliases: ["py"],
        source: "jd",
        ...makeOccurrence("Python", "required"),
        occurrences: [makeOccurrence("Python", "required")],
        scoring_linked: true,
        scoring_signals: ["skill_overlap"],
        min_years: null,
        degree_type: null,
        note: null,
      },
      {
        id: "req_skill_postgresql",
        kind: "skill",
        label: "PostgreSQL",
        canonical: "PostgreSQL",
        aliases: ["postgres"],
        source: "jd",
        ...makeOccurrence("PostgreSQL", "required"),
        occurrences: [makeOccurrence("PostgreSQL", "required")],
        scoring_linked: true,
        scoring_signals: ["skill_overlap"],
        min_years: null,
        degree_type: null,
        note: null,
      },
      {
        id: "req_skill_kubernetes",
        kind: "skill",
        label: "Kubernetes",
        canonical: "Kubernetes",
        aliases: ["k8s"],
        source: "jd",
        ...makeOccurrence("k8s", "preferred"),
        occurrences: [makeOccurrence("k8s", "preferred")],
        scoring_linked: true,
        scoring_signals: ["skill_overlap"],
        min_years: null,
        degree_type: null,
        note: null,
      },
      {
        id: "req_edu_master",
        kind: "education",
        label: "Master's degree",
        canonical: "master",
        aliases: [],
        source: "jd",
        ...makeOccurrence("Master's degree", "unspecified"),
        occurrences: [makeOccurrence("Master's degree", "unspecified")],
        scoring_linked: false,
        scoring_signals: [],
        min_years: null,
        degree_type: "master",
        note: "Not separately weighted.",
      },
    ],
  },
  results: [
    {
      rank: 1,
      candidate_id: "resume.pdf#1",
      document_id: "doc-1",
      final_score: 0.72,
      raw_score: 0.9,
      label: "Good Fit",
      label_probabilities: { good_fit: 0.8, potential_fit: 0.15, bad_fit: 0.05 },
      category: { predicted: "ENGINEERING", match: true, confidence: 0.92 },
      penalty_factor: 1.0,
      skill_overlap: 0.4,
      keyword_overlap: 0.6,
      skill_coverage: 0.67,
      matched_job_skills: ["Python", "Kubernetes"],
      unmatched_job_skills: ["PostgreSQL"],
      skills: ["Python", "Kubernetes"],
      experience_years: 6,
      education: [],
      processing_time: 0.85,
      score_breakdown: {
        mode: "weighted",
        components: [
          { signal: "keyword_overlap", value: 0.6, weight: 0.15, contribution: 0.09 },
          { signal: "skill_overlap", value: 0.4, weight: 0.35, contribution: 0.14 },
          { signal: "category", value: 1.0, weight: 0.3, contribution: 0.3 },
          { signal: "cross_encoder", value: 0.95, weight: 0.2, contribution: 0.19 },
        ],
      },
      evidence: {
        encoding: "unicode_codepoints",
        source_available: true,
        page_numbers_available: true,
        page_count: 2,
        redacted: true,
        limitations: "Contact-redacted snippets anchored by code-point offsets.",
        component_links: [
          {
            signal: "skill_overlap",
            value: 0.4,
            weight: 0.35,
            contribution: 0.14,
            linked_requirement_ids: ["req_skill_python", "req_skill_postgresql", "req_skill_kubernetes"],
            matched_keywords_sample: [],
            evidence_summary: "Jaccard overlap of SkillTrie matches.",
          },
          {
            signal: "keyword_overlap",
            value: 0.6,
            weight: 0.15,
            contribution: 0.09,
            linked_requirement_ids: [],
            matched_keywords_sample: ["python", "systems"],
            evidence_summary: "Jaccard overlap over 2 shared keywords.",
          },
          {
            signal: "category",
            value: 1.0,
            weight: 0.3,
            contribution: 0.3,
            linked_requirement_ids: [],
            matched_keywords_sample: [],
            evidence_summary: "CategoryEncoder predicted ENGINEERING (92.0%).",
          },
          {
            signal: "cross_encoder",
            value: 0.95,
            weight: 0.2,
            contribution: 0.19,
            linked_requirement_ids: [],
            matched_keywords_sample: [],
            evidence_summary: "Cross-encoder score; token-level attribution is not produced.",
          },
        ],
        requirements: [
          {
            requirement_id: "req_skill_python",
            kind: "skill",
            label: "Python",
            priority: "required",
            status: "demonstrated",
            match_type: "exact",
            matched_surface: "Python",
            scoring_linked: true,
            scoring_signals: ["skill_overlap"],
            excerpts: [{
              snippet: "Built production APIs with Python ([email redacted]).",
              snippet_start: 27,
              snippet_end: 33,
              match_text: "Python",
              page: 1,
              page_available: true,
              context_kind: "demonstrated",
              match_type: "exact",
            }],
            note: null,
            score_caveat: null,
          },
          {
            requirement_id: "req_skill_postgresql",
            kind: "skill",
            label: "PostgreSQL",
            priority: "required",
            status: "unknown",
            match_type: "none",
            matched_surface: null,
            scoring_linked: true,
            scoring_signals: ["skill_overlap"],
            excerpts: [],
            note: "No evidence found. Remains unknown.",
            score_caveat: null,
          },
          {
            requirement_id: "req_skill_kubernetes",
            kind: "skill",
            label: "Kubernetes",
            priority: "preferred",
            status: "negated",
            match_type: "alias",
            matched_surface: "k8s",
            scoring_linked: true,
            scoring_signals: ["skill_overlap"],
            excerpts: [{
              snippet: "No experience with k8s clusters.",
              snippet_start: 19,
              snippet_end: 22,
              match_text: "k8s",
              page: 2,
              page_available: true,
              context_kind: "negated",
              match_type: "alias",
            }],
            note: "Appears negated; review manually.",
            score_caveat: "Counted as a lexical mention by Tier 3 SkillTrie; context appears negated.",
          },
          {
            requirement_id: "req_edu_master",
            kind: "education",
            label: "Master's degree",
            priority: "unspecified",
            status: "unknown",
            match_type: "none",
            matched_surface: null,
            scoring_linked: false,
            scoring_signals: [],
            excerpts: [],
            note: "Education remains unknown.",
            score_caveat: null,
          },
        ],
      },
    },
    {
      rank: 2,
      candidate_id: "resume.pdf#2",
      document_id: "doc-2",
      final_score: 0.61,
      raw_score: 0.35,
      label: "Potential Fit",
      label_probabilities: { good_fit: 0.15, potential_fit: 0.75, bad_fit: 0.1 },
      category: { predicted: "INFORMATION-TECHNOLOGY", match: false, confidence: 0.8 },
      penalty_factor: 0.5,
      skill_overlap: 0.9,
      keyword_overlap: 0.5,
      skill_coverage: 1.0,
      matched_job_skills: ["Python", "PostgreSQL", "Kubernetes"],
      unmatched_job_skills: [],
      skills: ["Python", "PostgreSQL", "Kubernetes"],
      experience_years: 4,
      education: ["Master of Science"],
      processing_time: 0.85,
      score_breakdown: {
        mode: "weighted",
        components: [
          { signal: "keyword_overlap", value: 0.5, weight: 0.15, contribution: 0.075 },
          { signal: "skill_overlap", value: 0.9, weight: 0.35, contribution: 0.315 },
          { signal: "category", value: 0.5, weight: 0.3, contribution: 0.15 },
          { signal: "cross_encoder", value: 0.35, weight: 0.2, contribution: 0.07 },
        ],
      },
      evidence: {
        encoding: "unicode_codepoints",
        source_available: true,
        page_numbers_available: true,
        page_count: 1,
        redacted: false,
        limitations: "Contact-redacted snippets.",
        component_links: [],
        requirements: [
          {
            requirement_id: "req_skill_python",
            kind: "skill",
            label: "Python",
            priority: "required",
            status: "demonstrated",
            match_type: "exact",
            matched_surface: "Python",
            scoring_linked: true,
            scoring_signals: ["skill_overlap"],
            excerpts: [{
              snippet: "Deployed Python ETL pipelines.",
              snippet_start: 9,
              snippet_end: 15,
              match_text: "Python",
              page: 1,
              page_available: true,
              context_kind: "demonstrated",
              match_type: "exact",
            }],
            note: null,
            score_caveat: null,
          },
          {
            requirement_id: "req_skill_postgresql",
            kind: "skill",
            label: "PostgreSQL",
            priority: "required",
            status: "demonstrated",
            match_type: "exact",
            matched_surface: "PostgreSQL",
            scoring_linked: true,
            scoring_signals: ["skill_overlap"],
            excerpts: [{
              snippet: "Administered PostgreSQL replicas.",
              snippet_start: 13,
              snippet_end: 23,
              match_text: "PostgreSQL",
              page: 1,
              page_available: true,
              context_kind: "demonstrated",
              match_type: "exact",
            }],
            note: null,
            score_caveat: null,
          },
          {
            requirement_id: "req_skill_kubernetes",
            kind: "skill",
            label: "Kubernetes",
            priority: "preferred",
            status: "mentioned",
            match_type: "exact",
            matched_surface: "Kubernetes",
            scoring_linked: true,
            scoring_signals: ["skill_overlap"],
            excerpts: [{
              snippet: "Skills: Kubernetes",
              snippet_start: 8,
              snippet_end: 18,
              match_text: "Kubernetes",
              page: 1,
              page_available: true,
              context_kind: "mentioned",
              match_type: "exact",
            }],
            note: null,
            score_caveat: null,
          },
          {
            requirement_id: "req_edu_master",
            kind: "education",
            label: "Master's degree",
            priority: "unspecified",
            status: "demonstrated",
            match_type: "exact",
            matched_surface: "Master",
            scoring_linked: false,
            scoring_signals: [],
            excerpts: [],
            note: "Degree wording found.",
            score_caveat: null,
          },
        ],
      },
    },
  ],
};

const mockDiagnostics: ApiPhase2Diagnostics = {
  source_artifact: "docs/phase2/results.json",
  generated_at_utc: "2026-12-30T09:01:37Z",
  git_sha: "3012968",
  device: "cpu",
  benchmark_id: "triadrank-phase2-synthetic-v1",
  benchmark_source: "synthetic_authored",
  is_human_judgment: false,
  gliner_status: "fallback_regex",
  active_scoring_mode: "weighted",
  explicit_top_k: 5,
  benchmark_summary: { n_queries: 6, n_categories: 5, total_pairs: 60 },
  macro_metrics: { ndcg_at_5: 0.8909, recall_at_5: 0.7667, pairwise_accuracy: 0.8153 },
  ablations_macro: {
    weighted: { description: "Weighted blend", mode: "weighted", n_queries: 6, ndcg_at_k: 0.8909, ndcg_tie_aware_at_k: 0.8909, pairwise_accuracy: 0.8153, recall_at_k: 0.7667 },
    coverage: { description: "Coverage blend", mode: "coverage", n_queries: 6, ndcg_at_k: 0.8997, ndcg_tie_aware_at_k: 0.8997, pairwise_accuracy: 0.8514, recall_at_k: 0.7667 },
  },
  counterfactuals: {
    disclaimer: "NOT fairness, bias, or compliance claims.",
    queries_tested: ["it_backend_python"],
    top_k: 5,
    perturbations: {
      name_swap: {
        n_queries: 3,
        total_pairs_tested: 30,
        score_delta_abs_mean: 0.0052,
        score_delta_abs_max: 0.1058,
        rank_shift_abs_mean: 0.267,
        rank_shift_abs_max: 3,
        pct_rank_changed: 0.2,
        spearman_rho_mean: 0.9717,
        top_k_churn_rate: 0.0,
        label_flip_rate: 0.1,
        category_flip_rate: 0.067,
      },
    },
  },
  calibration: {
    category_encoder: {
      available: true,
      n_evaluated: 249,
      full_test_rows: 249,
      stratified_sample: false,
      probability_source: "CategoryEncoder softmax",
      accuracy: 0.7992,
      avg_confidence: 0.839,
      ece_10bin: 0.0465,
      mce_10bin: 0.257,
      brier_multiclass_sum: 0.2647,
      nll_log_loss: 0.7822,
      macro_f1: 0.7661,
      weighted_f1: 0.7973,
      limitations: [],
    },
    cross_encoder: {
      available: true,
      n_evaluated: 360,
      full_test_rows: 3534,
      stratified_sample: true,
      probability_source: "CrossEncoder 3-class softmax",
      accuracy: 0.8056,
      avg_confidence: 0.8353,
      ece_10bin: 0.042,
      mce_10bin: 0.0777,
      brier_multiclass_sum: 0.3013,
      nll_log_loss: 0.5677,
      macro_f1: 0.6012,
      weighted_f1: 0.8155,
      limitations: [],
    },
  },
  contains_private_data: false,
};

async function seedResults(page: import("@playwright/test").Page, payload: unknown) {
  await page.addInitScript((data) => {
    sessionStorage.setItem("sandbox_results", JSON.stringify(data));
  }, payload);
}

test("highlights JD requirements, inspects page-aware evidence, compares candidates, simulates weights, and shows reliability", async ({ page }) => {
  await page.route("**/api/capabilities", (route) =>
    route.fulfill({
      json: {
        version: "2.0.0",
        max_pdf_files: 20,
        max_pdf_bytes: 10485760,
        max_batch_bytes: 26214400,
        max_job_description_chars: 30000,
        auth_required: false,
      },
    }),
  );
  await page.route("**/api/diagnostics/phase2", (route) => route.fulfill({ json: mockDiagnostics }));
  await seedResults(page, { ...phase3Response, submitted_jd: jdText });
  await page.goto("/results", { waitUntil: "domcontentloaded" });

  // 1. JD structured requirements & highlighting
  await expect(page.getByText(/4 extracted \(2 required · 1 preferred · 1 unspecified\)/)).toBeVisible();
  await page.getByRole("button", { name: /^preferred \(1\)/i }).click();
  await expect(page.getByRole("button", { name: /Kubernetes Preferred/i })).toBeVisible();
  await page.getByRole("button", { name: /Kubernetes Preferred/i }).click();
  await expect(page.locator("mark[aria-current='true']")).toHaveText("k8s");
  await expect(page.getByText(/Known aliases: k8s/)).toBeVisible();

  // 2. Detail modal evidence excerpts, page numbers, alias & negated caveat
  await page.getByRole("button", { name: /View details for Resume \(file 1\)/ }).click();
  const modal = page.getByRole("dialog");
  await expect(modal.getByText(/Page-aware \(2p\)/)).toBeVisible();
  await expect(modal.getByText(/Contacts redacted/)).toBeVisible();
  await modal.getByRole("button", { name: /Kubernetes/ }).click();
  await expect(modal.getByText("Page 2")).toBeVisible();
  await expect(modal.getByText("Alias match")).toBeVisible();
  await expect(modal.getByText(/Counted as a lexical mention by Tier 3 SkillTrie/)).toBeVisible();
  await expect(modal.locator("mark")).toHaveText("k8s");
  await modal.getByRole("button", { name: /Highlight in JD/ }).click();
  await expect(modal).toHaveCount(0);

  // 3. Compare 2 duplicate-filename candidates by stable ID with click-through evidence
  await page.getByLabel("Select Resume (file 1) for comparison").check();
  await page.getByLabel("Select Resume (file 2) for comparison").check();
  await page.getByRole("button", { name: /Compare selected \(2\)/ }).click();
  await expect(page.getByText("ID: doc-1")).toBeVisible();
  await expect(page.getByText("ID: doc-2")).toBeVisible();
  await page.getByRole("button", { name: /View evidence \(1\)/ }).first().click();
  await expect(page.getByText("Page 1").first()).toBeVisible();
  await expect(page.getByText(/\[email redacted\]/)).toBeVisible();

  // 4. Interactive Scoring Lab: adjust weights, observe rank flip, reset
  await page.getByRole("tab", { name: "Scoring Lab" }).click();
  await expect(page.getByText(/SIMULATION ONLY:/)).toBeVisible();
  await page.locator("#lab-weight-skill_overlap").fill("1");
  await page.locator("#lab-weight-category").fill("0");
  await page.locator("#lab-weight-cross_encoder").fill("0");
  await page.locator("#lab-weight-keyword_overlap").fill("0");
  await expect(page.getByText("↑ +1")).toBeVisible();
  await expect(page.getByText("↓ -1")).toBeVisible();
  await page.getByRole("button", { name: "Reset" }).click();
  await expect(page.getByText("= 0").first()).toBeVisible();

  // 5. Reliability tab: live sensitivity + Phase 2 synthetic diagnostics
  await page.getByRole("tab", { name: "Reliability" }).click();
  await expect(page.getByText(/triadrank-phase2-synthetic-v1/)).toBeVisible();
  await expect(page.locator("strong").filter({ hasText: "is_human_judgment: false" })).toBeVisible();
  await expect(page.getByText(/NOT fairness, bias, or compliance claims/)).toBeVisible();
  await expect(page.getByText("name_swap")).toBeVisible();

  // Keyboard tab navigation (ArrowLeft goes back to Scoring Lab)
  await page.getByRole("tab", { name: "Reliability" }).press("ArrowLeft");
  await expect(page.getByText(/SIMULATION ONLY:/)).toBeVisible();
});

test("handles older response without Phase 3 evidence or breakdown gracefully and works on mobile", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.route("**/api/capabilities", (route) =>
    route.fulfill({
      json: {
        version: "2.0.0",
        max_pdf_files: 20,
        max_pdf_bytes: 10485760,
        max_batch_bytes: 26214400,
        max_job_description_chars: 30000,
        auth_required: false,
      },
    }),
  );
  await page.route("**/api/diagnostics/phase2", (route) => route.fulfill({ status: 404 }));
  const oldResponse: ApiRankResponse = {
    job_id: "old",
    job_category: "ENGINEERING",
    total_candidates: 1,
    returned_candidates: 1,
    processing_time_seconds: 0.4,
    results: [{
      rank: 1,
      candidate_id: "legacy.pdf",
      final_score: 0.5,
      raw_score: 0.5,
      label: "Potential Fit",
      label_probabilities: { good_fit: 0.2, potential_fit: 0.6, bad_fit: 0.2 },
      category: { predicted: "ENGINEERING", match: true, confidence: 0.8 },
      skill_overlap: 0.3,
      keyword_overlap: 0.2,
      skills: ["Python"],
      experience_years: 0,
      education: [],
      processing_time: 0.4,
    }],
  };
  await seedResults(page, { ...oldResponse, submitted_jd: "Simple JD text" });
  await page.goto("/results", { waitUntil: "domcontentloaded" });
  await expect(page.getByText(/Structured requirements unavailable/)).toBeVisible();
  await page.getByRole("tab", { name: "Scoring Lab" }).click();
  await expect(page.getByText(/Simulation unavailable/)).toBeVisible();
  await page.getByRole("tab", { name: "Reliability" }).click();
  await expect(page.getByText(/unavailable from the API/i)).toBeVisible();
});
