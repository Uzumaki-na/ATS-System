import { test, expect } from "@playwright/test";
import type { ApiRankResponse, ApiDocumentStatus } from "../../lib/api";

const files = ["same.pdf", "same.pdf", "scan.pdf"].map((name, i) => ({
  name, mimeType: "application/pdf", buffer: Buffer.from(`PDF ${i}`),
}));

const documents: ApiDocumentStatus[] = files.map(({ name }, i) => ({
  index: i + 1, document_id: `d${i}`, filename: name,
  candidate_id: i === 2 ? null : `same.pdf#${i + 1}`,
  status: i === 2 ? "skipped" : i === 0 ? "ranked" : "not_returned",
  code: i === 2 ? "insufficient_text" : null,
  message: i === 2 ? "Try a searchable PDF." : null,
}));

const response: ApiRankResponse = {
  job_id: "test", job_category: "ENGINEERING", total_candidates: 2, returned_candidates: 1,
  scored_candidates: 2, processing_time_seconds: 1.23, documents,
  results: [{
    rank: 1, candidate_id: "same.pdf#1", document_id: "d0",
    final_score: 0.55, raw_score: 0.6, label: "Potential Fit",
    label_probabilities: { good_fit: 0.1, potential_fit: 0.8, bad_fit: 0.1 },
    category: { predicted: "ENGINEERING", match: true, confidence: 0.75 },
    penalty_factor: 1, skill_overlap: 0.2, keyword_overlap: 0.4,
    skill_coverage: 0.5, matched_job_skills: ["Python"], unmatched_job_skills: ["SQL"],
    skills: ["Python", "Git"], experience_years: 0, education: [], processing_time: 1.12,
    score_breakdown: {
      mode: "weighted",
      components: [
        { signal: "keyword_overlap", value: 0.4, weight: 0.15, contribution: 0.06 },
        { signal: "skill_overlap", value: 0.2, weight: 0.35, contribution: 0.07 },
        { signal: "category", value: 1, weight: 0.3, contribution: 0.3 },
        { signal: "cross_encoder", value: 0.6, weight: 0.2, contribution: 0.12 },
      ],
    },
  }],
};

test.beforeEach(async ({ page }) => {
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
  await page.route("**/api/categories", (route) => route.fulfill({ json: { categories: ["ENGINEERING"] } }));
  await page.goto("/sandbox", { waitUntil: "domcontentloaded" });
  await expect(page.getByText(/API v2\.0\.0 · Live limits/i)).toBeVisible();
  await expect(page.getByLabel("Job Description")).toBeVisible();
  await page.getByLabel("Job Description").fill("Python and SQL");
  await expect(page.getByLabel("Job Description")).toHaveValue("Python and SQL");
});

test("preserves equal-size filenames and separates extraction failures from shortlisting", async ({ page }) => {
  await page.route("**/api/rank/pdf", (route) => route.fulfill({ json: response }));
  await page.locator('input[type=file]').setInputFiles(files);
  await expect(page.getByText("same.pdf", { exact: true })).toHaveCount(2);
  await page.getByRole("button", { name: /Initialize Inference/i }).click();
  await page.waitForURL("**/results**");
  await expect(page.getByText(/1 returned of 2 scored/)).toBeVisible();
  await expect(page.getByText(/Batch time 1.23s/)).toBeVisible();
  await expect(page.getByText(/Outside the requested shortlist/)).toBeVisible();
  await expect(page.getByText(/Try a searchable PDF/)).toBeVisible();
  await expect(page.getByText("Unknown")).toBeVisible();
  await page.getByRole("button", { name: /View details for Same \(file 1\)/ }).press("Enter");
  const modal = page.getByRole("dialog");
  await expect(modal.getByText("Estimated experience · Unknown")).toBeVisible();
  await expect(modal.getByText("Education · Unknown")).toBeVisible();
  await expect(modal.getByText("0.2000 × 0.3500 = 0.0700")).toBeVisible();
  await expect(modal.getByText("1 of 2")).toBeVisible();
  await expect(modal.getByText(/No evidence found · SQL/)).toBeVisible();
  await page.keyboard.press("Escape");
  // Verify nothing was persisted to browser storage.
  const stored = await page.evaluate(() => sessionStorage.getItem("sandbox_results"));
  expect(stored).toBeNull();
  // Client-side navigation preserves the in-memory run independently of a later draft.
  await page.getByRole("navigation", { name: "Primary" }).getByRole("link", { name: "Sandbox" }).click();
  await page.waitForURL("**/sandbox");
  await page.getByLabel("Job Description").fill("Another role");
  await page.getByRole("navigation", { name: "Primary" }).getByRole("link", { name: "Results" }).click();
  await page.waitForURL("**/results");
  await expect(page.getByText("Python and SQL")).toBeVisible();
  await expect(page.getByText(/ENGINEERING · 1 returned/)).toBeVisible();
});

test("shows per-file diagnostics for a rejected batch and lets the user remove the file", async ({ page }) => {
  await page.route("**/api/rank/pdf", (route) => route.fulfill({
    status: 400, json: { detail: { message: "No readable files", documents: [documents[2]] } },
  }));
  await page.locator('input[type=file]').setInputFiles(files[2]);
  await page.getByRole("button", { name: /Initialize Inference/i }).click();
  await expect(page.getByRole("alert").filter({ hasText: "No readable files" })).toBeVisible();
  await expect(page.getByText(/Try a searchable PDF/)).toBeVisible();
  await page.getByRole("button", { name: "Remove file 1, scan.pdf" }).click();
  await expect(page.getByText(/Try a searchable PDF/)).toHaveCount(0);
});
