import { test, expect } from "@playwright/test";
import type { ApiCapabilities, ApiRankResponse } from "../../lib/api";

const BASE_CAPS: ApiCapabilities = {
  version: "2.0.0",
  max_pdf_files: 20,
  max_pdf_bytes: 10_485_760,
  max_batch_bytes: 26_214_400,
  max_job_description_chars: 30_000,
  auth_required: false,
};

const OK_RESPONSE: ApiRankResponse = {
  job_id: "p5-job",
  job_category: "ENGINEERING",
  total_candidates: 1,
  returned_candidates: 1,
  scored_candidates: 1,
  processing_time_seconds: 0.42,
  results: [
    {
      rank: 1,
      candidate_id: "alpha.pdf",
      document_id: "doc-alpha",
      final_score: 0.78,
      raw_score: 0.8,
      label: "Good Fit",
      label_probabilities: { good_fit: 0.82, potential_fit: 0.14, bad_fit: 0.04 },
      category: { predicted: "ENGINEERING", match: true, confidence: 0.94 },
      penalty_factor: 1.0,
      skill_overlap: 0.6,
      keyword_overlap: 0.5,
      skills: ["Python"],
      experience_years: 5,
      education: ["B.S. Computer Science"],
      processing_time: 0.42,
      score_breakdown: {
        mode: "weighted",
        components: [
          { signal: "keyword_overlap", value: 0.5, weight: 0.15, contribution: 0.075 },
          { signal: "skill_overlap", value: 0.6, weight: 0.35, contribution: 0.21 },
          { signal: "category", value: 1.0, weight: 0.3, contribution: 0.3 },
          { signal: "cross_encoder", value: 0.975, weight: 0.2, contribution: 0.195 },
        ],
      },
    },
  ],
};

test("displays live capabilities version, fixes methodology typo, and wires footer & navbar controls", async ({ page }) => {
  await page.route("**/api/capabilities", (route) =>
    route.fulfill({ json: { ...BASE_CAPS, version: "2.0.0" } }),
  );
  await page.route("**/api/health", (route) => route.fulfill({ json: { status: "ok" } }));

  await page.goto("/", { waitUntil: "domcontentloaded" });
  await expect(page.getByText(/TriadRank Research Group · v2\.0\.0/)).toBeVisible();
  await expect(page.getByText("v1.0.1")).toHaveCount(0);
  await expect(page.locator("footer").getByRole("link", { name: "Performance" })).toHaveAttribute(
    "href",
    "/performance",
  );

  // Navbar Activity Log control toggles terminal panel cleanly
  await page.getByRole("button", { name: /Open activity terminal/i }).click();
  const terminal = page.getByRole("region", { name: /Client activity log/i });
  await expect(terminal).toBeVisible();
  await terminal.getByRole("button", { name: /Close activity terminal/i }).click();
  await expect(terminal).toHaveCount(0);

  // Navbar Settings control opens runtime settings dialog
  await page.getByRole("button", { name: /^Settings/i }).click();
  const dlg = page.getByRole("dialog");
  await expect(dlg.getByText("Runtime Settings & Privacy")).toBeVisible();
  await expect(dlg.getByText("Live /capabilities")).toBeVisible();
  await page.keyboard.press("Escape");

  // Methodology page: version updated and typo removed
  await page.goto("/methodology", { waitUntil: "domcontentloaded" });
  await expect(page.locator("aside").getByText("v2.0.0")).toBeVisible();
  const content = await page.locator("main").innerText();
  expect(content.toLowerCase()).not.toContain("threely");
  expect(content).toContain("three independently inspectable stages");
});

test("enforces dynamic /capabilities limits including batch SUM and in-memory Bearer auth without persistence", async ({ page }) => {
  const tightCaps: ApiCapabilities = {
    version: "2.0.0",
    max_pdf_files: 2,
    max_pdf_bytes: 100,
    max_batch_bytes: 150,
    max_job_description_chars: 40,
    auth_required: true,
  };

  let receivedAuth: string | null = null;
  await page.route("**/api/capabilities", (route) => route.fulfill({ json: tightCaps }));
  await page.route("**/api/health", (route) => route.fulfill({ json: { status: "ok" } }));
  await page.route("**/api/categories", (route) =>
    route.fulfill({ json: { categories: ["ENGINEERING"] } }),
  );
  await page.route("**/api/rank/pdf", (route) => {
    receivedAuth = route.request().headers()["authorization"] ?? null;
    if (receivedAuth !== "Bearer demo-token-123") {
      return route.fulfill({ status: 401, json: { detail: "Unauthorized" } });
    }
    return route.fulfill({ json: OK_RESPONSE });
  });

  await page.goto("/sandbox", { waitUntil: "domcontentloaded" });
  await expect(page.getByText(/requires an API Bearer key/i)).toBeVisible();
  await expect(page.getByText(/API v2\.0\.0 · Live limits/i)).toBeVisible();

  // JD over 40 chars triggers dynamic validation
  await page.getByLabel("Job Description").fill("A".repeat(45));
  await expect(page.getByText(/Reduce the job description by 5 character/i)).toBeVisible();

  // Enter valid JD and two files fitting per-file (90 <= 100) but exceeding batch SUM (180 > 150)
  await page.getByLabel("Job Description").fill("Senior Python Engineer");
  await page.locator('input[type="file"]').setInputFiles([
    { name: "one.pdf", mimeType: "application/pdf", buffer: Buffer.alloc(90, 65) },
    { name: "two.pdf", mimeType: "application/pdf", buffer: Buffer.alloc(90, 66) },
  ]);
  await expect(page.getByText(/Batch: 180 B \/ 150 B/i)).toBeVisible();
  await page.getByRole("button", { name: /Initialize Inference/i }).click();
  await expect(page.getByRole("alert").filter({ hasText: /Combined batch size/i })).toBeVisible();

  // Remove one file so batch fits (90 <= 150), open Settings and enter in-memory Bearer key
  await page.getByRole("button", { name: "Remove file 2, two.pdf" }).click();
  await page.getByRole("button", { name: /Settings \(API key required\)/i }).click();
  const dlg = page.getByRole("dialog");
  await dlg.getByLabel("Enter Bearer API key").or(dlg.locator("#settings-api-key")).fill("demo-token-123");
  await dlg.getByRole("button", { name: /Apply & Verify/i }).click();
  await expect(dlg.getByText(/Key applied in memory/i)).toBeVisible();
  await page.keyboard.press("Escape");

  // Submit succeeds with Bearer header and leaves storage clean
  await page.getByRole("button", { name: /Initialize Inference/i }).click();
  await page.waitForURL("**/results");
  expect(receivedAuth).toBe("Bearer demo-token-123");
  await expect(page.getByText(/In-memory run · not persisted/i)).toBeVisible();

  const storageAudit = await page.evaluate(() => ({
    sessionKeys: Object.keys(sessionStorage),
    localKeys: Object.keys(localStorage),
    cookies: document.cookie,
  }));
  expect(storageAudit.sessionKeys).toEqual([]);
  expect(storageAudit.localKeys).toEqual([]);
  expect(storageAudit.cookies).not.toContain("demo-token-123");
});

test("supports actionable Retry-After recovery and avoids port 8000 errors", async ({ page }) => {
  let attempt = 0;
  await page.route("**/api/capabilities", (route) => route.fulfill({ json: BASE_CAPS }));
  await page.route("**/api/categories", (route) =>
    route.fulfill({ json: { categories: ["ENGINEERING"] } }),
  );
  await page.route("**/api/rank/pdf", async (route) => {
    attempt += 1;
    if (attempt === 1) {
      return route.fulfill({
        status: 503,
        headers: { "retry-after": "1", "x-error-code": "overloaded", "x-request-id": "req-retry-1" },
        json: { detail: "Backend busy", code: "overloaded" },
      });
    }
    return route.fulfill({ json: OK_RESPONSE });
  });

  await page.goto("/sandbox", { waitUntil: "domcontentloaded" });
  await expect(page.getByText(/API v2\.0\.0 · Live limits/i)).toBeVisible();
  await page.getByLabel("Job Description").fill("Python engineer");
  await expect(page.getByLabel("Job Description")).toHaveValue("Python engineer");
  await page.locator('input[type="file"]').setInputFiles([
    { name: "alpha.pdf", mimeType: "application/pdf", buffer: Buffer.from("%PDF-1.4") },
  ]);
  await expect(page.getByText("alpha.pdf")).toBeVisible();
  await page.getByRole("button", { name: /Initialize Inference/i }).click();

  const alert = page.getByRole("alert");
  await expect(alert.getByText(/Backend busy/i)).toBeVisible();
  await expect(alert.getByText(/req-retry-1/i)).toBeVisible();
  const bodyText = await page.locator("body").innerText();
  expect(bodyText).not.toMatch(/port 8000/i);

  const retryBtn = alert.getByRole("button", { name: /Retry/i });
  await expect(retryBtn).toBeEnabled({ timeout: 5_000 });
  await retryBtn.click();
  await page.waitForURL("**/results");
  expect(attempt).toBe(2);
});

test("allows cancelling an active upload", async ({ page }) => {
  await page.route("**/api/capabilities", (route) => route.fulfill({ json: BASE_CAPS }));
  await page.route("**/api/categories", (route) =>
    route.fulfill({ json: { categories: ["ENGINEERING"] } }),
  );
  await page.route("**/api/rank/pdf", async (route) => {
    await new Promise((r) => setTimeout(r, 8_000));
    await route.fulfill({ json: OK_RESPONSE }).catch(() => undefined);
  });

  await page.goto("/sandbox", { waitUntil: "domcontentloaded" });
  await expect(page.getByText(/API v2\.0\.0 · Live limits/i)).toBeVisible();
  await page.getByLabel("Job Description").fill("Python engineer");
  await expect(page.getByLabel("Job Description")).toHaveValue("Python engineer");
  await page.locator('input[type="file"]').setInputFiles([
    { name: "slow.pdf", mimeType: "application/pdf", buffer: Buffer.from("%PDF-1.4") },
  ]);
  await expect(page.getByText("slow.pdf")).toBeVisible();
  await page.getByRole("button", { name: /Initialize Inference/i }).click();
  await expect(page.getByRole("button", { name: /Cancel/i })).toBeVisible();
  await page.getByRole("button", { name: /Cancel/i }).click();
  await expect(page.getByRole("alert").filter({ hasText: /Request cancelled/i })).toBeVisible();
});

test("renders cleanly at mobile 390x844 with no horizontal overflow", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.route("**/api/capabilities", (route) => route.fulfill({ json: BASE_CAPS }));
  await page.route("**/api/categories", (route) =>
    route.fulfill({ json: { categories: ["ENGINEERING"] } }),
  );
  await page.route("**/api/runtime/stats", (route) => route.fulfill({ status: 503, json: { detail: "down" } }));
  await page.route("**/api/diagnostics/phase4", (route) => route.fulfill({ status: 404, json: {} }));

  const routes: Array<[string, RegExp]> = [
    ["/", /./],
    ["/sandbox", /Input Sandbox/i],
    ["/results", /Results/i],
    ["/performance", /Performance & Reliability Dashboard/i],
    ["/methodology", /1\. Overview/i],
  ];
  for (const [path, heading] of routes) {
    await page.goto(path, { waitUntil: "domcontentloaded" });
    await expect(page.locator("main")).toBeVisible();
    await expect(page.locator("main").getByRole("heading", { name: heading }).first()).toBeVisible();
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
    );
    expect(overflow, `horizontal overflow on ${path}`).toBeLessThanOrEqual(2);
  }

  // Verify top-level Methodology heading and mobile TOC matches section 7 heading
  await page.goto("/methodology", { waitUntil: "domcontentloaded" });
  await expect(page.locator("main").getByRole("heading", { level: 1, name: "Methodology" })).toBeVisible();
  await page.getByRole("button", { name: "Contents" }).click();
  await expect(page.getByRole("link", { name: "7. Review and limitations" })).toBeVisible();
});
