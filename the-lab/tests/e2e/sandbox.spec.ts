import { test, expect } from "@playwright/test";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import type { ApiRankResponse } from "../../lib/api";

/* ─────────────────────────────────────────────────────────────────────────
 * Full-stack integration + OUTPUT-CORRECTNESS gate.
 *
 * Uses the observed POST /api/rank/pdf network response as the authoritative
 * backend payload (Phase 5 removed sessionStorage["sandbox_results"]
 * persistence — raw JDs, resumes, and evidence stay strictly in React memory).
 *
 * Tests:
 *   1. Synthetic PDF full-stack exercise (always runs when /api/health is OK):
 *      builds a minimal valid PDF in memory (zero real applicant data, zero
 *      external calls), checks live /categories contract, asserts /api/rank/pdf
 *      output bounds and rendered table + Detail Modal consistency, and verifies
 *      zero browser persistence (including across page reload).
 *   2. Optional private fixture regression (runs only if the local dataset PDF
 *      exists): IT sysadmin vs Senior ML Engineer mismatch ground truth.
 * ───────────────────────────────────────────────────────────────────────── */

const FIXTURE = resolve(
  process.cwd(),
  "..",
  "datasets",
  "resume_pdfs",
  "INFORMATION-TECHNOLOGY",
  "10089434.pdf",
);

const SYNTHETIC_FILENAME = "synthetic-backend-engineer.pdf";
const SYNTHETIC_JD = [
  "Senior Backend Python Engineer",
  "",
  "Requirements:",
  "- 3+ years of software engineering experience building backend APIs",
  "- Proficiency in Python, SQL, PostgreSQL, Docker, and Kubernetes",
  "- Experience with Linux, Git, and automated CI/CD pipelines",
  "",
  "Education:",
  "- Bachelor of Science in Computer Science or related field",
].join("\n");

const SYNTHETIC_RESUME_LINES = [
  "Synthetic Software Engineer Candidate",
  "Summary: Backend software engineer with 5 years of experience building APIs and distributed services.",
  "Experience: 2021 - 2026 Senior Backend Engineer, Example Cloud Systems",
  "Designed Python FastAPI microservices, PostgreSQL schemas, Docker containers, and Kubernetes deployments.",
  "Built automated CI/CD pipelines, SQL analytics queries, and observability dashboards for backend services.",
  "Skills: Python, FastAPI, SQL, PostgreSQL, Docker, Kubernetes, Linux, Git, PySpark",
  "Education: Bachelor of Science in Computer Science, Example State University, 2017 - 2021",
];

function buildSyntheticPdf(lines: string[]): Buffer {
  const escapePdfText = (value: string) =>
    value.replace(/\\/g, "\\\\").replace(/\(/g, "\\(").replace(/\)/g, "\\)");

  const contentLines = [
    "BT",
    "/F1 11 Tf",
    "50 750 Td",
    "15 TL",
    ...lines.map((line, i) => `${i === 0 ? "" : "T* "}(${escapePdfText(line)}) Tj`),
    "ET",
  ].join("\n");

  const objects = [
    "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
    "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
    "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
    `4 0 obj\n<< /Length ${Buffer.byteLength(contentLines, "utf8")} >>\nstream\n${contentLines}\nendstream\nendobj\n`,
    "5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
  ];

  let body = "%PDF-1.4\n";
  const offsets: number[] = [0];
  for (const obj of objects) {
    offsets.push(Buffer.byteLength(body, "utf8"));
    body += obj;
  }
  const xrefOffset = Buffer.byteLength(body, "utf8");
  body += `xref\n0 ${objects.length + 1}\n`;
  body += "0000000000 65535 f \n";
  for (let i = 1; i < offsets.length; i++) {
    body += `${String(offsets[i]).padStart(10, "0")} 00000 n \n`;
  }
  body += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`;
  return Buffer.from(body, "utf8");
}

// Skills the optional fixture resume provably does NOT contain.
const FORBIDDEN_HALLUCINATION = [
  "Python", "PyTorch", "TensorFlow", "scikit-learn",
  "Kubernetes", "Docker", "MLflow",
];

// Known SkillTrie Aho-Corasick substring false-positives observed on the optional
// fixture resume (extractor-quality limitation, NOT an integration regression).
const KNOWN_SUBSTRING_JUNK = [
  "Lysis", "Syman", "Monit", "STATISTICA", "LESS", "NDepend", "Tadoma",
];

// Categories the backend does NOT have — legacy mock-data.ts shipped these.
const DEAD_CATEGORY_NAMES = [
  "MARKETING", "EDUCATION", "LEGAL", "REAL-ESTATE", "RESTAURANT",
  "TRANSPORTATION", "ADMINISTRATIVE", "ARCHITECTURE", "CREATIVE-ARTS",
  "CUSTOMER-SERVICE",
];

async function assertNoBrowserPersistence(page: import("@playwright/test").Page) {
  await expect(page.getByText(/In-memory run · not persisted/i)).toBeVisible();
  const storage = await page.evaluate(() => ({
    sandboxResults: sessionStorage.getItem("sandbox_results"),
    // Exclude Next.js dev-server internal channel keys (never present in `next start`).
    appSessionKeys: Object.keys(sessionStorage).filter(
      (key) => !key.startsWith("__next_debug_channel:"),
    ),
    localKeys: Object.keys(localStorage),
  }));
  expect(storage.sandboxResults, "sandbox_results must never be written").toBeNull();
  expect(storage.appSessionKeys, "sessionStorage must have no app keys").toEqual([]);
  expect(storage.localKeys, "localStorage must stay empty").toEqual([]);
}

async function assertRenderedMatchesResponse(
  page: import("@playwright/test").Page,
  raw: ApiRankResponse,
) {
  const cand = raw.results[0];
  const dispScore = (Math.round(cand.final_score * 10_000) / 10_000).toFixed(4);
  const dispSO = Math.round(Math.min(1, Math.max(0, cand.skill_overlap)) * 100);
  const dispExp = cand.experience_years > 0 ? `${cand.experience_years}y` : "Unknown";

  const headerTexts = (await page.locator("table thead th").allTextContents()).map((s) =>
    s.replace(/[↑↓]/g, "").trim().toLowerCase(),
  );
  const col = (name: string) => {
    const idx = headerTexts.findIndex((h) => h.includes(name));
    expect(idx, `expected column header containing "${name}"`).toBeGreaterThanOrEqual(0);
    return idx;
  };

  const row = page.locator("table tbody tr").first();
  await expect(row).toBeVisible();
  await expect(row.locator("td").nth(0).locator('input[type="checkbox"]')).toBeVisible();
  await expect(row.locator("td").nth(col("score"))).toContainText(dispScore);
  await expect(row.locator("td").nth(col("label"))).toContainText(cand.label);
  await expect(row.locator("td").nth(col("category"))).toContainText(cand.category.predicted);
  await expect(row.locator("td").nth(col("match"))).toContainText(cand.category.match ? /✓/ : /✗/);
  await expect(row.locator("td").nth(col("skill overlap"))).toContainText(`${dispSO}%`);
  await expect(row.locator("td").nth(col("est. experience"))).toContainText(dispExp);
  await expect(
    page.getByText(`Batch time ${raw.processing_time_seconds.toFixed(2)}s`, { exact: false }),
  ).toBeVisible();

  await row.click();
  const dlg = page.getByRole("dialog");
  await expect(dlg.getByText(/Candidate Detail/i)).toBeVisible();
  await expect(dlg.getByText(dispScore)).toBeVisible();
  const verdictPill = dlg.locator("span.inline-block.font-mono.font-semibold", {
    hasText: cand.label,
  });
  await expect(verdictPill).toBeVisible();
  await expect(dlg.getByText(cand.category.predicted, { exact: true }).first()).toBeVisible();
  await expect(
    dlg.getByText(cand.category.match ? /✓\s*Matched/ : /✗\s*Mismatched/),
  ).toBeVisible();
  if (cand.penalty_factor != null) {
    await expect(dlg.getByText(`Category factor · ${cand.penalty_factor.toFixed(4)}`)).toBeVisible();
  }
  if (cand.score_breakdown) {
    await expect(dlg.getByText("Score contributions")).toBeVisible();
    let total = 0;
    for (const component of cand.score_breakdown.components) {
      total += component.contribution;
      expect(component.value * component.weight).toBeCloseTo(component.contribution, 8);
      await expect(
        dlg.getByText(
          `${component.value.toFixed(4)} × ${component.weight.toFixed(4)} = ${component.contribution.toFixed(4)}`,
        ),
      ).toBeVisible();
    }
    expect(total).toBeCloseTo(cand.final_score, 4);
  }
  await expect(dlg.getByText(`Extracted Skills (${cand.skills.length})`)).toBeVisible();
}

test.describe("sandbox → results: integration + output correctness", () => {
  test.beforeEach(async ({ request }) => {
    // Full-stack precondition: backend reachable THROUGH the Next streaming proxy.
    // Skip cleanly if down — a missing stack must not masquerade as a code bug.
    let healthy = false;
    try {
      const r = await request.get("/api/health", { timeout: 8_000 });
      healthy = r.ok();
    } catch {
      healthy = false;
    }
    test.skip(
      !healthy,
      "Backend unhealthy at /api/health — start the backend on loopback before running e2e.",
    );
  });

  test("synthetic PDF resume → live /api/rank/pdf response + rendered UI + zero persistence", async ({ page }) => {
    const externalRequests: string[] = [];
    page.on("request", (req) => {
      const url = req.url();
      if (/^https?:\/\//i.test(url)) {
        const host = new URL(url).hostname;
        if (host !== "127.0.0.1" && host !== "localhost" && host !== "[::1]") {
          externalRequests.push(url);
        }
      }
    });

    await page.goto("/sandbox", { waitUntil: "domcontentloaded" });
    const initBtn = page.getByRole("button", { name: /Initialize Inference/i });
    await expect(initBtn).toBeVisible();

    // Runtime categories: 24 real, incl. IT/ENGINEERING, excl. dead mock names.
    const combobox = page.getByRole("combobox");
    await combobox.click();
    const options = page.getByRole("option");
    await expect(options).toHaveCount(24, { timeout: 10_000 });
    const optTexts = (await options.allTextContents()).map((s) => s.trim());
    expect(optTexts).toContain("ENGINEERING");
    expect(optTexts).toContain("INFORMATION-TECHNOLOGY");
    for (const dead of DEAD_CATEGORY_NAMES) {
      expect(optTexts, `dead mock category must not be offered: ${dead}`).not.toContain(dead);
    }
    await page.keyboard.press("Escape");

    // Fill synthetic JD and upload synthetic PDF built in memory.
    await page.getByLabel("Job Description").fill(SYNTHETIC_JD);
    await page.locator('input[type="file"]').setInputFiles({
      name: SYNTHETIC_FILENAME,
      mimeType: "application/pdf",
      buffer: buildSyntheticPdf(SYNTHETIC_RESUME_LINES),
    });
    await expect(page.getByText(SYNTHETIC_FILENAME)).toBeVisible();

    // Observe the authoritative /api/rank/pdf response directly (no sessionStorage).
    const rankResponsePromise = page.waitForResponse(
      (res) => res.url().includes("/api/rank/pdf") && res.request().method() === "POST",
      { timeout: 60_000 },
    );
    await initBtn.click();
    const rankResponse = await rankResponsePromise;
    expect(rankResponse.ok(), `/api/rank/pdf failed with HTTP ${rankResponse.status()}`).toBe(true);
    const raw = (await rankResponse.json()) as ApiRankResponse;
    await page.waitForURL("**/results**", { timeout: 30_000 });

    // Contract & bounds assertions on observed response.
    expect(raw.results.length, "one synthetic candidate returned").toBe(1);
    const cand = raw.results[0];
    expect(cand.candidate_id).toBe(SYNTHETIC_FILENAME);
    expect(["Good Fit", "Potential Fit", "Bad Fit"]).toContain(cand.label);
    const lp = cand.label_probabilities;
    for (const v of Object.values(lp)) {
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(1);
    }
    expect(lp.good_fit + lp.potential_fit + lp.bad_fit).toBeCloseTo(1, 2);
    for (const k of ["skill_overlap", "keyword_overlap", "final_score", "raw_score"] as const) {
      expect(cand[k], `${k} ∈ [0,1]`).toBeGreaterThanOrEqual(0);
      expect(cand[k], `${k} ∈ [0,1]`).toBeLessThanOrEqual(1);
    }
    expect(cand.category.confidence).toBeGreaterThanOrEqual(0);
    expect(cand.category.confidence).toBeLessThanOrEqual(1);
    expect(cand.processing_time).toBeGreaterThan(0);
    if (raw.documents?.length) {
      expect(raw.documents[0].status).toBe("ranked");
      expect(raw.documents[0].document_id).toBe(cand.document_id);
    }

    // Rendered table + detail modal agree with the observed API response.
    await assertRenderedMatchesResponse(page, raw);
    await page.keyboard.press("Escape");

    // Zero browser persistence (and refresh clears the in-memory run).
    await assertNoBrowserPersistence(page);
    expect(externalRequests, "synthetic full-stack test must make zero external calls").toEqual([]);
    await page.reload({ waitUntil: "domcontentloaded" });
    await expect(page.getByText(/No ranking results in memory/i)).toBeVisible();
  });

  test("sysadmin resume vs Senior-ML-Engineer JD → correct mismatch verdict + sane outputs (optional fixture)", async ({ page }) => {
    test.skip(!existsSync(FIXTURE), "Optional private fixture PDF is not present locally.");
    const warnings: string[] = [];

    /* ── 1. Sandbox loads ─────────────────────────────────────────────── */
    await page.goto("/sandbox", { waitUntil: "domcontentloaded" });
    const initBtn = page.getByRole("button", { name: /Initialize Inference/i });
    await expect(initBtn).toBeVisible();

    /* ── 2. Runtime categories: 24 real, incl. IT, excl. the dead names ── */
    await page.getByRole("combobox").click();
    const options = page.getByRole("option");
    await expect(options).toHaveCount(24, { timeout: 10_000 });
    const optTexts = (await options.allTextContents()).map((s) => s.trim());
    expect(optTexts).toContain("INFORMATION-TECHNOLOGY");
    for (const dead of DEAD_CATEGORY_NAMES) {
      expect(optTexts, `dead mock category must not be offered: ${dead}`).not.toContain(dead);
    }
    await page.keyboard.press("Escape"); // close dropdown; default ENGINEERING stays

    /* ── 3. JD is the Senior ML Engineer sample (the mismatch premise) ─── */
    const jd = page.locator("textarea").first();
    await expect(jd).not.toBeEmpty();
    await expect(jd).toHaveValue(/Machine Learning/i);

    /* ── 4. Upload the fixture via the (hidden) file input ─────────────── */
    await page.locator('input[type="file"]').setInputFiles(FIXTURE);
    await expect(page.getByText("10089434.pdf")).toBeVisible();

    /* ── 5. Run inference & observe /api/rank/pdf directly ─────────────── */
    const rankResponsePromise = page.waitForResponse(
      (res) => res.url().includes("/api/rank/pdf") && res.request().method() === "POST",
      { timeout: 60_000 },
    );
    await initBtn.click();
    const rankResponse = await rankResponsePromise;
    expect(rankResponse.ok(), `/api/rank/pdf failed with HTTP ${rankResponse.status()}`).toBe(true);
    const raw = (await rankResponse.json()) as ApiRankResponse;
    await page.waitForURL("**/results**", { timeout: 30_000 });

    expect(raw.results.length, "at least one candidate returned").toBeGreaterThanOrEqual(1);
    const cand = raw.results[0];

    /* ═════════════════════════════════════════════════════════════════════
     *  RAW OUTPUT CORRECTNESS — observed /api/rank/pdf payload
     * ═════════════════════════════════════════════════════════════════════ */
    expect(cand.candidate_id, "candidate_id is the uploaded filename (API contract)").toBe("10089434.pdf");
    expect(["Good Fit", "Potential Fit", "Bad Fit"]).toContain(cand.label);
    expect(cand.label, "sysadmin vs Sr ML Eng must not read 'Good Fit'").not.toBe("Good Fit");
    expect(cand.final_score, "final_score capped to [0,1], low for mismatch").toBeLessThan(0.5);

    const lp = cand.label_probabilities;
    for (const v of Object.values(lp)) {
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(1);
    }
    expect(lp.good_fit + lp.potential_fit + lp.bad_fit).toBeCloseTo(1, 2);
    expect(lp.bad_fit, "mismatch candidate must not produce uniform/degenerate probs").toBeGreaterThan(
      lp.good_fit,
    );

    expect(cand.category.predicted, "sysadmin resume → predicted IT").toBe("INFORMATION-TECHNOLOGY");
    expect(cand.category.confidence, "category confidence high on a prototypical IT resume").toBeGreaterThan(0.9);
    expect(cand.category.match, "ENGINEERING JD ≠ IT resume → match false").toBe(false);

    for (const k of ["skill_overlap", "keyword_overlap", "final_score", "raw_score"] as const) {
      expect(cand[k], `${k} ∈ [0,1]`).toBeGreaterThanOrEqual(0);
      expect(cand[k], `${k} ∈ [0,1]`).toBeLessThanOrEqual(1);
    }

    expect(cand.experience_years, "years > 0 (Aug-2005 start)").toBeGreaterThan(0);
    expect(cand.experience_years, "years < 60 (sanity ceiling)").toBeLessThan(60);
    expect(cand.processing_time, "processing_time > 0").toBeGreaterThan(0);

    expect(cand.education.length, "education entries returned").toBeGreaterThan(0);
    expect(
      cand.education.some((e) => /bachelor/i.test(e)),
      "at least one education entry mentions a Bachelor's degree",
    ).toBe(true);

    expect(cand.skills.length, "SkillTrie should surface many skills on a verbose resume").toBeGreaterThan(20);
    for (const s of cand.skills) {
      expect(s.trim().length, `no degenerate/whitespace skill token: ${JSON.stringify(s)}`).toBeGreaterThanOrEqual(2);
    }
    const lower = cand.skills.map((s) => s.toLowerCase());
    for (const h of FORBIDDEN_HALLUCINATION) {
      expect(
        lower,
        `must NOT hallucinate a JD skill the resume provably lacks: ${h}`,
      ).not.toContain(h.toLowerCase());
    }
    if (raw.documents?.length) {
      expect(raw.documents[0].status).toBe("ranked");
      expect(raw.documents[0].document_id).toBe(cand.document_id);
    }

    /* ═════════════════════════════════════════════════════════════════════
     *  RENDERED CONSISTENCY + ZERO PERSISTENCE
     * ═════════════════════════════════════════════════════════════════════ */
    await assertRenderedMatchesResponse(page, raw);
    await page.keyboard.press("Escape");
    await assertNoBrowserPersistence(page);

    /* ═════════════════════════════════════════════════════════════════════
     *  WARNINGS — known upstream extractor limitations (log, don't fail)
     * ═════════════════════════════════════════════════════════════════════ */
    const junkFound = cand.skills.filter((s) => KNOWN_SUBSTRING_JUNK.includes(s));
    if (junkFound.length) {
      warnings.push(
        `SkillTrie substring false-positives (extractor limitation, NOT integration bug): ${junkFound.join(", ")}`,
      );
    }
    if (cand.education[0] && !/bachelor/i.test(cand.education[0])) {
      warnings.push(
        `education[0] is a job-duty blob, not the degree (extractor education-segmentation weakness): "${String(cand.education[0]).slice(0, 60)}…"`,
      );
    }
    if (warnings.length) {
      console.log(
        "\n[e2e WARN — known upstream extractor limitations, NOT failures]\n" +
          warnings.map((w) => "  • " + w).join("\n") +
          "\n",
      );
    }
  });
});
