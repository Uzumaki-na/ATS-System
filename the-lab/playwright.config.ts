import { defineConfig, devices } from "@playwright/test";

/**
 * End-to-end integration + OUTPUT-CORRECTNESS gate.
 *
 * Lanes are deliberately separate (see package.json):
 *   - `npm test`         : Vitest unit gate — pure logic, mocked fetch, ~220ms,
 *                          no DOM/backend. Cheap + flicker-free; runs anywhere.
 *   - `npm run test:e2e` : Playwright browser gate (this dir). Offline contract
 *                          specs mock `/api/*` directly; `sandbox.spec.ts` drives
 *                          browser → Next streaming proxy → backend on loopback
 *                          and asserts displayed outputs match the observed
 *                          `/api/rank/pdf` response with zero browser storage.
 *
 * Proxy architecture:
 *   - Same-origin `/api/*` is handled by the Node.js streaming App Router route
 *     at `app/api/[...path]/route.ts` backed by `lib/proxy.ts` (replacing Next 16
 *     `rewrites()`, which truncated multipart PDF uploads above ~10 MiB).
 *   - `BACKEND_URL` is read server-side only and never ships to the browser.
 *
 * Env overrides (for isolated verification without touching port 3000):
 *   - `PLAYWRIGHT_BASE_URL`      : target base URL (default `http://localhost:3000`).
 *   - `PLAYWRIGHT_SKIP_WEBSERVER`: set to `1` to target an already-running server.
 *   - `PLAYWRIGHT_USE_START`     : set to `1` to run `npm run start` instead of dev.
 */
const baseURL = process.env.PLAYWRIGHT_BASE_URL?.trim() || "http://localhost:3000";
const skipWebServer = process.env.PLAYWRIGHT_SKIP_WEBSERVER === "1";
const useStartServer = process.env.PLAYWRIGHT_USE_START === "1";
const port = new URL(baseURL).port || (baseURL.startsWith("https:") ? "443" : "80");

export default defineConfig({
  testDir: "./tests/e2e",
  workers: 1, // single-candidate backend; avoid concurrent inference / dev-server races
  fullyParallel: false,
  retries: process.env.CI ? 2 : 0, // locally: surface real breaks (don't retry over them)
  forbidOnly: !!process.env.CI,
  reporter: "list",
  use: {
    baseURL,
    trace: "on-first-retry",
    actionTimeout: 15_000,
    navigationTimeout: 60_000,
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: skipWebServer
    ? undefined
    : {
        command: useStartServer ? `npm run start -- -H 127.0.0.1 -p ${port}` : "npm run dev",
        url: baseURL,
        reuseExistingServer: !process.env.CI,
        timeout: 120_000, // Next 16 first-boot compile can be slow
        stdout: "pipe",
        stderr: "pipe",
      },
});
