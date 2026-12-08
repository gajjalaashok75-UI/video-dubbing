import { defineConfig, devices } from "@playwright/test";

/**
 * Browser tests against the interface with a mock engine.
 *
 * Real inference is minutes of GPU per test and would make the suite useless
 * in CI. The mock (e2e/mock-api.mjs) answers the same endpoints with the same
 * shapes, so what is exercised here is the interface's own logic: routing,
 * the render lifecycle, the phrase editor and the run report.
 *
 *   npm run test:e2e            headless
 *   npm run test:e2e -- --ui    with the trace viewer
 */
export default defineConfig({
  testDir: "./e2e",
  // One mock process serves every test and its demo project is mutable, so
  // tests that run at the same time see each other's cuts and re-takes.
  fullyParallel: false,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  workers: 1,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  timeout: 45_000,
  expect: { timeout: 10_000 },
  use: {
    baseURL: "http://127.0.0.1:5173/app/",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
    reducedMotion: "reduce",
    colorScheme: "dark",
  },
  projects: [
    { name: "chromium", use: { ...devices["Desktop Chrome"] } },
  ],
  webServer: [
    {
      command: "node e2e/mock-api.mjs 8000",
      port: 8000,
      reuseExistingServer: !process.env.CI,
      env: { MOCK_STEPS_PER_POLL: "3" },
      stdout: "pipe",
    },
    {
      command: "npx vite --port 5173 --strictPort",
      url: "http://127.0.0.1:5173/app/",
      reuseExistingServer: !process.env.CI,
      stdout: "pipe",
    },
  ],
});
