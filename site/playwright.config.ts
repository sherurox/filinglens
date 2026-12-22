// End-to-end tests of the built site (FL-M9 T14, spec M9.6). Run `npm run build` first, then
// `npm run e2e`: the tests open dist/ through `astro preview`, the same files Pages publishes.
import { defineConfig, devices } from "@playwright/test";

const CI = Boolean(process.env.CI);

export default defineConfig({
  testDir: "e2e",
  forbidOnly: CI, // a leftover test.only must not turn the suite green
  retries: 0, // nothing here depends on a real network, so a flaky test is a bug to fix
  reporter: CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: {
    baseURL: "http://localhost:4321/filinglens/",
    trace: "retain-on-failure",
  },
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"] } },
    { name: "phone", use: { ...devices["Pixel 7"] } },
  ],
  webServer: {
    // --ignore-lock: always a foreground process that Playwright can stop, never Astro's background one
    command: "npm run preview -- --port 4321 --ignore-lock",
    url: "http://localhost:4321/filinglens/",
    reuseExistingServer: !CI,
  },
});
