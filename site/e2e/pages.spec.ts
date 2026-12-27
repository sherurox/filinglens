// Every page type renders its content; the fixture adds "no console errors, no outside requests".
import { data, expect, test } from "./fixtures";
import type { Company, ExportIndex } from "../src/lib/export";

const index = data<ExportIndex>("export/index.json");
const entry = (test: (e: ExportIndex["companies"][number]) => boolean) => index.companies.find(test)!;

test("home: search finds a company and opens its page", async ({ page }) => {
  await page.goto("./");
  await expect(page.getByTestId("wall").getByRole("link")).toHaveCount(index.companies.length);
  await expect(page.getByTestId("company-search-count")).toContainText(`${index.companies.length} companies`);
  await page.getByTestId("company-search-input").fill("aapl");
  await page.getByTestId("company-search").getByRole("link", { name: /^AAPL/ }).click();
  await expect(page).toHaveURL(/\/filinglens\/companies\/aapl\/$/);
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("AAPL: Apple Inc.");
});

test("company page: both charts, one table row per fiscal year, risk mix and peers", async ({ page }) => {
  const e = entry((c) => c.slug === "aapl");
  const company = data<Company>(`export/${e.file}`);
  await page.goto(`companies/${e.slug}/`);
  for (const id of ["chart-income", "chart-margins"]) {
    const chart = page.getByTestId(id);
    await chart.scrollIntoViewIfNeeded();
    await expect(chart.locator("svg.recharts-surface")).toBeVisible();
  }
  await expect(page.getByTestId("financials-table").locator("tbody tr")).toHaveCount(company.financials.rows.length);
  await expect(page.getByTestId("risk-mix").locator("thead th")).toHaveCount(company.risk.years.length + 1);
  await expect(page.getByTestId("peers").getByRole("listitem")).toHaveCount(company.peers.items.length);
});

test("a company without financials, risk labels or peers says why", async ({ page }) => {
  const e = entry((c) => !c.has_financials && !c.has_risk && !c.has_peers);
  await page.goto(`companies/${e.slug}/`);
  for (const id of ["financials-missing", "risk-missing", "peers-missing"]) await expect(page.getByTestId(id)).toBeVisible();
  await expect(page.locator("figure.viz")).toHaveCount(0);
});

test("compare: opens from a company page, keeps the choice in the address", async ({ page }) => {
  await page.goto("companies/ko/");
  await page.getByTestId("compare-link").click();
  const compare = page.getByTestId("compare");
  await expect(compare).toHaveAttribute("data-state", "ready");
  await expect(page.getByTestId("chart-compare").locator("path.recharts-line-curve")).toHaveCount(3);
  await page.getByTestId("compare-company-2").selectOption("");
  await expect(page).toHaveURL(/\?c=ko,,/);
  await expect(page.getByTestId("chart-compare").locator("path.recharts-line-curve")).toHaveCount(2);
  const address = page.url();
  await page.goto("./");
  await page.goto(address);
  await expect(page.getByTestId("compare-company-1")).toHaveValue("ko");
  await expect(page.getByTestId("compare-company-2")).toHaveValue("");
});

test("drift: both charts and the yearly table", async ({ page }) => {
  await page.goto("drift/");
  for (const id of ["chart-drift-categories", "chart-drift-themes"]) {
    const chart = page.getByTestId(id);
    await chart.scrollIntoViewIfNeeded();
    await expect(chart.locator("svg.recharts-surface")).toBeVisible();
  }
  await expect(page.getByTestId("drift-mix").locator("tbody tr")).toHaveCount(index.categories.length);
});

test("a corrected answer says so, and every company page says where its figures come from", async ({ page }) => {
  await page.goto("gallery/");
  await expect(page.locator("#test-025").getByTestId("gallery-correction")).toContainText("This figure is wrong");
  await expect(page.getByTestId("gallery-correction")).toHaveCount(1);
  await page.goto("companies/mrk/");
  await expect(page.getByTestId("financials-basis")).toContainText("Later restatements are not applied");
  // 2019 was restated later; the 10-K for 2019 reported growth of 10.7%
  const row = page.getByTestId("financials-table").getByRole("row").filter({ has: page.getByRole("cell", { name: "2019", exact: true }) });
  await expect(row.getByRole("cell").last()).toHaveText("10.7%");
});

test("gallery: every question of the run; a citation opens its source", async ({ page }) => {
  const gallery = data<{ run: { questions: number }; questions: { status: string }[] }>("gallery.json");
  await page.goto("gallery/");
  const items = page.getByTestId("gallery-item");
  await expect(items).toHaveCount(gallery.run.questions);
  await expect(page.locator("[data-status=blocked]")).toHaveCount(gallery.questions.filter((q) => q.status === "blocked").length);
  const cite = items.first().locator("a.qa__cite").first();
  const target = page.locator(`[id="${(await cite.getAttribute("href"))!.slice(1)}"]`);
  await expect(target).toBeHidden();
  await cite.click();
  await expect(target).toBeInViewport();
});

test("home: the introduction leads to the other pages", async ({ page }) => {
  await page.goto("./");
  await expect(page.locator(".start a")).toHaveCount(4);
  await page.locator(".start").getByRole("link", { name: /^Changes over time/ }).click();
  await expect(page).toHaveURL(/\/filinglens\/drift\/$/);
});

test("architecture: diagrams in both themes, numbers linked to bench files, links between documents", async ({ page }) => {
  await page.goto("architecture/");
  for (const [scheme, shown, hidden] of [["light", "light", "dark"], ["dark", "dark", "light"]] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await expect(page.locator(`.diagram__${shown} svg`).first()).toBeVisible();
    await expect(page.locator(`.diagram__${hidden} svg`).first()).toBeHidden();
  }
  await expect(page.locator("figure.diagram")).toHaveCount(5);
  await expect(page.locator('a[title="Measured in bench/render_gonogo.json"]')).toHaveText("204.9");
  await page.getByRole("main").getByRole("link", { name: "decision records" }).click();
  await expect(page).toHaveURL(/\/filinglens\/decisions\/$/);
  await page.getByRole("main").getByRole("link", { name: "0004" }).click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(/^0004: /);
});

test("a milestone page: results linked to bench files, commands to reproduce, links to other milestones", async ({ page }) => {
  await page.goto("milestones/m4-fine-tuning/");
  const main = page.getByRole("main");
  await expect(main.locator('a[title="Measured in bench/m4_test_comparison.json"]', { hasText: "0.7948" })).toBeVisible();
  await expect(main.locator("pre", { hasText: "filinglens.train.final_comparison" })).toBeAttached();
  await main.getByRole("link", { name: "M2", exact: true }).click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(/^M2: /);
});

test("costs: the teardown table comes from the README", async ({ page }) => {
  await page.goto("costs/");
  await expect(page.getByRole("main").getByRole("row", { name: /^Render free web service/ })).toHaveCount(1);
  // every table that scrolls sideways can be reached with the keyboard
  const unreachable = () => page.locator(".sl-markdown-content table").evaluateAll((all) => all.filter((t) => t.scrollWidth > t.clientWidth && t.getAttribute("tabindex") !== "0").length);
  await expect.poll(unreachable).toBe(0);
});

test("about renders, and no page type is wider than the screen", async ({ page }) => {
  for (const path of ["about/", "./", "companies/aapl/", "compare/", "drift/", "gallery/", "ask/", "how-it-is-built/", "architecture/", "system-design/", "security/", "milestones/m1-data-foundation/", "milestones/m5-serving/", "decisions/", "decisions/0006-distilled-student/", "demo/", "experiments/", "model-card/", "data/", "reproduce/", "costs/", "provenance/", "posts/one-wrong-figure/"]) {
    await page.goto(path);
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    await expect(page.getByTestId("made-by").getByRole("link"), path).toHaveCount(3);
    expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), path).toBeLessThanOrEqual(0);
  }
});

test("demo: the video, its captions and its chapters are served with the page", async ({ page, request }) => {
  await page.goto("demo/");
  const player = page.getByTestId("walkthrough");
  const file = (await player.locator("video").getAttribute("src"))!;
  const answer = await request.head(file);
  expect(answer.status()).toBe(200);
  expect(answer.headers()["content-type"]).toBe("video/mp4");
  const captions = await (await request.get((await player.locator("track").getAttribute("src"))!)).text();
  expect(captions).toMatch(/^WEBVTT\n/);
  await expect(player.getByRole("button")).toHaveCount(10);
  await player.getByText("Read what the video says").click();
  await expect(player.getByText("Read what changed.")).toBeVisible();
});
