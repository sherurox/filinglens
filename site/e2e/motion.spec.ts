// The moving pictures on "How it is built" and "Changes over time" (FL-M10 T17).
import { expect, test } from "./fixtures";

test("the map: four stories, a step for every part, and it plays on its own", async ({ page }) => {
  await page.goto("how-it-is-built/");
  const map = page.getByTestId("system-map");
  await expect(map.locator(".map__now")).toContainText("1. Download.");
  await expect(map.locator(".map__now")).toContainText("2. Load the numbers.", { timeout: 8000 });
  await map.getByRole("button", { name: "Teaching a small model", exact: true }).click();
  await expect(map.locator("section:visible li")).toHaveCount(5);
  await map.getByRole("button", { name: /^Student/ }).click(); // choosing a part shows its step and stops
  await expect(map.locator(".map__now")).toContainText("3. Teach the small one.");
  await expect(map.getByRole("button", { name: "Play" })).toBeVisible();
  await expect(map.locator("section:visible a.measured").first()).toHaveAttribute("href", /\/blob\/main\/bench\//);
  // Every part of a story is on screen, and no part covers another one.
  for (const story of ["From filings to pages", "Teaching a small model", "One question, live", "Checking every figure"]) {
    await map.getByRole("button", { name: story, exact: true }).click();
    await page.waitForTimeout(1300);
    const problems = await map.evaluate((el) => {
      const stage = el.querySelector("canvas")!.getBoundingClientRect();
      const boxes = [...el.querySelectorAll("[data-part][data-on]")].map((p) => ({ id: (p as HTMLElement).dataset.part, r: p.getBoundingClientRect() }));
      const outside = boxes.filter(({ r }) => r.left < stage.left - 2 || r.right > stage.right + 2 || r.top < stage.top - 2 || r.bottom > stage.bottom + 2).map((b) => `${b.id} outside`);
      const over = boxes.flatMap((a, i) => boxes.slice(i + 1).filter((b) => a.r.left < b.r.right && b.r.left < a.r.right && a.r.top < b.r.bottom && b.r.top < a.r.bottom).map((b) => `${a.id} over ${b.id}`));
      return [...outside, ...over];
    });
    expect(problems, story).toEqual([]);
  }
});

test("the header leads to the map, and Architecture has it too", async ({ page }) => {
  await page.goto("architecture/");
  await expect(page.getByTestId("system-map")).toBeVisible();
  await page.goto("how-it-is-built/");
  await page.getByRole("main").getByRole("link", { name: /^Architecture Every/ }).or(page.locator(".start a").first()).first().click();
  await expect(page).toHaveURL(/\/architecture\/$/);
});

test("the stack: a year and a risk give the measured count", async ({ page }) => {
  await page.goto("drift/");
  const stack = page.getByTestId("stack");
  await stack.getByRole("button", { name: "2020" }).click();
  await expect(stack.locator(".stack__count")).toHaveText("1,412");
  await expect(stack.locator(".stack__share")).toHaveText("5.8% of 24,176 labeled paragraphs");
  await stack.getByRole("button", { name: "Climate and environment" }).click();
  await expect(stack.locator(".stack__name")).toHaveText("Climate and environment, fiscal 2020");
  await stack.getByRole("button", { name: "Play" }).click();
  await expect(stack.locator(".stack__name")).toHaveText("Climate and environment, fiscal 2021", { timeout: 8000 });
});

test("a company page: the filing of a year, and what grew", async ({ page }) => {
  await page.goto("companies/dal/");
  const filing = page.getByTestId("filing");
  await filing.getByRole("button", { name: "2020" }).click();
  await expect(filing.locator(".motion__text")).toHaveText("Fiscal 2020: 70 labeled risk paragraphs, 19 more than in 2019. Health and pandemic grew most, by 14.");
  await expect(filing.locator(".filing__money strong")).toHaveText("$17.1B");
  await filing.getByRole("button", { name: "Play" }).click();
  await expect(filing.locator(".motion__text")).toContainText("Fiscal 2021:", { timeout: 8000 });
  await page.goto("companies/bns/"); // no labels, so no picture
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  await expect(page.getByTestId("filing")).toHaveCount(0);
});

test("compare: the picture follows the choice", async ({ page }) => {
  await page.goto("compare/?c=aapl,dal,");
  const piles = page.getByTestId("compare-piles");
  await expect(piles.locator(".motion__text")).toContainText(/AAPL FY\d{4} \d+%, DAL FY\d{4} \d+%\.$/);
  await page.getByTestId("compare-company-2").selectOption("");
  await expect(piles.locator(".motion__text")).not.toContainText("DAL");
  await page.getByTestId("compare-company-1").selectOption("");
  await expect(piles).toBeHidden();
});

test("gallery: the gates add up to the scores, and a card leads to its question", async ({ page }) => {
  await page.goto("gallery/");
  const gates = page.getByTestId("gates");
  await expect(gates.locator(".motion__text")).toHaveText("21 of 30 pass all checks. 7 stop at “faithful to the excerpts”, and the system withheld 2 itself.");
  await page.emulateMedia({ reducedMotion: "reduce" }); // all cards at the end of their way
  await page.waitForTimeout(300);
  const card = await gates.evaluate((el) => (el as unknown as { at: { x: number; y: number }[] }).at[2]);
  await gates.locator("canvas").hover({ position: card });
  await expect(gates.locator(".motion__text")).toContainText(/^Question 3: /);
  await gates.locator("canvas").click({ position: card });
  await expect(page).toHaveURL(/#test-003$/);
});

test("about: how one company page is made", async ({ page }) => {
  await page.goto("about/");
  const map = page.getByTestId("system-map");
  await expect(map.locator("[data-part]")).toHaveCount(7);
  await map.getByRole("button", { name: /^Peers/ }).click();
  await expect(map.locator(".map__now")).toContainText("4. Find similar companies.");
});

test("the models up close: measured numbers and the router's plans", async ({ page }) => {
  await page.goto("how-it-is-built/");
  await expect(page.getByTestId("model-adapter")).toContainText("10 of the 1,000 cells are the adapter");
  const rerank = page.getByTestId("model-rerank");
  await rerank.getByRole("button", { name: "Pause" }).click();
  await rerank.getByRole("button", { name: "With the reranker" }).click();
  await expect(rerank.locator(".motion__text")).toContainText("79 of 100");
  await expect(rerank.getByRole("button", { name: "Pause" })).toBeVisible(); // a choice starts it again
  const router = page.getByTestId("model-router");
  await router.getByRole("button", { name: "GPU off" }).click();
  await expect(router.locator(".motion__text")).toContainText("all 750 requests have a place, for $0.40 a day at list prices");
  await router.getByRole("button", { name: "Greedy rule" }).click();
  await expect(router.locator(".motion__text")).toContainText("50 long summaries find no place");
});

test("failure: a part can be switched off and on", async ({ page }) => {
  await page.goto("system-design/");
  const map = page.getByTestId("failure-map");
  const database = map.locator('[data-part="neon"]');
  await database.click();
  await expect(map.locator(".map__now")).toContainText("Database down.");
  await expect(database).toHaveAttribute("data-off", "");
  await database.click();
  await expect(map.locator(".map__now")).toContainText("All working.");
  await expect(database).not.toHaveAttribute("data-off");
  await map.getByRole("button", { name: "API asleep" }).click();
  const api = map.locator('[data-part="api"]');
  await expect(api).toHaveAttribute("data-off", "");
  await expect(api).not.toHaveAttribute("data-off", { timeout: 9000 }); // it wakes
});

test("security: every case has its text", async ({ page }) => {
  await page.goto("security/");
  const limits = page.getByTestId("request-limits");
  for (const [name, text] of [["A huge request", "4,096 bytes"], ["Many visitors", "100 answers a day"], ["A trick question", "Nothing filters this one"]]) {
    await limits.getByRole("button", { name }).click();
    await expect(limits.locator(".map__now")).toContainText(text);
  }
});

const KINDS = [["milestones/m1-data-foundation/", "pace"], ["milestones/m2-labels-and-extraction/", "cells"], ["milestones/m10-checks-and-docs/", "scan"], ["decisions/0006-distilled-student/", "fork"], ["tech-report/", "sheets"], ["costs/", "meter"]];

test("document pages: each kind of picture runs, keeps its size and can be paused", async ({ page }) => {
  for (const [path, kind] of KINDS) {
    await page.goto(path);
    const picture = page.getByTestId("page-picture");
    await expect(picture).toHaveAttribute("data-kind", kind);
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(400);
    const shot = () => picture.locator("canvas").evaluate((c: HTMLCanvasElement) => c.toDataURL());
    const height = (await picture.boundingBox())!.height;
    const first = await shot();
    await expect.poll(async () => (await shot()) !== first, { message: path }).toBe(true);
    expect((await picture.boundingBox())!.height, path).toBe(height);
    await picture.getByRole("button", { name: "Pause" }).click();
    await expect(picture.getByRole("button", { name: "Play" })).toBeVisible();
  }
});

test("decisions: the picture marks what the record chose, and the index leads to every record", async ({ page }) => {
  await page.goto("decisions/0007-gptq-on-vllm/");
  const chosen = page.getByTestId("page-picture").locator("[data-chosen]");
  await expect(chosen).toHaveCount(1);
  await expect(chosen).toContainText("GPTQ, 4 bits");
  await page.goto("decisions/");
  await expect(page.getByTestId("page-picture").getByRole("link")).toHaveCount(11);
  await page.getByTestId("page-picture").getByRole("link", { name: "Route requests with a linear program" }).click();
  await expect(page).toHaveURL(/decisions\/0008-router-as-linear-program\/$/);
});

test.describe("with reduced motion", () => {
  test.use({ contextOptions: { reducedMotion: "reduce" } });
  for (const [path, id] of [["how-it-is-built/", "system-map"], ["drift/", "stack"], ["ask/", "ask-search"], ["companies/dal/", "filing"], ["compare/", "compare-piles"], ["gallery/", "gates"], ["about/", "system-map"], ["how-it-is-built/", "model-adapter"], ["how-it-is-built/", "model-rerank"], ["how-it-is-built/", "model-router"], ["system-design/", "failure-map"], ["security/", "request-limits"], ...KINDS.map(([path]) => [path, "page-picture"])]) {
    test(`${path} ${id} stands still`, async ({ page }) => {
      await page.goto(path);
      const stage = page.getByTestId(id);
      await stage.locator("canvas").scrollIntoViewIfNeeded();
      await expect(stage.getByRole("button", { name: "Play", exact: true })).toBeVisible();
      await page.evaluate(() => document.fonts.ready);
      await page.waitForTimeout(600);
      const picture = () => stage.locator("canvas").evaluate((c: HTMLCanvasElement) => c.toDataURL());
      const before = await picture();
      await page.waitForTimeout(900);
      expect((await picture()) === before).toBe(true);
    });
  }
});
