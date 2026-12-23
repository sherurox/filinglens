// The home page's moving pictures (FL-M10 T17): the controls work, playing can be paused, and
// visitors who ask for less motion get a still picture with the same content.
import type { Locator } from "@playwright/test";
import { readFileSync } from "node:fs";
import { data, expect, test } from "./fixtures";

const tagged: { totals: { paragraphs: number } } = JSON.parse(readFileSync(new URL("../../bench/batch_tag.json", import.meta.url), "utf8"));
const picture = (canvas: Locator) => canvas.evaluate((c: HTMLCanvasElement) => c.toDataURL());
const pressed = (stage: Locator, group: string) => stage.locator(`[data-group=${group}] [aria-pressed=true]`);

test("the marks spell the measured number and rearrange on request", async ({ page }) => {
  await page.goto("./");
  const marks = page.getByTestId("marks");
  await expect(marks.locator(".motion__text")).toContainText(tagged.totals.paragraphs.toLocaleString("en-US"));
  await marks.getByRole("button", { name: "By year" }).click();
  await expect(marks.getByRole("button", { name: "Play" })).toBeVisible(); // choosing stops the tour
  await expect(marks.locator(".motion__text")).toContainText("in fiscal 2019");
  await marks.getByRole("button", { name: "Climate and environment" }).click();
  await expect(marks.locator(".motion__text")).toContainText(/^Climate and environment: /);
  await expect(pressed(marks, "scene")).toHaveText("By year");
});

test("by company: pointing names a company, a click opens its page", async ({ page }) => {
  const first = data<{ companies: { name: string; slug: string }[] }>("export/index.json").companies[0];
  await page.goto("./");
  const marks = page.getByTestId("marks");
  await marks.getByRole("button", { name: "By company" }).click();
  await marks.locator("canvas").hover({ position: { x: 8, y: 8 } });
  await expect(marks.locator(".motion__text")).toContainText(first.name);
  await marks.locator("canvas").click({ position: { x: 8, y: 8 } });
  await expect(page).toHaveURL(new RegExp(`/companies/${first.slug}/$`));
});

test("both pictures play on their own and can be paused", async ({ page }) => {
  await page.goto("./");
  const marks = page.getByTestId("marks");
  await expect(pressed(marks, "scene")).toHaveText("By year", { timeout: 12_000 });
  await marks.getByRole("button", { name: "Pause" }).click();
  await page.waitForTimeout(6500);
  await expect(pressed(marks, "scene")).toHaveText("By year");
  const lens = page.getByTestId("lens");
  await expect(pressed(lens, "year")).toHaveText("2018"); // it waits until it is on screen
  await lens.locator("canvas").scrollIntoViewIfNeeded();
  await expect(pressed(lens, "year")).toHaveText("2019", { timeout: 8000 });
});

test("the lens names the share of the chosen year and risk", async ({ page }) => {
  await page.goto("./");
  const lens = page.getByTestId("lens");
  await lens.getByRole("button", { name: "2020" }).click();
  await expect(lens.locator(".motion__text")).toHaveText(/^Health and pandemic: 6\.8% .* fiscal 2020\.$/);
});

test("the dots: every paragraph, and the peak of the chosen risk", async ({ page }) => {
  await page.goto("./");
  const dots = page.getByTestId("dots");
  await expect(dots.locator(".motion__text")).toContainText(tagged.totals.paragraphs.toLocaleString("en-US"));
  await dots.getByRole("button", { name: "One risk" }).click();
  await expect(dots.locator(".motion__text")).toHaveText("Health and pandemic peaks in fiscal 2021, with 1,441 paragraphs.");
  await dots.getByRole("button", { name: "Technology and cyber" }).click();
  await expect(dots.locator(".motion__text")).toContainText(/^Technology and cyber peaks in fiscal \d{4}/);
});

test("the wall: colors by year and risk, and the search dims the other tiles", async ({ page }) => {
  await page.goto("./");
  const wall = page.getByTestId("wall");
  await wall.scrollIntoViewIfNeeded();
  await expect(wall.locator(".wall__text")).not.toBeEmpty();
  await wall.getByLabel("Fiscal year").fill("2");
  await expect(wall.locator(".wall__year")).toHaveText("2020");
  await expect(wall.locator(".wall__text")).toHaveText("253 of 264 companies have at least one paragraph on it.");
  await expect(wall.locator("[data-level=none]")).toHaveCount(300 - 264);
  await page.getByTestId("company-search-input").fill("aapl");
  await expect(wall.locator("a:not([data-off])")).toHaveText(["AAPL"]);
  await page.getByTestId("company-search-input").fill("");
  await expect(wall.locator("a[data-off]")).toHaveCount(0);
});

test("page not found keeps its own message", async ({ page }) => {
  await page.goto("404.html");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("404");
  await expect(page.locator("canvas")).toHaveCount(0);
});

test.describe("with reduced motion", () => {
  test.use({ contextOptions: { reducedMotion: "reduce" } });
  test("nothing moves, and the controls still work", async ({ page }) => {
    await page.goto("./");
    await page.evaluate(() => document.fonts.ready);
    for (const [id, choice] of [["marks", "By risk"], ["dots", "By year"], ["lens", "2023"]]) {
      const stage = page.getByTestId(id);
      const canvas = stage.locator("canvas[role=img]");
      await canvas.scrollIntoViewIfNeeded();
      await expect(stage.getByRole("button", { name: "Play" })).toBeVisible();
      await page.waitForTimeout(600);
      const before = await picture(canvas);
      await page.waitForTimeout(900);
      expect(await picture(canvas) === before, `${id} stands still`).toBe(true);
      await stage.getByRole("button", { name: choice }).click();
      await expect.poll(async () => (await picture(canvas)) !== before).toBe(true);
    }
  });
});
