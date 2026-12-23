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

test.describe("with reduced motion", () => {
  test.use({ contextOptions: { reducedMotion: "reduce" } });
  for (const [path, id] of [["how-it-is-built/", "system-map"], ["drift/", "stack"], ["ask/", "ask-search"]]) {
    test(`${id} stands still`, async ({ page }) => {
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
