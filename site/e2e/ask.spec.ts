// Ask: the live path against a faked API, and the fallback to recorded answers (spec M9 D2, D3).
import type { Page } from "@playwright/test";
import type { Answer } from "../src/lib/ask";
import { data, expect, fakeApi, json, test } from "./fixtures";

const { answers } = data<{ answers: Answer[] }>("ask_recorded.json");
const recorded = answers.find((a) => a.citations.length > 1)!;
const filing = "https://www.sec.gov/Archives/edgar/data/1/2/3-index.htm";
const LIVE: Answer = {
  ticker: "CVS",
  question: "q",
  answer: "Margins may fall <b>sharply</b> [2]. Costs may rise [1].",
  model: "fake-model",
  citations: [
    { n: 2, fiscal_year: 2024, heading: "Second", filing_url: filing },
    { n: 1, fiscal_year: 2023, heading: null, filing_url: filing },
  ],
};

async function askAbout(page: Page, ticker: string, question: string) {
  await page.getByTestId("ask-company").selectOption(ticker);
  await page.getByTestId("ask-question").fill(question);
  await page.getByTestId("ask-submit").click();
}

test("live: one request, the answer as plain text, its sources in number order", async ({ page }) => {
  let sent: unknown;
  const calls = await fakeApi(page, {
    answer: (route) => {
      sent = route.request().postDataJSON();
      return json(route, 200, LIVE);
    },
  });
  await page.goto("ask/");
  await askAbout(page, "CVS", "What about margins?");
  const card = page.getByTestId("ask-answer-live");
  await expect(card).toContainText("Live answer · CVS · fake-model");
  await expect(card).toContainText("Margins may fall <b>sharply</b> [2].");
  await expect(card.getByRole("listitem")).toHaveText([/^\[1\] FY2023 10-K$/, /^\[2\] FY2024 10-K: Second$/]);
  await expect(card.getByRole("link", { name: "FY2023 10-K" })).toHaveAttribute("href", filing);
  await expect(page.getByTestId("ask-fallback")).toHaveCount(0);
  expect(sent).toEqual({ ticker: "CVS", question: "What about margins?" });
  expect(calls).toEqual({ health: 1, answer: 1 });
  // The picture shows one source for each citation, in the citation's own year.
  await expect(page.getByTestId("ask-search")).toHaveAttribute("data-sources", "1:2023,2:2024");
  await expect(page.getByTestId("ask-search").locator(".motion__text")).toHaveText("2 sources, each from the year shown.");
  await page.getByTestId("ask-company").selectOption("DAL");
  await expect(page.getByTestId("ask-search").locator(".motion__text")).toContainText(/^DAL: 476 risk paragraphs/);
});

test("recorded answers are on the page and can be put in the form", async ({ page }) => {
  await page.goto("ask/");
  const items = page.getByTestId("recorded-answer");
  await expect(items).toHaveCount(answers.length);
  await items.first().locator("summary").click();
  await items.first().getByRole("button").click();
  await expect(page.getByTestId("ask-company")).toHaveValue(answers[0].ticker);
  await expect(page.getByTestId("ask-question")).toHaveValue(answers[0].question);
});

test.describe("when the API can't answer", () => {
  test.use({ expectedErrors: [/^Failed to load resource/] });

  test("asleep: shows that it is waking, then the live answer", async ({ page }) => {
    await page.clock.install();
    const calls = await fakeApi(page, {
      health: (route, n) => (n < 3 ? route.abort() : json(route, 200, {})),
      answer: (route) => json(route, 200, LIVE),
    });
    await page.goto("ask/");
    await askAbout(page, "CVS", "What about margins?");
    await expect.poll(() => calls.health).toBe(1);
    await page.clock.runFor(3500);
    await expect(page.getByTestId("ask-status")).toContainText("Waking the live service");
    await expect.poll(() => calls.health).toBe(2);
    await page.clock.runFor(3500);
    await expect(page.getByTestId("ask-answer-live")).toBeVisible();
    expect(calls).toEqual({ health: 3, answer: 1 });
  });

  test("blocked: gives up after two minutes and falls back to the recorded answer", async ({ page }) => {
    await page.clock.install();
    const calls = await fakeApi(page, { health: (route) => route.abort() });
    await page.emulateMedia({ reducedMotion: "reduce" }); // the fake clock would also draw every frame of the picture
    await page.goto("ask/");
    await askAbout(page, recorded.ticker, recorded.question);
    const fallback = page.getByTestId("ask-fallback");
    await expect(async () => {
      await page.clock.runFor(3000); // one poll at a time: each fake failure is a real round trip
      await expect(fallback).toBeVisible({ timeout: 50 });
    }).toPass({ intervals: [0], timeout: 25_000 });
    await expect(fallback).toHaveAttribute("data-reason", "asleep");
    const card = page.getByTestId("ask-answer-fallback");
    await expect(card).toContainText("Recorded answer");
    await expect(card.getByRole("listitem")).toHaveCount(recorded.citations.length);
    expect(calls.answer).toBe(0);
  });

  const refusals = [
    { name: "too many questions", status: 429, detail: { error: "x", retry_after_s: 41 }, reason: "too_many", text: "Try again in 41 seconds" },
    { name: "daily limit", status: 503, detail: { error: "x", retry_after_s: 9000, hits: [] }, reason: "daily_limit", text: "free answers" },
    { name: "model error", status: 502, detail: { error: "x", hits: [] }, reason: "failed", text: "couldn't answer" },
  ];
  for (const r of refusals) {
    test(`${r.name}: says so, sends nothing twice, falls back`, async ({ page }) => {
      const calls = await fakeApi(page, { answer: (route) => json(route, r.status, { detail: r.detail }) });
      await page.goto("ask/");
      await askAbout(page, recorded.ticker, recorded.question);
      await expect(page.getByTestId("ask-fallback")).toHaveAttribute("data-reason", r.reason);
      await expect(page.getByTestId("ask-fallback")).toContainText(r.text);
      await expect(page.getByTestId("ask-answer-fallback")).toBeVisible();
      expect(calls.answer).toBe(1);
    });
  }

  test("a question without a recorded answer gets none", async ({ page }) => {
    await fakeApi(page, { answer: (route) => json(route, 502, { detail: { error: "x" } }) });
    await page.goto("ask/");
    await askAbout(page, recorded.ticker, "Something nobody recorded?");
    await expect(page.getByTestId("ask-fallback")).toContainText("no recorded answer");
    await expect(page.getByTestId("ask-answer-fallback")).toHaveCount(0);
  });

  test("stop ends the wait at once", async ({ page }) => {
    const calls = await fakeApi(page, { health: (route) => route.abort() });
    await page.goto("ask/");
    await askAbout(page, recorded.ticker, recorded.question);
    await page.getByTestId("ask-stop").click();
    await expect(page.getByTestId("ask-fallback")).toHaveAttribute("data-reason", "stopped");
    await expect(page.getByTestId("ask-submit")).toBeEnabled();
    expect(calls.answer).toBe(0);
  });
});
