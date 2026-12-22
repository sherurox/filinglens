// The live Ask page in a real browser (FL-M9 T15), one phase per run; prints one JSON line.
// Run by src/filinglens/api/ask_live_check.py, which decides what the results should be.
//   node scripts/ask-live.mjs ask   '{"ticker":"CVS","question":"..."}'
//   node scripts/ask-live.mjs limit '{"ticker":"DAL","question":"<a recorded one>","requests":7}'
import { pathToFileURL } from "node:url";
import { chromium } from "@playwright/test";
import { API_URL } from "../src/lib/ask.ts";

const PAGE = process.env.ASK_PAGE ?? "https://sherurox.github.io/filinglens/ask/";
const DONE_MS = 240_000; // the page itself gives up after 120 s asleep + 60 s answering

/** Open the page and record what it sends to the API and anything unexpected in the console. */
async function open(context) {
  const page = await context.newPage();
  const seen = { calls: [], console: [] };
  const log = (request, status) => {
    if (request.url().startsWith(API_URL) && request.method() !== "OPTIONS")
      seen.calls.push({ method: request.method(), path: new URL(request.url()).pathname, status });
  };
  page.on("response", (r) => log(r.request(), r.status()));
  page.on("requestfailed", (r) => log(r, "failed"));
  page.on("pageerror", (e) => seen.console.push(`exception: ${e.message}`));
  page.on("console", (m) => {
    // The browser's own line about a refused or failed request is expected here; the calls list has it.
    const own = /^Failed to load resource|has been blocked by CORS policy/.test(m.text());
    if (["error", "warning"].includes(m.type()) && !own) seen.console.push(m.text());
  });
  await page.goto(PAGE, { waitUntil: "networkidle" });
  return { page, seen };
}

/** Ask through the form; times come from the page's own state changes. */
async function askThePage(page, { ticker, question }) {
  await page.evaluate(() => {
    const box = document.querySelector("[data-testid=ask]");
    const w = (window.__steps = { at: {}, wakingShown: false });
    new MutationObserver(() => {
      w.at[box.dataset.step] ??= performance.now();
      if (box.textContent.includes("Waking the live service")) w.wakingShown = true;
    }).observe(box, { attributes: true, childList: true, characterData: true, subtree: true });
  });
  await page.getByTestId("ask-company").selectOption(ticker);
  await page.getByTestId("ask-question").fill(question);
  await page.getByTestId("ask-submit").click();
  await page.locator("[data-testid=ask][data-step=done]").waitFor({ timeout: DONE_MS });
  const steps = await page.evaluate(() => window.__steps);
  const seconds = (from, to) => (steps.at[to] && steps.at[from] ? Number(((steps.at[to] - steps.at[from]) / 1000).toFixed(3)) : null);
  const live = page.getByTestId("ask-answer-live");
  const fallback = page.getByTestId("ask-fallback");
  const isLive = (await live.count()) === 1;
  return {
    ticker,
    question,
    outcome: isLive ? "live" : "fallback",
    reason: isLive ? null : await fallback.getAttribute("data-reason"),
    message: isLive ? null : await fallback.innerText(),
    recorded_shown: (await page.getByTestId("ask-answer-fallback").count()) === 1,
    waking_message_shown: steps.wakingShown,
    ready_s: seconds("waking", "answering"),
    answer_s: seconds("answering", "done"),
    citation_links: isLive ? await live.getByRole("link", { name: /10-K$/ }).evaluateAll((all) => all.map((a) => a.href)) : [],
  };
}

/** POST /answer from the page's origin; the ticker doesn't exist, so it can't reach Gemini. */
const probe = (page) =>
  page.evaluate(async (api) => {
    const r = await fetch(`${api}/answer`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-user": "live-check" },
      body: JSON.stringify({ ticker: "NOTREAL", question: "Is the rate limit on?" }),
    });
    const body = await r.json().catch(() => null);
    return { status: r.status, retry_after_s: body?.detail?.retry_after_s ?? null };
  }, API_URL);

export async function runPhase(context, phase, args) {
  const { page, seen } = await open(context);
  if (phase === "ask") return { ...(await askThePage(page, args)), ...seen };
  if (phase !== "limit") throw new Error(`unknown phase ${phase}`);
  const probes = [];
  for (let i = 0; i < args.requests; i += 1) probes.push(await probe(page));
  const asked = await askThePage(page, args); // while the address is over its limit
  const wait = probes.at(-1).retry_after_s ?? 60;
  await page.waitForTimeout((wait + 1) * 1000);
  return { probes, asked, after_wait: await probe(page), console: seen.console };
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [phase, args] = process.argv.slice(2);
  const browser = await chromium.launch();
  try {
    console.log(JSON.stringify(await runPhase(await browser.newContext(), phase, JSON.parse(args))));
  } finally {
    await browser.close();
  }
}
