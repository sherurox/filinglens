// The Ask page's request logic against a fake API and a fake clock (FL-M9 T13).
// Run: npm test (Node's own test runner; Node 22.18+ reads the TypeScript file directly).
import assert from "node:assert/strict";
import { test } from "node:test";
import { ask, isFilingUrl, parseAnswer, recordedFor, refusal } from "../src/lib/ask.ts";

const URL_OK = "https://www.sec.gov/Archives/edgar/data/1/2/3-index.htm";
const ANSWER = {
  ticker: "MSFT",
  question: "Q?",
  answer: "Because [1].",
  model: "m",
  citations: [{ n: 1, fiscal_year: 2024, heading: "Risk", filing_url: URL_OK, score: 0.5 }],
};

/** A fake API: `health` and `answer` are functions of the call number that return a Response or throw. */
function fake({ health = () => Response.json({}), answer = () => Response.json(ANSWER) } = {}) {
  const calls = { health: 0, answer: 0 };
  const phases = [];
  let clock = 0;
  const options = {
    api: "https://api",
    now: () => clock,
    sleep: async (ms) => void (clock += ms),
    onPhase: (p) => phases.push(p),
    fetch: async (url, init) => {
      const kind = url.endsWith("/health") ? "health" : "answer";
      calls[kind] += 1;
      if (kind === "answer") calls.init = init;
      return (kind === "health" ? health : answer)(calls[kind]);
    },
  };
  return { calls, phases, options };
}
const refused = (status, detail) => () => Response.json({ detail }, { status });

test("a live answer keeps its citations and sends one POST", async () => {
  const f = fake();
  const out = await ask("MSFT", "Q?", f.options);
  assert.equal(out.kind, "live");
  assert.deepEqual(out.answer.citations, [{ n: 1, fiscal_year: 2024, heading: "Risk", filing_url: URL_OK }]);
  assert.deepEqual(JSON.parse(f.calls.init.body), { ticker: "MSFT", question: "Q?" });
  assert.deepEqual(f.phases, ["waking", "answering"]);
  assert.equal(f.calls.answer, 1);
});

test("polls while the service starts: network errors and 502s, then up", async () => {
  const f = fake({
    health: (n) => {
      if (n <= 2) throw new TypeError("Failed to fetch");
      return new Response("", { status: n === 3 ? 502 : 200 });
    },
  });
  assert.equal((await ask("MSFT", "Q?", f.options)).kind, "live");
  assert.deepEqual([f.calls.health, f.calls.answer], [4, 1]);
});

test("gives up after the wake limit without sending the question", async () => {
  const f = fake({ health: () => { throw new TypeError("Failed to fetch"); } });
  assert.deepEqual(await ask("MSFT", "Q?", f.options), { kind: "none", reason: "asleep", retryAfterS: null });
  assert.equal(f.calls.answer, 0);
  assert.equal(f.calls.health, 41); // every 3 s for 120 s, and the first
});

test("a failed POST is not repeated", async () => {
  for (const answer of [() => { throw new TypeError("Failed to fetch"); }, refused(502, { error: "x" }), () => new Response("<html>")]) {
    const f = fake({ answer });
    assert.equal((await ask("MSFT", "Q?", f.options)).reason, "failed");
    assert.equal(f.calls.answer, 1);
  }
});

test("a stalled model is given up on at the time limit, without a second POST", async () => {
  const f = fake();
  const send = f.options.fetch;
  const stall = (url, init) =>
    url.endsWith("/health") ? send(url, init) : (send(url, init), new Promise((_, no) => init.signal.addEventListener("abort", () => no(init.signal.reason))));
  // Node lets the process end while only an AbortSignal timer is pending, so hold it open.
  const hold = setTimeout(() => {}, 5000);
  const out = await ask("MSFT", "Q?", { ...f.options, fetch: stall, answerTimeoutMs: 20 });
  clearTimeout(hold);
  assert.deepEqual(out, { kind: "none", reason: "failed", retryAfterS: null });
  assert.equal(f.calls.answer, 1);
});

test("limits are told apart, with the wait from the body", () => {
  assert.deepEqual(refusal(429, { detail: { error: "x", retry_after_s: 40 } }), { reason: "too_many", retryAfterS: 40 });
  assert.deepEqual(refusal(503, { detail: { error: "x", retry_after_s: 3600, hits: [] } }), { reason: "daily_limit", retryAfterS: 3600 });
  assert.equal(refusal(429, { detail: { error: "quota: used up", hits: [] } }).reason, "daily_limit");
  assert.equal(refusal(503, { detail: { error: "answer cap unavailable", hits: [] } }).reason, "failed");
  assert.equal(refusal(422, { detail: [{ msg: "too long" }] }).reason, "failed");
  assert.equal(refusal(500, null).reason, "failed");
});

test("stopping while the service starts ends the wait", async () => {
  const stop = new AbortController();
  const f = fake({ health: (n) => { if (n === 2) stop.abort(); throw new TypeError("Failed to fetch"); } });
  assert.equal((await ask("MSFT", "Q?", { ...f.options, signal: stop.signal })).reason, "stopped");
  assert.deepEqual([f.calls.health, f.calls.answer], [2, 0]);
});

test("stopping between two polls doesn't wait for the next one", async () => {
  const stop = new AbortController();
  const f = fake({ health: () => { throw new TypeError("Failed to fetch"); } });
  const never = () => new Promise(() => setTimeout(() => stop.abort(), 5));
  assert.equal((await ask("MSFT", "Q?", { ...f.options, sleep: never, signal: stop.signal })).reason, "stopped");
});

test("a response of the wrong shape or with a foreign link isn't shown as an answer", () => {
  assert.equal(parseAnswer({ ...ANSWER, answer: " " }), null);
  assert.equal(parseAnswer({ ...ANSWER, citations: undefined }), null);
  assert.equal(parseAnswer({ ...ANSWER, citations: [{ n: 1, fiscal_year: 2024, filing_url: "javascript:alert(1)" }] }), null);
  assert.equal(isFilingUrl("https://www.sec.gov.example.com/Archives/edgar/data/"), false);
});

test("sources are listed by number, whatever order the API sends", () => {
  const cite = (n) => ({ n, fiscal_year: 2020 + n, heading: null, filing_url: URL_OK });
  assert.deepEqual(parseAnswer({ ...ANSWER, citations: [cite(5), cite(1), cite(3)] }).citations.map((c) => c.n), [1, 3, 5]);
});

test("a recorded answer is used only for the same company and question", () => {
  const rows = [{ ticker: "DAL", question: "How do fuel prices affect the company?" }];
  assert.equal(recordedFor(rows, "DAL", " how do fuel prices affect the company "), rows[0]);
  assert.equal(recordedFor(rows, "MSFT", rows[0].question), null);
  assert.equal(recordedFor(rows, "DAL", "How do fares affect the company?"), null);
});
