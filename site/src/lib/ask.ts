/**
 * One question to the live API (FL-M9 T13), as a value: a live answer, or why there is none.
 *
 * The API sleeps after 15 idle minutes and takes about a minute to start. While it starts, the
 * host's proxy answers without CORS headers, which a browser reports as a network error. So the
 * client first polls GET /health, which is free to repeat, and sends POST /answer once the
 * service is up. The POST is never repeated: each one can spend part of the daily quota.
 */

export const API_URL = "https://filinglens-api-832c.onrender.com";
export const QUESTION_MIN = 3;
export const QUESTION_MAX = 500;

export interface Citation {
  n: number;
  fiscal_year: number;
  heading: string | null;
  filing_url: string;
}

export interface Answer {
  ticker: string;
  question: string;
  answer: string;
  model: string;
  citations: Citation[];
}

export type Reason = "asleep" | "too_many" | "daily_limit" | "failed" | "stopped";
export type Outcome =
  | { kind: "live"; answer: Answer }
  | { kind: "none"; reason: Reason; retryAfterS: number | null };
export type Phase = "waking" | "answering";

export interface Options {
  api?: string;
  fetch?: typeof fetch;
  sleep?: (ms: number) => Promise<void>;
  now?: () => number;
  signal?: AbortSignal;
  onPhase?: (phase: Phase) => void;
  /** Render says about a minute; twice that before giving up. */
  wakeTimeoutMs?: number;
  answerTimeoutMs?: number;
}

const HEALTH_TIMEOUT_MS = 15_000;
/**
 * The free model answers in a few seconds or stalls until the API's own 60 s limit: of 20 calls
 * logged on 22 Dec 2026, 16 succeeded, all within 6.4 s, and 2 timed out. Waiting longer than
 * this only delays the recorded answer.
 */
const ANSWER_TIMEOUT_MS = 20_000;
const POLL_MS = 3_000;

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null;

/** Only links to SEC filings are shown, whatever a response contains. */
export function isFilingUrl(url: unknown): url is string {
  return typeof url === "string" && url.startsWith("https://www.sec.gov/Archives/edgar/data/");
}

/** The response as an Answer, or null if it doesn't have the expected shape. */
export function parseAnswer(body: unknown): Answer | null {
  if (!isRecord(body) || !Array.isArray(body.citations)) return null;
  const { ticker, question, answer, model } = body;
  if (typeof ticker !== "string" || typeof question !== "string") return null;
  if (typeof answer !== "string" || answer.trim() === "" || typeof model !== "string") return null;
  const citations: Citation[] = [];
  for (const c of body.citations as unknown[]) {
    if (!isRecord(c) || typeof c.n !== "number" || typeof c.fiscal_year !== "number" || !isFilingUrl(c.filing_url)) return null;
    citations.push({ n: c.n, fiscal_year: c.fiscal_year, heading: typeof c.heading === "string" ? c.heading : null, filing_url: c.filing_url });
  }
  citations.sort((a, b) => a.n - b.n); // the API lists them in the order the answer cites them
  return { ticker, question, answer, model, citations };
}

/** Why a refused request was refused. The body carries the wait: browsers hide Retry-After here. */
export function refusal(status: number, body: unknown): { reason: Reason; retryAfterS: number | null } {
  const detail = isRecord(body) && isRecord(body.detail) ? body.detail : {};
  const wait = typeof detail.retry_after_s === "number" ? detail.retry_after_s : null;
  // The per-address limit is a 429 with a wait; a 429 without one is the model's own free quota.
  if (status === 429) return { reason: wait === null ? "daily_limit" : "too_many", retryAfterS: wait };
  if (status === 503 && wait !== null) return { reason: "daily_limit", retryAfterS: wait };
  return { reason: "failed", retryAfterS: null };
}

/** The caller's stop signal or a time limit, whichever comes first. */
function limited(ms: number, signal?: AbortSignal): AbortSignal {
  return AbortSignal.any([AbortSignal.timeout(ms), ...(signal ? [signal] : [])]);
}

export async function ask(ticker: string, question: string, options: Options = {}): Promise<Outcome> {
  const {
    api = API_URL,
    fetch: send = fetch,
    sleep = (ms) => new Promise((done) => setTimeout(done, ms)),
    now = () => performance.now(),
    signal,
    onPhase = () => {},
    wakeTimeoutMs = 120_000,
    answerTimeoutMs = ANSWER_TIMEOUT_MS,
  } = options;
  const none = (reason: Reason, retryAfterS: number | null = null): Outcome => ({
    kind: "none",
    reason: signal?.aborted ? "stopped" : reason,
    retryAfterS,
  });

  const stopped = new Promise<void>((done) => signal?.addEventListener("abort", () => done(), { once: true }));

  onPhase("waking");
  const started = now();
  for (;;) {
    try {
      if ((await send(`${api}/health`, { signal: limited(HEALTH_TIMEOUT_MS, signal) })).ok) break;
    } catch {
      // Not up yet, or stopped: checked below.
    }
    if (signal?.aborted || now() - started >= wakeTimeoutMs) return none("asleep");
    await Promise.race([sleep(POLL_MS), stopped]);
    if (signal?.aborted) return none("stopped");
  }

  onPhase("answering");
  try {
    const response = await send(`${api}/answer`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-user": "site" },
      body: JSON.stringify({ ticker, question }),
      signal: limited(answerTimeoutMs, signal),
    });
    const body: unknown = await response.json().catch(() => null);
    if (!response.ok) {
      const { reason, retryAfterS } = refusal(response.status, body);
      return none(reason, retryAfterS);
    }
    const answer = parseAnswer(body);
    return answer ? { kind: "live", answer } : none("failed");
  } catch {
    return none("failed");
  }
}

const plain = (s: string) => s.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();

/** The recorded answer to this exact question (case and punctuation aside), if there is one. */
export function recordedFor<T extends { ticker: string; question: string }>(recorded: T[], ticker: string, question: string): T | null {
  return recorded.find((r) => r.ticker === ticker && plain(r.question) === plain(question)) ?? null;
}
