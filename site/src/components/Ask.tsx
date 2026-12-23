import { createElement, useEffect, useRef, useState } from "react";
import { ask, QUESTION_MAX, QUESTION_MIN, recordedFor, type Answer, type Outcome, type Phase, type Reason } from "../lib/ask";
import { paragraphs } from "../lib/citations";

interface Props {
  sectors: { label: string; companies: { ticker: string; name: string }[] }[];
  recorded: Answer[];
  /** "December 22, 2026" */
  recordedOn: string;
  /** Risk paragraphs of each company by fiscal year, for the moving picture. */
  search: { years: number[]; paragraphs: Record<string, number[]> };
}

type State = { step: "idle" } | { step: Phase } | { step: "done"; outcome: Outcome; ticker: string; question: string };

function why(reason: Reason, retryAfterS: number | null): string {
  switch (reason) {
    case "asleep":
      return "The live service didn't start in time.";
    case "too_many":
      return `That's more questions than the live service takes from one address. Try again in ${retryAfterS} seconds.`;
    case "daily_limit":
      return "The live service has used up its free answers for now. The daily limit resets at midnight Pacific time.";
    case "stopped":
      return "Stopped.";
    case "failed":
      return "The live service couldn't answer this time. The free language model behind it is sometimes too busy; asking again often works.";
  }
}

/** Ask a question about one company: live if the API answers, otherwise a recorded answer. */
export default function Ask({ sectors, recorded, recordedOn, search }: Props) {
  const [ticker, setTicker] = useState(recorded[0].ticker);
  const [question, setQuestion] = useState("");
  const [state, setState] = useState<State>({ step: "idle" });
  const [seconds, setSeconds] = useState(0);
  const running = useRef<AbortController | null>(null);
  const busy = state.step === "waking" || state.step === "answering";

  useEffect(() => {
    if (!busy) return;
    setSeconds(0);
    const timer = setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => clearInterval(timer);
  }, [busy]);
  useEffect(() => () => running.current?.abort(), []);
  useEffect(() => void import("../lib/motion/search"), []); // defines the custom element, in the browser only

  async function submit(event: { preventDefault(): void }) {
    event.preventDefault();
    const text = question.trim();
    if (busy || text.length < QUESTION_MIN) return;
    const controller = new AbortController();
    running.current = controller;
    const outcome = await ask(ticker, text, { signal: controller.signal, onPhase: (step) => setState({ step }) });
    setState({ step: "done", outcome, ticker, question: text });
  }

  const outcome = state.step === "done" ? state.outcome : null;
  const match = state.step === "done" && outcome?.kind === "none" ? recordedFor(recorded, state.ticker, state.question) : null;

  const shown = outcome?.kind === "live" ? outcome.answer : match;
  // The picture is a custom element: it reads these attributes and draws; React only sets them.
  const picture = createElement(
    "passage-search",
    {
      class: "motion night",
      "data-testid": "ask-search",
      "data-step": state.step,
      "data-ticker": shown && shown.ticker === ticker ? shown.ticker : ticker,
      "data-sources": shown && shown.ticker === ticker ? shown.citations.map((c) => `${c.n}:${c.fiscal_year}`).join(",") : "",
    },
    <canvas key="canvas" aria-hidden="true" />,
    <div key="row" className="motion__row">
      <button type="button" className="motion__play">Pause</button>
      <p className="motion__text" style={{ flex: "1 1 12rem" }} />
    </div>,
    <script key="data" type="application/json" dangerouslySetInnerHTML={{ __html: JSON.stringify(search) }} />,
  );

  return (
    <div className="ask" data-testid="ask" data-step={state.step}>
      <div className="ask__top">
      <form onSubmit={submit}>
        <label>
          <span>Company</span>
          <select value={ticker} onChange={(e) => setTicker(e.target.value)} disabled={busy} data-testid="ask-company">
            {sectors.map((s) => (
              <optgroup key={s.label} label={s.label}>
                {s.companies.map((c) => (
                  <option key={c.ticker} value={c.ticker}>
                    {c.ticker}: {c.name}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
        <label>
          <span>Question about its risk factors</span>
          <textarea
            rows={3}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            minLength={QUESTION_MIN}
            maxLength={QUESTION_MAX}
            required
            readOnly={busy}
            placeholder="e.g. How do fuel prices affect the company?"
            data-testid="ask-question"
          />
        </label>
        <div className="ask__actions">
          <button type="submit" disabled={busy} data-testid="ask-submit">
            Ask
          </button>
          {busy && (
            <button type="button" className="ask__secondary" onClick={() => running.current?.abort()} data-testid="ask-stop">
              Stop
            </button>
          )}
        </div>
      </form>
      {picture}
      </div>

      <div aria-live="polite" data-testid="ask-status">
        {state.step === "waking" && (
          <p>
            {seconds < 3
              ? "Contacting the live service…"
              : "Waking the live service. It sleeps when nobody uses it, and starting takes about a minute."}
          </p>
        )}
        {state.step === "answering" && <p>Reading the filings…</p>}
        {outcome?.kind === "none" && (
          <p data-testid="ask-fallback" data-reason={outcome.reason}>
            {why(outcome.reason, outcome.retryAfterS)}{" "}
            {match ? "Here is the recorded answer to this question." : "There is no recorded answer to this question; the recorded ones are below."}
          </p>
        )}
      </div>
      {busy && seconds >= 3 && <p className="ask__clock">{seconds} s</p>}

      {outcome?.kind === "live" && <AnswerCard answer={outcome.answer} id="live" label="Live answer" />}
      {match && <AnswerCard answer={match} id="fallback" label={`Recorded answer, ${recordedOn}`} />}

      <h2 id="recorded">Recorded answers</h2>
      <p>
        Ten questions the live service answered on {recordedOn}, kept exactly as they came. One asks for a figure that risk
        factors don't contain.
      </p>
      {recorded.map((a) => (
        <details key={a.ticker + a.question} data-testid="recorded-answer">
          <summary>
            {a.ticker}: {a.question}
          </summary>
          <AnswerCard answer={a} id={`recorded-${a.ticker}`} label={`Recorded answer, ${recordedOn}`} />
          <button
            type="button"
            className="ask__secondary"
            disabled={busy}
            onClick={() => {
              setTicker(a.ticker);
              setQuestion(a.question);
              document.querySelector<HTMLElement>("[data-testid=ask-question]")?.focus();
            }}
          >
            Put this question in the form
          </button>
        </details>
      ))}
    </div>
  );
}

function AnswerCard({ answer, id, label }: { answer: Answer; id: string; label: string }) {
  const cited = new Set(answer.citations.map((c) => String(c.n)));
  return (
    <article className="ask__answer" data-testid={`ask-answer-${id}`}>
      <p className="ask__label">
        {label} · {answer.ticker} · {answer.model}
      </p>
      {paragraphs(answer.answer).map((parts, i) => (
        <p key={i}>
          {parts.map((x, j) =>
            "text" in x ? (
              x.text
            ) : cited.has(x.tag) ? (
              <a key={j} href={`#${id}-${x.tag}`}>
                [{x.tag}]
              </a>
            ) : (
              `[${x.tag}]`
            ),
          )}
        </p>
      ))}
      {answer.citations.length > 0 && (
        <ul>
          {answer.citations.map((c) => (
            <li key={c.n} id={`${id}-${c.n}`}>
              [{c.n}]{" "}
              <a href={c.filing_url} rel="noopener">
                FY{c.fiscal_year} 10-K
              </a>
              {c.heading && `: ${c.heading}`}
            </li>
          ))}
        </ul>
      )}
    </article>
  );
}
