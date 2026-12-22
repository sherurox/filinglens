"""Recorded answers for the site's Ask page (FL-M9 T13, spec M9.3).

The page calls the live API and falls back to these when it is asleep for too long, down or out of
quota. They come from the same route (POST /answer) of the deployed service, so a fallback shows
what the live system said, not a different system or a hand-written sample. The ten questions are
fixed below and every answer is kept as it came, including "the excerpts don't say". One of the
ten asks for a figure that Item 1A doesn't hold, to show that case.

Also records GET /companies: the page needs the list of companies it can ask about while the API
is down.

At most one retry, on a 502 (the model call failed); any other status stops the run and nothing is
written. Requests are spaced to stay under the API's 5 answers a minute. Gemini calls: 10, at most
20, counted by the API's daily cap (100).

    uv run python -m filinglens.app.record_ask --url https://<service>.onrender.com
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

OUT = Path("site/src/data/ask_recorded.json")
SPACING_S = 13.0  # 5 a minute per address
WAKE_TIMEOUT_S = 240.0
QUESTIONS = (
    ("MSFT", "What cybersecurity risks does the company describe?"),
    ("CRWD", "What risks does the company see in artificial intelligence?"),
    ("JPM", "How could changes in interest rates affect results?"),
    ("WMT", "How do tariffs and trade policy affect the business?"),
    ("MCD", "What risks come from relying on franchisees?"),
    ("PFE", "What happens when a product loses patent protection?"),
    ("LMT", "How dependent is the company on U.S. government contracts?"),
    ("DAL", "How do fuel prices affect the company?"),
    ("FCX", "How do copper prices affect the company?"),
    ("DELL", "What was the company's revenue last year?"),
)


def wake(client, sleep: Callable[[float], None], clock: Callable[[], float]) -> None:
    import httpx

    started = clock()
    while clock() - started < WAKE_TIMEOUT_S:
        try:
            if client.get("/health").status_code == 200:
                return
        except httpx.HTTPError:
            pass  # asleep: Render's proxy may refuse or time out while the instance starts
        sleep(3)
    raise SystemExit(f"/health didn't answer within {WAKE_TIMEOUT_S:.0f} s: nothing written")


def one_answer(client, ticker: str, question: str, sleep: Callable[[float], None]) -> dict:
    body = {"ticker": ticker, "question": question}
    r = client.post("/answer", json=body, headers={"X-User": "site-recording"})
    if r.status_code == 502:
        sleep(SPACING_S)
        r = client.post("/answer", json=body, headers={"X-User": "site-recording"})
    if r.status_code != 200:
        raise SystemExit(f"{ticker}: HTTP {r.status_code}: nothing written. {r.text[:200]}")
    got = r.json()
    return {
        "ticker": got["ticker"],
        "question": got["question"],
        "answer": got["answer"],
        "model": got["model"],
        "citations": [
            {k: c[k] for k in ("n", "fiscal_year", "heading", "filing_url")}
            for c in got["citations"]
        ],
    }


def record(
    client,
    questions=QUESTIONS,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict:
    wake(client, sleep, clock)
    companies = client.get("/companies")
    companies.raise_for_status()
    listed = [{"ticker": c["ticker"], "sector": c["sector"]} for c in companies.json()["companies"]]
    missing = {t for t, _ in questions} - {c["ticker"] for c in listed}
    if missing:  # before any Gemini call
        raise SystemExit(f"not in the API's database: {sorted(missing)}: nothing written")
    answers = []
    for i, (ticker, question) in enumerate(questions):
        if i:
            sleep(SPACING_S)
        answers.append(one_answer(client, ticker, question, sleep))
        print(f"{ticker}: {len(answers[-1]['citations'])} citations", flush=True)
    return {"companies": sorted(listed, key=lambda c: c["ticker"]), "answers": answers}


def main(argv: list[str] | None = None) -> None:
    import httpx

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if not args.url.startswith("https://"):
        raise SystemExit("--url must be the https:// service URL")
    if OUT.exists() and not args.overwrite:
        raise SystemExit(f"{OUT} exists: pass --overwrite to record all ten again")
    with httpx.Client(base_url=args.url.rstrip("/"), timeout=120.0) as client:
        result = record(client)
    doc = {
        "ask_version": 1,
        "api": args.url.rstrip("/"),
        "recorded_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **result,
    }
    OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    print(f"{OUT}: {len(doc['answers'])} answers, {len(doc['companies'])} companies")


if __name__ == "__main__":
    main()
