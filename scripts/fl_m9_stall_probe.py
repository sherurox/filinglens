"""Why did the second question of both live Ask checks stall for 60 s? (FL-M9 T15)

Both stalls (bench/ask_live_check_run1.json, _run2.json) were the second question, sent right after
the first, and both were the Comcast question. Three explanations are separated here by a 2 x 2
design on the deployed API: pairs of /answer calls where the second follows at once or after
--slow-gap-s seconds, in both question orders.
- follows the short gap: the API's own HTTP connection to Gemini is the suspect (httpx keeps an
  idle connection for 5 s; a second call within that time reuses it);
- follows the question: the content is the suspect;
- spread over all cells: Gemini's free tier stalls at random.
Decision, fixed before the run: "gap" if at least 6 of the 8 quick second calls stall and at most 1
of the 8 slow ones; "question" if at least 12 of the 16 calls of one question stall and at most 2 of
the other; otherwise "not explained by either".

16 pairs = 32 Gemini calls, counted by the API's daily cap (100). The order is shuffled with a fixed
seed, and pairs are at least --rest-s apart (5 answers a minute per address, and no connection is
left open from the pair before).

    uv run python scripts/fl_m9_stall_probe.py --url https://<service>.onrender.com
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

OUT = Path("bench/ask_stall_probe.json")
QUESTIONS = {
    "CVS": "What risks does the company describe about drug pricing and reimbursement?",
    "CMCSA": "How does competition from streaming services affect the business?",
}
STALL_S = 55.0  # the API ends a Gemini attempt at 60 s; the slowest success so far took 6.32 s


def call(client: httpx.Client, ticker: str) -> dict:
    started = time.monotonic()
    body = {"ticker": ticker, "question": QUESTIONS[ticker]}
    try:
        r = client.post("/answer", json=body, headers={"X-User": "stall-probe"})
        status = r.status_code
        detail = r.json().get("detail") if status != 200 else None
        error = detail.get("error", "")[:80] if isinstance(detail, dict) else detail
    except httpx.HTTPError as failure:
        status, error = "failed", type(failure).__name__
    seconds = round(time.monotonic() - started, 2)
    return {"ticker": ticker, "status": status, "s": seconds, "error": error}


def stalled(c: dict) -> bool:
    return c["s"] >= STALL_S


def decide(pairs: list[dict]) -> dict:
    second = {g: [p["second"] for p in pairs if p["gap"] == g] for g in ("quick", "slow")}
    stalls = {f"second_{g}": sum(map(stalled, calls)) for g, calls in second.items()}
    stalls["first"] = sum(stalled(p["first"]) for p in pairs)
    calls = [c for p in pairs for c in (p["first"], p["second"])]
    asked = {t: sum(stalled(c) for c in calls if c["ticker"] == t) for t in QUESTIONS}
    low, high = sorted(asked.values())
    if stalls["second_quick"] >= 6 and stalls["second_slow"] <= 1:
        verdict = "gap"
    elif high >= 12 and low <= 2:
        verdict = "question"
    else:
        verdict = "not explained by either"
    return {"stalls": stalls, "stalls_by_question": asked, "verdict": verdict}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True)
    parser.add_argument("--slow-gap-s", type=float, default=10.0)
    parser.add_argument("--rest-s", type=float, default=30.0)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    cells = [(g, a, b) for g in ("quick", "slow") for a, b in (("CVS", "CMCSA"), ("CMCSA", "CVS"))]
    plan = cells * args.repeats
    random.Random(20261222).shuffle(plan)
    pairs = []
    with httpx.Client(base_url=args.url.rstrip("/"), timeout=120.0) as client:
        while True:  # wake the service first: a cold start would look like a slow answer
            try:
                if client.get("/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(3)
        for i, (gap, a, b) in enumerate(plan, start=1):
            first = call(client, a)
            if gap == "slow":
                time.sleep(args.slow_gap_s)
            pairs.append({"gap": gap, "first": first, "second": call(client, b)})
            shown = " -> ".join(
                f"{c['ticker']} {c['status']} {c['s']} s" for c in (first, pairs[-1]["second"])
            )
            print(f"{i}/{len(plan)} {gap}: {shown}", flush=True)
            time.sleep(args.rest_s)
    out = {
        "command": f"python scripts/fl_m9_stall_probe.py --url {args.url}",
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "slow_gap_s": args.slow_gap_s,
        "rest_s": args.rest_s,
        **decide(pairs),
        "pairs": pairs,
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("stalls", "stalls_by_question", "verdict")}, indent=2))


if __name__ == "__main__":
    main()
