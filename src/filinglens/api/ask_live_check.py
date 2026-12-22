"""Live check of the Ask page: the published site against the deployed API (FL-M9 T15, spec M9 D2).

A real browser (site/scripts/ask-live.mjs, Playwright) opens the Ask page on GitHub Pages, so CORS,
the page's code and the API are tested together. In order:
1. idle: no request for --idle-s seconds (default 1020 = 17 min, past Render's 15-minute
   spin-down), then one question: the page must wake the service and show a live answer;
2. warm: a second question while the service is up;
3. rate limit: 7 requests in a row for a ticker that doesn't exist (they spend the per-address
   allowance of 5 a minute, end in 404 and never reach Gemini), then a question through the page:
   it must be refused (429) and fall back to the recorded answer; after the wait the API gave, a
   request passes again;
4. daily cap: today's count in Neon is set to the cap, one question must be refused (503) and
   fall back, and the count is put back (in a `finally`). For those few seconds real visitors get
   recorded answers too. If the process is killed in between, live answers stay off until midnight
   Pacific time, when the next day's count starts at 0.
The counter is read around the phases: exactly 2 Gemini calls in all, 0 from phases 3 and 4.
Another visitor's question during the run would add to it and fail that check: run it again.

Writes bench/ask_live_check.json. Needs `npx playwright install chromium` in site/ (T14).

    set -a; source .env; set +a
    DATABASE_URL="$NEON_DATABASE_URL" uv run --group api python -m filinglens.api.ask_live_check
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from filinglens.api.quota import USED, pacific_day

OUT = Path("bench/ask_live_check.json")
SITE = Path("site")
CAP = 100  # GEMINI_DAILY_CAP on Render
PER_MIN = 5  # RATE_ANSWER_PER_MIN on Render
WINDOW_S = 65.0  # the per-address window (60 s) and a margin
COLD_S = 5.0  # an awake service answers /health well under this (0.14 s in bench/render_check.json)
QUESTIONS = (
    ("CVS", "What risks does the company describe about drug pricing and reimbursement?"),
    ("CMCSA", "How does competition from streaming services affect the business?"),
)
RECORDED = ("DAL", "How do fuel prices affect the company?")  # in site/src/data/ask_recorded.json
FILINGS = "https://www.sec.gov/Archives/edgar/data/"
SHIFT = "UPDATE api.gemini_daily SET used = used + %(by)s WHERE day = %(day)s RETURNING used"


class NeonCounter:
    """Today's row of api.gemini_daily; a new connection per call (Neon suspends when idle)."""

    def __init__(self, url: str, day: str) -> None:
        self.url, self.day = url, day

    def _one(self, sql: str, **params) -> int | None:
        import psycopg

        with psycopg.connect(self.url, autocommit=True) as con:
            row = con.execute(sql, {"day": self.day, **params}).fetchone()
        return None if row is None else int(row[0])

    def used(self) -> int:
        return self._one(USED) or 0

    def shift(self, by: int) -> int:
        """Add `by` to the count, so answers counted by visitors in the meantime are kept."""
        after = self._one(SHIFT, by=by)
        if after is None:
            raise SystemExit(f"no counter row for {self.day}: nothing changed")
        return after


def browser(phase: str, args: dict) -> dict:
    """One phase in a real browser; the script prints its result as the last line."""
    done = subprocess.run(
        ["node", "scripts/ask-live.mjs", phase, json.dumps(args)],
        cwd=SITE,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if done.returncode != 0:
        raise SystemExit(f"browser phase {phase} failed:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def answer_statuses(phase: dict) -> list:
    return [c["status"] for c in phase["calls"] if c["path"] == "/answer"]


def judge(out: dict) -> dict[str, bool]:
    cold, warm, limit, cap, n = (out[k] for k in ("cold", "warm", "limit", "cap", "counter"))
    probes = [p["status"] for p in limit["probes"]]
    waits = [p["retry_after_s"] for p in limit["probes"] if p["status"] == 429]

    def live(phase: dict) -> bool:
        links = phase["citation_links"]
        cited = len(links) > 0 and all(u.startswith(FILINGS) for u in links)
        return phase["outcome"] == "live" and cited and answer_statuses(phase) == [200]

    return {
        "cold_live_answer": live(cold),
        "cold_was_asleep": (cold["ready_s"] or 0) > COLD_S,
        "cold_waking_message": cold["waking_message_shown"],
        "warm_live_answer": live(warm),
        "limit_5_a_minute": probes == [404] * PER_MIN + [429] * (len(probes) - PER_MIN)
        and len(probes) > PER_MIN,
        "limit_gives_the_wait": bool(waits) and all(1 <= (w or 0) <= 60 for w in waits),
        "limit_page_falls_back": limit["asked"]["reason"] == "too_many"
        and limit["asked"]["recorded_shown"],
        "limit_ends_after_the_wait": limit["after_wait"]["status"] == 404,
        "cap_page_falls_back": cap["reason"] == "daily_limit"
        and cap["recorded_shown"]
        and answer_statuses(cap) == [503],
        "counter_live_2": n["after_live"] - n["before"] == 2,
        "counter_limit_0": n["after_limit"] == n["after_live"],
        "counter_restored": n["after_restore"] == n["after_limit"],
        "console_clean": not any(p["console"] for p in (cold, warm, limit, cap)),
    }


def run(
    counter,
    phase: Callable[[str, dict], dict],
    idle_s: float,
    sleep: Callable[[float], None] = time.sleep,
    say: Callable[[str], None] = lambda text: print(text, flush=True),
) -> dict:
    def ask(ticker: str, question: str) -> dict:
        return phase("ask", {"ticker": ticker, "question": question})

    recorded = {"ticker": RECORDED[0], "question": RECORDED[1]}
    n = {"before": counter.used()}  # before the idle time: it wakes Neon, which must sleep too
    if n["before"] + len(QUESTIONS) > CAP:
        raise SystemExit(f"{n['before']} of {CAP} answers used today: run it tomorrow")
    say(f"idle for {idle_s / 60:.0f} min: don't open the Ask page or call the API")
    sleep(idle_s)
    say("cold: waking the service through the page")
    out: dict[str, Any] = {"idle_s": idle_s, "cold": ask(*QUESTIONS[0])}
    say("warm")
    out["warm"] = ask(*QUESTIONS[1])
    n["after_live"] = counter.used()
    sleep(WINDOW_S)
    say("rate limit")
    out["limit"] = phase("limit", {**recorded, "requests": PER_MIN + 2})
    n["after_limit"] = counter.used()
    sleep(WINDOW_S)
    say("daily cap: the count is raised for a few seconds")
    by = CAP - n["after_limit"]
    n["raised_to"] = counter.shift(by)
    try:
        out["cap"] = phase("ask", recorded)
    finally:
        n["after_restore"] = counter.shift(-by)
        say(f"count back to {n['after_restore']}")
    out["counter"] = n
    out["checks"] = judge(out)
    out["all_ok"] = all(out["checks"].values())
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--idle-s", type=float, default=1020.0)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    url = os.environ.get("DATABASE_URL", "")
    if ".neon.tech" not in url:  # the deployed API's counter, not the local database's
        raise SystemExit('set DATABASE_URL="$NEON_DATABASE_URL"')
    started = datetime.now(UTC)
    day = pacific_day()
    result = run(NeonCounter(url, day), browser, args.idle_s)
    if pacific_day() != day:
        raise SystemExit("the Pacific day changed during the run: nothing written, run it again")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    record = {
        "command": " ".join(["python -m filinglens.api.ask_live_check", *map(shlex.quote, argv)]),
        "commit": commit.stdout.strip(),
        "started_utc": started.isoformat(timespec="seconds"),
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **result,
    }
    OUT.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    shown = ("cold", "warm")
    print(json.dumps({k: {t: record[k][t] for t in ("ready_s", "answer_s")} for k in shown}))
    print(json.dumps({k: record[k] for k in ("counter", "checks", "all_ok")}, indent=2))
    sys.exit(0 if result["all_ok"] else 1)


if __name__ == "__main__":
    main()
