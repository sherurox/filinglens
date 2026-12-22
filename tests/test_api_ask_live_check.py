"""The live Ask check's order, counter handling and verdicts, with a fake browser (FL-M9 T15)."""

import json
from pathlib import Path

import pytest

from filinglens.api.ask_live_check import CAP, RECORDED, run

LINK = "https://www.sec.gov/Archives/edgar/data/1/2/3-index.htm"


class Counter:
    def __init__(self, used=3):
        self.n = used

    def used(self):
        return self.n

    def shift(self, by):
        self.n += by
        return self.n


def asked(outcome, reason=None, status=200, ready=0.2):
    live = outcome == "live"
    return {
        "outcome": outcome,
        "reason": reason,
        "recorded_shown": not live,
        "waking_message_shown": ready > 3,
        "ready_s": ready,
        "citation_links": [LINK] if live else [],
        "calls": [
            {"method": "GET", "path": "/health", "status": 200},
            {"method": "POST", "path": "/answer", "status": status},
        ],
        "console": [],
    }


def site(counter, **change):
    """A stand-in for the browser and the API behind it; `change` breaks one behaviour."""
    state = {"asks": 0}

    def phase(name, args):
        if name == "limit":
            allowed = change.get("allowed", 5)
            statuses = [404] * allowed + [429] * (args["requests"] - allowed)
            if change.get("probes_cost"):
                counter.n += 5
            return {
                "probes": [
                    {"status": s, "retry_after_s": 58 if s == 429 else None} for s in statuses
                ],
                "asked": asked("fallback", "too_many", 429),
                "after_wait": {"status": change.get("after_wait", 404), "retry_after_s": None},
                "console": [],
            }
        if counter.n >= CAP and not change.get("cap_ignored"):
            if change.get("crash"):
                raise RuntimeError("browser crashed")
            return asked("fallback", "daily_limit", 503)
        counter.n += 1
        state["asks"] += 1
        cold = state["asks"] == 1 and not change.get("never_slept")
        out = asked("live", ready=48.0 if cold else 0.2)
        return out | ({"console": ["boom"]} if change.get("noisy") else {})

    return phase


def check(used=3, **change):
    counter, slept = Counter(used), []
    out = run(counter, site(counter, **change), 1020, slept.append, lambda text: None)
    return out, counter, slept


def failed(out):
    return {k for k, ok in out["checks"].items() if not ok}


def test_a_healthy_service_passes_and_the_count_is_put_back():
    out, counter, slept = check()
    assert failed(out) == set() and out["all_ok"] is True
    assert out["counter"] == {
        "before": 3,
        "after_live": 5,
        "after_limit": 5,
        "raised_to": CAP,
        "after_restore": 5,
    }
    assert counter.n == 5
    assert slept[0] == 1020 and all(s > 60 for s in slept[1:])  # a fresh window for each phase


@pytest.mark.parametrize(
    ("change", "names"),
    [
        ({"never_slept": True}, {"cold_was_asleep", "cold_waking_message"}),
        ({"allowed": 7}, {"limit_5_a_minute", "limit_gives_the_wait"}),
        ({"allowed": 3}, {"limit_5_a_minute"}),
        ({"after_wait": 429}, {"limit_ends_after_the_wait"}),
        ({"probes_cost": True}, {"counter_limit_0"}),
        ({"noisy": True}, {"console_clean"}),
        ({"cap_ignored": True}, {"cap_page_falls_back", "counter_restored"}),
    ],
)
def test_each_fault_fails_its_own_check(change, names):
    out, _, _ = check(**change)
    assert failed(out) == names and out["all_ok"] is False


def test_the_count_is_put_back_when_the_browser_crashes():
    counter = Counter(3)
    with pytest.raises(RuntimeError):
        run(counter, site(counter, crash=True), 0, lambda s: None, lambda text: None)
    assert counter.n == 5


def test_refuses_to_start_near_the_cap():
    with pytest.raises(SystemExit, match="run it tomorrow"):
        check(used=CAP - 1)


def test_the_fallback_question_is_a_recorded_one():
    recorded = json.loads(Path("site/src/data/ask_recorded.json").read_text())["answers"]
    assert RECORDED in {(a["ticker"], a["question"]) for a in recorded}
