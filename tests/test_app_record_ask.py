"""Recording the Ask page's fallback answers, against a fake API (no network) (FL-M9 T13)."""

import json

import httpx
import pytest

from filinglens.app.record_ask import QUESTIONS, SPACING_S, record

ASKED = (("AAA", "First question?"), ("BBB", "Second question?"))


def fake(answer_statuses=(), asleep_for=0, tickers=("BBB", "AAA")):
    """A client whose /answer returns `answer_statuses` in turn, then 200s; and its request log."""
    statuses, log, health = list(answer_statuses), [], {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/health":
            health["n"] += 1
            if health["n"] <= asleep_for:
                raise httpx.ConnectTimeout("asleep")
            return httpx.Response(200, json={"status": "ok"})
        if path == "/companies":
            rows = [{"ticker": t, "sector": "retail", "chunks": 5} for t in tickers]
            return httpx.Response(200, json={"companies": rows})
        body = json.loads(request.content)
        log.append(body["ticker"])
        status = statuses.pop(0) if statuses else 200
        if status != 200:
            return httpx.Response(status, json={"detail": {"error": "no"}})
        cite = {"n": 1, "fiscal_year": 2024, "heading": None, "filing_url": "https://x", "score": 1}
        return httpx.Response(
            200, json=body | {"answer": "A [1].", "model": "m", "citations": [cite]}
        )

    return httpx.Client(transport=httpx.MockTransport(handler), base_url="https://x"), log


def run(client):
    slept: list[float] = []
    return record(client, ASKED, slept.append, lambda: sum(slept)), slept


def test_records_every_answer_in_order_and_keeps_only_what_the_page_shows():
    client, log = fake()
    out, slept = run(client)
    assert log == ["AAA", "BBB"]
    assert [a["question"] for a in out["answers"]] == [q for _, q in ASKED]
    assert set(out["answers"][0]["citations"][0]) == {"n", "fiscal_year", "heading", "filing_url"}
    assert [c["ticker"] for c in out["companies"]] == ["AAA", "BBB"]  # sorted, without counts
    assert slept == [SPACING_S]  # between the answers, not before the first


def test_waits_for_a_sleeping_service_and_gives_up_in_the_end():
    client, _ = fake(asleep_for=3)
    assert len(run(client)[0]["answers"]) == 2
    client, log = fake(asleep_for=10_000)
    with pytest.raises(SystemExit, match="nothing written"):
        run(client)
    assert log == []


def test_a_502_is_retried_once():
    client, log = fake(answer_statuses=[502])
    assert len(run(client)[0]["answers"]) == 2 and log == ["AAA", "AAA", "BBB"]
    client, log = fake(answer_statuses=[502, 502])
    with pytest.raises(SystemExit, match="HTTP 502"):
        run(client)
    assert log == ["AAA", "AAA"]


@pytest.mark.parametrize("status", [429, 503, 500])
def test_any_other_status_stops_without_a_retry(status):
    client, log = fake(answer_statuses=[status])
    with pytest.raises(SystemExit, match=f"HTTP {status}"):
        run(client)
    assert log == ["AAA"]


def test_an_unknown_company_is_found_before_any_answer_is_spent():
    client, log = fake(tickers=("AAA",))
    with pytest.raises(SystemExit, match="BBB"):
        run(client)
    assert log == []


def test_the_fixed_questions_fit_the_api_limits():
    assert len(QUESTIONS) == len(set(QUESTIONS)) == 10
    assert all(3 <= len(q) <= 500 for _, q in QUESTIONS)
