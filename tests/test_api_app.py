"""API routes with a fake store, encoder and model (test client; no database, no network).

FL-M9 T6 adds: /health without the database, /ready, the CORS allowlist, the request-body cap
and the request log line. T7: the per-address limits (the author's SlidingWindowLimiter on a fake
clock) and the global daily cap (a fake PgDailyCap).
"""

import asyncio
import re
from pathlib import Path

import fakes
import numpy as np
import pytest

pytest.importorskip("fastapi")  # the `api` dependency group: uv run --group api pytest

from fastapi.testclient import TestClient  # noqa: E402

from filinglens.api import app as app_module  # noqa: E402
from filinglens.api.app import Deps, create_app  # noqa: E402
from filinglens.api.hardening import Settings  # noqa: E402
from filinglens.api.logic import Hit  # noqa: E402
from filinglens.api.quota import CapReached, CapUnavailable  # noqa: E402
from filinglens.api.ratelimit import SlidingWindowLimiter  # noqa: E402
from filinglens.serve.backends import DailyQuota, HttpResult, Reply, TransportError  # noqa: E402
from filinglens.serve.cost_meter import Prices  # noqa: E402

PRICES = Prices(0.25, 1.50, 0.1817, {"vllm": 64.1, "gguf": 75.0})
DAL = {"cik": 27904, "ticker": "DAL", "sector": "transport_utilities", "chunks": 3}
SITE = "https://sherurox.github.io"
SETTINGS = Settings(allowed_origins=(SITE,))


class FakeStore:
    def __init__(self) -> None:
        self.searched: list[tuple] = []

    def ping(self):
        return True

    def companies(self):
        return [{"ticker": "DAL", "sector": DAL["sector"], "chunks": 3}]

    def company(self, ticker):
        return DAL if ticker.upper() == "DAL" else None

    def search(self, cik, vector, k):
        self.searched.append((cik, vector.shape, k))
        return [
            Hit(f"c{i}", "DAL", 2024, "0000027904-25-000004", "Fuel", f"t{i}", 0.9)
            for i in range(k)
        ]

    def costs(self):
        row = {"route": "answer", "backend": "gemini", "requests": 2, "prompt_tokens": 10}
        return [row | {"output_tokens": 4, "latency_p95_s": 1.0, "cost_usd": 1e-5, "errors": 0}]


class FakeEmbedder:
    def embed_queries(self, questions):
        return np.ones((len(questions), 768), dtype=np.float32) / np.sqrt(768)


class FakeLLM:
    def __init__(self, reply: Reply) -> None:
        self.reply, self.calls = reply, []

    async def chat(self, conv, schema=None, max_tokens=400, *, route, user):
        self.calls.append({"conv": conv, "max_tokens": max_tokens, "route": route, "user": user})
        return self.reply


class DownStore(FakeStore):
    def ping(self):
        raise ConnectionError("server closed the connection")


class FakeCap:
    """PgDailyCap's interface: take() counts one call or raises."""

    def __init__(self, cap=100, fail=None):
        self.cap, self.fail, self.taken = cap, fail, 0

    def take(self):
        if self.fail:
            raise self.fail
        if self.taken >= self.cap:
            raise CapReached(self.cap, "2026-12-19")
        self.taken += 1
        return self.taken


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def client(
    reply: Reply | None = None,
    store=None,
    settings: Settings = SETTINGS,
    logs=None,
    cap=None,
    limiters=None,
) -> tuple[TestClient, FakeStore, FakeLLM]:
    store = store or FakeStore()
    llm = FakeLLM(reply or Reply("gemini", "m", "Fuel is volatile [1].", 400, 20, 0, 1.2, "STOP"))
    emit = logs.append if logs is not None else (lambda record: None)
    deps = Deps(store, FakeEmbedder(), llm, PRICES, cap=cap)
    app = create_app(deps, settings=settings, log_emit=emit, limiters=limiters)
    return TestClient(app), store, llm


def limiters_on(clock, answer=2, search=3):
    return {"answer": SlidingWindowLimiter(answer, 60.0, clock=clock),
            "search": SlidingWindowLimiter(search, 60.0, clock=clock)}  # fmt: skip


ASK = {"ticker": "DAL", "question": "fuel risk?"}


def test_health_and_companies():
    c, _, _ = client()
    with c:
        assert c.get("/health").json() == {"status": "ok", "spend_usd": 0}
        body = c.get("/companies").json()
        assert body["count"] == 1 and body["companies"][0]["ticker"] == "DAL"


def test_health_never_touches_the_database_but_ready_does():
    c, _, _ = client(store=DownStore())
    with c:
        assert c.get("/health").status_code == 200  # a probe must not depend on Neon
        r = c.get("/ready")
    assert r.status_code == 503
    assert r.json() == {"status": "not ready", "database": False, "error": "ConnectionError"}
    c, _, _ = client()
    with c:
        assert c.get("/ready").json() == {"status": "ready", "database": True}


def test_cors_allows_only_the_site_origin():
    c, _, _ = client()
    preflight = {"Access-Control-Request-Method": "POST",
                 "Access-Control-Request-Headers": "content-type"}  # fmt: skip
    with c:
        ok = c.options("/answer", headers={"Origin": SITE} | preflight)
        bad = c.options("/answer", headers={"Origin": "https://evil.example"} | preflight)
        simple_ok = c.get("/companies", headers={"Origin": SITE})
        simple_bad = c.get("/companies", headers={"Origin": "https://evil.example"})
    assert ok.status_code == 200 and ok.headers["access-control-allow-origin"] == SITE
    assert "POST" in ok.headers["access-control-allow-methods"]
    assert bad.status_code == 400 and "access-control-allow-origin" not in bad.headers
    assert simple_ok.headers["access-control-allow-origin"] == SITE
    assert "access-control-allow-origin" not in simple_bad.headers  # the browser blocks it


def test_no_allowed_origins_means_no_browser_access():
    c, _, _ = client(settings=Settings())
    with c:
        r = c.get("/companies", headers={"Origin": SITE})
    assert r.status_code == 200 and "access-control-allow-origin" not in r.headers


def test_oversized_body_is_413_before_validation_and_keeps_cors_headers():
    c, _, llm = client()
    big = {"ticker": "DAL", "question": "x" * 5000}  # also too long for the model (422)
    with c:
        r = c.post("/answer", json=big, headers={"Origin": SITE})
    assert r.status_code == 413 and r.json()["max_bytes"] == 4096
    assert r.headers["access-control-allow-origin"] == SITE  # the page can read the error
    assert llm.calls == []


def test_each_request_is_logged_once_without_body_or_address():
    logs = []
    c, _, _ = client(logs=logs)
    with c:
        r = c.post("/answer?debug=1", json={"ticker": "DAL", "question": "secret fuel plan?"})
    [line] = logs
    assert line["event"] == "request" and line["method"] == "POST" and line["status"] == 200
    assert line["path"] == "/answer"  # no query string
    assert line["request_id"] == r.headers["x-request-id"]
    assert len(line["client"]) == 12 and line["client"] != "testclient"
    assert "secret" not in str(line) and line["ms"] >= 0


def test_search_is_per_company_and_links_filings():
    c, store, _ = client()
    with c:
        r = c.post("/search", json={"ticker": "dal", "question": "fuel price risk?", "k": 3})
    assert r.status_code == 200
    hits = r.json()["hits"]
    assert len(hits) == 3 and hits[0]["filing_url"].startswith("https://www.sec.gov/Archives/")
    assert store.searched == [(27904, (768,), 3)]


def test_unknown_ticker_is_404_and_bad_input_is_422():
    c, _, _ = client()
    with c:
        assert c.post("/search", json={"ticker": "ZZZ", "question": "any risk?"}).status_code == 404
        assert c.post("/search", json={"ticker": "DAL", "question": "x"}).status_code == 422
        assert (
            c.post("/search", json={"ticker": "DAL", "question": "ok?", "k": 99}).status_code == 422
        )


def test_answer_cites_meters_and_prices():
    c, _, llm = client()
    with c:
        r = c.post("/answer", json={"ticker": "DAL", "question": "fuel risk?"},
                   headers={"X-User": "analyst-a"})  # fmt: skip
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Fuel is volatile [1]." and body["citations"][0]["n"] == 1
    assert llm.calls[0]["route"] == "answer" and llm.calls[0]["user"] == "analyst-a"
    assert llm.calls[0]["max_tokens"] == 300
    assert body["cost"]["actual_spend_usd"] == 0
    assert body["cost"]["list_price_usd"] == pytest.approx((400 * 0.25 + 20 * 1.50) / 1e6)


def test_answer_maps_quota_to_429_and_keeps_the_hits():
    failed = Reply("gemini", "m", "", 0, 0, 0, 0.0, None, "quota: 500 / 500 requests already sent")
    c, _, _ = client(failed)
    with c:
        r = c.post("/answer", json={"ticker": "DAL", "question": "fuel risk?"})
    assert r.status_code == 429
    assert len(r.json()["detail"]["hits"]) == 5


def test_answer_maps_other_failures_to_502():
    failed = Reply("gemini", "m", "", 0, 0, 0, 2.0, None, "HTTP 503: high demand")
    c, _, _ = client(failed)
    with c:
        assert (
            c.post("/answer", json={"ticker": "DAL", "question": "fuel risk?"}).status_code == 502
        )


def test_costs():
    c, _, _ = client()
    with c:
        body = c.get("/costs").json()
    assert body["actual_spend_usd"] == 0 and body["list_price_usd_total"] == pytest.approx(1e-5)


def test_fake_llm_is_async():  # guards the fake against drifting from MeteredBackend.chat
    llm = FakeLLM(Reply("gemini", "m", "x", 1, 1, 0, 0.1, "STOP"))
    assert asyncio.run(llm.chat([], route="r", user="u")).text == "x"


def test_answer_is_limited_per_address_with_retry_after():
    clock = FakeClock()
    c, _, llm = client(limiters=limiters_on(clock, answer=2))
    with c:
        assert [c.post("/answer", json=ASK).status_code for _ in range(2)] == [200, 200]
        r = c.post("/answer", json=ASK)
        clock.now += 60  # the oldest of the two expires
        again = c.post("/answer", json=ASK)
    assert r.status_code == 429 and r.headers["retry-after"] == "60"
    assert r.json()["detail"]["retry_after_s"] == 60
    assert again.status_code == 200 and len(llm.calls) == 3  # the refused one never reached it


def test_search_has_its_own_allowance():
    clock = FakeClock()
    c, _, _ = client(limiters=limiters_on(clock, answer=1, search=2))
    body = {"ticker": "DAL", "question": "fuel price risk?", "k": 1}
    with c:
        assert c.post("/answer", json=ASK).status_code == 200
        assert c.post("/answer", json=ASK).status_code == 429  # answers used up ...
        codes = [c.post("/search", json=body).status_code for _ in range(3)]
    assert codes == [200, 200, 429]  # ... searches counted separately


def test_limits_are_per_client_address_behind_the_proxy():
    clock = FakeClock()
    settings = Settings(allowed_origins=(SITE,), trusted_proxy_hops=1)
    c, _, _ = client(settings=settings, limiters=limiters_on(clock, answer=1))
    a = {"X-Forwarded-For": "203.0.113.7"}
    b = {"X-Forwarded-For": "6.6.6.6, 198.51.100.2"}  # a forged left entry: the client is .2
    with c:
        assert c.post("/answer", json=ASK, headers=a).status_code == 200
        assert c.post("/answer", json=ASK, headers=a).status_code == 429
        assert c.post("/answer", json=ASK, headers=b).status_code == 200
        forged = {"X-Forwarded-For": "1.1.1.1, 203.0.113.7"}  # can't escape by forging the left
        assert c.post("/answer", json=ASK, headers=forged).status_code == 429


def test_a_429_carries_cors_headers_so_the_site_can_show_it():
    c, _, _ = client(limiters=limiters_on(FakeClock(), answer=1))
    with c:
        c.post("/answer", json=ASK, headers={"Origin": SITE})
        r = c.post("/answer", json=ASK, headers={"Origin": SITE})
    assert r.status_code == 429 and r.headers["access-control-allow-origin"] == SITE


def test_each_answer_takes_one_from_the_daily_cap_after_the_search():
    cap = FakeCap(cap=5)
    c, _, _ = client(cap=cap)
    with c:
        assert c.post("/answer", json=ASK).status_code == 200
        assert c.post("/answer", json={"ticker": "ZZZ", "question": "any risk?"}).status_code == 404
        assert c.post("/search", json={"ticker": "DAL", "question": "fuel?"}).status_code == 200
    assert cap.taken == 1  # the unknown ticker and the search didn't spend an answer


def test_the_cap_reached_is_503_until_pacific_midnight_and_gemini_is_not_called():
    c, _, llm = client(cap=FakeCap(cap=0))
    with c:
        r = c.post("/answer", json=ASK)
    assert r.status_code == 503 and llm.calls == []
    detail = r.json()["detail"]
    assert detail["error"].startswith("daily cap of 0 answers reached")
    assert int(r.headers["retry-after"]) == detail["retry_after_s"] >= 1
    assert len(detail["hits"]) == 5  # the excerpts are still returned


def test_an_unreachable_counter_refuses_instead_of_calling_gemini():
    c, _, llm = client(cap=FakeCap(fail=CapUnavailable("PoolTimeout")))
    with c:
        r = c.post("/answer", json=ASK)
    assert r.status_code == 503 and llm.calls == []
    assert r.json()["detail"]["error"] == "answer cap unavailable (PoolTimeout)"
    assert "retry-after" not in r.headers


# ---------- FL-M9 T15: a stalled Gemini call ----------


class StallingGemini:
    """Each attempt takes its whole time limit and times out, or returns the queued result."""

    def __init__(self, clock, results):
        self.clock, self.results, self.limits = clock, list(results), []

    async def post(self, url, headers, body, timeout):
        self.limits.append(timeout)
        result = self.results.pop(0)
        if result == "stall":
            await self.clock.sleep(timeout)
            raise TransportError("Timeout")
        await self.clock.sleep(result[1])
        return result[0]


def visitor_reply(tmp_path, results):
    clock = fakes.FakeClock()
    transport = StallingGemini(clock, results)
    quota = DailyQuota(500, tmp_path / "quota.json")
    backend = app_module.visitor_gemini(
        "key", 15, quota, transport=transport, clock=clock, rng=lambda: 1.0
    )

    async def go():
        await backend.bucket.acquire()  # another question just took the turn: this one waits first
        started = clock.now()
        reply = await backend.chat([{"role": "user", "content": "q"}])
        return reply, transport, clock.now() - started

    return asyncio.run(go())


GEMINI_OK = HttpResult(
    200, {"candidates": [{"content": {"parts": [{"text": "A [1]."}]}, "finishReason": "STOP"}]}
)
GEMINI_BUSY = HttpResult(503, {"error": {"message": "high demand"}})


def test_a_stalled_gemini_call_is_retried_once_after_8_seconds(tmp_path):
    reply, transport, _ = visitor_reply(tmp_path, ["stall", (GEMINI_OK, 2.0)])
    assert reply.error is None and reply.text == "A [1]."
    assert transport.limits[0] == 8.0 and len(transport.limits) == 2


@pytest.mark.parametrize(
    "results",
    [
        ["stall", "stall"],
        [(GEMINI_BUSY, 1.0), "stall", "stall"],
        [(GEMINI_BUSY, 7.9), (GEMINI_BUSY, 7.9)],
        ["stall", (GEMINI_BUSY, 7.9), "stall"],
    ],
)
def test_the_api_gives_its_reason_before_the_page_stops_waiting(tmp_path, results):
    reply, _, seconds = visitor_reply(tmp_path, results)
    assert reply.error is not None
    page = Path("site/src/lib/ask.ts").read_text()
    limit_s = int(re.search(r"ANSWER_TIMEOUT_MS = ([\d_]+);", page).group(1)) / 1000
    assert seconds + 4 < limit_s  # 4 s left for the search, the database and the network
