"""The Render outside check against a fake service (httpx.MockTransport; no network) (FL-M9 T10)."""

import httpx
import pytest

from filinglens.api.render_check import SITE, run

COMPANIES = [{"ticker": t} for t in ["AEP", "ABT", "ZTS"] + [f"C{i:02d}" for i in range(74)]]


def fake_service(asleep_for=0, broken_after_idle=False, cors_open=False):
    """A stand-in for the deployed API; `slept` counts the check's idle sleeps."""
    state = {"health_calls": 0, "slept": False}

    def handler(request: httpx.Request) -> httpx.Response:
        path, method = request.url.path, request.method
        rid = {"x-request-id": "abc"}
        if path == "/health":
            state["health_calls"] += 1
            if state["health_calls"] <= asleep_for:
                return httpx.Response(502)  # Render's proxy while the instance spins up
            return httpx.Response(200, json={"status": "ok", "spend_usd": 0}, headers=rid)
        if method == "OPTIONS":
            origin = request.headers["origin"]
            if origin == SITE or cors_open:
                return httpx.Response(200, headers={"access-control-allow-origin": origin})
            return httpx.Response(400, text="Disallowed CORS origin")
        if state["slept"] and broken_after_idle and path in ("/ready", "/search"):
            return httpx.Response(500)  # the FL-M8 failure
        if path == "/ready":
            return httpx.Response(200, json={"status": "ready", "database": True})
        if path == "/companies":
            return httpx.Response(200, json={"companies": COMPANIES})
        if path == "/search":
            return httpx.Response(200, json={"hits": []})
        if path == "/answer":
            if len(request.content) > 4096:
                return httpx.Response(413, json={"detail": "request body too large"})
            return httpx.Response(200, json={"answer": "x", "citations": [1, 2, 3]})
        return httpx.Response(404)

    def sleep(seconds):
        if seconds >= 60:  # the idle phase, not a wake retry
            state["slept"] = True

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="https://x")
    return client, sleep, state


def test_a_healthy_service_passes_every_check():
    client, sleep, _ = fake_service()
    out = run(client, idle_s=420, sleep=sleep)
    assert out["all_ok"] is True and all(out["checks"].values())
    assert out["companies"] == 77 and out["search"]["ok"] == 10
    assert out["answer"] == {"status": 200, "s": out["answer"]["s"], "citations": 3}
    assert out["cors"]["allowed_acao"] == SITE and out["cors"]["other_acao"] is None
    assert out["oversized_body_status"] == 413
    assert out["after_idle"]["ready_status"] == 200 and out["after_idle"]["idle_s"] == 420


def test_a_sleeping_service_is_waited_for():
    client, sleep, state = fake_service(asleep_for=3)
    out = run(client, idle_s=420, sleep=sleep)
    assert state["health_calls"] == 4 and out["wake_s"] is not None and out["all_ok"]


def test_the_fl_m8_failure_after_idle_is_caught():
    client, sleep, _ = fake_service(broken_after_idle=True)
    out = run(client, idle_s=420, sleep=sleep)
    assert out["all_ok"] is False
    assert out["checks"]["after_idle_ready_200"] is False
    assert out["checks"]["after_idle_search_200"] is False


def test_an_open_cors_policy_is_caught():
    client, sleep, _ = fake_service(cors_open=True)
    out = run(client, idle_s=420, sleep=sleep)
    assert out["checks"]["cors_other_refused"] is False and out["all_ok"] is False


def test_a_service_that_never_wakes_is_recorded_not_crashed():
    client, sleep, _ = fake_service(asleep_for=10**6)
    out = run(client, idle_s=420, wake_timeout_s=0.05, sleep=lambda s: None)
    assert out["wake_s"] is None and out["checks"]["woke"] is False and out["all_ok"] is False


@pytest.mark.parametrize("url", ["http://x.onrender.com", "x.onrender.com"])
def test_the_url_must_be_https(url):
    from filinglens.api.render_check import main

    with pytest.raises(SystemExit, match="https"):
        main(["--url", url, "--image", "i"])
