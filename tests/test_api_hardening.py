"""API hardening pieces: settings, client address, body cap, request log (FL-M9 T6).

The middlewares are exercised on a tiny Starlette app, so these need no database or model.
"""

import asyncio

import pytest

pytest.importorskip("starlette")

from starlette.applications import Starlette  # noqa: E402
from starlette.requests import Request  # noqa: E402
from starlette.responses import JSONResponse  # noqa: E402
from starlette.routing import Route  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from filinglens.api.hardening import (  # noqa: E402
    BodyLimit,
    RequestLog,
    Settings,
    check_origin,
    client_ip,
    ip_tag,
)

SITE = "https://sherurox.github.io"


# ---------------------------------------------------------------- settings


def test_settings_from_env_parse_and_default():
    s = Settings.from_env({"ALLOWED_ORIGINS": f" {SITE}/ ,http://localhost:4321",
                           "MAX_BODY_BYTES": "2048", "TRUSTED_PROXY_HOPS": "1"})  # fmt: skip
    assert s.allowed_origins == (SITE, "http://localhost:4321")  # trimmed, no trailing slash
    assert (s.max_body_bytes, s.trusted_proxy_hops) == (2048, 1)
    assert Settings.from_env({}) == Settings()  # nothing set: no origins, 4096 B, peer address
    assert Settings().pool_min == 0 and Settings().pool_max_idle_s < 300  # under Neon's 5 min
    limits = Settings.from_env({"RATE_ANSWER_PER_MIN": "3", "RATE_SEARCH_PER_MIN": "20",
                                "GEMINI_DAILY_CAP": "50"})  # fmt: skip
    assert (limits.answer_per_min, limits.search_per_min, limits.gemini_daily_cap) == (3, 20, 50)
    assert (Settings().answer_per_min, Settings().gemini_daily_cap) == (5, 100)  # defaults


@pytest.mark.parametrize(
    "env, message",
    [
        ({"ALLOWED_ORIGINS": "*"}, "not one exact origin"),
        ({"ALLOWED_ORIGINS": "https://*.github.io"}, "not one exact origin"),
        ({"ALLOWED_ORIGINS": f"{SITE}/filinglens"}, "not one exact origin"),
        ({"ALLOWED_ORIGINS": "http://sherurox.github.io"}, "must be https"),
        ({"MAX_BODY_BYTES": "0"}, "MAX_BODY_BYTES must be >= 1"),
        ({"MAX_BODY_BYTES": "4kb"}, "MAX_BODY_BYTES must be an integer"),
        ({"TRUSTED_PROXY_HOPS": "-1"}, "TRUSTED_PROXY_HOPS must be >= 0"),
        ({"DB_POOL_MIN": "5", "DB_POOL_MAX": "4"}, "DB_POOL_MIN <= DB_POOL_MAX"),
        ({"DB_POOL_MAX_IDLE_S": "0"}, "must be > 0"),
        ({"RATE_ANSWER_PER_MIN": "0"}, "RATE_ANSWER_PER_MIN must be >= 1"),
        ({"RATE_SEARCH_PER_MIN": "-3"}, "RATE_SEARCH_PER_MIN must be >= 1"),
        ({"GEMINI_DAILY_CAP": "0"}, "GEMINI_DAILY_CAP must be >= 1"),
        ({"GEMINI_DAILY_CAP": "lots"}, "GEMINI_DAILY_CAP must be an integer"),
    ],
)
def test_bad_settings_stop_the_process(env, message):
    with pytest.raises(ValueError, match=message):
        Settings.from_env(env)


def test_localhost_may_use_http_for_a_dev_server():
    check_origin("http://localhost:4321")
    check_origin("http://127.0.0.1:4321")
    check_origin(SITE)


# ---------------------------------------------------------------- client address


def test_client_ip_uses_the_peer_unless_proxies_are_trusted():
    assert client_ip("10.0.0.5", "6.6.6.6", hops=0) == "10.0.0.5"  # header ignored
    assert client_ip("10.0.0.5", "203.0.113.7", hops=1) == "203.0.113.7"
    assert client_ip(None, None, hops=0) == "unknown"


def test_a_forged_forwarded_for_entry_is_ignored():
    # the client sends "6.6.6.6"; Render's proxy appends the address it really saw
    assert client_ip("10.0.0.5", "6.6.6.6, 203.0.113.7", hops=1) == "203.0.113.7"
    assert client_ip("10.0.0.5", "6.6.6.6, 198.51.100.2, 203.0.113.7", hops=2) == "198.51.100.2"


def test_a_missing_or_short_header_falls_back_to_the_peer():
    assert client_ip("10.0.0.5", None, hops=1) == "10.0.0.5"
    assert client_ip("10.0.0.5", " , ", hops=1) == "10.0.0.5"
    assert client_ip("10.0.0.5", "203.0.113.7", hops=2) == "10.0.0.5"


def test_ip_tag_is_stable_per_salt_and_hides_the_address():
    a, b = ip_tag("203.0.113.7", b"salt-1"), ip_tag("203.0.113.7", b"salt-1")
    assert a == b and len(a) == 12 and "203" not in a
    assert ip_tag("203.0.113.7", b"salt-2") != a  # another process: unlinkable
    assert ip_tag("203.0.113.8", b"salt-1") != a


# ---------------------------------------------------------------- middlewares


async def echo(request: Request):
    body = await request.body()
    return JSONResponse({"bytes": len(body), "ip": request.state.client_ip})


async def boom(request: Request):
    raise RuntimeError("route failed")


def app_with(max_bytes=10, hops=0, logs=None):
    app = Starlette(routes=[Route("/echo", echo, methods=["GET", "POST"]),
                            Route("/boom", boom)])  # fmt: skip
    app.add_middleware(BodyLimit, max_bytes=max_bytes)
    app.add_middleware(RequestLog, trusted_proxy_hops=hops,
                       emit=(logs if logs is not None else []).append, salt=b"s")  # fmt: skip
    return app


def test_body_under_or_at_the_cap_reaches_the_route_intact():
    with TestClient(app_with()) as c:
        assert c.post("/echo", content=b"0123456789").json()["bytes"] == 10
        assert c.post("/echo", content=b"").json()["bytes"] == 0
        assert c.get("/echo").status_code == 200  # no body to check on GET


def test_declared_oversize_is_refused_with_413():
    with TestClient(app_with()) as c:
        r = c.post("/echo", content=b"x" * 11)
    assert r.status_code == 413 and r.json() == {"detail": "request body too large",
                                                 "max_bytes": 10}  # fmt: skip


def test_streamed_oversize_without_content_length_is_refused():
    def chunks():  # httpx sends a generator as chunked transfer: no Content-Length header
        yield b"x" * 6
        yield b"y" * 6

    with TestClient(app_with()) as c:
        r = c.post("/echo", content=chunks())
    assert r.status_code == 413


def test_a_malformed_content_length_is_400():
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    async def never(scope, receive, send):
        raise AssertionError("the route must not run")

    scope = {"type": "http", "method": "POST", "path": "/echo",
             "headers": [(b"content-length", b"12abc")]}  # fmt: skip
    asyncio.run(BodyLimit(never, 10)(scope, receive, send))
    assert sent[0]["status"] == 400


def test_log_line_has_the_request_facts_and_the_trusted_client():
    logs = []
    with TestClient(app_with(hops=1, logs=logs)) as c:
        r = c.post("/echo?q=1", content=b"abc", headers={"X-Forwarded-For": "6.6.6.6, 203.0.113.7"})
    assert r.json()["ip"] == "203.0.113.7"  # what the rate limiter (T7) will see
    [line] = logs
    assert {k: line[k] for k in ("event", "method", "path", "status")} == {
        "event": "request", "method": "POST", "path": "/echo", "status": 200}  # fmt: skip
    assert line["client"] == ip_tag("203.0.113.7", b"s")
    assert line["request_id"] == r.headers["x-request-id"] and len(line["request_id"]) == 32


def test_refused_and_failed_requests_are_logged_too():
    logs = []
    with TestClient(app_with(logs=logs), raise_server_exceptions=False) as c:
        assert c.post("/echo", content=b"x" * 50).status_code == 413
        assert c.get("/boom").status_code == 500
    assert [(line["path"], line["status"]) for line in logs] == [("/echo", 413), ("/boom", 500)]
