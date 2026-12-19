"""Public-API hardening: settings, client IP, request-body cap and request logs (FL-M9 T6, M9.4).

The FL-M9 API is public (Render free + the GitHub Pages site), so the app gets, besides its
routes:
- Settings.from_env: every knob from the environment, validated at startup (a bad value stops
  the process instead of quietly weakening a limit).
- client_ip: the address to log and to rate-limit (T7). Behind a proxy that appends the client's
  address to X-Forwarded-For (Render), the trustworthy entry is the one that proxy added, counted
  from the RIGHT; anything to its left was sent by the client and can be forged. With
  TRUSTED_PROXY_HOPS=0 (local, tests) the socket peer is used and the header is ignored.
- BodyLimit: refuses a request whose body is larger than MAX_BODY_BYTES with 413, whether it
  declares a Content-Length or streams chunks, before any route parses it.
- RequestLog: one JSON line per request (method, path without the query string, status,
  duration, a request id echoed as X-Request-ID, and the client as a salted hash, never the raw
  address; no bodies, so no question text in the logs). It also puts the client address in the
  request state (request.state.client_ip) for the rate limiter.
CORS itself is Starlette's CORSMiddleware, configured from ALLOWED_ORIGINS (see app.py). CORS is
not access control: it only stops other sites' pages from calling the API through a visitor's
browser; curl ignores it. The real limits are the per-IP limits (api.ratelimit, T7:
RATE_ANSWER_PER_MIN, RATE_SEARCH_PER_MIN) and the global daily Gemini cap (api.quota,
GEMINI_DAILY_CAP), both wired in app.py.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sys
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import urlsplit

from starlette.responses import JSONResponse

BODY_METHODS = {"POST", "PUT", "PATCH"}
LOCAL_HOSTS = {"localhost", "127.0.0.1"}


@dataclass(frozen=True)
class Settings:
    allowed_origins: tuple[str, ...] = ()  # exact origins that may call the API from a browser
    max_body_bytes: int = 4096  # the largest valid body (AnswerIn: 10 + 500 chars) is far below
    trusted_proxy_hops: int = 0  # 0 = socket peer; 1 = Render's proxy appends the client address
    pool_min: int = 0  # 0: no connection held while idle (Neon can suspend; Render can sleep)
    pool_max: int = 4  # as the Cloud Run --concurrency 4
    pool_max_idle_s: float = 240.0  # close idle connections before Neon's 5-minute suspend
    pool_timeout_s: float = 10.0  # wait at most this long for a free connection
    answer_per_min: int = 5  # per client address: /answer (each may be a Gemini call)
    search_per_min: int = 30  # per client address: /search (encoder + database only)
    gemini_daily_cap: int = 100  # all clients together, per Pacific day (free tier: ~500)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        origins = tuple(o.strip().rstrip("/") for o in env.get("ALLOWED_ORIGINS", "").split(","))
        settings = cls(
            allowed_origins=tuple(o for o in origins if o),
            max_body_bytes=_int(env, "MAX_BODY_BYTES", cls.max_body_bytes),
            trusted_proxy_hops=_int(env, "TRUSTED_PROXY_HOPS", cls.trusted_proxy_hops),
            pool_min=_int(env, "DB_POOL_MIN", cls.pool_min),
            pool_max=_int(env, "DB_POOL_MAX", cls.pool_max),
            pool_max_idle_s=_float(env, "DB_POOL_MAX_IDLE_S", cls.pool_max_idle_s),
            pool_timeout_s=_float(env, "DB_POOL_TIMEOUT_S", cls.pool_timeout_s),
            answer_per_min=_int(env, "RATE_ANSWER_PER_MIN", cls.answer_per_min),
            search_per_min=_int(env, "RATE_SEARCH_PER_MIN", cls.search_per_min),
            gemini_daily_cap=_int(env, "GEMINI_DAILY_CAP", cls.gemini_daily_cap),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        for origin in self.allowed_origins:
            check_origin(origin)
        if self.max_body_bytes < 1:
            raise ValueError(f"MAX_BODY_BYTES must be >= 1, got {self.max_body_bytes}")
        if self.trusted_proxy_hops < 0:
            raise ValueError(f"TRUSTED_PROXY_HOPS must be >= 0, got {self.trusted_proxy_hops}")
        if not 0 <= self.pool_min <= self.pool_max or self.pool_max < 1:
            raise ValueError(
                f"need 0 <= DB_POOL_MIN <= DB_POOL_MAX and DB_POOL_MAX >= 1, "
                f"got {self.pool_min} and {self.pool_max}"
            )
        if self.pool_max_idle_s <= 0 or self.pool_timeout_s <= 0:
            raise ValueError("DB_POOL_MAX_IDLE_S and DB_POOL_TIMEOUT_S must be > 0")
        for name, value in (("RATE_ANSWER_PER_MIN", self.answer_per_min),
                            ("RATE_SEARCH_PER_MIN", self.search_per_min),
                            ("GEMINI_DAILY_CAP", self.gemini_daily_cap)):  # fmt: skip
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")


def _int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    try:
        return default if raw in (None, "") else int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None


def _float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    try:
        return default if raw in (None, "") else float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None


def check_origin(origin: str) -> None:
    """An allowlist entry must be one exact origin: https://host[:port], or http only for
    localhost (a local dev server). No wildcard, no path: "*" would make the allowlist moot."""
    parts = urlsplit(origin)
    if "*" in origin or not parts.hostname or parts.path or parts.query or parts.fragment:
        raise ValueError(f"ALLOWED_ORIGINS entry {origin!r} is not one exact origin")
    if parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in LOCAL_HOSTS):
        raise ValueError(
            f"ALLOWED_ORIGINS entry {origin!r} must be https (http only for localhost)"
        )


# ---------------------------------------------------------------- client address


def client_ip(peer: str | None, forwarded_for: str | None, hops: int) -> str:
    """The client address: the socket peer, or with `hops` trusted proxies the hops-th entry of
    X-Forwarded-For from the right (each trusted proxy appends the address it saw). A missing or
    too-short header means the request didn't come through the proxies: fall back to the peer."""
    if hops > 0 and forwarded_for:
        entries = [e.strip() for e in forwarded_for.split(",") if e.strip()]
        if len(entries) >= hops:
            return entries[-hops]
    return peer or "unknown"


def ip_tag(ip: str, salt: bytes) -> str:
    """A 12-hex-digit HMAC of the address: the same client gets the same tag for the life of the
    process (enough to spot one abusive client in the logs) without logging the address."""
    return hmac.new(salt, ip.encode(), hashlib.sha256).hexdigest()[:12]


def _header(scope: dict, name: bytes) -> str | None:
    for key, value in scope.get("headers", []):
        if key.lower() == name:
            return value.decode("latin-1")
    return None


# ---------------------------------------------------------------- ASGI middlewares


class BodyLimit:
    """413 for a body over `max_bytes`: at once if Content-Length says so, otherwise while
    reading (chunked uploads). Under the cap, the body is buffered and replayed to the app."""

    def __init__(self, app, max_bytes: int) -> None:
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope["method"] not in BODY_METHODS:
            await self.app(scope, receive, send)
            return
        declared = _header(scope, b"content-length")
        if declared is not None:
            if not declared.isdigit():
                await JSONResponse({"detail": "bad Content-Length"}, 400)(scope, receive, send)
                return
            if int(declared) > self.max_bytes:
                await self._too_large(scope, receive, send)
                return
        chunks, total = [], 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return  # the client went away: nothing to answer
            body = message.get("body", b"")
            total += len(body)
            if total > self.max_bytes:
                await self._too_large(scope, receive, send)
                return
            chunks.append(body)
            if not message.get("more_body", False):
                break
        replayed = False

        async def replay():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": b"".join(chunks), "more_body": False}
            return await receive()  # after the body: wait for the disconnect, as Starlette expects

        await self.app(scope, replay, send)

    async def _too_large(self, scope, receive, send) -> None:
        body = {"detail": "request body too large", "max_bytes": self.max_bytes}
        await JSONResponse(body, 413)(scope, receive, send)


def stdout_line(record: dict) -> None:
    sys.stdout.write(json.dumps(record, sort_keys=True) + "\n")
    sys.stdout.flush()


class RequestLog:
    """One JSON line per HTTP request, after it finishes (or fails). Outermost middleware, so it
    also logs what CORS and BodyLimit refused."""

    def __init__(
        self,
        app,
        trusted_proxy_hops: int = 0,
        emit: Callable[[dict], None] = stdout_line,
        salt: bytes | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.app, self.hops, self.emit, self.clock = app, trusted_proxy_hops, emit, clock
        self.salt = salt if salt is not None else secrets.token_bytes(16)  # per process

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = self.clock()
        peer = (scope.get("client") or (None, None))[0]
        ip = client_ip(peer, _header(scope, b"x-forwarded-for"), self.hops)
        scope.setdefault("state", {})["client_ip"] = ip  # request.state.client_ip for T7
        request_id = uuid.uuid4().hex
        status = {"code": 500}  # if the app raises before starting a response

        async def send_with_id(message) -> None:
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
                message = message | {
                    "headers": [*message.get("headers", []), (b"x-request-id", request_id.encode())]
                }
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            self.emit(
                {
                    "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
                    "event": "request",
                    "method": scope["method"],
                    "path": scope["path"],
                    "status": status["code"],
                    "ms": round((self.clock() - started) * 1000, 1),
                    "client": ip_tag(ip, self.salt),
                    "request_id": request_id,
                }
            )
