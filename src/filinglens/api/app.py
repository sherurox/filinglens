r"""FilingLens API (FastAPI): per-company search and cited answers (FL-M5 T12).

    # local: compose postgres (demo schema loaded by api.demo_db), .env sourced
    uv run --group api uvicorn filinglens.api.app:app --port 8080
    curl -s localhost:8080/health

Routes:
- GET  /health      process up (FL-M9 T6: no database call, so platform health probes don't keep
                    Neon's compute awake or fail while Neon resumes)
- GET  /ready       the database answers through the pool (503 if not): for deploy checks
- GET  /companies   the tickers the demo database holds
- POST /search      {ticker, question, k} (T7: RATE_SEARCH_PER_MIN a minute per client address):
                    int8 bge-base query vector, then FL-M3's per-company
                    exact inner-product search (api.demo_db.SEARCH_SQL); each hit links to its
                    SEC filing
- POST /answer      {ticker, question}: /search, then Gemini answers from the top 5 excerpts with
                    numbered citations; metered (serve.cost_meter, route "answer") per user
                    (header X-User, default "anonymous"; a demo label, not authentication)
                    FL-M9 T7: per client address at most RATE_ANSWER_PER_MIN a minute (429 +
                    Retry-After), and one global daily cap taken just before the Gemini call
                    (api.quota): 503 + Retry-After (seconds to Pacific midnight) when reached,
                    503 when the counter can't be reached (fails closed). Either way the
                    excerpts found are returned, so a caller can still show them.
                    T15: a stalled Gemini call is given up after 8 s and retried once (24 s in
                    all, VISITOR_GEMINI). The daily cap counts answers, so one counted answer can
                    use up to 4 requests of Gemini's own quota (one retry each for a 429, a 503
                    and a timeout).
- GET  /costs       requests, tokens, p95 latency and list-price cost per route and backend from
                    serve.requests; actual spend is $0 (Gemini free tier)
- POST /crew        {question}: the FL-M6 analyst crew (FL-M7 T10, decision M7-3). Local only: it
                    needs vLLM, the reranker and Postgres on the laptop, so it is registered only
                    when FILINGLENS_CREW=1 (and the `agents` group is installed); never deployed.
                    Gemini calls are capped per process (CREW_MAX_GEMINI_CALLS, default 4).
                    Returns the answer with its trace_id.

Tracing (FL-M7 T10): every request is one trace. FastAPI's own telemetry (0.165) makes the SERVER
span ("POST /crew", http.route, parent only from the request's traceparent header) and operation
spans (fastapi.dependencies / endpoint / serialization); under fastapi.endpoint come the
model-call spans (serve.cost_meter) and, for /crew, the crew's agent, step and tool spans
(agents.crew). Our provider (serve.tracing: OTEL_EXPORTER_OTLP_ENDPOINT to Jaeger v2 in compose,
OTEL_CONSOLE=1 to stdout) is installed globally at startup, so all of them share it. FastAPI's
metrics and logs are off (its logs would carry exception messages and stack traces), and so is its
auto-configuration (it would add a second OTLP exporter and send every span twice).

Database (FL-M9 T6, the FL-M8 carry-over): one psycopg_pool.ConnectionPool shared by the routes
and the cost meter's writer. Every connection is checked (a round-trip) before it is handed out,
so a connection the server closed while idle (Neon suspends its compute after 5 idle minutes and
kills its connections; FL-M8 saw every database route return 500 until the instance was
replaced) is discarded and replaced instead of failing the request. Idle connections are closed
after DB_POOL_MAX_IDLE_S (240 s, under Neon's 5 minutes), and none is held while idle (DB_POOL_MIN
0). Each new connection gets the pgvector adapter and the per-parameter plan setting.

Public-API hardening (FL-M9 T6, api.hardening): CORS for ALLOWED_ORIGINS only (none = no browser
access), MAX_BODY_BYTES (413), one JSON log line per request (client as a salted hash),
TRUSTED_PROXY_HOPS for the client address behind Render's proxy. T7: the per-IP limits
(api.ratelimit, the author's SlidingWindowLimiter, keyed on that address) and the global daily
Gemini cap in Postgres (api.quota.PgDailyCap, on the same pool).

Only Gemini runs in the cloud; the local GPU / CPU backends are demo-only on the laptop (spec).
Settings, all from the environment: DATABASE_URL (or POSTGRES_PASSWORD for the local compose
database), GEMINI_API_KEY, GEMINI_RPM / GEMINI_RPD (AI Studio free-tier limits), GEMINI_QUOTA_FILE,
EMBED_MODEL / EMBED_TOKENIZER (ONNX graph + tokenizer.json), ROUTER_INPUTS (list prices),
OTEL_CONSOLE=1 to print spans as JSON lines (Cloud Run sends stdout to Cloud Logging),
OTEL_EXPORTER_OTLP_ENDPOINT, FILINGLENS_CREW, CREW_MAX_GEMINI_CALLS, CREW_BUDGET, CREW_SEARCH_K,
and (T6) ALLOWED_ORIGINS, MAX_BODY_BYTES, TRUSTED_PROXY_HOPS, DB_POOL_MIN, DB_POOL_MAX,
DB_POOL_MAX_IDLE_S, DB_POOL_TIMEOUT_S and (T7) RATE_ANSWER_PER_MIN, RATE_SEARCH_PER_MIN,
GEMINI_DAILY_CAP (api.hardening.Settings).
"""

from __future__ import annotations

import json
import math
import os
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from opentelemetry import trace
from pydantic import BaseModel, Field
from starlette.middleware.cors import CORSMiddleware

from filinglens.api.hardening import BodyLimit, RequestLog, Settings, stdout_line
from filinglens.api.logic import (
    ANSWER_CONTEXT_CHUNKS,
    ANSWER_MAX_TOKENS,
    Hit,
    answer_messages,
    citations,
    hit_json,
    http_status_for,
)
from filinglens.api.quota import CapReached, CapUnavailable, seconds_to_pacific_midnight
from filinglens.api.ratelimit import SlidingWindowLimiter

ONNX_DIR = Path("data/interim/serve/onnx")
COSTS_SQL = (
    "SELECT route, backend, count(*), sum(prompt_tokens), sum(output_tokens + thinking_tokens),"
    " percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_s), sum(cost_usd),"
    " count(*) FILTER (WHERE error IS NOT NULL)"
    " FROM serve.requests WHERE ts > now() - interval '30 days' GROUP BY 1, 2 ORDER BY 1, 2"
)


class Store(Protocol):
    def ping(self) -> bool: ...
    def companies(self) -> list[dict]: ...
    def company(self, ticker: str) -> dict | None: ...
    def search(self, cik: int, vector: Any, k: int) -> list[Hit]: ...
    def costs(self) -> list[dict]: ...


def make_pool(settings: Settings, conninfo: str | None = None, configure: Any = None):
    """The API's connection pool (not opened: the app's lifespan opens and closes it).

    check_connection makes a round-trip before a connection is handed out and replaces it if the
    server closed it; configure prepares every new connection as demo_db.connect did."""
    from psycopg_pool import ConnectionPool

    from filinglens.serve.cost_meter import pg_conninfo

    def prepare(con) -> None:
        from pgvector.psycopg import register_vector

        register_vector(con)
        # a plan per parameter set, as FL-M3 (a generic plan could skip the cik B-tree)
        con.execute("SET plan_cache_mode = force_custom_plan")

    return ConnectionPool(
        conninfo or pg_conninfo(),
        min_size=settings.pool_min,
        max_size=settings.pool_max,
        max_idle=settings.pool_max_idle_s,
        timeout=settings.pool_timeout_s,
        kwargs={"autocommit": True},
        configure=configure or prepare,
        check=ConnectionPool.check_connection,
        open=False,
        name="filinglens-api",
    )


class PgStore:
    """The demo database through the pool: each call borrows a checked connection."""

    def __init__(self, pool) -> None:
        self.pool = pool

    def _all(self, sql: str, params: dict | None = None) -> list[tuple]:
        with self.pool.connection() as con:
            return con.execute(sql, params).fetchall()

    def ping(self) -> bool:
        return self._all("SELECT 1")[0][0] == 1

    def companies(self) -> list[dict]:
        rows = self._all("SELECT ticker, sector, chunks FROM demo.companies ORDER BY ticker")
        return [{"ticker": t, "sector": s, "chunks": n} for t, s, n in rows]

    def company(self, ticker: str) -> dict | None:
        from filinglens.api.demo_db import COMPANY_SQL

        rows = self._all(COMPANY_SQL, {"ticker": ticker.upper()})
        if not rows:
            return None
        cik, t, sector, n = rows[0]
        return {"cik": cik, "ticker": t, "sector": sector, "chunks": n}

    def search(self, cik: int, vector: Any, k: int) -> list[Hit]:
        from filinglens.api.demo_db import SEARCH_SQL

        rows = self._all(SEARCH_SQL, {"q": vector, "cik": cik, "k": k})
        return [Hit(*r) for r in rows]

    def costs(self) -> list[dict]:
        rows = self._all(COSTS_SQL)
        keys = ("route", "backend", "requests", "prompt_tokens", "output_tokens",
                "latency_p95_s", "cost_usd", "errors")  # fmt: skip
        return [dict(zip(keys, r, strict=True)) for r in rows]


class PoolSink:
    """serve.cost_meter's request rows (same DDL, INSERT and columns as PostgresSink), written
    through the pool, so a connection Neon closed can't fail the metering of an answer."""

    def __init__(self, pool) -> None:
        self.pool = pool
        self._ready = False
        self._lock = threading.Lock()

    def write(self, record: dict) -> None:
        from filinglens.serve.cost_meter import COLUMNS, DDL, INSERT

        with self.pool.connection() as con:
            with self._lock:
                if not self._ready:  # CREATE ... IF NOT EXISTS, once per process
                    con.execute(DDL)
                    self._ready = True
            con.execute(INSERT, {c: record[c] for c in COLUMNS})


@dataclass
class Deps:
    store: Store
    embedder: Any  # .embed_queries(list[str]) -> (n, 768) array
    llm: Any  # serve.cost_meter.MeteredBackend (or a fake with the same chat())
    prices: Any  # serve.cost_meter.Prices
    pool: Any = None  # the connection pool, opened and closed by the app's lifespan
    cap: Any = None  # api.quota.PgDailyCap (or a fake with take()); None = no global cap


TRACER_NAME = "filinglens.api"
# FL-M9 T15: a visitor is waiting. Gemini's free tier usually answers in a few seconds, but a call
# sometimes hangs until its time limit (bench/ask_live_check_run1.json, _run2.json: 60 s; 1 of 32
# calls in bench/ask_stall_probe.json). So an attempt gets 8 s, and one that times out is retried
# once: cancelling it closes its connection, so the retry opens a new one. 24 s in all, below the
# Ask page's 30 s (site/src/lib/ask.ts), so the page gets the API's reason instead of guessing.
VISITOR_GEMINI: dict[str, Any] = {"timeout_s": 8.0, "retries_on_timeout": 1, "deadline_s": 24.0}
CREW_DEFAULTS = {"CREW_MAX_GEMINI_CALLS": "4", "CREW_BUDGET": "8192", "CREW_SEARCH_K": "20"}
FASTAPI_TELEMETRY: dict[str, Any] = {
    "tracing": True,
    "metrics": False,
    "logs": False,
    "auto_configure": False,
}


def crew_enabled(crew: Any) -> bool:
    return crew is not None or os.environ.get("FILINGLENS_CREW") == "1"


def crew_from_env():
    """The FL-M6 crew as run for its final test (budget 8192, 20 hits per search), with the T14
    guardrails on (questions come from outside); Gemini capped for the life of the process."""
    from filinglens.agents.crew import build_crew

    env = CREW_DEFAULTS | dict(os.environ)
    crew, _cap = build_crew(
        budget=int(env["CREW_BUDGET"]),
        max_gemini_calls=int(env["CREW_MAX_GEMINI_CALLS"]),
        user="api:crew",
        search_k=int(env["CREW_SEARCH_K"]),
        guardrails=True,
    )
    return crew


def visitor_gemini(key: str, rpm: int, quota: Any, **kwargs):
    """The public API's Gemini backend; `kwargs` (transport, clock, rng) are for tests."""
    from filinglens.serve.backends import GeminiBackend
    from filinglens.serve.router_inputs import GEMINI_MODEL

    return GeminiBackend(GEMINI_MODEL, key, rpm, quota, **VISITOR_GEMINI, **kwargs)


def default_deps(provider, settings: Settings) -> Deps:
    from filinglens.api.embedder import OnnxEmbedder
    from filinglens.serve.backends import DailyQuota
    from filinglens.serve.cost_meter import MeteredBackend, Prices

    env = os.environ
    embedder = OnnxEmbedder(
        Path(env.get("EMBED_MODEL", ONNX_DIR / "bge-base.eager-opt-int8.onnx")),
        Path(env.get("EMBED_TOKENIZER", ONNX_DIR / "bge-base.tokenizer.json")),
        threads=int(env.get("EMBED_THREADS", "1")),
    )
    key = env.get("GEMINI_API_KEY", "")
    quota = DailyQuota(
        int(env.get("GEMINI_RPD", "500")),
        Path(env.get("GEMINI_QUOTA_FILE", "data/interim/serve/gemini_quota.json")),
    )
    gemini = visitor_gemini(key, int(env.get("GEMINI_RPM", "15")), quota)
    prices = Prices.from_inputs(
        json.loads(Path(env.get("ROUTER_INPUTS", "bench/router_inputs.json")).read_text())
    )
    from filinglens.api.quota import PgDailyCap

    pool = make_pool(settings)
    llm = MeteredBackend(gemini, prices, [PoolSink(pool)], provider.get_tracer(TRACER_NAME))
    cap = PgDailyCap(pool, settings.gemini_daily_cap)  # always on in the real app
    return Deps(PgStore(pool), embedder, llm, prices, pool, cap)


class SearchIn(BaseModel):
    ticker: str = Field(min_length=1, max_length=10)
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=10, ge=1, le=20)


class AnswerIn(BaseModel):
    ticker: str = Field(min_length=1, max_length=10)
    question: str = Field(min_length=3, max_length=500)


class CrewIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)


CREW_KEYS = ("status", "answer", "citations", "problems", "attempts", "plan_source", "seconds")


def create_app(
    deps: Deps | None = None,
    crew: Any = None,
    tracer_provider: Any = None,
    settings: Settings | None = None,
    log_emit: Any = None,
    limiters: dict[str, Any] | None = None,
) -> FastAPI:
    """`deps`, `crew`, `tracer_provider`, `settings`, `log_emit` (where request log lines go)
    and `limiters` ({"answer": ..., "search": ...}, e.g. on a fake clock) for tests; None =
    build the real ones (settings from the environment)."""
    with_crew = crew_enabled(crew)
    settings = settings or Settings.from_env()  # validated now: a bad value fails at startup
    limiters = limiters or {
        "answer": SlidingWindowLimiter(settings.answer_per_min, 60.0),
        "search": SlidingWindowLimiter(settings.search_per_min, 60.0),
    }

    def rate_limited(name: str):
        """A dependency that spends one request of the client's allowance for route `name`."""

        def check(request: Request) -> None:
            ip = getattr(request.state, "client_ip", None) or "unknown"  # set by RequestLog
            decision = limiters[name].check(ip)
            if not decision.allowed:
                retry = max(1, math.ceil(decision.retry_after_s))
                raise HTTPException(
                    429,
                    {
                        "error": f"too many {name} requests from this address",
                        "retry_after_s": retry,
                    },
                    headers={"Retry-After": str(retry)},
                )

        return Depends(check)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        from filinglens.serve.tracing import install, provider_from_env

        fresh = None if tracer_provider else provider_from_env("filinglens-api")
        # Before the first request: FastAPI's own spans go to the global provider.
        provider = tracer_provider if fresh is None else install(fresh)
        app.state.deps = deps or default_deps(provider, settings)
        pool = app.state.deps.pool
        if pool is not None:
            pool.open(wait=False)  # min_size 0: nothing to wait for; connects on first use
        app.state.crew = crew or (crew_from_env() if with_crew else None)
        yield
        if pool is not None:
            pool.close()
        if fresh is not None and provider is fresh:
            # this app installed it: flush the batched spans
            fresh.shutdown()

    telemetry: Any = FASTAPI_TELEMETRY | (
        {"tracer_provider": tracer_provider} if tracer_provider else {}
    )
    app = FastAPI(title="FilingLens", version="0.1.0", lifespan=lifespan, telemetry=telemetry)
    # Starlette runs the last-added middleware first: RequestLog -> CORS -> BodyLimit -> routes,
    # so refusals by CORS and BodyLimit are logged, and a 413 still carries the CORS headers.
    app.add_middleware(BodyLimit, max_bytes=settings.max_body_bytes)
    if settings.allowed_origins:  # none configured: no CORS headers, so browsers can't call it
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.allowed_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["content-type", "x-user"],
            allow_credentials=False,
            max_age=600,
        )
    app.add_middleware(
        RequestLog, trusted_proxy_hops=settings.trusted_proxy_hops, emit=log_emit or stdout_line
    )

    def company_or_404(d: Deps, ticker: str) -> dict:
        company = d.store.company(ticker)
        if company is None:
            raise HTTPException(404, f"{ticker!r} isn't in the demo database: see /companies")
        return company

    def search(d: Deps, body: SearchIn | AnswerIn, k: int) -> tuple[dict, list[Hit]]:
        company = company_or_404(d, body.ticker)
        vector = d.embedder.embed_queries([body.question])[0]
        return company, d.store.search(company["cik"], vector, k)

    @app.get("/health")
    def health() -> dict:
        """Liveness only: no database call (see the module docstring)."""
        return {"status": "ok", "spend_usd": 0}

    @app.get("/ready")
    def ready():
        """The database answers through the pool, or 503 with the error type (no message: it
        could carry connection details)."""
        try:
            ok = app.state.deps.store.ping()
        except Exception as error:  # any failure means not ready; the type says which
            ok, kind = False, type(error).__name__
        else:
            kind = None if ok else "ping returned no row"
        if ok:
            return {"status": "ready", "database": True}
        return JSONResponse({"status": "not ready", "database": False, "error": kind}, 503)

    @app.get("/companies")
    def companies() -> dict:
        rows = app.state.deps.store.companies()
        return {"companies": rows, "count": len(rows)}

    @app.post("/search", dependencies=[rate_limited("search")])
    def search_route(body: SearchIn) -> dict:
        company, hits = search(app.state.deps, body, body.k)
        return {
            "ticker": company["ticker"],
            "question": body.question,
            "hits": [hit_json(h, company["cik"]) for h in hits],
            "method": "bge-base int8 query vector; exact inner product within the company",
        }

    @app.post("/answer", dependencies=[rate_limited("answer")])
    async def answer_route(body: AnswerIn, x_user: str = Header("anonymous")) -> dict:
        d: Deps = app.state.deps
        company, hits = await run_in_threadpool(search, d, body, ANSWER_CONTEXT_CHUNKS)
        if not hits:
            raise HTTPException(404, f"no excerpts for {company['ticker']}")
        if d.cap is not None:  # taken after the search, so a 404 doesn't spend an answer
            found = [hit_json(h, company["cik"]) for h in hits]
            try:
                await run_in_threadpool(d.cap.take)
            except CapReached as reached:
                retry = seconds_to_pacific_midnight()
                raise HTTPException(
                    503,
                    {"error": str(reached), "retry_after_s": retry, "hits": found},
                    headers={"Retry-After": str(retry)},
                ) from None
            except CapUnavailable as error:
                raise HTTPException(
                    503, {"error": f"answer cap unavailable ({error})", "hits": found}
                ) from None
        conv = answer_messages(company["ticker"], body.question, hits)
        reply = await d.llm.chat(
            conv, None, ANSWER_MAX_TOKENS, route="answer", user=x_user[:64] or "anonymous"
        )
        if reply.error:
            raise HTTPException(
                http_status_for(reply.error),
                {"error": reply.error[:200], "hits": [hit_json(h, company["cik"]) for h in hits]},
            )
        from filinglens.serve.cost_meter import request_cost

        usd, basis = request_cost(reply, d.prices)
        return {
            "ticker": company["ticker"],
            "question": body.question,
            "answer": reply.text,
            "citations": citations(reply.text, hits, company["cik"]),
            "model": reply.model,
            "latency_s": round(reply.latency_s, 3),
            "tokens": {"prompt": reply.prompt_tokens, "output": reply.output_tokens},
            "cost": {"list_price_usd": usd, "basis": basis, "actual_spend_usd": 0},
        }

    @app.get("/costs")
    def costs() -> dict:
        rows = app.state.deps.store.costs()
        return {
            "window": "last 30 days",
            "by_route_backend": rows,
            "list_price_usd_total": sum(r["cost_usd"] or 0 for r in rows),
            "actual_spend_usd": 0,
        }

    if with_crew:

        @app.post("/crew")
        async def crew_route(body: CrewIn) -> dict:
            from filinglens.agents.crew import answer

            result = await answer(app.state.crew, body.question)
            trace_id = format(trace.get_current_span().get_span_context().trace_id, "032x")
            return {k: result[k] for k in CREW_KEYS} | {
                "steps": result["trace"],
                "trace_id": trace_id,
            }

    return app


app = create_app()
