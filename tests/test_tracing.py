"""Tracing (FL-M7 T10): one trace from the API's server span through the crew to the model calls.

In-memory span exporter, fake tools and fake model backends: no network, no database, no GPU.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

from filinglens.serve import tracing
from filinglens.serve.backends import Reply
from filinglens.serve.cost_meter import MemorySink, MeteredBackend, Prices

PRICES = Prices(0.25, 1.50, 0.1817, {"vllm": 64.1, "gguf": 75.0})
QUESTION = "What does Delta Air Lines (DAL) say about fuel price risk in its 10-K for fiscal 2023?"
HIT = {
    "chunk_id": "c1",
    "fiscal_year": 2023,
    "report_date": "2023-12-31",
    "filing_url": "https://www.sec.gov/Archives/edgar/data/27904/x.htm",
    "heading": "Fuel",
    "text": "Jet fuel prices may rise sharply and reduce our margins.",
    "rerank_score": 0.9,
    "dense_score": 0.5,
}


def memory_provider():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def one(spans, name):
    found = [s for s in spans if s.name == name]
    assert len(found) == 1, (name, [s.name for s in spans])
    return found[0]


# ---------------------------------------------------------------- setup


def test_otlp_url_and_console_export(capsys):
    assert tracing.otlp_traces_url("http://127.0.0.1:4318/") == "http://127.0.0.1:4318/v1/traces"
    provider = tracing.provider_from_env("svc", {"OTEL_CONSOLE": "1"})
    with provider.get_tracer("t").start_as_current_span("hello"):
        pass
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["name"] == "hello"
    assert line["resource"]["attributes"]["service.name"] == "svc"


def test_no_exporter_without_settings_and_a_batched_one_with_an_endpoint():
    quiet = tracing.provider_from_env("svc", {})
    assert quiet._active_span_processor._span_processors == ()
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http")
    provider = tracing.provider_from_env(
        "svc", {"OTEL_EXPORTER_OTLP_ENDPOINT": "http://127.0.0.1:9"}
    )
    (processor,) = provider._active_span_processor._span_processors
    assert type(processor).__name__ == "BatchSpanProcessor"
    provider.shutdown()  # nothing recorded, so nothing is sent


# ---------------------------------------------------------------- the crew


def crew_module():
    pytest.importorskip("workflows")  # the `agents` group (python-ci installs it)
    from filinglens.agents import crew

    return crew


class FakeModel:
    def __init__(self, name: str, replies: list[Reply]) -> None:
        self.name, self.model, self.replies = name, f"{name}-model", list(replies)

    async def chat(self, conv, schema=None, max_tokens=400):
        return self.replies.pop(0)


class FakeTools:
    def company(self, ticker):
        return {"ticker": ticker}

    async def search_filings(self, company, query, years, k):
        return {"company": {"ticker": company}, "hits": [HIT]}

    def get_financials(self, company, years):
        raise AssertionError("the question asks for no figures")


def fake_crew(tracer):
    down = Reply("vllm", "vllm-model", "", 0, 0, 0, 0.01, None, "HTTP 503: down")
    draft = Reply(
        "gemini", "gemini-model", "Jet fuel prices may rise [1].", 120, 9, 0, 0.02, "STOP"
    )
    planner = MeteredBackend(FakeModel("vllm", [down]), PRICES, [MemorySink()], tracer)
    writer = MeteredBackend(FakeModel("gemini", [draft]), PRICES, [MemorySink()], tracer)
    return crew_module().Crew(
        tools=FakeTools(),
        planner=planner.chat,
        writer=writer.chat,
        budget=512,
        count=lambda texts: [len(t.split()) for t in texts],
        user="test",
        tracer=tracer,
    )


def test_one_trace_from_the_agent_to_its_steps_tools_and_model_calls():
    provider, exporter = memory_provider()
    crew = fake_crew(provider.get_tracer("test"))
    out = asyncio.run(crew_module().answer(crew, QUESTION))
    assert out["status"] == "answered" and out["plan_source"] == "fallback"
    spans = exporter.get_finished_spans()
    assert len({s.context.trace_id for s in spans}) == 1
    agent = one(spans, "invoke_agent filinglens-crew")
    assert agent.parent is None
    assert agent.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert agent.attributes["filinglens.status"] == "answered"
    steps = {n: one(spans, f"crew {n}") for n in ("plan", "retrieve", "write", "check")}
    assert all(s.parent.span_id == agent.context.span_id for s in steps.values())
    planner_call = one(spans, "chat vllm-model")
    assert planner_call.parent.span_id == steps["plan"].context.span_id
    assert planner_call.status.status_code == StatusCode.ERROR  # the 503 is visible in the trace
    assert one(spans, "chat gemini-model").parent.span_id == steps["write"].context.span_id
    tool = one(spans, "execute_tool search_filings")
    assert tool.parent.span_id == steps["retrieve"].context.span_id
    assert tool.attributes["gen_ai.tool.name"] == "search_filings"
    assert steps["plan"].attributes["filinglens.source"] == "fallback"  # _trace info on the span
    assert steps["check"].attributes["filinglens.ok"] is True


# ---------------------------------------------------------------- the API


class PingStore:
    def ping(self):
        return True


def api_app(provider, crew=None):
    pytest.importorskip("fastapi")  # the `api` group
    from filinglens.api.app import Deps, create_app

    return create_app(Deps(PingStore(), None, None, PRICES), crew=crew, tracer_provider=provider)


def client_for(app):
    from fastapi.testclient import TestClient

    return TestClient(app)


def test_crew_route_is_one_trace_from_fastapi_down_to_the_model_calls():
    provider, exporter = memory_provider()
    app = api_app(provider, crew=fake_crew(provider.get_tracer("test")))
    with client_for(app) as client:
        r = client.post("/crew", json={"question": QUESTION})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "answered" and len(body["trace_id"]) == 32
    assert [s["step"] for s in body["steps"]] == ["plan", "retrieve", "write", "check"]
    spans = exporter.get_finished_spans()
    assert {format(s.context.trace_id, "032x") for s in spans} == {body["trace_id"]}
    server = one(spans, "POST /crew")  # FastAPI's own server span (FastAPI 0.165 telemetry)
    assert server.parent is None and server.kind == SpanKind.SERVER
    assert server.attributes["http.route"] == "/crew"
    endpoint = one(spans, "fastapi.endpoint")
    assert endpoint.parent.span_id == server.context.span_id
    agent = one(spans, "invoke_agent filinglens-crew")
    assert agent.parent.span_id == endpoint.context.span_id
    write = one(spans, "crew write")
    assert write.parent.span_id == agent.context.span_id
    assert one(spans, "chat gemini-model").parent.span_id == write.context.span_id


def test_server_spans_for_every_route_and_crew_is_off_by_default(monkeypatch):
    monkeypatch.delenv("FILINGLENS_CREW", raising=False)
    provider, exporter = memory_provider()
    app = api_app(provider)
    with client_for(app) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/crew", json={"question": QUESTION}).status_code == 404
    server = one(exporter.get_finished_spans(), "GET /health")
    assert server.kind == SpanKind.SERVER and server.parent is None
    assert server.attributes["http.route"] == "/health"


def test_a_caller_traceparent_is_joined_and_nothing_else_is():
    provider, exporter = memory_provider()
    app = api_app(provider)
    caller_trace, caller_span = "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7"
    header = {"traceparent": f"00-{caller_trace}-{caller_span}-01"}
    outer = provider.get_tracer("test").start_span("unrelated span active in the test process")
    with trace.use_span(outer), client_for(app) as client:  # must not become the parent
        assert client.get("/health", headers=header).status_code == 200
        assert client.get("/health").status_code == 200
    outer.end()
    joined, fresh = [s for s in exporter.get_finished_spans() if s.name == "GET /health"]
    assert format(joined.context.trace_id, "032x") == caller_trace
    assert format(joined.parent.span_id, "016x") == caller_span and joined.parent.is_remote
    assert fresh.parent is None and fresh.context.trace_id != outer.context.trace_id
