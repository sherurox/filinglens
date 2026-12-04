"""Jaeger trace checker (FL-M7 T11) on synthetic OTLP JSON shaped like Jaeger v2's /api/v3."""

from __future__ import annotations

import json

from filinglens.serve import trace_check as tc

TRACE = "01ae731b9936007457c5aa1dc4ade84b"


def span(sid, name, parent=None, kind=1, start=0, **attrs):
    return {
        "traceId": TRACE,
        "spanId": sid,
        "parentSpanId": parent or "",
        "name": name,
        "kind": kind,
        "startTimeUnixNano": str(1_000 + start),
        "endTimeUnixNano": str(2_000_000 + start),
        "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in attrs.items()],
        "status": {},
    }


def good_spans():
    return {
        "fastapi": [
            span("01", "POST /crew", kind=2),
            span("02", "fastapi.endpoint", "01", start=1),
        ],
        "test": [
            span("03", "invoke_agent filinglens-crew", "02", start=2),
            span("04", "crew plan", "03", start=3),
            span(
                "05", "chat gptq-w4a16", "04", kind=3, start=4, **{"gen_ai.provider.name": "vllm"}
            ),
            span("06", "crew retrieve", "03", start=5),
            span("07", "execute_tool search_filings", "06", start=6),
            span("08", "crew write", "03", start=7),
            span("09", "chat gemini-3.1-flash-lite", "08", kind=3, start=8),
            span("10", "crew check", "03", start=9),
        ],
    }


def otlp(scopes):
    return {
        "result": {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {"key": "service.name", "value": {"stringValue": "filinglens-api"}}
                        ]
                    },
                    "scopeSpans": [{"scope": {"name": n}, "spans": s} for n, s in scopes.items()],
                }
            ]
        }
    }


def test_the_full_chain_passes_and_the_tree_nests():
    spans = tc.flatten([otlp(good_spans())])
    result = tc.check_chain(spans, TRACE)
    assert result["ok"], result["checks"]
    assert result["found"]["services"] == ["filinglens-api"]
    assert [m["under"] for m in result["found"]["model_calls"]] == ["crew plan", "crew write"]
    lines = tc.tree(spans)
    assert lines[0].startswith("POST /crew [SERVER")
    assert "\n      crew write [INTERNAL" in "\n".join(
        lines
    )  # depth 3: under server/endpoint/agent


def test_streamed_chunks_are_merged():
    scopes = good_spans()
    first, second = otlp({"fastapi": scopes["fastapi"]}), otlp({"test": scopes["test"]})
    chunks = tc.json_objects(json.dumps(first) + "\n" + json.dumps(second))
    assert len(chunks) == 2
    assert tc.check_chain(tc.flatten(chunks), TRACE)["ok"]


def test_a_broken_link_fails_its_check():
    scopes = good_spans()
    scopes["test"][0]["parentSpanId"] = "01"  # agent directly under the server span
    result = tc.check_chain(tc.flatten([otlp(scopes)]), TRACE)
    assert not result["ok"] and not result["checks"]["agent_under_endpoint"]
    assert result["checks"]["endpoint_under_server"]


def test_two_roots_a_missing_writer_call_or_a_foreign_trace_fail():
    scopes = good_spans()
    scopes["test"] = [s for s in scopes["test"] if not s["name"].startswith("chat gemini")]
    scopes["test"].append(span("99", "GET /health", kind=2))
    result = tc.check_chain(tc.flatten([otlp(scopes)]), TRACE)
    assert not result["checks"]["root_is_fastapi_server_span"]
    assert not result["checks"]["writer_call_under_write"]
    assert not tc.check_chain(tc.flatten([otlp(good_spans())]), "f" * 32)["checks"]["one_trace"]


def test_attribute_values_are_typed():
    assert tc.attr_value({"intValue": "42"}) == 42
    assert tc.attr_value({"arrayValue": {"values": [{"stringValue": "stop"}]}}) == ["stop"]
    assert tc.attr_value({"boolValue": True}) is True


def test_a_trace_counts_as_read_once_its_root_is_in_and_a_reread_matches():
    spans = tc.flatten([otlp(good_spans())])
    partial = [s for s in spans if s["parent_span_id"] is not None][:4]  # first batch: no root
    assert not tc.complete(partial, -1) and not tc.complete(partial, len(partial))
    assert not tc.complete(spans, -1)  # root in, but not yet read twice
    assert tc.complete(spans, len(spans))
    assert not tc.complete([], 0)
