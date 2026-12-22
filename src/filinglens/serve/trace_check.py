"""Read one trace back from Jaeger and check the API -> crew -> model-call chain (FL-M7 T11, B6).

    uv run --group api python -m filinglens.serve.trace_check \
        --response bench/otel_crew_response.json

Input: the JSON a `POST /crew` returned (its `trace_id`). The trace is fetched from Jaeger v2's
query API v3 (GET /api/v3/traces/{trace_id}; OTLP JSON: result.resourceSpans[].scopeSpans[].spans[])
and written to bench/otel_trace.json: the raw OTLP, a flat span list and the checks.

The chain, each a parent -> child link in one trace:
1. one root, FastAPI's SERVER span "POST /crew";
2. fastapi.endpoint under it;
3. "invoke_agent filinglens-crew" under fastapi.endpoint;
4. the steps "crew plan", "crew retrieve", "crew write", "crew check" under the agent span;
5. a model call ("chat <model>", CLIENT) under "crew plan" (planner) and "crew write" (writer);
6. "execute_tool search_filings" under "crew retrieve".
Every span must carry the requested trace id. A step can occur twice (one revision of a draft).
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

JAEGER = "http://127.0.0.1:16686"
OUT = Path("bench/otel_trace.json")
SPAN_KIND = {
    0: "UNSPECIFIED",
    1: "INTERNAL",
    2: "SERVER",
    3: "CLIENT",
    4: "PRODUCER",
    5: "CONSUMER",
}
STEPS = ("plan", "retrieve", "write", "check")


def json_objects(text: str) -> list[dict]:
    """One or more JSON objects back to back (the v3 gateway may stream a trace in chunks)."""
    decoder, out, i = json.JSONDecoder(), [], 0
    text = text.strip()
    while i < len(text):
        obj, end = decoder.raw_decode(text, i)
        out.append(obj)
        i = end
        while i < len(text) and text[i].isspace():
            i += 1
    return out


def attr_value(v: dict):
    for key in ("stringValue", "boolValue", "doubleValue"):
        if key in v:
            return v[key]
    if "intValue" in v:
        return int(v["intValue"])
    if "arrayValue" in v:
        return [attr_value(x) for x in v["arrayValue"].get("values", [])]
    return None


def flatten(chunks: list[dict]) -> list[dict]:
    spans = []
    for chunk in chunks:
        for rs in chunk.get("result", {}).get("resourceSpans", []):
            resource = {
                a["key"]: attr_value(a["value"]) for a in rs["resource"].get("attributes", [])
            }
            for ss in rs.get("scopeSpans", []):
                scope = ss.get("scope", {}).get("name", "")
                for s in ss.get("spans", []):
                    start, end = int(s["startTimeUnixNano"]), int(s["endTimeUnixNano"])
                    spans.append(
                        {
                            "trace_id": s["traceId"],
                            "span_id": s["spanId"],
                            "parent_span_id": s.get("parentSpanId") or None,
                            "name": s["name"],
                            "kind": SPAN_KIND.get(s.get("kind", 0), str(s.get("kind"))),
                            "scope": scope,
                            "service": resource.get("service.name"),
                            "duration_ms": round((end - start) / 1e6, 3),
                            "start_ns": start,
                            "status": s.get("status", {}).get("code", "UNSET"),
                            "attributes": {
                                a["key"]: attr_value(a["value"]) for a in s.get("attributes", [])
                            },
                        }
                    )
    return sorted(spans, key=lambda s: s["start_ns"])


def check_chain(spans: list[dict], trace_id: str) -> dict:
    """Each check -> True/False, plus what was found."""
    by_id = {s["span_id"]: s for s in spans}
    named: dict[str, list[dict]] = {}
    for s in spans:
        named.setdefault(s["name"], []).append(s)

    def parent_name(s: dict) -> str | None:
        p = by_id.get(s["parent_span_id"]) if s["parent_span_id"] else None
        return p["name"] if p else None

    def all_under(name: str, parent: str) -> bool:
        return bool(named.get(name)) and all(parent_name(s) == parent for s in named[name])

    roots = [s for s in spans if s["parent_span_id"] is None]
    chats = [s for s in spans if s["name"].startswith("chat ")]
    checks = {
        "one_trace": bool(spans) and all(s["trace_id"] == trace_id for s in spans),
        "root_is_fastapi_server_span": len(roots) == 1
        and roots[0]["name"] == "POST /crew"
        and roots[0]["kind"] == "SERVER"
        and roots[0]["scope"] == "fastapi",
        "endpoint_under_server": all_under("fastapi.endpoint", "POST /crew"),
        "agent_under_endpoint": len(named.get("invoke_agent filinglens-crew", [])) == 1
        and all_under("invoke_agent filinglens-crew", "fastapi.endpoint"),
        "steps_under_agent": all(
            all_under(f"crew {step}", "invoke_agent filinglens-crew") for step in STEPS
        ),
        "planner_call_under_plan": any(
            parent_name(s) == "crew plan" and s["kind"] == "CLIENT" for s in chats
        ),
        "writer_call_under_write": any(
            parent_name(s) == "crew write" and s["kind"] == "CLIENT" for s in chats
        ),
        "search_tool_under_retrieve": all_under("execute_tool search_filings", "crew retrieve"),
        "no_orphans": all(
            s["parent_span_id"] is None or s["parent_span_id"] in by_id for s in spans
        ),
    }
    found = {
        "spans": len(spans),
        "names": dict(Counter(s["name"] for s in spans)),
        "services": sorted({s["service"] for s in spans if s["service"]}),
        "model_calls": [
            {
                "name": s["name"],
                "under": parent_name(s),
                "provider": s["attributes"].get("gen_ai.provider.name"),
                "input_tokens": s["attributes"].get("gen_ai.usage.input_tokens"),
                "output_tokens": s["attributes"].get("gen_ai.usage.output_tokens"),
                "duration_ms": s["duration_ms"],
                "status": s["status"],
            }
            for s in chats
        ],
    }
    return {"checks": checks, "ok": all(checks.values()), "found": found}


def tree(spans: list[dict]) -> list[str]:
    children: dict[str | None, list[dict]] = {}
    for s in spans:
        children.setdefault(s["parent_span_id"], []).append(s)
    lines: list[str] = []

    def walk(parent: str | None, depth: int) -> None:
        for s in children.get(parent, []):
            lines.append(f"{'  ' * depth}{s['name']} [{s['kind']}, {s['duration_ms']} ms]")
            walk(s["span_id"], depth + 1)

    walk(None, 0)
    return lines


def complete(spans: list[dict], previous_count: int) -> bool:
    """A trace is read back once its root is there and a second read found the same spans.

    The batch exporter sends spans in the order they end and the root (the server span) ends
    last, so its arrival means the rest has been sent; the repeat read is the safety margin."""
    has_root = any(s["parent_span_id"] is None for s in spans)
    return bool(spans) and has_root and len(spans) == previous_count


def fetch(trace_id: str, base: str, attempts: int, wait_s: float) -> tuple[str, list[dict]]:
    url = f"{base}/api/v3/traces/{trace_id}"
    last, previous = "", -1
    for i in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=10) as r:  # localhost only
                last = r.read().decode("utf-8")
            chunks = json_objects(last)
            spans = flatten(chunks)
            if complete(spans, previous):
                return url, chunks
            previous = len(spans)
        except OSError as error:  # 404 until the first batch arrives; refused if Jaeger is down
            last = f"{type(error).__name__}: {error}"
        if i + 1 < attempts:
            time.sleep(wait_s)
    raise SystemExit(f"trace {trace_id} at {url} not complete after {attempts} reads: {last[:200]}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--response", type=Path, required=True, help="the saved POST /crew response")
    p.add_argument("--jaeger", default=JAEGER)
    p.add_argument("--attempts", type=int, default=10)
    p.add_argument("--wait", type=float, default=3.0)
    args = p.parse_args(argv)
    response = json.loads(args.response.read_text())
    trace_id = response["trace_id"]
    url, chunks = fetch(trace_id, args.jaeger, args.attempts, args.wait)
    spans = flatten(chunks)
    result = check_chain(spans, trace_id)
    record = {
        "command": "uv run --group api python -m filinglens.serve.trace_check --response "
        + str(args.response),
        "fetched_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "trace_id": trace_id,
        "source": url,
        "response": {k: response.get(k) for k in ("status", "attempts", "plan_source", "seconds")},
        **result,
        "tree": tree(spans),
        "spans": spans,
        "otlp": chunks,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2) + "\n")
    shown = {k: record[k] for k in ("trace_id", "source", "response", "checks", "ok", "found")}
    print(json.dumps(shown, indent=2))
    print("\n".join(record["tree"]))
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
