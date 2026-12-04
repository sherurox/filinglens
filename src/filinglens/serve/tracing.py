"""Tracing setup for the API and the crew (FL-M7 T10).

One TracerProvider per process, named by service. Exporters come from the environment:
- OTEL_EXPORTER_OTLP_ENDPOINT (e.g. http://127.0.0.1:4318, Jaeger v2 in compose): OTLP over
  HTTP/protobuf to <endpoint>/v1/traces, through a BatchSpanProcessor, so a request never waits
  on the collector; if the collector is down, spans are lost, requests are not.
- OTEL_CONSOLE=1: one JSON line per span on stdout (FL-M5's Cloud Run setting, unchanged).
With neither, spans are still created (the cost meter stores real trace ids) and dropped.

`install()` makes the provider the global one, so code that asks `trace.get_tracer()` (the cost
meter's default, the crew) joins the same traces. OpenTelemetry allows that once per process; a
second call keeps the first provider (and logs a warning).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider

OTLP_TRACES_PATH = "/v1/traces"


def otlp_traces_url(endpoint: str) -> str:
    return endpoint.rstrip("/") + OTLP_TRACES_PATH


def provider_from_env(service: str, env: Mapping[str, str] | None = None) -> TracerProvider:
    env = os.environ if env is None else env
    provider = TracerProvider(resource=Resource.create({"service.name": service}))
    if env.get("OTEL_CONSOLE") == "1":
        from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

        # out= explicitly: the exporter's default is the sys.stdout of the moment its module was
        # first imported, which may no longer be the process's stdout
        exporter = ConsoleSpanExporter(
            out=sys.stdout, formatter=lambda s: s.to_json(indent=None) + "\n"
        )
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    endpoint = env.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    if endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        except ImportError as error:
            raise SystemExit(
                "OTEL_EXPORTER_OTLP_ENDPOINT is set but the OTLP exporter isn't installed:"
                " run with `uv run --group api`"
            ) from error
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_traces_url(endpoint)))
        )
    return provider


def install(provider: TracerProvider):
    """Make `provider` the global one (once per process); returns the global provider."""
    trace.set_tracer_provider(provider)
    return trace.get_tracer_provider()
