import json
import os
import time
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

from nimbus.models import Trace
from sqlalchemy import select


def setup():
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if endpoint and not isinstance(trace.get_tracer_provider(), TracerProvider):
        provider = TracerProvider(resource=Resource.create({"service.name": "nimbus-agent"}))
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint + "/v1/traces", timeout=3)))
        trace.set_tracer_provider(provider)


def safe(value):
    serialized = json.dumps(value, ensure_ascii=False, default=str)
    for name, secret in os.environ.items():
        if ("TOKEN" in name or "API_KEY" in name) and len(secret) >= 4:
            serialized = serialized.replace(secret, "[REDACTED]")
    return json.loads(serialized)


def usage_summary(database, request_id):
    with database.session() as session:
        rows = list(session.scalars(select(Trace).where(Trace.request_id == request_id)))
    calls = [row for row in rows if row.name == "llm.start"]
    results = [row.data for row in rows if row.name == "llm.end"]
    measured = [row["usage"] for row in results if row.get("usage")]
    costs = [row["cost"] for row in results if row.get("cost") is not None]
    return {"llm_calls": len(calls), "llm_retries": sum(bool(row.get("retry")) for row in results),
            "input_tokens_reported": sum(row.get("prompt_tokens", 0) for row in measured),
            "output_tokens_reported": sum(row.get("completion_tokens", 0) for row in measured),
            "usage_complete": bool(calls) and len(measured) == len(calls),
            "cost": sum(costs) if calls and len(costs) == len(calls) else None,
            "cost_known_subtotal": sum(costs),
            "tool_calls": sum(row.name == "tool.start" for row in rows),
            "tool_retries": sum(row.name == "tool.retry" and bool(row.data.get("retry")) for row in rows)}


class Recorder:
    def __init__(self, database, request_id):
        self.database = database
        self.request_id = request_id
        self.tracer = trace.get_tracer("nimbus")

    def event(self, name, data):
        data = safe(data)
        with self.database.session() as session:
            session.add(Trace(request_id=self.request_id, name=name, time=time.time(), data=data))
        trace.get_current_span().add_event(name, {"data": json.dumps(data, ensure_ascii=False)})

    @contextmanager
    def span(self, name):
        started = time.perf_counter()
        with self.tracer.start_as_current_span(name, attributes={"request_id": self.request_id}):
            try:
                yield
            except BaseException as error:
                self.event(name + ".end", {"duration": time.perf_counter() - started, "error": type(error).__name__})
                raise
            else:
                self.event(name + ".end", {"duration": time.perf_counter() - started, "status": "ok"})
