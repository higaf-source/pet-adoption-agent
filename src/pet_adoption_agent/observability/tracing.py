"""OpenTelemetry distributed tracing setup with Cloud Trace and OTLP support.

Links spans from the initial user request across coordinator routing, sub-agents,
LLM calls, tool invocations, policy guardrails, HITL pauses, and async background
memory consolidation (via OpenTelemetry span links).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import SERVICE_NAME, SERVICE_VERSION, Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Link, SpanContext, Status, StatusCode, Tracer

SERVICE_DEFAULT_NAME = "pet-adoption-agent"
SERVICE_DEFAULT_VERSION = "0.2.0"

_ACTIVE_PROVIDER: TracerProvider | None = None


class SpanRecorder(SpanExporter):
    """In-memory OpenTelemetry span exporter used for unit tests and local evaluation."""

    def __init__(self) -> None:
        self.spans: list[ReadableSpan] = []

    def export(self, spans: Any) -> SpanExportResult:
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True

    def clear(self) -> None:
        self.spans.clear()

    def names(self) -> list[str]:
        return [span.name for span in self.spans]


def configure_tracing(
    *,
    service_name: str = SERVICE_DEFAULT_NAME,
    service_version: str = SERVICE_DEFAULT_VERSION,
    otlp_endpoint: str | None = None,
    export_cloud_trace: bool = False,
    project_id: str | None = None,
    console_export: bool = False,
    in_memory_recorder: SpanRecorder | None = None,
) -> TracerProvider:
    """Configure an OpenTelemetry ``TracerProvider`` with the requested exporters."""
    global _ACTIVE_PROVIDER
    resource = Resource.create({SERVICE_NAME: service_name, SERVICE_VERSION: service_version})
    provider = TracerProvider(resource=resource)

    if in_memory_recorder is not None:
        provider.add_span_processor(SimpleSpanProcessor(in_memory_recorder))

    if console_export:
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

    if otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint)))

    if export_cloud_trace:
        from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter

        exporter = (
            CloudTraceSpanExporter(project_id=project_id)
            if project_id
            else CloudTraceSpanExporter()
        )
        provider.add_span_processor(BatchSpanProcessor(exporter))

    trace.set_tracer_provider(provider)
    _ACTIVE_PROVIDER = provider
    return provider


def get_tracer(name: str = SERVICE_DEFAULT_NAME) -> Tracer:
    """Return an OpenTelemetry tracer bound to the active provider."""
    provider = _ACTIVE_PROVIDER or trace.get_tracer_provider()
    return provider.get_tracer(name, SERVICE_DEFAULT_VERSION)


def current_span_context() -> SpanContext | None:
    """Return the active ``SpanContext`` if valid, else ``None``."""
    span = trace.get_current_span()
    ctx = span.get_span_context() if span else None
    if ctx and ctx.is_valid:
        return ctx
    return None


def current_trace_ids() -> tuple[str | None, str | None]:
    """Return hex-encoded ``(trace_id, span_id)`` for log correlation."""
    ctx = current_span_context()
    if ctx is None:
        return None, None
    return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")


def _safe_attr(value: Any) -> str | bool | int | float:
    if isinstance(value, (bool, int, float)):
        return value
    text = str(value)
    return text[:512] if len(text) > 512 else text


@contextmanager
def start_span(
    name: str,
    *,
    attributes: dict[str, Any] | None = None,
    tracer_name: str = SERVICE_DEFAULT_NAME,
) -> Iterator[Any]:
    """Context manager creating a child span with error recording."""
    tracer = get_tracer(tracer_name)
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for key, val in attributes.items():
                if val is not None:
                    span.set_attribute(key, _safe_attr(val))
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise


@contextmanager
def start_linked_span(
    name: str,
    *,
    parent_context: SpanContext | None = None,
    attributes: dict[str, Any] | None = None,
    tracer_name: str = SERVICE_DEFAULT_NAME,
) -> Iterator[Any]:
    """Start a root span for async background work linked to the triggering request span."""
    tracer = get_tracer(tracer_name)
    links = [Link(parent_context)] if parent_context and parent_context.is_valid else None
    with tracer.start_as_current_span(name, context=trace.set_span_in_context(trace.INVALID_SPAN), links=links) as span:
        if attributes:
            for key, val in attributes.items():
                if val is not None:
                    span.set_attribute(key, _safe_attr(val))
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise
