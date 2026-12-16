"""Structured JSON logging with PII redaction, trace correlation, and intent/outcome capture.

Outputs single-line JSON compatible with Google Cloud Logging (``severity``,
``logging.googleapis.com/trace``, ``logging.googleapis.com/spanId``) using ``structlog``.
"""

from __future__ import annotations

import logging
import sys
import time
import uuid
from dataclasses import dataclass
from typing import Any, TextIO

import structlog

from ..security.pii import PiiScrubber, RegexPiiScrubber
from .tracing import current_trace_ids

_DEFAULT_SCRUBBER: PiiScrubber = RegexPiiScrubber()


def _add_cloud_logging_fields(
    project_id: str | None,
) -> structlog.types.Processor:
    def _processor(_logger: Any, method_name: str, event_dict: dict[str, Any]) -> dict[str, Any]:
        event_dict.setdefault("severity", method_name.upper())
        event_dict.setdefault("service", "pet-adoption-agent")
        trace_id, span_id = current_trace_ids()
        if trace_id:
            event_dict.setdefault("trace_id", trace_id)
            if project_id:
                event_dict.setdefault(
                    "logging.googleapis.com/trace",
                    f"projects/{project_id}/traces/{trace_id}",
                )
        if span_id:
            event_dict.setdefault("span_id", span_id)
            event_dict.setdefault("logging.googleapis.com/spanId", span_id)
        return event_dict

    return _processor


def _redact_pii_processor(scrubber: PiiScrubber) -> structlog.types.Processor:
    def _processor(_logger: Any, _method_name: str, event_dict: dict[str, Any]) -> dict[str, Any]:
        return scrubber.redact_structure(event_dict)

    return _processor


def configure_logging(
    *,
    level: str = "INFO",
    stream: TextIO | None = None,
    project_id: str | None = None,
    scrubber: PiiScrubber | None = None,
) -> None:
    """Configure ``structlog`` to emit PII-scrubbed, Cloud Logging-ready JSON lines."""
    global _DEFAULT_SCRUBBER
    active_scrubber = scrubber or RegexPiiScrubber()
    _DEFAULT_SCRUBBER = active_scrubber

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    target_stream = stream if stream is not None else sys.stderr

    handler = logging.StreamHandler(target_stream)
    handler.setLevel(numeric_level)
    handler.setFormatter(logging.Formatter("%(message)s"))

    pkg_logger = logging.getLogger("pet_adoption_agent")
    pkg_logger.handlers.clear()
    pkg_logger.addHandler(handler)
    pkg_logger.setLevel(numeric_level)
    pkg_logger.propagate = False

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True, key="timestamp"),
            _add_cloud_logging_fields(project_id),
            _redact_pii_processor(active_scrubber),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(sort_keys=True),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str = "pet_adoption_agent") -> structlog.stdlib.BoundLogger:
    """Return a structured logger bound under the ``pet_adoption_agent`` hierarchy."""
    if not name.startswith("pet_adoption_agent"):
        name = f"pet_adoption_agent.{name}"
    return structlog.get_logger(name)


@dataclass(frozen=True)
class ActionIntent:
    """Handle linking a logged ``action_intent`` event to its ``action_outcome`` event."""

    action_id: str
    action_type: str
    target: str
    intended_goal: str
    started_monotonic: float


class IntentOutcomeLogger:
    """Records matched ``action_intent`` (pre-execution) and ``action_outcome`` (post) events."""

    def __init__(self, logger: structlog.stdlib.BoundLogger | None = None) -> None:
        self._logger = logger or get_logger("intent_outcome")

    def log_intent(
        self,
        *,
        action_type: str,
        target: str,
        intended_goal: str,
        agent_name: str | None = None,
        session_id: str | None = None,
        arguments: dict[str, Any] | None = None,
        action_id: str | None = None,
    ) -> ActionIntent:
        """Emit an ``action_intent`` record before executing a tool, model, or agent step."""
        intent = ActionIntent(
            action_id=action_id or uuid.uuid4().hex[:12],
            action_type=action_type,
            target=target,
            intended_goal=intended_goal,
            started_monotonic=time.monotonic(),
        )
        self._logger.info(
            "action_intent",
            action_id=intent.action_id,
            action_type=action_type,
            target=target,
            intended_goal=intended_goal,
            agent_name=agent_name,
            session_id=session_id,
            arguments=arguments or {},
        )
        return intent

    def log_outcome(
        self,
        intent: ActionIntent,
        *,
        status: str,
        intent_matched: bool,
        summary: str,
        agent_name: str | None = None,
        session_id: str | None = None,
        error_code: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Emit an ``action_outcome`` record paired with a prior ``ActionIntent``."""
        latency_ms = round((time.monotonic() - intent.started_monotonic) * 1000.0, 2)
        payload: dict[str, Any] = {
            "action_id": intent.action_id,
            "action_type": intent.action_type,
            "target": intent.target,
            "intended_goal": intent.intended_goal,
            "status": status,
            "intent_matched": intent_matched,
            "summary": summary,
            "latency_ms": latency_ms,
            "agent_name": agent_name,
            "session_id": session_id,
            "error_code": error_code,
            "metadata": metadata or {},
        }
        if status == "error":
            self._logger.error("action_outcome", **payload)
        elif status in {"blocked_by_policy", "rejected_by_human"}:
            self._logger.warning("action_outcome", **payload)
        else:
            self._logger.info("action_outcome", **payload)


# Ensure structured JSON stderr defaults at import time before CLI/runtime configures level.
if not logging.getLogger("pet_adoption_agent").handlers:
    configure_logging(level="WARNING")
