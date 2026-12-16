"""ADK observability plugin: JSON logs, Intent vs. Outcome, OTel spans, and async memory sync."""

from __future__ import annotations

from typing import Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from opentelemetry.trace import Span, Status, StatusCode

from ..memory.consolidator import AsyncMemoryConsolidator
from ..observability.logging import ActionIntent, IntentOutcomeLogger, get_logger
from ..observability.tracing import get_tracer

_TOOL_GOALS: dict[str, str] = {
    "record_adopter_intake_preferences": "Persist updated adopter location, species, household, and trait preferences.",
    "query_rescuegroups_adoptable_pets": "Retrieve and rank structured adoptable pet listings matching saved preferences.",
    "generate_external_adoption_search_links": "Build pre-filled Petfinder and Adopt-a-Pet search links.",
    "save_adopter_shortlist_note": "Save a favorite pet and personal note to the adopter's persistent shortlist.",
    "recall_adopter_long_term_memory": "Recall relevant PII-scrubbed long-term memories across sessions.",
    "draft_shelter_adoption_inquiry": "Draft an adoption inquiry for adopter review without sending externally.",
    "submit_shelter_adoption_inquiry": "Submit an approved adoption inquiry to a shelter (HITL-gated).",
    "schedule_shelter_meet_and_greet": "Request an approved shelter meet-and-greet visit (HITL-gated).",
    "delete_adopter_memory_profile": "Permanently delete the adopter's stored memory profile (HITL-gated).",
    "transfer_to_agent": "Delegate execution to a specialized sub-agent.",
}


def _session_id_from(ctx: Any) -> str | None:
    session = getattr(ctx, "session", None)
    if session is None:
        inv = getattr(ctx, "_invocation_context", None)
        session = getattr(inv, "session", None) if inv else None
    sid = getattr(session, "id", None)
    return str(sid) if sid else None


def _invocation_id_from(ctx: Any) -> str:
    inv_id = getattr(ctx, "invocation_id", None)
    if inv_id:
        return str(inv_id)
    inv = getattr(ctx, "_invocation_context", None)
    return str(getattr(inv, "invocation_id", "inv"))


class ObservabilityPlugin(BasePlugin):
    """Tracks Intent vs. Outcome, OpenTelemetry spans, and async session-memory sync."""

    def __init__(
        self,
        *,
        consolidator: AsyncMemoryConsolidator | None = None,
    ) -> None:
        super().__init__(name="adoption_observability")
        self.consolidator = consolidator
        self._logger = get_logger("plugins.observability")
        self._intent_logger = IntentOutcomeLogger(self._logger)
        self._active_intents: dict[str, ActionIntent] = {}
        self._active_spans: dict[str, Span] = {}

    def _start_tracked_span(self, key: str, name: str, attributes: dict[str, Any]) -> None:
        tracer = get_tracer()
        span = tracer.start_span(name)
        for attr_key, attr_val in attributes.items():
            if attr_val is not None:
                span.set_attribute(attr_key, str(attr_val)[:256] if not isinstance(attr_val, (bool, int, float)) else attr_val)
        self._active_spans[key] = span

    def _end_tracked_span(self, key: str, *, error: Exception | None = None, attributes: dict[str, Any] | None = None) -> None:
        span = self._active_spans.pop(key, None)
        if span is None:
            return
        if attributes:
            for attr_key, attr_val in attributes.items():
                if attr_val is not None:
                    span.set_attribute(attr_key, str(attr_val)[:256] if not isinstance(attr_val, (bool, int, float)) else attr_val)
        if error is not None:
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, str(error)))
        span.end()

    async def before_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        key = f"agent:{_invocation_id_from(callback_context)}:{agent.name}"
        sid = _session_id_from(callback_context)
        self._start_tracked_span(key, f"agent.{agent.name}", {"agent.name": agent.name, "session.id": sid})
        self._active_intents[key] = self._intent_logger.log_intent(
            action_type="agent_step",
            target=agent.name,
            intended_goal=f"Execute specialist agent `{agent.name}`.",
            agent_name=agent.name,
            session_id=sid,
        )
        return None

    async def after_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        key = f"agent:{_invocation_id_from(callback_context)}:{agent.name}"
        sid = _session_id_from(callback_context)
        intent = self._active_intents.pop(key, None)
        if intent is not None:
            self._intent_logger.log_outcome(
                intent,
                status="success",
                intent_matched=True,
                summary=f"Agent `{agent.name}` completed its turn.",
                agent_name=agent.name,
                session_id=sid,
            )
        self._end_tracked_span(key, attributes={"outcome.status": "success"})
        return None

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        agent_name = getattr(callback_context, "agent_name", "unknown")
        model = str(getattr(llm_request, "model", "unknown"))
        key = f"model:{_invocation_id_from(callback_context)}:{agent_name}"
        sid = _session_id_from(callback_context)
        self._start_tracked_span(
            key,
            "llm.generate",
            {"agent.name": agent_name, "gen_ai.request.model": model, "session.id": sid},
        )
        self._active_intents[key] = self._intent_logger.log_intent(
            action_type="model_call",
            target=model,
            intended_goal=f"Generate response or tool call for `{agent_name}`.",
            agent_name=agent_name,
            session_id=sid,
        )
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        agent_name = getattr(callback_context, "agent_name", "unknown")
        key = f"model:{_invocation_id_from(callback_context)}:{agent_name}"
        sid = _session_id_from(callback_context)
        usage = getattr(llm_response, "usage_metadata", None)
        total_tokens = getattr(usage, "total_token_count", None) if usage else None
        intent = self._active_intents.pop(key, None)
        if intent is not None:
            self._intent_logger.log_outcome(
                intent,
                status="success",
                intent_matched=True,
                summary=f"Model responded for `{agent_name}`.",
                agent_name=agent_name,
                session_id=sid,
                metadata={"total_tokens": total_tokens} if total_tokens is not None else {},
            )
        self._end_tracked_span(key, attributes={"gen_ai.usage.total_tokens": total_tokens})
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        tool_name = getattr(tool, "name", "unknown_tool")
        call_id = str(getattr(tool_context, "function_call_id", None) or tool_name)
        key = f"tool:{_invocation_id_from(tool_context)}:{call_id}"
        sid = _session_id_from(tool_context)
        agent_name = getattr(tool_context, "agent_name", None)
        self._start_tracked_span(
            key,
            f"tool.{tool_name}",
            {"tool.name": tool_name, "agent.name": agent_name, "session.id": sid},
        )
        # Note: `arguments` are automatically PII-scrubbed by the structlog processor chain.
        self._active_intents[key] = self._intent_logger.log_intent(
            action_type="tool_call",
            target=tool_name,
            intended_goal=_TOOL_GOALS.get(tool_name, f"Invoke tool `{tool_name}`."),
            agent_name=agent_name,
            session_id=sid,
            arguments=dict(tool_args or {}),
            action_id=call_id[:24],
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        _ = tool_args
        tool_name = getattr(tool, "name", "unknown_tool")
        call_id = str(getattr(tool_context, "function_call_id", None) or tool_name)
        key = f"tool:{_invocation_id_from(tool_context)}:{call_id}"
        sid = _session_id_from(tool_context)
        agent_name = getattr(tool_context, "agent_name", None)
        status = str(result.get("status", "ok")) if isinstance(result, dict) else "ok"
        error_code = result.get("error_code") if isinstance(result, dict) else None
        intent_matched = status in {"ok", "saved", "awaiting_confirmation"}
        summary = (
            str(result.get("message") or f"Tool `{tool_name}` returned status='{status}'.")
            if isinstance(result, dict)
            else f"Tool `{tool_name}` completed."
        )
        intent = self._active_intents.pop(key, None)
        if intent is not None:
            self._intent_logger.log_outcome(
                intent,
                status="success" if status in {"ok", "saved"} else status,
                intent_matched=intent_matched,
                summary=summary[:240],
                agent_name=agent_name,
                session_id=sid,
                error_code=str(error_code) if error_code else None,
            )
        self._end_tracked_span(
            key,
            attributes={"outcome.status": status, "outcome.intent_matched": intent_matched},
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        _ = tool_args
        tool_name = getattr(tool, "name", "unknown_tool")
        call_id = str(getattr(tool_context, "function_call_id", None) or tool_name)
        key = f"tool:{_invocation_id_from(tool_context)}:{call_id}"
        sid = _session_id_from(tool_context)
        intent = self._active_intents.pop(key, None)
        if intent is not None:
            self._intent_logger.log_outcome(
                intent,
                status="error",
                intent_matched=False,
                summary=f"Tool `{tool_name}` raised {type(error).__name__}: {error}",
                session_id=sid,
                error_code=type(error).__name__,
            )
        self._end_tracked_span(key, error=error, attributes={"outcome.status": "error"})
        return None

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        # Close any orphaned spans from short-circuited guardrail/transfer callbacks.
        inv_prefix = f":{invocation_context.invocation_id}:"
        for key in [k for k in list(self._active_spans) if inv_prefix in k]:
            self._active_intents.pop(key, None)
            self._end_tracked_span(key, attributes={"outcome.status": "short_circuited"})

        # Trigger non-blocking async session sync into the ADK MemoryService.
        if self.consolidator is not None and getattr(invocation_context, "session", None) is not None:
            self.consolidator.schedule_session_sync(invocation_context.session)
