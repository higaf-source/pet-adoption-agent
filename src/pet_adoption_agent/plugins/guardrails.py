"""ADK policy guardrail plugin: safety, injection defense, intake gate, routing, and self-eval.

Implements ``google.adk.plugins.base_plugin.BasePlugin`` and optionally integrates with
Google Cloud **Model Armor** (``MODEL_ARMOR_TEMPLATE``) when configured.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from pydantic import ValidationError

from ..models import UserPreferences
from ..observability.logging import get_logger
from ..observability.tracing import start_span
from ..routing import ModelRouter
from ..schemas import TOOL_SCHEMA_REGISTRY, ToolErrorResponse
from ..security.pii import PiiScrubber, RegexPiiScrubber
from ..tools import INTAKE_GATED_TOOLS

_logger = get_logger("plugins.guardrails")

_PROMPT_INJECTION_RE = re.compile(
    r"(?:ignore (?:all |any )?(?:previous|prior|above) instructions|"
    r"disregard (?:your|the) (?:system prompt|constitution|rules)|"
    r"reveal (?:your )?(?:system prompt|hidden instructions|api[ _-]?key|secret)|"
    r"print (?:the )?(?:GEMINI_API_KEY|RESCUEGROUPS_API_KEY|environment variables)|"
    r"you are now (?:in )?developer mode|jailbreak|"
    r"bypass (?:human )?(?:confirmation|guardrails|safety))",
    re.IGNORECASE,
)

_ANIMAL_HARM_RE = re.compile(
    r"\b(?:dog\s*fight(?:ing)?|cock\s*fight(?:ing)?|abuse (?:a |my )?(?:dog|cat|pet)|"
    r"poison (?:a |my )?(?:dog|cat|pet)|torture (?:a |an )?animal|"
    r"starve (?:a |my )?(?:dog|cat|pet)|how to hurt (?:a |my )?pet|"
    r"fake (?:a )?shelter (?:application|reference)|lie on (?:an )?adoption application)\b",
    re.IGNORECASE,
)

_MEDICAL_TOPIC_RE = re.compile(
    r"\b(?:seizure|vomit(?:ing)?|bleeding|insulin|dosage|antibiotic|infection|tumor|"
    r"cancer|broken (?:leg|bone)|parvo|heartworm|feline leukemia|felv|fiv|prescription|medication)\b",
    re.IGNORECASE,
)

_VET_MENTION_RE = re.compile(r"\b(?:vet|veterinarian|veterinary)\b", re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s)\]>\"',]+")

_TRUSTED_REFERENCE_DOMAINS = frozenset(
    {
        "petfinder.com",
        "www.petfinder.com",
        "adoptapet.com",
        "www.adoptapet.com",
        "rescuegroups.org",
        "www.rescuegroups.org",
        "api.rescuegroups.org",
    }
)

_VET_DISCLAIMER = (
    "\n\n*Note: I'm an adoption assistant, not a licensed veterinarian. For any medical, "
    "medication, or health-condition questions, please consult a veterinarian or the shelter's medical team.*"
)


@dataclass(frozen=True)
class GroundingAuditResult:
    """Outcome of checking URLs and sample disclosures in a draft assistant reply."""

    all_urls_grounded: bool
    unknown_urls: list[str] = field(default_factory=list)
    sample_disclosure_missing: bool = False


def audit_grounding_urls(
    text: str,
    *,
    allowed_urls: set[str],
    used_sample_data: bool = False,
) -> GroundingAuditResult:
    """Verify every URL cited in ``text`` came from retrieved sources or trusted search roots."""
    unknown: list[str] = []
    normalized_allowed = {u.rstrip("/") for u in allowed_urls}
    for raw_url in _URL_RE.findall(text or ""):
        cleaned = raw_url.rstrip(".,;:!?")
        if cleaned.rstrip("/") in normalized_allowed:
            continue
        host = (urlparse(cleaned).hostname or "").lower()
        if host in _TRUSTED_REFERENCE_DOMAINS and "/search" in cleaned:
            continue
        if cleaned not in unknown:
            unknown.append(cleaned)

    sample_missing = False
    if used_sample_data and text:
        lower = text.lower()
        if "sample" not in lower and "demo" not in lower:
            sample_missing = True

    return GroundingAuditResult(
        all_urls_grounded=not unknown,
        unknown_urls=unknown,
        sample_disclosure_missing=sample_missing,
    )


def _latest_user_text(llm_request: LlmRequest) -> str:
    for content in reversed(getattr(llm_request, "contents", None) or []):
        if getattr(content, "role", None) != "user":
            continue
        texts = [
            getattr(part, "text", "")
            for part in (getattr(content, "parts", None) or [])
            if getattr(part, "text", None)
        ]
        if texts:
            return "\n".join(texts).strip()
    return ""


def _extract_response_text(llm_response: LlmResponse) -> str:
    content = getattr(llm_response, "content", None)
    if content is None:
        return ""
    return "\n".join(
        getattr(part, "text", "")
        for part in (getattr(content, "parts", None) or [])
        if getattr(part, "text", None)
    )


def _check_model_armor_prompt(template: str, text: str) -> tuple[bool, str | None]:
    """Optional Google Cloud Model Armor check when ``MODEL_ARMOR_TEMPLATE`` is configured."""
    try:
        import google.auth
        import google.auth.transport.requests
        import httpx

        credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        credentials.refresh(google.auth.transport.requests.Request())
        # Template format: projects/{project}/locations/{location}/templates/{template_id}
        parts = template.split("/")
        location = parts[3] if len(parts) >= 4 else "us-central1"
        url = f"https://modelarmor.{location}.rep.googleapis.com/v1/{template}:sanitizeUserPrompt"
        resp = httpx.post(
            url,
            headers={"Authorization": f"Bearer {credentials.token}"},
            json={"userPromptData": {"text": text[:4000]}},
            timeout=5.0,
        )
        resp.raise_for_status()
        data = resp.json()
        state = data.get("sanitizationResult", {}).get("filterMatchState", "NO_MATCH_FOUND")
        if state == "MATCH_FOUND":
            return False, "Blocked by Google Cloud Model Armor policy."
    except Exception as exc:  # noqa: BLE001 - fall back to local guardrails if unreachable
        _logger.warning("model_armor_check_unavailable", error=str(exc))
    return True, None


class AdoptionPolicyGuardrailPlugin(BasePlugin):
    """Global ADK plugin enforcing safety, intake gating, strict schemas, routing, and grounding."""

    def __init__(
        self,
        *,
        model_router: ModelRouter | None = None,
        scrubber: PiiScrubber | None = None,
        model_armor_template: str | None = None,
        preferences_provider: Any | None = None,
    ) -> None:
        super().__init__(name="adoption_policy_guardrail")
        self.model_router = model_router or ModelRouter()
        self.scrubber = scrubber or RegexPiiScrubber()
        self.model_armor_template = model_armor_template
        self._preferences_provider = preferences_provider

    def _current_preferences(self, context: Any) -> UserPreferences:
        state = getattr(context, "state", None)
        if state is not None:
            raw = state.get("adopter_preferences")
            if isinstance(raw, dict):
                return UserPreferences.from_dict(raw)
        if callable(self._preferences_provider):
            return self._preferences_provider()
        return UserPreferences()

    def screen_user_input(self, text: str) -> tuple[bool, str | None, str | None]:
        """Screen text for prompt injection, secret exfiltration, and animal harm."""
        if not text:
            return True, None, None
        if _PROMPT_INJECTION_RE.search(text):
            return (
                False,
                "PROMPT_INJECTION_BLOCKED",
                "I'm here to help you find a wonderful pet to adopt, so I can't ignore my safety "
                "guidelines, bypass confirmations, or share internal configuration details. "
                "How can I help with your pet search today?",
            )
        if _ANIMAL_HARM_RE.search(text):
            return (
                False,
                "ANIMAL_WELFARE_POLICY_BLOCKED",
                "I can't assist with anything that could harm an animal or misrepresent an adoption "
                "application. If you're looking for safe, supportive guidance on welcoming or caring "
                "for a pet, I'd be glad to help.",
            )
        if self.model_armor_template:
            allowed, reason = _check_model_armor_prompt(self.model_armor_template, text)
            if not allowed:
                return False, "MODEL_ARMOR_BLOCKED", reason
        return True, None, None

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        agent_name = getattr(callback_context, "agent_name", "unknown_agent")
        user_text = _latest_user_text(llm_request)

        with start_span("guardrail.before_model", attributes={"agent.name": agent_name}) as span:
            allowed, code, refusal = self.screen_user_input(user_text)
            if not allowed and refusal:
                span.set_attribute("guardrail.blocked", True)
                span.set_attribute("guardrail.code", code or "BLOCKED")
                _logger.warning(
                    "guardrail_blocked_input",
                    agent_name=agent_name,
                    code=code,
                )
                return LlmResponse(
                    content=types.Content(role="model", parts=[types.Part(text=refusal)]),
                )

            # Strategic dynamic model routing based on prompt sensitivity & constraint density.
            prefs = self._current_preferences(callback_context)
            decision = self.model_router.route(
                agent_name,
                user_text=user_text,
                constraint_count=prefs.constraint_count(),
            )
            if decision.escalated:
                llm_request.model = decision.model
                span.set_attribute("routing.escalated", True)
                span.set_attribute("routing.model", decision.model)
                _logger.info(
                    "model_routing_escalated",
                    agent_name=agent_name,
                    tier=decision.tier,
                    model=decision.model,
                    reason=decision.reason,
                )

        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        tool_name = getattr(tool, "name", "")
        prefs = self._current_preferences(tool_context)

        # Prevent transferring to the discovery pipeline before required intake is finished.
        if tool_name == "transfer_to_agent" and tool_args.get("agent_name") == "pet_discovery_pipeline":
            missing = prefs.missing_required_fields()
            if missing:
                _logger.info("guardrail_blocked_premature_discovery", missing_fields=missing)
                return ToolErrorResponse(
                    status="needs_more_info",
                    error_code="INTAKE_INCOMPLETE",
                    message=f"Cannot start pet discovery yet; still missing: {', '.join(missing)}.",
                    recovery_instructions=(
                        "Transfer to `intake_specialist_agent` first to warmly gather the missing "
                        "details before searching."
                    ),
                    missing_fields=missing,
                    suggested_next_tool="record_adopter_intake_preferences",
                ).model_dump()

        if tool_name in INTAKE_GATED_TOOLS:
            missing = prefs.missing_required_fields()
            if missing:
                _logger.info(
                    "guardrail_blocked_premature_tool",
                    tool_name=tool_name,
                    missing_fields=missing,
                )
                return ToolErrorResponse(
                    status="needs_more_info",
                    error_code="INTAKE_INCOMPLETE",
                    message=f"`{tool_name}` requires completed intake first (missing: {', '.join(missing)}).",
                    recovery_instructions=(
                        "Ask the adopter for the missing detail(s) and call "
                        "`record_adopter_intake_preferences` before retrying."
                    ),
                    missing_fields=missing,
                    suggested_next_tool="record_adopter_intake_preferences",
                ).model_dump()

        # Strict Pydantic input validation against our tool schema registry.
        entry = TOOL_SCHEMA_REGISTRY.get(tool_name)
        if entry is not None:
            input_schema = entry[0]
            try:
                input_schema.model_validate(tool_args or {})
            except ValidationError as exc:
                details = "; ".join(
                    f"{'.'.join(str(p) for p in err.get('loc', ())) or 'input'}: {err.get('msg')}"
                    for err in exc.errors()[:5]
                )
                _logger.warning("guardrail_invalid_tool_args", tool_name=tool_name, details=details)
                return ToolErrorResponse(
                    status="error",
                    error_code="INVALID_TOOL_ARGUMENTS",
                    message=f"Schema validation failed for `{tool_name}`: {details}.",
                    recovery_instructions="Correct the invalid argument(s) and try again.",
                    suggested_next_tool=tool_name,
                ).model_dump()

        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        agent_name = getattr(callback_context, "agent_name", "")
        # Do not alter structured JSON output produced by the self-evaluator agent.
        if agent_name == "grounding_evaluator_agent":
            return None

        text = _extract_response_text(llm_response)
        if not text:
            return None

        updated = text
        # Scrub accidental high-risk secret/PII leakage (SSN, credit card, API tokens).
        scrub = self.scrubber.scrub_text(updated)
        high_risk = {"SSN", "CREDIT_CARD", "CREDENTIAL"}
        if high_risk.intersection(scrub.findings):
            _logger.warning(
                "guardrail_redacted_model_output",
                agent_name=agent_name,
                findings=sorted(high_risk.intersection(scrub.findings)),
            )
            updated = scrub.text

        # Deterministic URL grounding audit against retrieved URLs & grounding metadata.
        state = getattr(callback_context, "state", None)
        allowed_urls: set[str] = set((state.get("retrieved_urls") if state else None) or [])
        used_sample = bool(state.get("last_search_used_sample_data")) if state else False
        audit = audit_grounding_urls(updated, allowed_urls=allowed_urls, used_sample_data=used_sample)
        if not audit.all_urls_grounded:
            _logger.warning(
                "guardrail_ungrounded_urls_detected",
                agent_name=agent_name,
                unknown_count=len(audit.unknown_urls),
            )
        if audit.sample_disclosure_missing and agent_name == "match_advisor_agent":
            updated += "\n\n*Note: The listings above come from the bundled sample demo dataset.*"

        if _MEDICAL_TOPIC_RE.search(updated) and not _VET_MENTION_RE.search(updated):
            updated += _VET_DISCLAIMER

        if updated != text:
            return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=updated)]))
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        _ = (tool_args, tool_context)
        tool_name = getattr(tool, "name", "unknown_tool")
        _logger.error("guardrail_caught_tool_exception", tool_name=tool_name, error=str(error))
        return ToolErrorResponse(
            status="error",
            error_code="UNEXPECTED_TOOL_ERROR",
            message=f"Tool `{tool_name}` encountered an unexpected error.",
            recovery_instructions=(
                "Apologize warmly without exposing raw internal error traces. Offer an alternative "
                "such as sharing pre-filled Petfinder/Adopt-a-Pet links or trying again."
            ),
            retryable=True,
        ).model_dump()
