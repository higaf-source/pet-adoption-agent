"""Google ADK multi-agent orchestration, App wiring, and runtime wrapper.

Topology
--------
- ``adoption_coordinator_agent`` (``LlmAgent``, reasoning tier): Root orchestrator that
  greets adopters, recalls long-term memory, and delegates to specialists.
- ``intake_specialist_agent`` (``LlmAgent``, balanced tier): Gathers location, species,
  household constraints, and desired traits.
- ``pet_discovery_pipeline`` (``SequentialAgent``):
    1. ``parallel_source_researcher`` (``ParallelAgent``):
       - ``structured_catalog_search_agent`` (``LlmAgent``, balanced tier): RescueGroups v5 + links.
       - ``web_grounding_search_agent`` (``LlmAgent``, balanced tier): ADK ``google_search`` tool.
    2. ``match_and_verify_loop`` (``LoopAgent``, max_iterations configurable):
       - ``match_advisor_agent`` (``LlmAgent``, reasoning tier): Ranks & writes empathetic reply.
       - ``grounding_evaluator_agent`` (``LlmAgent``, fast tier, ``output_schema=SelfEvalVerdict``):
         Audits grounding, constraints, sample disclosure, and tone.
       - ``eval_loop_exit_agent`` (``BaseAgent``): Escalates to exit loop once ``approved=True``.
- ``shelter_outreach_agent`` (``LlmAgent``, balanced tier): Shortlists, drafts, and HITL-gated
  inquiry submission, meet-and-greet scheduling, and profile deletion.

Exposes module-level ``root_agent`` and ``app`` for discovery by ``adk web``, ``adk run``,
``adk eval``, ``adk api_server``, and ``adk deploy``.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass, replace
from typing import Any

from google.adk.agents import BaseAgent, LlmAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.apps.app import App, ResumabilityConfig
from google.adk.events import Event, EventActions
from google.adk.models import Gemini
from google.adk.runners import Runner
from google.adk.tools import google_search
from google.genai import types

from .config import Settings
from .hitl import ConfirmationRequest, HumanConfirmationGate
from .memory import (
    AsyncMemoryConsolidator,
    PersistentMemoryStore,
    TokenBudgetHistoryCompactor,
    build_adk_compaction_config,
    build_adk_context_cache_config,
    build_memory_service,
    build_session_service,
)
from .models import AgentTurn, Citation, UserPreferences
from .observability import configure_logging, configure_tracing, current_trace_ids, start_span
from .plugins import AdoptionPolicyGuardrailPlugin, ObservabilityPlugin
from .prompts import (
    COORDINATOR_INSTRUCTION,
    GROUNDING_EVALUATOR_INSTRUCTION,
    INTAKE_SPECIALIST_INSTRUCTION,
    MATCH_ADVISOR_INSTRUCTION,
    SHELTER_OUTREACH_INSTRUCTION,
    STRUCTURED_CATALOG_SEARCH_INSTRUCTION,
    WEB_GROUNDING_SEARCH_INSTRUCTION,
    WELCOME_MESSAGE,
)
from .routing import ModelRouter
from .schemas import SelfEvalVerdict
from .security import PiiScrubber, build_pii_scrubber
from .tools import PetAdoptionToolbox, RescueGroupsClient


class EvalLoopExitAgent(BaseAgent):
    """Deterministic workflow agent that exits ``match_and_verify_loop`` on approval."""

    async def _run_async_impl(
        self,
        ctx: InvocationContext,
    ) -> AsyncGenerator[Event, None]:
        verdict = ctx.session.state.get("self_eval_verdict")
        approved = False
        if isinstance(verdict, dict):
            approved = bool(verdict.get("approved", False))
        elif hasattr(verdict, "approved"):
            approved = bool(verdict.approved)
        elif isinstance(verdict, str):
            try:
                approved = bool(json.loads(verdict).get("approved", False))
            except json.JSONDecodeError:
                approved = False

        if approved:
            yield Event(
                author=self.name,
                actions=EventActions(escalate=True),
            )


def _safety_config() -> types.GenerateContentConfig:
    """Explicit Gemini safety settings reinforcing animal-welfare and harassment protections."""
    return types.GenerateContentConfig(
        safety_settings=[
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            ),
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            ),
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            ),
        ]
    )


def _make_gemini(model_name: str, settings: Settings) -> Gemini:
    return Gemini(
        model=model_name,
        use_interactions_api=settings.use_interactions_api,
    )


@dataclass
class AgentRuntime:
    """Bundle of wired ADK services, plugins, tools, and persistence handles."""

    settings: Settings
    app: App
    root_agent: LlmAgent
    toolbox: PetAdoptionToolbox
    store: PersistentMemoryStore
    scrubber: PiiScrubber
    hitl_gate: HumanConfirmationGate
    model_router: ModelRouter
    consolidator: AsyncMemoryConsolidator
    guardrail_plugin: AdoptionPolicyGuardrailPlugin
    observability_plugin: ObservabilityPlugin
    session_service: Any
    memory_service: Any
    runner: Runner


def build_agent_runtime(
    settings: Settings | None = None,
    *,
    rescuegroups_client: RescueGroupsClient | None = None,
    init_telemetry: bool = False,
) -> AgentRuntime:
    """Construct the complete ADK multi-agent application and supporting services."""
    cfg = settings or Settings.from_env()
    scrubber = build_pii_scrubber(
        enable_cloud_dlp=cfg.enable_cloud_dlp,
        project_id=cfg.google_cloud_project,
    )
    if init_telemetry:
        configure_logging(
            level=cfg.log_level,
            project_id=cfg.google_cloud_project,
            scrubber=scrubber,
        )
        configure_tracing(
            otlp_endpoint=cfg.otel_otlp_endpoint,
            export_cloud_trace=cfg.otel_export_cloud_trace,
            project_id=cfg.google_cloud_project,
            console_export=cfg.otel_console_export,
        )

    store = PersistentMemoryStore(cfg.resolved_memory_db_path, scrubber=scrubber)
    hitl_gate = HumanConfirmationGate(ttl_seconds=cfg.hitl_ttl_seconds)
    toolbox = PetAdoptionToolbox(
        cfg,
        UserPreferences(radius_miles=cfg.default_radius_miles),
        store=store,
        hitl_gate=hitl_gate,
        rescuegroups_client=rescuegroups_client,
    )
    model_router = cfg.build_model_router()
    session_service = build_session_service(cfg)
    memory_service = build_memory_service(cfg, store)
    consolidator = AsyncMemoryConsolidator(store, memory_service=memory_service)

    guardrail_plugin = AdoptionPolicyGuardrailPlugin(
        model_router=model_router,
        scrubber=scrubber,
        model_armor_template=cfg.model_armor_template,
        preferences_provider=lambda: toolbox.preferences,
    )
    observability_plugin = ObservabilityPlugin(consolidator=consolidator)

    adk_tools = toolbox.build_adk_tools()
    safety_cfg = _safety_config()

    # 1. Intake specialist (balanced tier)
    intake_agent = LlmAgent(
        name="intake_specialist_agent",
        model=_make_gemini(model_router.default_model_for_agent("intake_specialist_agent"), cfg),
        description=(
            "Warmly gathers and saves the adopter's location/ZIP, travel radius, species, "
            "household fit, and desired personality traits (cuddly, energetic, indoor-only, etc.)."
        ),
        instruction=INTAKE_SPECIALIST_INSTRUCTION,
        tools=[adk_tools["record_adopter_intake_preferences"]],
        generate_content_config=safety_cfg,
    )

    # 2. Parallel source research (structured API + isolated Google Search grounding)
    catalog_agent = LlmAgent(
        name="structured_catalog_search_agent",
        model=_make_gemini(
            model_router.default_model_for_agent("structured_catalog_search_agent"), cfg
        ),
        description="Queries RescueGroups API v5 (or sample data) and builds Petfinder/Adopt-a-Pet links.",
        instruction=STRUCTURED_CATALOG_SEARCH_INSTRUCTION,
        tools=[
            adk_tools["query_rescuegroups_adoptable_pets"],
            adk_tools["generate_external_adoption_search_links"],
        ],
        output_key="structured_search_results",
        generate_content_config=safety_cfg,
    )

    research_sub_agents: list[BaseAgent] = [catalog_agent]
    if cfg.enable_web_search:
        # ADK isolates built-in `google_search` in its own dedicated agent.
        web_agent = LlmAgent(
            name="web_grounding_search_agent",
            model=_make_gemini(
                model_router.default_model_for_agent("web_grounding_search_agent"), cfg
            ),
            description="Searches Petfinder, Adopt-a-Pet, and local rescues with Google Search grounding.",
            instruction=WEB_GROUNDING_SEARCH_INSTRUCTION,
            tools=[google_search],
            output_key="web_grounding_findings",
            generate_content_config=safety_cfg,
        )
        research_sub_agents.append(web_agent)

    parallel_researcher = ParallelAgent(
        name="parallel_source_researcher",
        description="Concurrently searches structured adoption catalogs and live web grounding sources.",
        sub_agents=research_sub_agents,
    )

    # 3. Match advisor + grounding self-evaluation loop
    match_advisor = LlmAgent(
        name="match_advisor_agent",
        model=_make_gemini(model_router.default_model_for_agent("match_advisor_agent"), cfg),
        description="Ranks adoptable pets against soft traits and writes compassionate, cited recommendations.",
        instruction=MATCH_ADVISOR_INSTRUCTION,
        output_key="draft_recommendations",
        generate_content_config=safety_cfg,
    )

    pipeline_steps: list[BaseAgent] = [parallel_researcher]
    if cfg.enable_self_eval_loop:
        grounding_evaluator = LlmAgent(
            name="grounding_evaluator_agent",
            model=_make_gemini(
                model_router.default_model_for_agent("grounding_evaluator_agent"), cfg
            ),
            description="Self-evaluates draft recommendations for grounding, constraint safety, and empathy.",
            instruction=GROUNDING_EVALUATOR_INSTRUCTION,
            output_schema=SelfEvalVerdict,
            output_key="self_eval_verdict",
            generate_content_config=safety_cfg,
        )
        exit_agent = EvalLoopExitAgent(
            name="eval_loop_exit_agent",
            description="Exits the match-and-verify loop once grounding_evaluator_agent approves.",
        )
        pipeline_steps.append(
            LoopAgent(
                name="match_and_verify_loop",
                description="Iteratively synthesizes and self-evaluates recommendations until approved.",
                sub_agents=[match_advisor, grounding_evaluator, exit_agent],
                max_iterations=cfg.self_eval_max_iterations,
            )
        )
    else:
        pipeline_steps.append(match_advisor)

    discovery_pipeline = SequentialAgent(
        name="pet_discovery_pipeline",
        description=(
            "End-to-end discovery workflow: runs parallel structured + web search, then ranks "
            "and self-evaluates grounded recommendations. Only invoke after intake is complete."
        ),
        sub_agents=pipeline_steps,
    )

    # 4. Shelter outreach & profile specialist (includes HITL-gated tools)
    outreach_agent = LlmAgent(
        name="shelter_outreach_agent",
        model=_make_gemini(model_router.default_model_for_agent("shelter_outreach_agent"), cfg),
        description=(
            "Saves favorite pets to the shortlist, drafts shelter inquiries, and handles "
            "HITL-confirmed inquiry submission, meet-and-greet requests, and profile deletion."
        ),
        instruction=SHELTER_OUTREACH_INSTRUCTION,
        tools=[
            adk_tools["save_adopter_shortlist_note"],
            adk_tools["draft_shelter_adoption_inquiry"],
            adk_tools["submit_shelter_adoption_inquiry"],
            adk_tools["schedule_shelter_meet_and_greet"],
            adk_tools["delete_adopter_memory_profile"],
        ],
        generate_content_config=safety_cfg,
    )

    # 5. Root Coordinator agent (reasoning tier)
    coordinator = LlmAgent(
        name="adoption_coordinator_agent",
        model=_make_gemini(model_router.default_model_for_agent("adoption_coordinator_agent"), cfg),
        description="Compassionate root coordinator orchestrating intake, grounded discovery, and outreach.",
        instruction=COORDINATOR_INSTRUCTION,
        tools=[adk_tools["recall_adopter_long_term_memory"]],
        sub_agents=[intake_agent, discovery_pipeline, outreach_agent],
        generate_content_config=safety_cfg,
    )

    adk_app = App(
        name=cfg.app_name,
        root_agent=coordinator,
        plugins=[observability_plugin, guardrail_plugin],
        events_compaction_config=build_adk_compaction_config(cfg),
        context_cache_config=build_adk_context_cache_config(cfg),
        resumability_config=ResumabilityConfig(is_resumable=True),
    )

    runner = Runner(
        app=adk_app,
        session_service=session_service,
        memory_service=memory_service,
        auto_create_session=True,
    )

    return AgentRuntime(
        settings=cfg,
        app=adk_app,
        root_agent=coordinator,
        toolbox=toolbox,
        store=store,
        scrubber=scrubber,
        hitl_gate=hitl_gate,
        model_router=model_router,
        consolidator=consolidator,
        guardrail_plugin=guardrail_plugin,
        observability_plugin=observability_plugin,
        session_service=session_service,
        memory_service=memory_service,
        runner=runner,
    )


def _extract_grounding_citations(event: Event, seen_urls: set[str]) -> list[Citation]:
    citations: list[Citation] = []
    meta = getattr(event, "grounding_metadata", None)
    chunks = getattr(meta, "grounding_chunks", None) or []
    for chunk in chunks:
        web = getattr(chunk, "web", None)
        uri = (getattr(web, "uri", None) or "").strip() if web else ""
        if not uri or uri in seen_urls:
            continue
        seen_urls.add(uri)
        title = (getattr(web, "title", None) or uri).strip()
        citations.append(Citation(title=title, url=uri))
    return citations


class PetAdoptionAgent:
    """High-level conversational wrapper around the ADK multi-agent runtime."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        user_id: str = "local_adopter",
        session_id: str | None = None,
        rescuegroups_client: RescueGroupsClient | None = None,
        validate_auth: bool = True,
    ) -> None:
        cfg = settings or Settings.from_env()
        if validate_auth and cfg.auth_mode == "unconfigured":
            raise ValueError(
                "No Gemini credentials configured. Either enable Google Cloud ADC "
                "(run `gcloud auth application-default login` and set "
                "GOOGLE_GENAI_USE_ENTERPRISE=true or pass `--project`), set GEMINI_API_KEY "
                "in `.env` (see .env.example), or run with `--demo` for the offline walkthrough."
            )
        if validate_auth:
            cfg.apply_genai_env_defaults()

        self.runtime = build_agent_runtime(
            cfg,
            rescuegroups_client=rescuegroups_client,
            init_telemetry=True,
        )
        self.settings = cfg
        self.user_id = user_id
        self.session_id = session_id or f"sess_{uuid.uuid4().hex[:10]}"
        self.toolbox.set_context_ids(user_id=self.user_id, session_id=self.session_id)
        self._compactor = TokenBudgetHistoryCompactor(
            max_tokens=cfg.compaction_token_threshold,
            scrubber=self.runtime.scrubber,
        )
        self._history: list[dict[str, str]] = []
        self._summary: str = ""
        self._load_persisted_session()

    def _load_persisted_session(self) -> None:
        saved = self.runtime.store.load_session_state(self.session_id)
        if saved and saved.get("preferences"):
            self.toolbox.preferences = UserPreferences.from_dict(saved["preferences"])
            self._summary = str(saved.get("summary") or "")

    @property
    def toolbox(self) -> PetAdoptionToolbox:
        return self.runtime.toolbox

    @property
    def preferences(self) -> UserPreferences:
        return self.runtime.toolbox.preferences

    @property
    def welcome_message(self) -> str:
        return WELCOME_MESSAGE

    def reset(self) -> None:
        """Start a fresh session while preserving long-term cross-session memories."""
        self.session_id = f"sess_{uuid.uuid4().hex[:10]}"
        self.toolbox.preferences = UserPreferences(radius_miles=self.settings.default_radius_miles)
        self.toolbox.retrieved_urls.clear()
        self.toolbox.last_search_used_sample_data = False
        self.toolbox.set_context_ids(user_id=self.user_id, session_id=self.session_id)
        self._history.clear()
        self._summary = ""

    def pending_confirmations(self) -> list[ConfirmationRequest]:
        return self.runtime.hitl_gate.pending_for_session(self.session_id)

    def approve_confirmation(self, confirmation_id: str, *, note: str | None = None) -> ConfirmationRequest:
        """Approve a paused high-stakes action outside the LLM."""
        return self.runtime.hitl_gate.approve(confirmation_id, note=note)

    def reject_confirmation(self, confirmation_id: str, *, note: str | None = None) -> ConfirmationRequest:
        """Reject a paused high-stakes action outside the LLM."""
        return self.runtime.hitl_gate.reject(confirmation_id, note=note)

    async def send_async(self, user_message: str) -> AgentTurn:
        """Run one user turn through the ADK Runner with tracing, compaction, and async memory."""
        with start_span(
            "pet_adoption.user_turn",
            attributes={"session.id": self.session_id, "user.id": self.user_id},
        ):
            trace_id, _ = current_trace_ids()
            content = types.Content(role="user", parts=[types.Part(text=user_message)])
            state_delta = {
                "adopter_preferences": self.preferences.to_dict(),
                "intake_ready": self.preferences.is_ready_to_search(),
                "use_sample_data": self.settings.use_sample_data,
            }

            reply_parts: list[str] = []
            citations: list[Citation] = []
            seen_urls: set[str] = set()
            tool_calls_made: list[str] = []
            last_invocation_id: str | None = None

            async for event in self.runtime.runner.run_async(
                user_id=self.user_id,
                session_id=self.session_id,
                new_message=content,
                state_delta=state_delta,
            ):
                if getattr(event, "invocation_id", None):
                    last_invocation_id = str(event.invocation_id)
                citations.extend(_extract_grounding_citations(event, seen_urls))

                ev_content = getattr(event, "content", None)
                author = getattr(event, "author", "")
                for part in getattr(ev_content, "parts", None) or []:
                    fn_call = getattr(part, "function_call", None)
                    if fn_call and getattr(fn_call, "name", None):
                        tool_calls_made.append(str(fn_call.name))
                    text = getattr(part, "text", None)
                    # Hide internal evaluator JSON & intermediate parallel researcher notes from user text.
                    if (
                        text
                        and not getattr(event, "partial", False)
                        and author
                        not in {
                            "grounding_evaluator_agent",
                            "structured_catalog_search_agent",
                            "web_grounding_search_agent",
                            "eval_loop_exit_agent",
                        }
                    ):
                        reply_parts.append(text.strip())

            final_text = reply_parts[-1] if reply_parts else (
                "I'm here and ready to help—could you share a little more about what you're looking for?"
            )

            # Local sliding-window compaction + non-blocking async memory consolidation.
            self._history.append({"role": "user", "content": user_message})
            self._history.append({"role": "assistant", "content": final_text})
            compacted = self._compactor.compact(self._history, prior_summary=self._summary)
            if compacted.compacted:
                self._history = compacted.messages
                self._summary = compacted.summary

            self.runtime.consolidator.schedule_turn_consolidation(
                user_id=self.user_id,
                session_id=self.session_id,
                user_message=user_message,
                agent_reply=final_text,
                preferences=self.preferences.to_dict(),
                summary=self._summary,
            )

            pending = [req.to_public_dict() for req in self.pending_confirmations()]
            return AgentTurn(
                text=final_text,
                citations=citations,
                invocation_id=last_invocation_id,
                trace_id=trace_id,
                tool_calls_made=tool_calls_made,
                pending_confirmations=pending,
            )

    def send(self, user_message: str) -> AgentTurn:
        """Synchronous convenience wrapper around ``send_async``."""
        return asyncio.run(self.send_async(user_message))

    async def close_async(self) -> None:
        """Flush pending background memory consolidation tasks cleanly."""
        await self.runtime.consolidator.shutdown()


# Module-level ADK exports required by `adk web`, `adk run`, `adk eval`, and `adk deploy`.
# ADK CLI attaches its own SessionService/MemoryService; avoid opening SQLite eagerly at import time.
_default_runtime = build_agent_runtime(
    replace(Settings.from_env(), session_backend="in_memory", memory_backend="in_memory"),
    init_telemetry=False,
)
root_agent: LlmAgent = _default_runtime.root_agent
app: App = _default_runtime.app
