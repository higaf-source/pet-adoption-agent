"""Descriptive, strictly validated tool functions and ADK FunctionTool bindings."""

from __future__ import annotations

import re
from typing import Any

from google.adk.tools import FunctionTool, ToolContext
from pydantic import ValidationError

from ..config import Settings
from ..hitl import HumanConfirmationGate
from ..memory.store import PersistentMemoryStore
from ..models import UserPreferences
from ..observability.logging import get_logger
from ..schemas import (
    TOOL_SCHEMA_REGISTRY,
    AdopterIntakePreferencesInput,
    AdopterIntakePreferencesOutput,
    DeleteMemoryProfileInput,
    DeleteMemoryProfileOutput,
    DraftShelterInquiryInput,
    DraftShelterInquiryOutput,
    ExternalSearchLinksInput,
    ExternalSearchLinksOutput,
    MemoryRecordSchema,
    PetListingSchema,
    QueryAdoptablePetsInput,
    QueryAdoptablePetsOutput,
    RecallMemoryInput,
    RecallMemoryOutput,
    ScheduleMeetAndGreetInput,
    ScheduleMeetAndGreetOutput,
    ShortlistNoteInput,
    ShortlistNoteOutput,
    SubmitShelterInquiryInput,
    SubmitShelterInquiryOutput,
    ToolErrorResponse,
    export_tool_json_schemas,
)
from .links import build_external_search_links
from .rescuegroups import RescueGroupsClient, RescueGroupsError
from .sample_store import search_sample_pets

_logger = get_logger("tools")

HIGH_STAKES_TOOLS = frozenset(
    {
        "submit_shelter_adoption_inquiry",
        "schedule_shelter_meet_and_greet",
        "delete_adopter_memory_profile",
    }
)

INTAKE_GATED_TOOLS = frozenset(
    {
        "query_rescuegroups_adoptable_pets",
        "draft_shelter_adoption_inquiry",
        "submit_shelter_adoption_inquiry",
        "schedule_shelter_meet_and_greet",
    }
)

_EMAIL_QUICK_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _mask_contact(channel: str, value: str) -> str:
    cleaned = value.strip()
    if channel == "email" and "@" in cleaned:
        local, domain = cleaned.split("@", 1)
        prefix = local[:2] if len(local) >= 2 else local[:1]
        return f"{prefix}***@{domain}"
    digits = re.sub(r"\D", "", cleaned)
    if len(digits) >= 4:
        return f"***-***-{digits[-4:]}"
    return "***"


def _validation_error_response(tool_name: str, exc: ValidationError) -> dict[str, Any]:
    issues = []
    for err in exc.errors()[:5]:
        loc = ".".join(str(part) for part in err.get("loc", ())) or "input"
        issues.append(f"{loc}: {err.get('msg', 'invalid value')}")
    detail = "; ".join(issues)
    return ToolErrorResponse(
        status="error",
        error_code="INVALID_TOOL_ARGUMENTS",
        message=f"Arguments passed to `{tool_name}` failed schema validation: {detail}.",
        recovery_instructions=(
            "Fix the invalid or unexpected field(s) to match the tool's JSON schema and retry. "
            "Do not invent missing fields—ask the adopter kindly if a value is unknown."
        ),
        retryable=False,
        suggested_next_tool=tool_name,
    ).model_dump()


class PetAdoptionToolbox:
    """Stateful execution layer backing all agent tools with strict schemas and HITL gating."""

    def __init__(
        self,
        settings: Settings,
        preferences: UserPreferences | None = None,
        *,
        store: PersistentMemoryStore | None = None,
        hitl_gate: HumanConfirmationGate | None = None,
        rescuegroups_client: RescueGroupsClient | None = None,
        user_id: str = "default_user",
        session_id: str = "default_session",
    ) -> None:
        self.settings = settings
        self.preferences = preferences or UserPreferences(radius_miles=settings.default_radius_miles)
        self.store = store or PersistentMemoryStore(settings.resolved_memory_db_path)
        self.hitl_gate = hitl_gate or HumanConfirmationGate(ttl_seconds=settings.hitl_ttl_seconds)
        self.user_id = user_id
        self.session_id = session_id
        self.retrieved_urls: set[str] = set()
        self.last_search_used_sample_data: bool = False
        self.last_retrieved_pets: list[dict[str, Any]] = []

        if rescuegroups_client is not None:
            self._rescuegroups: RescueGroupsClient | None = rescuegroups_client
        elif settings.rescuegroups_api_key:
            self._rescuegroups = RescueGroupsClient(
                settings.rescuegroups_api_key.get_secret_value(),
                timeout_seconds=settings.request_timeout_seconds,
            )
        else:
            self._rescuegroups = None

    @property
    def has_rescuegroups(self) -> bool:
        return self._rescuegroups is not None

    def set_context_ids(self, *, user_id: str, session_id: str) -> None:
        self.user_id = user_id
        self.session_id = session_id

    def _active_ids(self, tool_context: ToolContext | None) -> tuple[str, str]:
        if tool_context is None:
            return self.user_id, self.session_id
        inv = getattr(tool_context, "_invocation_context", None)
        session = getattr(inv, "session", None) if inv else None
        uid = str(getattr(session, "user_id", None) or self.user_id)
        sid = str(getattr(session, "id", None) or self.session_id)
        return uid, sid

    def _sync_state(self, tool_context: ToolContext | None) -> None:
        if tool_context is None:
            return
        state = getattr(tool_context, "state", None)
        if state is None:
            return
        state["adopter_preferences"] = self.preferences.to_dict()
        state["intake_ready"] = self.preferences.is_ready_to_search()
        state["use_sample_data"] = self.settings.use_sample_data
        state["last_search_used_sample_data"] = self.last_search_used_sample_data
        state["retrieved_urls"] = sorted(self.retrieved_urls)

    # -- Tool implementations -------------------------------------------------

    def record_adopter_intake_preferences(
        self,
        raw_args: dict[str, Any],
        *,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        try:
            parsed = AdopterIntakePreferencesInput.model_validate(raw_args)
        except ValidationError as exc:
            return _validation_error_response("record_adopter_intake_preferences", exc)

        self.preferences.update(**parsed.model_dump(exclude_none=True))
        uid, sid = self._active_ids(tool_context)
        self.store.save_session_state(
            session_id=sid,
            user_id=uid,
            preferences=self.preferences.to_dict(),
        )
        self._sync_state(tool_context)

        missing = self.preferences.missing_required_fields()
        ready = not missing
        guidance = (
            "All required intake fields are complete. Warmly summarize the profile and delegate "
            "to `pet_discovery_pipeline` (or call `query_rescuegroups_adoptable_pets`)."
            if ready
            else f"Still missing: {', '.join(missing)}. Ask kindly for 1–2 missing details before searching."
        )
        return AdopterIntakePreferencesOutput(
            ready_to_search=ready,
            missing_required_fields=missing,
            preferences=self.preferences.to_dict(),
            next_step_guidance=guidance,
        ).model_dump()

    def query_rescuegroups_adoptable_pets(
        self,
        raw_args: dict[str, Any],
        *,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        try:
            parsed = QueryAdoptablePetsInput.model_validate(raw_args)
        except ValidationError as exc:
            return _validation_error_response("query_rescuegroups_adoptable_pets", exc)

        missing = self.preferences.missing_required_fields()
        if missing:
            return ToolErrorResponse(
                status="needs_more_info",
                error_code="INTAKE_INCOMPLETE",
                message=f"Cannot search yet because required intake details are missing: {', '.join(missing)}.",
                recovery_instructions=(
                    "Warmly ask the adopter for the missing detail(s) and save them with "
                    "`record_adopter_intake_preferences` before searching again."
                ),
                missing_fields=missing,
                suggested_next_tool="record_adopter_intake_preferences",
            ).model_dump()

        external_links = build_external_search_links(self.preferences)
        self.retrieved_urls.update(external_links.values())

        if self.settings.use_sample_data:
            pets = search_sample_pets(self.preferences, limit=parsed.limit)
            pet_models = [PetListingSchema.model_validate(p.to_dict()) for p in pets]
            self.last_search_used_sample_data = True
            self.last_retrieved_pets = [p.model_dump() for p in pet_models]
            self.retrieved_urls.update(p.url for p in pet_models if p.url)
            self._sync_state(tool_context)
            return QueryAdoptablePetsOutput(
                source="sample_data",
                count=len(pet_models),
                pets=pet_models,
                external_links=external_links,
                message=(
                    "Bundled sample demo listings (is_sample=true, not real live pets). "
                    "Clearly disclose this to the adopter."
                ),
            ).model_dump()

        if self._rescuegroups is None:
            self._sync_state(tool_context)
            return ToolErrorResponse(
                status="no_api_key",
                error_code="RESCUEGROUPS_API_KEY_MISSING",
                message="RESCUEGROUPS_API_KEY is not configured in the environment or Secret Manager.",
                recovery_instructions=(
                    "Do not treat this as a failure for the user. Rely on `web_grounding_findings` "
                    "from Google Search (if available) to surface live listings on Petfinder, "
                    "Adopt-a-Pet, and local shelters, and share the returned `external_links`."
                ),
                external_links=external_links,
                suggested_next_tool="generate_external_adoption_search_links",
            ).model_dump()

        if not self.preferences.postal_code:
            self._sync_state(tool_context)
            return ToolErrorResponse(
                status="needs_postal_code",
                error_code="POSTAL_CODE_REQUIRED_FOR_RADIUS",
                message="RescueGroups API v5 radius filtering requires a 5-digit US ZIP/postal code.",
                recovery_instructions=(
                    "Kindly ask the adopter for a 5-digit ZIP code for exact distance matching "
                    "(save it via `record_adopter_intake_preferences`). In the meantime, you may "
                    "share the pre-filled `external_links` and any grounded web search findings."
                ),
                missing_fields=["postal_code"],
                external_links=external_links,
                suggested_next_tool="record_adopter_intake_preferences",
            ).model_dump()

        try:
            pets = self._rescuegroups.search(self.preferences, limit=parsed.limit)
        except RescueGroupsError as exc:
            self._sync_state(tool_context)
            return ToolErrorResponse(
                status="error",
                error_code="RESCUEGROUPS_UPSTREAM_ERROR",
                message=str(exc),
                recovery_instructions=(
                    "Apologize briefly without showing raw technical details. Fall back to "
                    "`web_grounding_findings` from Google Search (if available), share the "
                    "returned `external_links`, and offer to retry shortly."
                ),
                retryable=True,
                external_links=external_links,
            ).model_dump()

        pet_models = [PetListingSchema.model_validate(p.to_dict()) for p in pets]
        self.last_search_used_sample_data = False
        self.last_retrieved_pets = [p.model_dump() for p in pet_models]
        self.retrieved_urls.update(p.url for p in pet_models if p.url)
        self._sync_state(tool_context)
        return QueryAdoptablePetsOutput(
            source="rescuegroups",
            count=len(pet_models),
            pets=pet_models,
            external_links=external_links,
            message=None if pet_models else "No matching adoptable pets found within this radius.",
        ).model_dump()

    def generate_external_adoption_search_links(
        self,
        raw_args: dict[str, Any],
        *,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        try:
            parsed = ExternalSearchLinksInput.model_validate(raw_args)
        except ValidationError as exc:
            return _validation_error_response("generate_external_adoption_search_links", exc)

        temp_prefs = UserPreferences.from_dict(self.preferences.to_dict())
        temp_prefs.update(**parsed.model_dump(exclude_none=True))
        links = build_external_search_links(temp_prefs)
        self.retrieved_urls.update(links.values())
        self._sync_state(tool_context)
        return ExternalSearchLinksOutput(
            external_links=links,
            note="Pre-filled links let the adopter browse Petfinder and Adopt-a-Pet directly without scraping.",
        ).model_dump()

    def save_adopter_shortlist_note(
        self,
        raw_args: dict[str, Any],
        *,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        try:
            parsed = ShortlistNoteInput.model_validate(raw_args)
        except ValidationError as exc:
            return _validation_error_response("save_adopter_shortlist_note", exc)

        uid, sid = self._active_ids(tool_context)
        total = self.store.save_shortlist_item(
            user_id=uid,
            pet_id=parsed.pet_id,
            pet_name=parsed.pet_name,
            shelter_name=parsed.shelter_name,
            listing_url=parsed.listing_url,
            reason=parsed.reason,
        )
        self.store.add_memory(
            user_id=uid,
            session_id=sid,
            category="shortlist",
            content=f"Shortlisted {parsed.pet_name} (id={parsed.pet_id}): {parsed.reason}",
        )
        return ShortlistNoteOutput(
            pet_id=parsed.pet_id,
            pet_name=parsed.pet_name,
            total_shortlisted=total,
        ).model_dump()

    def recall_adopter_long_term_memory(
        self,
        raw_args: dict[str, Any],
        *,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        try:
            parsed = RecallMemoryInput.model_validate(raw_args)
        except ValidationError as exc:
            return _validation_error_response("recall_adopter_long_term_memory", exc)

        uid, _ = self._active_ids(tool_context)
        records = self.store.search_memories(user_id=uid, query=parsed.query, top_k=parsed.top_k)
        models = [
            MemoryRecordSchema(
                memory_id=r.memory_id,
                category=r.category,
                content=r.content,
                similarity_score=r.similarity_score,
                created_at=r.created_at,
            )
            for r in records
        ]
        return RecallMemoryOutput(count=len(models), memories=models).model_dump()

    def draft_shelter_adoption_inquiry(
        self,
        raw_args: dict[str, Any],
        *,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        try:
            parsed = DraftShelterInquiryInput.model_validate(raw_args)
        except ValidationError as exc:
            return _validation_error_response("draft_shelter_adoption_inquiry", exc)

        if parsed.contact_channel == "email" and not _EMAIL_QUICK_RE.match(parsed.contact_value):
            return ToolErrorResponse(
                status="error",
                error_code="INVALID_EMAIL_FORMAT",
                message="The provided contact value does not look like a valid email address.",
                recovery_instructions="Politely ask the adopter to double-check their email address and retry drafting.",
                suggested_next_tool="draft_shelter_adoption_inquiry",
            ).model_dump()

        uid, sid = self._active_ids(tool_context)
        masked = _mask_contact(parsed.contact_channel, parsed.contact_value)
        subject = f"Adoption Inquiry: {parsed.pet_name} (ID: {parsed.pet_id})"
        note_block = f"\n\n{parsed.personal_note}" if parsed.personal_note else ""
        sample_banner = "[SAMPLE DEMO DRAFT — NOT A REAL LISTING]\n" if parsed.is_sample_listing else ""
        body = (
            f"{sample_banner}Hello {parsed.shelter_name} team,\n\n"
            f"My name is {parsed.adopter_first_name}, and I'm very interested in learning more about "
            f"adopting {parsed.pet_name}. Could you share whether {parsed.pet_name} is still "
            f"available and what the next steps in your adoption process look like?{note_block}\n\n"
            f"You can reach me by {parsed.contact_channel} at {masked}.\n\n"
            f"Warm regards,\n{parsed.adopter_first_name}"
        )

        draft = self.store.save_inquiry_draft(
            user_id=uid,
            session_id=sid,
            pet_id=parsed.pet_id,
            pet_name=parsed.pet_name,
            shelter_name=parsed.shelter_name,
            subject=subject,
            body=body,
            contact_channel=parsed.contact_channel,
            contact_masked=masked,
            is_sample=parsed.is_sample_listing,
        )
        return DraftShelterInquiryOutput(
            draft_id=draft.draft_id,
            pet_name=draft.pet_name,
            shelter_name=draft.shelter_name,
            subject=draft.subject,
            body_preview=draft.body,
            next_step_guidance=(
                "Show the adopter this exact draft and ask if they'd like to edit anything or submit it. "
                "Do NOT call `submit_shelter_adoption_inquiry` until they confirm."
            ),
        ).model_dump()

    def submit_shelter_adoption_inquiry(
        self,
        raw_args: dict[str, Any],
        *,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        try:
            parsed = SubmitShelterInquiryInput.model_validate(raw_args)
        except ValidationError as exc:
            return _validation_error_response("submit_shelter_adoption_inquiry", exc)

        draft = self.store.get_inquiry_draft(parsed.draft_id)
        if draft is None:
            return ToolErrorResponse(
                status="error",
                error_code="DRAFT_NOT_FOUND",
                message=f"No inquiry draft found with draft_id '{parsed.draft_id}'.",
                recovery_instructions=(
                    "Call `draft_shelter_adoption_inquiry` first to create a draft for the user to review."
                ),
                suggested_next_tool="draft_shelter_adoption_inquiry",
            ).model_dump()

        if draft.status == "submitted":
            return ToolErrorResponse(
                status="error",
                error_code="DRAFT_ALREADY_SUBMITTED",
                message=f"Draft '{draft.draft_id}' was already submitted.",
                recovery_instructions="Let the adopter know this inquiry was already queued and avoid resending.",
            ).model_dump()

        _, sid = self._active_ids(tool_context)
        gate = self.hitl_gate.require_or_consume(
            session_id=sid,
            action_name="submit_shelter_adoption_inquiry",
            summary=f"Submit adoption inquiry for {draft.pet_name} to {draft.shelter_name}",
            payload={"draft_id": draft.draft_id, "pet_id": draft.pet_id, "shelter_name": draft.shelter_name},
            preview={
                "draft_id": draft.draft_id,
                "pet_name": draft.pet_name,
                "shelter_name": draft.shelter_name,
                "subject": draft.subject,
                "contact": f"{draft.contact_channel}: {draft.contact_masked}",
                "body_preview": draft.body,
                "is_sample": draft.is_sample,
            },
            confirmation_id=parsed.confirmation_id,
            tool_context=tool_context,
        )

        if not gate.allowed:
            if gate.status == "awaiting_confirmation" and gate.request is not None:
                return SubmitShelterInquiryOutput(
                    status="awaiting_confirmation",
                    draft_id=draft.draft_id,
                    confirmation_id=gate.request.confirmation_id,
                    shelter_name=draft.shelter_name,
                    pet_name=draft.pet_name,
                    delivery_mode="pending",
                    message=(
                        f"Human confirmation required before sending. Ask the adopter to review "
                        f"draft `{draft.draft_id}` for {draft.pet_name} ({draft.shelter_name}) and "
                        f"explicitly approve confirmation `{gate.request.confirmation_id}`."
                    ),
                ).model_dump()
            return ToolErrorResponse(
                status="rejected_by_human" if gate.status == "rejected_by_human" else "error",
                error_code="HITL_REJECTED" if gate.status == "rejected_by_human" else "HITL_INVALID_TOKEN",
                message=gate.message,
                recovery_instructions=(
                    "Respect the adopter's choice—do NOT submit the inquiry. Offer to edit the draft or keep browsing."
                    if gate.status == "rejected_by_human"
                    else "Call `submit_shelter_adoption_inquiry` without `confirmation_id` to issue a fresh confirmation prompt."
                ),
            ).model_dump()

        delivery_mode = "simulated_sample_only" if draft.is_sample else "queued_for_shelter_outbox"
        submission_id = self.store.record_inquiry_submission(draft=draft, delivery_mode=delivery_mode)
        _logger.info(
            "shelter_inquiry_submitted",
            submission_id=submission_id,
            draft_id=draft.draft_id,
            shelter_name=draft.shelter_name,
            pet_name=draft.pet_name,
            delivery_mode=delivery_mode,
        )
        return SubmitShelterInquiryOutput(
            status="ok",
            draft_id=draft.draft_id,
            confirmation_id=parsed.confirmation_id,
            submission_id=submission_id,
            shelter_name=draft.shelter_name,
            pet_name=draft.pet_name,
            delivery_mode=delivery_mode,  # type: ignore[arg-type]
            message=(
                f"Simulated submission recorded ({submission_id}) because this is a sample demo listing."
                if draft.is_sample
                else f"Inquiry queued in the shelter outbox ({submission_id}) for {draft.shelter_name}."
            ),
        ).model_dump()

    def schedule_shelter_meet_and_greet(
        self,
        raw_args: dict[str, Any],
        *,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        try:
            parsed = ScheduleMeetAndGreetInput.model_validate(raw_args)
        except ValidationError as exc:
            return _validation_error_response("schedule_shelter_meet_and_greet", exc)

        uid, sid = self._active_ids(tool_context)
        gate = self.hitl_gate.require_or_consume(
            session_id=sid,
            action_name="schedule_shelter_meet_and_greet",
            summary=(
                f"Request {parsed.preferred_time_window} meet-and-greet with {parsed.pet_name} "
                f"at {parsed.shelter_name} on {parsed.preferred_date}"
            ),
            payload=parsed.model_dump(exclude={"confirmation_id"}),
            preview=parsed.model_dump(exclude={"confirmation_id"}),
            confirmation_id=parsed.confirmation_id,
            tool_context=tool_context,
        )

        if not gate.allowed:
            if gate.status == "awaiting_confirmation" and gate.request is not None:
                return ScheduleMeetAndGreetOutput(
                    status="awaiting_confirmation",
                    confirmation_id=gate.request.confirmation_id,
                    pet_name=parsed.pet_name,
                    shelter_name=parsed.shelter_name,
                    preferred_date=parsed.preferred_date,
                    preferred_time_window=parsed.preferred_time_window,
                    message=(
                        f"Human confirmation required before scheduling. Ask the adopter to approve "
                        f"confirmation `{gate.request.confirmation_id}`."
                    ),
                ).model_dump()
            return ToolErrorResponse(
                status="rejected_by_human" if gate.status == "rejected_by_human" else "error",
                error_code="HITL_REJECTED" if gate.status == "rejected_by_human" else "HITL_INVALID_TOKEN",
                message=gate.message,
                recovery_instructions="Do not book the visit. Ask if they prefer a different date or want to wait.",
            ).model_dump()

        request_id = self.store.record_meet_and_greet(
            user_id=uid,
            pet_id=parsed.pet_id,
            pet_name=parsed.pet_name,
            shelter_name=parsed.shelter_name,
            preferred_date=parsed.preferred_date,
            preferred_time_window=parsed.preferred_time_window,
            visitor_count=parsed.visitor_count,
        )
        return ScheduleMeetAndGreetOutput(
            status="ok",
            confirmation_id=parsed.confirmation_id,
            request_id=request_id,
            pet_name=parsed.pet_name,
            shelter_name=parsed.shelter_name,
            preferred_date=parsed.preferred_date,
            preferred_time_window=parsed.preferred_time_window,
            message=(
                f"Meet-and-greet request recorded ({request_id}) for {parsed.pet_name} at "
                f"{parsed.shelter_name} on {parsed.preferred_date} ({parsed.preferred_time_window}). "
                "Please wait for the shelter to confirm final appointment availability."
            ),
        ).model_dump()

    def delete_adopter_memory_profile(
        self,
        raw_args: dict[str, Any],
        *,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        try:
            parsed = DeleteMemoryProfileInput.model_validate(raw_args)
        except ValidationError as exc:
            return _validation_error_response("delete_adopter_memory_profile", exc)

        uid, sid = self._active_ids(tool_context)
        mem_count = self.store.count_memories(uid)
        sl_count = len(self.store.list_shortlist(uid))

        gate = self.hitl_gate.require_or_consume(
            session_id=sid,
            action_name="delete_adopter_memory_profile",
            summary=f"Permanently delete {mem_count} memory record(s) and {sl_count} shortlist item(s)",
            payload={"user_id": uid, "reason": parsed.reason},
            preview={
                "memories_to_delete": mem_count,
                "shortlist_items_to_delete": sl_count,
                "reason": parsed.reason,
                "irreversible": True,
            },
            confirmation_id=parsed.confirmation_id,
            tool_context=tool_context,
        )

        if not gate.allowed:
            if gate.status == "awaiting_confirmation" and gate.request is not None:
                return DeleteMemoryProfileOutput(
                    status="awaiting_confirmation",
                    confirmation_id=gate.request.confirmation_id,
                    message=(
                        f"This action permanently deletes {mem_count} memory record(s) and "
                        f"{sl_count} shortlist item(s). Ask the adopter to confirm `{gate.request.confirmation_id}`."
                    ),
                ).model_dump()
            return ToolErrorResponse(
                status="rejected_by_human" if gate.status == "rejected_by_human" else "error",
                error_code="HITL_REJECTED" if gate.status == "rejected_by_human" else "HITL_INVALID_TOKEN",
                message=gate.message,
                recovery_instructions="Leave all saved memories and shortlist items intact and reassure the user.",
            ).model_dump()

        deleted_mem, deleted_sl = self.store.delete_user_profile(uid)
        self.preferences = UserPreferences(radius_miles=self.settings.default_radius_miles)
        self._sync_state(tool_context)
        return DeleteMemoryProfileOutput(
            status="ok",
            confirmation_id=parsed.confirmation_id,
            deleted_memories=deleted_mem,
            deleted_shortlist_items=deleted_sl,
            message=f"Deleted {deleted_mem} memory record(s) and {deleted_sl} shortlist item(s).",
        ).model_dump()

    def execute(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """Dispatch a tool by descriptive name with guided recovery for unknown names."""
        dispatch = {
            "record_adopter_intake_preferences": self.record_adopter_intake_preferences,
            "query_rescuegroups_adoptable_pets": self.query_rescuegroups_adoptable_pets,
            "generate_external_adoption_search_links": self.generate_external_adoption_search_links,
            "save_adopter_shortlist_note": self.save_adopter_shortlist_note,
            "recall_adopter_long_term_memory": self.recall_adopter_long_term_memory,
            "draft_shelter_adoption_inquiry": self.draft_shelter_adoption_inquiry,
            "submit_shelter_adoption_inquiry": self.submit_shelter_adoption_inquiry,
            "schedule_shelter_meet_and_greet": self.schedule_shelter_meet_and_greet,
            "delete_adopter_memory_profile": self.delete_adopter_memory_profile,
        }
        handler = dispatch.get(name)
        if handler is None:
            return ToolErrorResponse(
                status="error",
                error_code="UNKNOWN_TOOL",
                message=f"Tool '{name}' does not exist.",
                recovery_instructions=(
                    f"Choose one of the available tools: {', '.join(sorted(dispatch))}."
                ),
            ).model_dump()
        return handler(arguments or {}, tool_context=tool_context)

    def build_adk_tools(self) -> dict[str, FunctionTool]:
        """Create ADK ``FunctionTool`` instances with rich Google-style docstrings and strict types."""

        def record_adopter_intake_preferences(
            location: str | None = None,
            postal_code: str | None = None,
            radius_miles: int | None = None,
            species: str | None = None,
            age_group: str | None = None,
            size_group: str | None = None,
            breed: str | None = None,
            sex: str | None = None,
            indoor_outdoor: str | None = None,
            activity_level: str | None = None,
            good_with_kids: bool | None = None,
            good_with_dogs: bool | None = None,
            good_with_cats: bool | None = None,
            housetrained: bool | None = None,
            traits: list[str] | None = None,
            traits_confirmed: bool | None = None,
            replace_traits: bool = False,
            notes: str | None = None,
            tool_context: ToolContext | None = None,
        ) -> dict[str, Any]:
            """Save or update the adopter's location, pet preferences, and desired traits.

            Call this tool whenever the adopter shares new or revised requirements during
            intake or follow-up turns. Automatically extracts a 5-digit US ZIP code from
            ``location`` when present, normalizes aliases (e.g., ``"kittens"`` -> ``"cat"``),
            persists the profile to SQLite, and reports whether intake is ready for search.

            Args:
                location: City, state, and/or ZIP code (e.g., ``"Austin, TX 78701"``).
                    Do not ask for or store a full street address.
                postal_code: Optional explicit 5-digit US ZIP or postal code for radius search.
                radius_miles: Maximum travel distance in miles, clamped to 1–500.
                species: Pet species (``dog``, ``cat``, ``rabbit``, ``bird``, ``small_furry``,
                    ``reptile``, ``horse``, or ``any``).
                age_group: Preferred life stage (``baby``, ``young``, ``adult``, ``senior``, or ``any``).
                size_group: Preferred adult size (``small``, ``medium``, ``large``, ``extra large``, or ``any``).
                breed: Optional preferred breed or mix name.
                sex: Optional preferred sex (``male``, ``female``, or ``any``).
                indoor_outdoor: Living setup (``indoor_only``, ``indoor_outdoor``, ``outdoor_only``, or ``any``).
                activity_level: Desired energy level (``low``, ``moderate``, ``high``, or ``any``).
                good_with_kids: Set True if the pet must be comfortable around children.
                good_with_dogs: Set True if the pet must be comfortable around other dogs.
                good_with_cats: Set True if the pet must be comfortable around cats.
                housetrained: Set True if house-trained or litter-trained is required.
                traits: Desired personality/lifestyle traits (e.g., ``["cuddly", "outdoorsy", "indoor-only"]``).
                traits_confirmed: Set True when the adopter confirms they have no trait preference.
                replace_traits: Set True to replace existing traits instead of appending.
                notes: Non-sensitive context such as allergies, apartment living, or grieving a prior pet.
                tool_context: Injected by Google ADK to synchronize session state.

            Returns:
                A dictionary matching ``AdopterIntakePreferencesOutput`` containing ``status``,
                ``ready_to_search``, ``missing_required_fields``, ``preferences``, and
                ``next_step_guidance`` (or ``ToolErrorResponse`` if validation fails).
            """
            raw = {
                k: v
                for k, v in {
                    "location": location,
                    "postal_code": postal_code,
                    "radius_miles": radius_miles,
                    "species": species,
                    "age_group": age_group,
                    "size_group": size_group,
                    "breed": breed,
                    "sex": sex,
                    "indoor_outdoor": indoor_outdoor,
                    "activity_level": activity_level,
                    "good_with_kids": good_with_kids,
                    "good_with_dogs": good_with_dogs,
                    "good_with_cats": good_with_cats,
                    "housetrained": housetrained,
                    "traits": traits,
                    "traits_confirmed": traits_confirmed,
                    "replace_traits": replace_traits,
                    "notes": notes,
                }.items()
                if v is not None
            }
            return self.record_adopter_intake_preferences(raw, tool_context=tool_context)

        def query_rescuegroups_adoptable_pets(
            limit: int = 8,
            tool_context: ToolContext | None = None,
        ) -> dict[str, Any]:
            """Query structured adoptable pet listings from RescueGroups.org API v5 (or sample data).

            Requires completed intake (``location``, ``species``, and ``traits`` or
            ``traits_confirmed=True``). Returns normalized pet records ranked by trait fit
            along with pre-filled Petfinder and Adopt-a-Pet search URLs.

            Args:
                limit: Maximum number of ranked listings to return (integer between 1 and 20).
                tool_context: Injected by Google ADK for session state synchronization.

            Returns:
                A dictionary matching ``QueryAdoptablePetsOutput`` with ``pets``, ``source``
                (``rescuegroups`` or ``sample_data``), ``external_links``, and ``freshness_notice``,
                or a guided ``ToolErrorResponse`` (``needs_more_info``, ``needs_postal_code``,
                ``no_api_key``, or ``error``) containing ``recovery_instructions``.
            """
            return self.query_rescuegroups_adoptable_pets({"limit": limit}, tool_context=tool_context)

        def generate_external_adoption_search_links(
            species: str | None = None,
            postal_code: str | None = None,
            location: str | None = None,
            radius_miles: int | None = None,
            age_group: str | None = None,
            tool_context: ToolContext | None = None,
        ) -> dict[str, Any]:
            """Build pre-filled Petfinder and Adopt-a-Pet search URLs matching the adopter's filters.

            Use this tool to give adopters clickable links to browse external sites directly
            without scraping protected pages. Any omitted parameter defaults to the saved
            intake profile.

            Args:
                species: Optional species override (e.g., ``dog``, ``cat``, ``rabbit``).
                postal_code: Optional 5-digit US ZIP code override.
                location: Optional city/state override for Adopt-a-Pet.
                radius_miles: Optional search radius override in miles (1–500).
                age_group: Optional life-stage override (``baby``, ``young``, ``adult``, ``senior``).
                tool_context: Injected by Google ADK.

            Returns:
                A dictionary matching ``ExternalSearchLinksOutput`` with ``external_links``
                (keys ``petfinder`` and ``adoptapet``) and a short usage note.
            """
            raw = {
                k: v
                for k, v in {
                    "species": species,
                    "postal_code": postal_code,
                    "location": location,
                    "radius_miles": radius_miles,
                    "age_group": age_group,
                }.items()
                if v is not None
            }
            return self.generate_external_adoption_search_links(raw, tool_context=tool_context)

        def save_adopter_shortlist_note(
            pet_id: str,
            pet_name: str,
            reason: str,
            shelter_name: str | None = None,
            listing_url: str | None = None,
            tool_context: ToolContext | None = None,
        ) -> dict[str, Any]:
            """Bookmark a favorite adoptable pet and note into the persistent SQLite shortlist.

            Safe, non-destructive helper called when an adopter asks to save or remember a
            pet. Automatically scrubs PII from ``reason`` before storing.

            Args:
                pet_id: Unique listing identifier for the pet (from retrieved search results).
                pet_name: Display name of the pet (e.g., ``"Maple"``).
                reason: Brief note describing why the adopter is interested in this pet.
                shelter_name: Optional name of the shelter or rescue caring for the pet.
                listing_url: Optional verified URL of the pet's listing.
                tool_context: Injected by Google ADK.

            Returns:
                A dictionary matching ``ShortlistNoteOutput`` with ``total_shortlisted``.
            """
            raw: dict[str, Any] = {"pet_id": pet_id, "pet_name": pet_name, "reason": reason}
            if shelter_name is not None:
                raw["shelter_name"] = shelter_name
            if listing_url is not None:
                raw["listing_url"] = listing_url
            return self.save_adopter_shortlist_note(raw, tool_context=tool_context)

        def recall_adopter_long_term_memory(
            query: str,
            top_k: int = 5,
            tool_context: ToolContext | None = None,
        ) -> dict[str, Any]:
            """Retrieve relevant PII-scrubbed long-term memories for the current adopter.

            Searches persisted cross-session preferences, household context, and shortlisted
            pet notes using TF-IDF cosine similarity. Call this when an adopter returns for
            a follow-up session or asks "what did I like last time?"

            Args:
                query: Natural-language search query describing what to recall.
                top_k: Maximum number of matching memory records to return (1–10).
                tool_context: Injected by Google ADK.

            Returns:
                A dictionary matching ``RecallMemoryOutput`` with ``count`` and ``memories``.
            """
            return self.recall_adopter_long_term_memory(
                {"query": query, "top_k": top_k}, tool_context=tool_context
            )

        def draft_shelter_adoption_inquiry(
            pet_id: str,
            pet_name: str,
            shelter_name: str,
            adopter_first_name: str,
            contact_channel: str,
            contact_value: str,
            personal_note: str | None = None,
            is_sample_listing: bool = False,
            tool_context: ToolContext | None = None,
        ) -> dict[str, Any]:
            """Draft a polite adoption inquiry for a specific pet without sending it externally.

            Safe preparation step that masks contact details in persisted storage and returns
            a ``draft_id`` plus exact preview text for the adopter to review before confirming
            submission via ``submit_shelter_adoption_inquiry``.

            Args:
                pet_id: Listing ID of the pet.
                pet_name: Name of the pet.
                shelter_name: Name of the shelter or rescue organization.
                adopter_first_name: Adopter's first name for signing the inquiry.
                contact_channel: Preferred reply method: ``"email"`` or ``"phone"``.
                contact_value: Adopter's email address or phone number (masked in logs/storage).
                personal_note: Optional warm note about the adopter's home or questions.
                is_sample_listing: Set True when drafting against a bundled sample demo pet.
                tool_context: Injected by Google ADK.

            Returns:
                A dictionary matching ``DraftShelterInquiryOutput`` with ``draft_id`` and
                ``body_preview``, or a guided ``ToolErrorResponse`` if validation fails.
            """
            raw: dict[str, Any] = {
                "pet_id": pet_id,
                "pet_name": pet_name,
                "shelter_name": shelter_name,
                "adopter_first_name": adopter_first_name,
                "contact_channel": contact_channel,
                "contact_value": contact_value,
                "is_sample_listing": is_sample_listing,
            }
            if personal_note is not None:
                raw["personal_note"] = personal_note
            return self.draft_shelter_adoption_inquiry(raw, tool_context=tool_context)

        def submit_shelter_adoption_inquiry(
            draft_id: str,
            confirmation_id: str | None = None,
            tool_context: ToolContext | None = None,
        ) -> dict[str, Any]:
            """Submit a previously drafted adoption inquiry to a shelter (HITL-gated).

            HIGH-STAKES ACTION: Enforces an explicit human confirmation pause via ADK
            ``ToolConfirmation`` and a single-use, payload-bound ``confirmation_id``. Never
            guess or fabricate ``confirmation_id``; omit it on the first call so the user can
            review and approve the exact draft.

            Args:
                draft_id: Identifier returned by ``draft_shelter_adoption_inquiry``.
                confirmation_id: Optional single-use approval token generated after the human
                    explicitly confirmed submission. Omit on the initial call.
                tool_context: Injected by Google ADK (carries ``tool_confirmation``).

            Returns:
                A dictionary matching ``SubmitShelterInquiryOutput`` (``awaiting_confirmation``
                or ``ok`` with ``submission_id``), or a guided ``ToolErrorResponse``.
            """
            raw: dict[str, Any] = {"draft_id": draft_id}
            if confirmation_id is not None:
                raw["confirmation_id"] = confirmation_id
            return self.submit_shelter_adoption_inquiry(raw, tool_context=tool_context)

        def schedule_shelter_meet_and_greet(
            pet_id: str,
            pet_name: str,
            shelter_name: str,
            preferred_date: str,
            preferred_time_window: str,
            visitor_count: int = 1,
            confirmation_id: str | None = None,
            tool_context: ToolContext | None = None,
        ) -> dict[str, Any]:
            """Request an in-person shelter meet-and-greet visit for a pet (HITL-gated).

            HIGH-STAKES ACTION: Pauses for explicit human confirmation before recording or
            transmitting an appointment request.

            Args:
                pet_id: Listing ID of the pet.
                pet_name: Name of the pet.
                shelter_name: Name of the shelter or rescue.
                preferred_date: Desired visit date formatted as ``YYYY-MM-DD``.
                preferred_time_window: One of ``"morning"``, ``"afternoon"``, or ``"evening"``.
                visitor_count: Number of visitors attending (1–10).
                confirmation_id: Optional single-use approval token after human confirmation.
                tool_context: Injected by Google ADK.

            Returns:
                A dictionary matching ``ScheduleMeetAndGreetOutput`` or ``ToolErrorResponse``.
            """
            raw: dict[str, Any] = {
                "pet_id": pet_id,
                "pet_name": pet_name,
                "shelter_name": shelter_name,
                "preferred_date": preferred_date,
                "preferred_time_window": preferred_time_window,
                "visitor_count": visitor_count,
            }
            if confirmation_id is not None:
                raw["confirmation_id"] = confirmation_id
            return self.schedule_shelter_meet_and_greet(raw, tool_context=tool_context)

        def delete_adopter_memory_profile(
            reason: str,
            confirmation_id: str | None = None,
            tool_context: ToolContext | None = None,
        ) -> dict[str, Any]:
            """Permanently delete the adopter's saved memories, shortlist, and session state (HITL-gated).

            HIGH-STAKES DESTRUCTIVE ACTION: Always requires explicit human confirmation
            before erasing persisted records.

            Args:
                reason: Short explanation confirming the adopter's request to delete their data.
                confirmation_id: Optional single-use approval token after human confirmation.
                tool_context: Injected by Google ADK.

            Returns:
                A dictionary matching ``DeleteMemoryProfileOutput`` or ``ToolErrorResponse``.
            """
            raw: dict[str, Any] = {"reason": reason}
            if confirmation_id is not None:
                raw["confirmation_id"] = confirmation_id
            return self.delete_adopter_memory_profile(raw, tool_context=tool_context)

        return {
            "record_adopter_intake_preferences": FunctionTool(record_adopter_intake_preferences),
            "query_rescuegroups_adoptable_pets": FunctionTool(query_rescuegroups_adoptable_pets),
            "generate_external_adoption_search_links": FunctionTool(
                generate_external_adoption_search_links
            ),
            "save_adopter_shortlist_note": FunctionTool(save_adopter_shortlist_note),
            "recall_adopter_long_term_memory": FunctionTool(recall_adopter_long_term_memory),
            "draft_shelter_adoption_inquiry": FunctionTool(draft_shelter_adoption_inquiry),
            "submit_shelter_adoption_inquiry": FunctionTool(
                submit_shelter_adoption_inquiry, require_confirmation=True
            ),
            "schedule_shelter_meet_and_greet": FunctionTool(
                schedule_shelter_meet_and_greet, require_confirmation=True
            ),
            "delete_adopter_memory_profile": FunctionTool(
                delete_adopter_memory_profile, require_confirmation=True
            ),
        }


__all__ = [
    "HIGH_STAKES_TOOLS",
    "INTAKE_GATED_TOOLS",
    "PetAdoptionToolbox",
    "RescueGroupsClient",
    "RescueGroupsError",
    "TOOL_SCHEMA_REGISTRY",
    "build_external_search_links",
    "export_tool_json_schemas",
    "search_sample_pets",
]
