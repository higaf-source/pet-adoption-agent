"""Strict Pydantic v2 input/output schemas and JSON Schema exporters.

Every tool boundary uses ``extra="forbid"`` and explicit field constraints so malformed
LLM arguments fail fast and return guided recovery instructions instead of crashing.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_US_ZIP_RE = re.compile(r"\b(\d{5})(?:-\d{4})?\b")

AgeGroup = Literal["baby", "young", "adult", "senior", "any"]
SizeGroup = Literal["small", "medium", "large", "extra large", "any"]
PetSex = Literal["male", "female", "any"]
IndoorOutdoor = Literal["indoor_only", "indoor_outdoor", "outdoor_only", "any"]
ActivityLevel = Literal["low", "moderate", "high", "any"]
Species = Literal["dog", "cat", "rabbit", "bird", "small_furry", "reptile", "horse", "any"]

ToolStatus = Literal[
    "ok",
    "saved",
    "needs_more_info",
    "needs_postal_code",
    "no_api_key",
    "awaiting_confirmation",
    "rejected_by_human",
    "blocked_by_policy",
    "error",
]


class StrictSchema(BaseModel):
    """Base schema rejecting unknown keys and stripping accidental whitespace."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ---------------------------------------------------------------------------
# Guided Error Schema
# ---------------------------------------------------------------------------


class ToolErrorResponse(StrictSchema):
    """Structured error returned to the LLM with explicit recovery instructions."""

    status: Literal[
        "error",
        "needs_more_info",
        "needs_postal_code",
        "no_api_key",
        "blocked_by_policy",
        "rejected_by_human",
    ] = Field(description="Machine-readable outcome classification.")
    error_code: str = Field(description="Stable error identifier (e.g., 'INTAKE_INCOMPLETE').")
    message: str = Field(description="Clear explanation of what prevented the tool from succeeding.")
    recovery_instructions: str = Field(
        description="Actionable next steps telling the agent how to recover or respond warmly."
    )
    retryable: bool = Field(
        default=False,
        description="Whether retrying the same call later without changing inputs may succeed.",
    )
    missing_fields: list[str] = Field(
        default_factory=list,
        description="Required intake fields still missing, when applicable.",
    )
    suggested_next_tool: str | None = Field(
        default=None,
        description="Optional descriptive name of the tool the agent should consider next.",
    )
    external_links: dict[str, str] = Field(
        default_factory=dict,
        description="Fallback pre-filled adoption search URLs when available.",
    )


# ---------------------------------------------------------------------------
# Core Domain & Tool Input/Output Schemas
# ---------------------------------------------------------------------------


class AdopterIntakePreferencesInput(StrictSchema):
    """Strict input schema for ``record_adopter_intake_preferences``."""

    location: str | None = Field(
        default=None,
        max_length=120,
        description="City, state, and/or ZIP code (e.g., 'Austin, TX' or '78701'). Avoid full street addresses.",
    )
    postal_code: str | None = Field(
        default=None,
        max_length=16,
        description="5-digit US ZIP code (or postal code) used for exact radius filtering.",
    )
    radius_miles: int | None = Field(
        default=None,
        ge=1,
        le=500,
        description="Maximum travel distance from the adopter's location, in miles (1–500).",
    )
    species: str | None = Field(
        default=None,
        max_length=40,
        description="Desired pet type (dog, cat, rabbit, bird, small_furry, reptile, horse, or any).",
    )
    age_group: AgeGroup | None = Field(default=None, description="Preferred age stage.")
    size_group: SizeGroup | None = Field(default=None, description="Preferred adult size category.")
    breed: str | None = Field(default=None, max_length=80, description="Optional preferred breed or mix.")
    sex: PetSex | None = Field(default=None, description="Optional preferred sex.")
    indoor_outdoor: str | None = Field(
        default=None,
        max_length=40,
        description="Living setup: indoor_only, indoor_outdoor, outdoor_only, or any.",
    )
    activity_level: str | None = Field(
        default=None,
        max_length=40,
        description="Desired energy/activity level: low, moderate, high, or any.",
    )
    good_with_kids: bool | None = Field(default=None, description="True if pet must be good with children.")
    good_with_dogs: bool | None = Field(default=None, description="True if pet must be good with other dogs.")
    good_with_cats: bool | None = Field(default=None, description="True if pet must be good with cats.")
    housetrained: bool | None = Field(default=None, description="True if house- or litter-trained is required.")
    traits: list[str] | None = Field(
        default=None,
        max_length=20,
        description="Desired personality/lifestyle traits (e.g., ['cuddly', 'energetic', 'outdoorsy', 'indoor-only']).",
    )
    traits_confirmed: bool | None = Field(
        default=None,
        description="Set true if the adopter explicitly confirmed they have no personality-trait preference.",
    )
    replace_traits: bool = Field(
        default=False,
        description="Set true to replace previously saved traits instead of appending to them.",
    )
    notes: str | None = Field(
        default=None,
        max_length=500,
        description="Non-sensitive lifestyle context (allergies, apartment living, first-time adopter, grief note).",
    )

    @field_validator("postal_code")
    @classmethod
    def _validate_postal(cls, value: str | None) -> str | None:
        if value is None or not value:
            return None
        match = _US_ZIP_RE.search(value)
        if match:
            return match.group(1)
        return value


class AdopterIntakePreferencesOutput(StrictSchema):
    """Strict output schema for ``record_adopter_intake_preferences``."""

    status: Literal["saved"] = "saved"
    ready_to_search: bool = Field(description="True once location, species, and traits are satisfied.")
    missing_required_fields: list[str] = Field(description="Intake fields still needed before searching.")
    preferences: dict[str, Any] = Field(description="Normalized snapshot of currently saved preferences.")
    next_step_guidance: str = Field(description="Guidance on whether to ask another question or begin searching.")


class PetListingSchema(StrictSchema):
    """Normalized adoptable pet record returned from a structured search source."""

    id: str
    name: str
    species: str
    breed: str
    age_group: str | None = None
    size_group: str | None = None
    sex: str | None = None
    activity_level: str | None = None
    indoor_outdoor: str | None = None
    good_with_kids: bool | None = None
    good_with_dogs: bool | None = None
    good_with_cats: bool | None = None
    housetrained: bool | None = None
    qualities: list[str] = Field(default_factory=list)
    description: str = ""
    shelter_name: str | None = None
    location: str | None = None
    distance_miles: float | None = None
    url: str | None = None
    photo_url: str | None = None
    source: str = "rescuegroups"
    is_sample: bool = False
    matched_traits: list[str] = Field(default_factory=list)


class QueryAdoptablePetsInput(StrictSchema):
    """Strict input schema for ``query_rescuegroups_adoptable_pets``."""

    limit: int = Field(
        default=8,
        ge=1,
        le=20,
        description="Maximum number of ranked adoptable pet listings to return (1–20).",
    )


class QueryAdoptablePetsOutput(StrictSchema):
    """Strict output schema for ``query_rescuegroups_adoptable_pets``."""

    status: Literal["ok"] = "ok"
    source: Literal["rescuegroups", "sample_data"]
    count: int = Field(ge=0)
    pets: list[PetListingSchema]
    external_links: dict[str, str]
    freshness_notice: str = (
        "Adoption availability changes rapidly; please confirm directly with the shelter or rescue."
    )
    message: str | None = None


class ExternalSearchLinksInput(StrictSchema):
    """Strict input schema for ``generate_external_adoption_search_links``."""

    species: str | None = Field(default=None, max_length=40, description="Optional species override.")
    postal_code: str | None = Field(default=None, max_length=16, description="Optional 5-digit ZIP override.")
    location: str | None = Field(default=None, max_length=120, description="Optional city/state override.")
    radius_miles: int | None = Field(default=None, ge=1, le=500, description="Optional radius in miles.")
    age_group: AgeGroup | None = Field(default=None, description="Optional age-stage override.")


class ExternalSearchLinksOutput(StrictSchema):
    """Strict output schema for ``generate_external_adoption_search_links``."""

    status: Literal["ok"] = "ok"
    external_links: dict[str, str] = Field(description="Map of site name to pre-filled search URL.")
    note: str


class ShortlistNoteInput(StrictSchema):
    """Strict input schema for ``save_adopter_shortlist_note``."""

    pet_id: str = Field(min_length=1, max_length=120, description="Unique listing identifier of the pet.")
    pet_name: str = Field(min_length=1, max_length=80, description="Name of the pet being saved.")
    shelter_name: str | None = Field(default=None, max_length=160, description="Rescue or shelter name.")
    listing_url: str | None = Field(default=None, max_length=500, description="Direct URL to the pet's listing.")
    reason: str = Field(
        min_length=2,
        max_length=400,
        description="Short note explaining why the adopter likes this pet.",
    )


class ShortlistNoteOutput(StrictSchema):
    """Strict output schema for ``save_adopter_shortlist_note``."""

    status: Literal["saved"] = "saved"
    pet_id: str
    pet_name: str
    total_shortlisted: int = Field(ge=1)


class RecallMemoryInput(StrictSchema):
    """Strict input schema for ``recall_adopter_long_term_memory``."""

    query: str = Field(
        min_length=2,
        max_length=300,
        description="Natural-language query describing prior adopter preferences, pets, or notes to recall.",
    )
    top_k: int = Field(default=5, ge=1, le=10, description="Maximum number of memory entries to return (1–10).")


class MemoryRecordSchema(StrictSchema):
    """A single recalled long-term memory record."""

    memory_id: str
    category: str
    content: str
    similarity_score: float = Field(ge=0.0, le=1.0)
    created_at: str


class RecallMemoryOutput(StrictSchema):
    """Strict output schema for ``recall_adopter_long_term_memory``."""

    status: Literal["ok"] = "ok"
    count: int = Field(ge=0)
    memories: list[MemoryRecordSchema]


# ---------------------------------------------------------------------------
# High-Stakes / Human-in-the-Loop Tool Schemas
# ---------------------------------------------------------------------------


class DraftShelterInquiryInput(StrictSchema):
    """Strict input schema for ``draft_shelter_adoption_inquiry`` (safe, read-only draft)."""

    pet_id: str = Field(min_length=1, max_length=120, description="Listing ID of the pet.")
    pet_name: str = Field(min_length=1, max_length=80, description="Pet's name.")
    shelter_name: str = Field(min_length=1, max_length=160, description="Recipient shelter or rescue name.")
    adopter_first_name: str = Field(min_length=1, max_length=60, description="Adopter's first name.")
    contact_channel: Literal["email", "phone"] = Field(
        description="Preferred method for the shelter to reply (email or phone)."
    )
    contact_value: str = Field(
        min_length=5,
        max_length=160,
        description="Adopter's email address or phone number (redacted from logs and memory).",
    )
    personal_note: str | None = Field(
        default=None,
        max_length=600,
        description="Optional warm note about the adopter's home, routine, or questions for the shelter.",
    )
    is_sample_listing: bool = Field(
        default=False,
        description="Set true when drafting against a sample demo pet listing.",
    )


class DraftShelterInquiryOutput(StrictSchema):
    """Strict output schema for ``draft_shelter_adoption_inquiry``."""

    status: Literal["ok"] = "ok"
    draft_id: str
    pet_name: str
    shelter_name: str
    subject: str
    body_preview: str
    requires_human_confirmation_to_submit: bool = True
    next_step_guidance: str


class SubmitShelterInquiryInput(StrictSchema):
    """Strict input schema for ``submit_shelter_adoption_inquiry`` (HITL-gated)."""

    draft_id: str = Field(
        min_length=1,
        max_length=64,
        description="Identifier returned by `draft_shelter_adoption_inquiry`.",
    )
    confirmation_id: str | None = Field(
        default=None,
        max_length=64,
        description="Single-use confirmation token issued after the human explicitly approved submission.",
    )


class SubmitShelterInquiryOutput(StrictSchema):
    """Strict output schema for ``submit_shelter_adoption_inquiry``."""

    status: Literal["ok", "awaiting_confirmation"]
    draft_id: str
    confirmation_id: str | None = None
    submission_id: str | None = None
    shelter_name: str
    pet_name: str
    delivery_mode: Literal["pending", "queued_for_shelter_outbox", "simulated_sample_only"]
    message: str


class ScheduleMeetAndGreetInput(StrictSchema):
    """Strict input schema for ``schedule_shelter_meet_and_greet`` (HITL-gated)."""

    pet_id: str = Field(min_length=1, max_length=120, description="Listing ID of the pet.")
    pet_name: str = Field(min_length=1, max_length=80, description="Pet's name.")
    shelter_name: str = Field(min_length=1, max_length=160, description="Shelter or rescue name.")
    preferred_date: str = Field(
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Requested visit date in ISO format (YYYY-MM-DD).",
    )
    preferred_time_window: Literal["morning", "afternoon", "evening"] = Field(
        description="Preferred time window for the meet-and-greet."
    )
    visitor_count: int = Field(default=1, ge=1, le=10, description="Number of people attending.")
    confirmation_id: str | None = Field(
        default=None,
        max_length=64,
        description="Single-use confirmation token issued after explicit human approval.",
    )


class ScheduleMeetAndGreetOutput(StrictSchema):
    """Strict output schema for ``schedule_shelter_meet_and_greet``."""

    status: Literal["ok", "awaiting_confirmation"]
    confirmation_id: str | None = None
    request_id: str | None = None
    pet_name: str
    shelter_name: str
    preferred_date: str
    preferred_time_window: str
    message: str


class DeleteMemoryProfileInput(StrictSchema):
    """Strict input schema for ``delete_adopter_memory_profile`` (HITL-gated destructive action)."""

    reason: str = Field(
        min_length=3,
        max_length=240,
        description="Short statement confirming why the adopter wants their saved profile deleted.",
    )
    confirmation_id: str | None = Field(
        default=None,
        max_length=64,
        description="Single-use confirmation token issued after explicit human approval.",
    )


class DeleteMemoryProfileOutput(StrictSchema):
    """Strict output schema for ``delete_adopter_memory_profile``."""

    status: Literal["ok", "awaiting_confirmation"]
    confirmation_id: str | None = None
    deleted_memories: int = Field(default=0, ge=0)
    deleted_shortlist_items: int = Field(default=0, ge=0)
    message: str


# ---------------------------------------------------------------------------
# Sub-Agent Structured Outputs (Self-Evaluation & Matching)
# ---------------------------------------------------------------------------


class SelfEvalVerdict(StrictSchema):
    """Structured verdict emitted by ``grounding_evaluator_agent``."""

    approved: bool = Field(description="True only if recommendations pass all grounding, tone, and safety checks.")
    compassionate_tone_score: int = Field(ge=1, le=5, description="Empathy and warmth rating (1–5).")
    grounding_verified: bool = Field(description="True if every named pet and URL matches retrieved sources.")
    constraints_respected: bool = Field(description="True if household/species/indoor-only limits are honored.")
    sample_disclosure_present: bool = Field(description="True if sample pets are labeled, or no sample pets used.")
    freshness_disclaimer_present: bool = Field(description="True if user is reminded to verify shelter availability.")
    issues: list[str] = Field(default_factory=list, description="Specific defects found that must be fixed.")
    revision_instructions: str = Field(
        default="",
        description="Actionable instructions for revising the draft when approved=False.",
    )


class ToolSchemaPair(StrictSchema):
    """Metadata binding a tool name to its strict input and output JSON Schemas."""

    name: str
    description: str
    high_stakes: bool = False
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]


TOOL_SCHEMA_REGISTRY: dict[str, tuple[type[BaseModel], type[BaseModel], bool, str]] = {
    "record_adopter_intake_preferences": (
        AdopterIntakePreferencesInput,
        AdopterIntakePreferencesOutput,
        False,
        "Save or update the adopter's location, pet preferences, and desired traits.",
    ),
    "query_rescuegroups_adoptable_pets": (
        QueryAdoptablePetsInput,
        QueryAdoptablePetsOutput,
        False,
        "Query live RescueGroups API v5 (or bundled sample data in demo mode) using saved preferences.",
    ),
    "generate_external_adoption_search_links": (
        ExternalSearchLinksInput,
        ExternalSearchLinksOutput,
        False,
        "Build pre-filled Petfinder and Adopt-a-Pet search URLs without scraping.",
    ),
    "save_adopter_shortlist_note": (
        ShortlistNoteInput,
        ShortlistNoteOutput,
        False,
        "Persist a favorite pet and note to the adopter's SQLite shortlist.",
    ),
    "recall_adopter_long_term_memory": (
        RecallMemoryInput,
        RecallMemoryOutput,
        False,
        "Search persisted, PII-scrubbed long-term memories across sessions.",
    ),
    "draft_shelter_adoption_inquiry": (
        DraftShelterInquiryInput,
        DraftShelterInquiryOutput,
        False,
        "Prepare an adoption inquiry draft for user review (does not send externally).",
    ),
    "submit_shelter_adoption_inquiry": (
        SubmitShelterInquiryInput,
        SubmitShelterInquiryOutput,
        True,
        "High-stakes: submit a drafted adoption inquiry to a shelter after explicit human confirmation.",
    ),
    "schedule_shelter_meet_and_greet": (
        ScheduleMeetAndGreetInput,
        ScheduleMeetAndGreetOutput,
        True,
        "High-stakes: request an in-person shelter meet-and-greet after explicit human confirmation.",
    ),
    "delete_adopter_memory_profile": (
        DeleteMemoryProfileInput,
        DeleteMemoryProfileOutput,
        True,
        "High-stakes: permanently erase persisted memories and shortlist items after explicit human confirmation.",
    ),
}


def export_tool_json_schemas() -> dict[str, dict[str, Any]]:
    """Export JSON Schema (draft 2020-12) definitions for every registered tool."""
    exported: dict[str, dict[str, Any]] = {}
    for name, (in_cls, out_cls, high_stakes, desc) in TOOL_SCHEMA_REGISTRY.items():
        pair = ToolSchemaPair(
            name=name,
            description=desc,
            high_stakes=high_stakes,
            input_schema=in_cls.model_json_schema(),
            output_schema=out_cls.model_json_schema(),
        )
        exported[name] = pair.model_dump()
    return exported


def write_tool_schemas_file(path: Path) -> Path:
    """Write all tool JSON Schemas to disk for documentation, CI, or external contracts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(export_tool_json_schemas(), indent=2) + "\n", encoding="utf-8")
    return path
