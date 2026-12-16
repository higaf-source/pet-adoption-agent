"""Interactive command-line interface for pet-adoption-agent."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from .agent import PetAdoptionAgent
from .config import Settings
from .models import PetListing, UserPreferences
from .schemas import write_tool_schemas_file
from .tools import build_external_search_links, search_sample_pets

HELP_TEXT = """Commands:
  /prefs          Show your currently saved preferences
  /shortlist      Show pets saved to your persistent shortlist
  /memories       Show recalled long-term memories (PII-scrubbed)
  /confirm <id>   Approve a pending high-stakes confirmation token
  /reject <id>    Reject a pending high-stakes confirmation token
  /reset          Start a fresh session (keeps long-term memories)
  /help           Show this help message
  /quit           Flush background memory tasks and exit
"""


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pet-adoption-agent",
        description="Chat with a compassionate, grounded Google ADK pet adoption assistant.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a guided offline walkthrough using bundled sample pets (no API keys needed).",
    )
    parser.add_argument(
        "--sample-data",
        action="store_true",
        help="Use Gemini/ADK with bundled sample pets instead of RescueGroups API calls.",
    )
    parser.add_argument(
        "--no-web-search",
        action="store_true",
        help="Disable the Google Search grounding sub-agent.",
    )
    parser.add_argument(
        "--no-self-eval",
        action="store_true",
        help="Disable the grounding self-evaluation loop.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override the balanced-tier Gemini model (default: gemini-3.8-flash).",
    )
    parser.add_argument(
        "--reasoning-model",
        type=str,
        default=None,
        help="Override the reasoning-tier Gemini model (default: gemini-3.1-pro-preview).",
    )
    parser.add_argument(
        "--fast-model",
        type=str,
        default=None,
        help="Override the fast-tier Gemini model (default: gemini-3.5-flash-lite).",
    )
    parser.add_argument(
        "--radius",
        type=int,
        default=None,
        help="Default search radius in miles (1-500).",
    )
    parser.add_argument(
        "--project",
        type=str,
        default=None,
        help="Google Cloud project ID (enables Application Default Credentials).",
    )
    parser.add_argument(
        "--location",
        type=str,
        default=None,
        help="Google Cloud location for Gemini (default: global).",
    )
    parser.add_argument(
        "--session-backend",
        choices=("sqlite", "vertex_ai", "in_memory"),
        default=None,
        help="Override ADK SessionService backend.",
    )
    parser.add_argument(
        "--memory-backend",
        choices=("sqlite_vector", "vertex_memory_bank", "in_memory"),
        default=None,
        help="Override ADK MemoryService backend.",
    )
    parser.add_argument(
        "--user-id",
        type=str,
        default="local_adopter",
        help="Adopter user ID for persistent cross-session memory.",
    )
    parser.add_argument(
        "--session-id",
        type=str,
        default=None,
        help="Resume an existing persistent session ID.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default=None,
        help="Structured JSON log level (emitted to stderr).",
    )
    parser.add_argument(
        "--export-schemas",
        type=str,
        default=None,
        help="Export all strict tool input/output JSON Schemas to the given path and exit.",
    )
    return parser


def _format_mode_banner(settings: Settings, session_id: str) -> str:
    if settings.use_sample_data:
        source = "Sample data (bundled demo pets)"
    elif settings.rescuegroups_api_key and settings.enable_web_search:
        source = "Hybrid (RescueGroups API v5 + Google Search grounding)"
    elif settings.rescuegroups_api_key:
        source = "RescueGroups API v5 only"
    elif settings.enable_web_search:
        source = "Google Search grounding (add RESCUEGROUPS_API_KEY for structured radius search)"
    else:
        source = "Links only"

    if settings.use_google_cloud:
        project_label = settings.google_cloud_project or "ADC default"
        auth = f"Google Cloud ADC ({project_label}, {settings.google_cloud_location})"
    else:
        auth = "GEMINI_API_KEY"

    return (
        f"Models: reasoning={settings.reasoning_model} | balanced={settings.balanced_model} | fast={settings.fast_model}\n"
        f"Auth: {auth} | Source: {source}\n"
        f"Session: {session_id} ({settings.session_backend}) | Memory: {settings.memory_backend}\n"
        "Type /help for commands or /quit to exit."
    )


def _prompt_non_empty(prompt: str) -> str:
    while True:
        answer = input(prompt).strip()
        if answer:
            return answer
        print("Take your time—just a quick answer helps me tailor the search.")


def _parse_yes_no_optional(answer: str) -> bool | None:
    cleaned = answer.strip().lower()
    if cleaned in {"y", "yes"}:
        return True
    if cleaned in {"n", "no"}:
        return False
    return None


def _print_sample_pet(pet: PetListing) -> None:
    meta = [part for part in (pet.breed, pet.age_group, pet.size_group, pet.sex) if part]
    print(f"\n- {pet.name} [SAMPLE DEMO LISTING] — {', '.join(meta)}")
    if pet.shelter_name or pet.location:
        place = " · ".join(part for part in (pet.shelter_name, pet.location) if part)
        print(f"  Where: {place}")
    if pet.matched_traits:
        print(f"  Matched traits: {', '.join(pet.matched_traits)}")
    print(f"  About: {pet.description}")
    if pet.url:
        print(f"  Link: {pet.url}")


def run_offline_demo(default_radius: int = 25) -> int:
    """Walk through intake and sample matching offline without any API keys."""
    print("Pet Adoption Agent — Offline Demo Mode (no API keys required)")
    print("Note: The listings below are bundled sample pets so you can preview the flow.\n")
    print(
        "Hi there! I'm so glad you're exploring pet adoption. Let's start with a few gentle "
        "questions to understand what would feel like a wonderful match for your home.\n"
    )

    try:
        location = _prompt_non_empty("1. Where are you located (city/state or ZIP code)? ")
        radius_raw = input(f"   How many miles are you willing to travel? [{default_radius}]: ").strip()
        species = _prompt_non_empty(
            "2. What kind of pet are you hoping to adopt (dog, cat, rabbit, or any)? "
        )
        age = input("   Any age preference (baby, young, adult, senior, or Enter for any)? ").strip()
        size = input("   Any size preference (small, medium, large, or Enter for any)? ").strip()
        indoor = input("   Indoor-only, indoor/outdoor, outdoor-only, or Enter for any? ").strip()
        kids = _parse_yes_no_optional(input("   Should they be good with kids? (y/n/Enter): "))
        dogs = _parse_yes_no_optional(input("   Should they be good with dogs? (y/n/Enter): "))
        cats = _parse_yes_no_optional(input("   Should they be good with cats? (y/n/Enter): "))
        traits_raw = input(
            "3. What personality or lifestyle traits matter most "
            "(e.g., cuddly, energetic, loving, outdoorsy, calm — comma-separated)? "
        ).strip()
    except (EOFError, KeyboardInterrupt):
        print("\nWishing you all the best on your adoption journey!")
        return 0

    radius = int(radius_raw) if radius_raw.isdigit() else default_radius
    traits = [part.strip() for part in traits_raw.split(",") if part.strip()]

    prefs = UserPreferences()
    prefs.update(
        location=location,
        radius_miles=radius,
        species=species,
        age_group=age or None,
        size_group=size or None,
        indoor_outdoor=indoor or None,
        good_with_kids=kids,
        good_with_dogs=dogs,
        good_with_cats=cats,
        traits=traits,
        traits_confirmed=True,
    )

    matches = search_sample_pets(prefs, limit=5)
    print("\nThank you for sharing! Here is what matched your preferences in the sample dataset:")
    if matches:
        for pet in matches:
            _print_sample_pet(pet)
    else:
        print(
            "\nI didn't find an exact match in the small sample set—that's okay! "
            "Widening one preference (like age, size, or compatibility) usually opens up great options."
        )

    links = build_external_search_links(prefs)
    labels = {"petfinder": "Petfinder", "adoptapet": "Adopt-a-Pet"}
    print("\nExplore live listings near you:")
    for name, url in links.items():
        print(f"  - {labels.get(name, name.title())}: {url}")
    print(
        "\nRemember: adoption availability changes quickly, so always check directly with the "
        "shelter or rescue. Configure Google Cloud ADC or GEMINI_API_KEY (or run `adk web src`) "
        "for the full multi-agent experience!"
    )
    return 0


def _print_turn(agent_text: str, citations: Sequence[object], trace_id: str | None) -> None:
    print(f"\nAgent: {agent_text}")
    if citations:
        print("\nSources:")
        for citation in citations:
            title = getattr(citation, "title", "")
            url = getattr(citation, "url", "")
            print(f"  - {title}: {url}")
    if trace_id:
        print(f"\n[trace_id: {trace_id}]")
    print()


async def _handle_pending_confirmations(agent: PetAdoptionAgent) -> None:
    """Explicit human-in-the-loop approval prompt rendered outside the LLM."""
    for req in agent.pending_confirmations():
        print("-" * 72)
        print(f"HUMAN CONFIRMATION REQUIRED [{req.confirmation_id}]")
        print(f"Action:  {req.action_name}")
        print(f"Summary: {req.summary}")
        print(json.dumps(req.preview, indent=2))
        print("-" * 72)
        try:
            decision = input("Approve and execute this action? (yes/no): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            decision = "no"

        if decision in {"y", "yes"}:
            agent.approve_confirmation(req.confirmation_id)
            print(f"Approved {req.confirmation_id}. Resuming...")
            turn = await agent.send_async(
                f"I explicitly approve `{req.action_name}` with confirmation_id `{req.confirmation_id}`. Please proceed."
            )
            _print_turn(turn.text, turn.citations, turn.trace_id)
        else:
            agent.reject_confirmation(req.confirmation_id)
            print(f"Declined {req.confirmation_id}. Action cancelled.")
            turn = await agent.send_async(
                f"I declined confirmation `{req.confirmation_id}` for `{req.action_name}`. Do not execute it."
            )
            _print_turn(turn.text, turn.citations, turn.trace_id)


async def _run_chat_async(
    settings: Settings,
    *,
    user_id: str,
    session_id: str | None,
) -> int:
    try:
        agent = PetAdoptionAgent(settings, user_id=user_id, session_id=session_id)
    except (ValueError, RuntimeError) as exc:
        print(f"Unable to start live agent: {exc}", file=sys.stderr)
        return 1

    print("=" * 72)
    print("Pet Adoption Agent (Google ADK Multi-Agent)")
    print(_format_mode_banner(settings, agent.session_id))
    print("=" * 72)
    print(f"\nAgent: {agent.welcome_message}\n")

    try:
        while True:
            try:
                user_text = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n\nAgent: Take good care, and best of luck finding your new companion!")
                return 0

            if not user_text:
                continue

            lower = user_text.lower()
            if lower in {"/quit", "/exit", "quit", "exit"}:
                print("\nAgent: Wishing you a joyful journey finding your new best friend!")
                return 0
            if lower == "/help":
                print(f"\n{HELP_TEXT}")
                continue
            if lower == "/prefs":
                print(f"\n{json.dumps(agent.preferences.to_dict(), indent=2)}\n")
                continue
            if lower == "/shortlist":
                items = agent.runtime.store.list_shortlist(agent.user_id)
                if not items:
                    print("\nYour shortlist is empty so far.\n")
                else:
                    for item in items:
                        print(f"  - {item.pet_name} ({item.shelter_name or 'Shelter'}): {item.reason}")
                    print()
                continue
            if lower == "/memories":
                records = agent.runtime.store.search_memories(
                    user_id=agent.user_id, query="pet adoption preferences traits", top_k=10, min_score=0.0
                )
                if not records:
                    print("\nNo saved long-term memories yet.\n")
                else:
                    for rec in records:
                        print(f"  - [{rec.category}] {rec.content}")
                    print()
                continue
            if lower.startswith("/confirm "):
                cid = user_text.split(None, 1)[1].strip()
                try:
                    req = agent.approve_confirmation(cid)
                    print(f"\nApproved `{req.confirmation_id}` ({req.action_name}).\n")
                except (KeyError, ValueError) as exc:
                    print(f"\nCould not approve: {exc}\n")
                continue
            if lower.startswith("/reject "):
                cid = user_text.split(None, 1)[1].strip()
                try:
                    req = agent.reject_confirmation(cid)
                    print(f"\nRejected `{req.confirmation_id}` ({req.action_name}).\n")
                except (KeyError, ValueError) as exc:
                    print(f"\nCould not reject: {exc}\n")
                continue
            if lower == "/reset":
                agent.reset()
                print(f"\nAgent: Of course—let's start a fresh session ({agent.session_id})!\n")
                print(f"Agent: {agent.welcome_message}\n")
                continue

            try:
                turn = await agent.send_async(user_text)
            except Exception as exc:  # noqa: BLE001 - keep interactive session alive on transient errors
                print(
                    f"\nAgent: I'm sorry, something went wrong while checking that ({exc}). Please try again.\n"
                )
                continue

            _print_turn(turn.text, turn.citations, turn.trace_id)
            if turn.pending_confirmations:
                await _handle_pending_confirmations(agent)
    finally:
        await agent.close_async()


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.export_schemas:
        out_path = write_tool_schemas_file(Path(args.export_schemas))
        print(f"Exported strict tool JSON Schemas to {out_path}")
        return 0

    settings = Settings.from_env(
        use_sample_data=args.sample_data,
        enable_web_search=False if args.no_web_search else None,
    )
    overrides: dict[str, object] = {}
    if args.model:
        overrides["balanced_model"] = args.model
    if args.reasoning_model:
        overrides["reasoning_model"] = args.reasoning_model
    if args.fast_model:
        overrides["fast_model"] = args.fast_model
    if args.radius is not None:
        overrides["default_radius_miles"] = max(1, min(500, args.radius))
    if args.project:
        overrides["use_google_cloud"] = True
        overrides["google_cloud_project"] = args.project.strip()
    if args.location:
        overrides["google_cloud_location"] = args.location.strip()
    if args.session_backend:
        overrides["session_backend"] = args.session_backend
    if args.memory_backend:
        overrides["memory_backend"] = args.memory_backend
    if args.no_self_eval:
        overrides["enable_self_eval_loop"] = False
    if args.log_level:
        overrides["log_level"] = args.log_level
    if overrides:
        settings = replace(settings, **overrides)  # type: ignore[arg-type]

    if args.demo:
        return run_offline_demo(default_radius=settings.default_radius_miles)

    return asyncio.run(
        _run_chat_async(settings, user_id=args.user_id, session_id=args.session_id)
    )
