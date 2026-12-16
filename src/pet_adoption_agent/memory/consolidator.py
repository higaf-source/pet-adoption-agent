"""Non-blocking asynchronous memory consolidation with strong-ref task tracking.

Expensive memory extraction, PII scrubbing, and persistence (SQLite vector store and/or
ADK ``MemoryService.add_session_to_memory``) run as background ``asyncio.Task`` jobs so
user-facing replies never block on memory generation.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from ..observability.logging import IntentOutcomeLogger, get_logger
from ..observability.tracing import current_span_context, start_linked_span
from .store import PersistentMemoryStore

MemoryExtractor = Callable[[str, str, dict[str, Any]], Awaitable[list[tuple[str, str]]]]


async def _default_extract_memories(
    user_message: str,
    agent_reply: str,
    preferences: dict[str, Any],
) -> list[tuple[str, str]]:
    """Extract concise, durable ``(category, text)`` facts from a completed turn."""
    facts: list[tuple[str, str]] = []
    if preferences.get("location") and preferences.get("species"):
        parts = [f"Looking for a {preferences['species']} near {preferences['location']}"]
        if preferences.get("radius_miles"):
            parts.append(f"within {preferences['radius_miles']} miles")
        if preferences.get("age_group"):
            parts.append(f"age={preferences['age_group']}")
        if preferences.get("size_group"):
            parts.append(f"size={preferences['size_group']}")
        if preferences.get("indoor_outdoor"):
            parts.append(f"environment={preferences['indoor_outdoor']}")
        facts.append(("preference", ", ".join(parts) + "."))

    traits = preferences.get("traits") or []
    if traits:
        facts.append(("trait_profile", f"Desired pet traits: {', '.join(traits)}."))

    household: list[str] = []
    if preferences.get("good_with_kids") is True:
        household.append("has/expects kids")
    if preferences.get("good_with_dogs") is True:
        household.append("has/expects dogs")
    if preferences.get("good_with_cats") is True:
        household.append("has/expects cats")
    if household:
        facts.append(("household", "Household context: " + ", ".join(household) + "."))

    if preferences.get("notes"):
        facts.append(("context_note", str(preferences["notes"])))
    elif any(
        kw in user_message.lower()
        for kw in ("allerg", "apartment", "first-time", "passed away", "lost my", "yard", "work from home")
    ):
        facts.append(("context_note", f"Adopter shared: {user_message[:280]}"))

    _ = agent_reply
    return facts


class AsyncMemoryConsolidator:
    """Schedules memory generation & consolidation onto the event loop without blocking UI."""

    def __init__(
        self,
        store: PersistentMemoryStore,
        *,
        memory_service: Any | None = None,
        extractor: MemoryExtractor | None = None,
        max_concurrency: int = 4,
    ) -> None:
        self.store = store
        self.memory_service = memory_service
        self._extractor = extractor or _default_extract_memories
        self._tasks: set[asyncio.Task[Any]] = set()
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._logger = get_logger("memory.consolidator")
        self._intent_logger = IntentOutcomeLogger(self._logger)

    @property
    def pending_count(self) -> int:
        return sum(1 for task in self._tasks if not task.done())

    def _track_task(self, task: asyncio.Task[Any]) -> asyncio.Task[Any]:
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def schedule_turn_consolidation(
        self,
        *,
        user_id: str,
        session_id: str,
        user_message: str,
        agent_reply: str,
        preferences: dict[str, Any],
        summary: str = "",
    ) -> asyncio.Task[int] | None:
        """Queue background extraction & PII-scrubbed persistence for one completed turn."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._logger.debug("async_memory_skipped_no_event_loop", session_id=session_id)
            return None

        parent_ctx = current_span_context()

        async def _worker() -> int:
            async with self._semaphore:
                with start_linked_span(
                    "memory.consolidate_turn",
                    parent_context=parent_ctx,
                    attributes={"session.id": session_id, "user.id": user_id},
                ) as span:
                    intent = self._intent_logger.log_intent(
                        action_type="async_memory",
                        target="consolidate_turn",
                        intended_goal="Extract, redact PII from, and persist durable adopter memories.",
                        session_id=session_id,
                    )
                    try:
                        facts = await self._extractor(user_message, agent_reply, dict(preferences))
                        written = 0

                        def _persist() -> int:
                            self.store.save_session_state(
                                session_id=session_id,
                                user_id=user_id,
                                preferences=preferences,
                                summary=summary,
                            )
                            count = 0
                            for category, text in facts:
                                self.store.add_memory(
                                    user_id=user_id,
                                    session_id=session_id,
                                    category=category,
                                    content=text,
                                )
                                count += 1
                            return count

                        written = await asyncio.to_thread(_persist)
                        span.set_attribute("memory.records_written", written)
                        self._intent_logger.log_outcome(
                            intent,
                            status="success",
                            intent_matched=True,
                            summary=f"Consolidated {written} PII-scrubbed memory record(s).",
                            session_id=session_id,
                            metadata={"records_written": written},
                        )
                        return written
                    except Exception as exc:  # noqa: BLE001 - isolate background failure from UI
                        self._intent_logger.log_outcome(
                            intent,
                            status="error",
                            intent_matched=False,
                            summary=f"Background memory consolidation failed: {exc}",
                            session_id=session_id,
                            error_code="MEMORY_CONSOLIDATION_ERROR",
                        )
                        return 0

        return self._track_task(loop.create_task(_worker(), name=f"memory-turn-{session_id}"))

    def schedule_session_sync(self, session: Any) -> asyncio.Task[bool] | None:
        """Asynchronously push an ADK ``Session`` to the configured ADK ``MemoryService``."""
        if self.memory_service is None:
            return None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None

        session_id = str(getattr(session, "id", "unknown"))
        parent_ctx = current_span_context()

        async def _worker() -> bool:
            async with self._semaphore:
                with start_linked_span(
                    "memory.sync_adk_session",
                    parent_context=parent_ctx,
                    attributes={"session.id": session_id},
                ):
                    try:
                        await self.memory_service.add_session_to_memory(session)
                        self._logger.info("adk_session_synced_to_memory", session_id=session_id)
                        return True
                    except Exception as exc:  # noqa: BLE001
                        self._logger.error(
                            "adk_session_memory_sync_failed",
                            session_id=session_id,
                            error=str(exc),
                        )
                        return False

        return self._track_task(loop.create_task(_worker(), name=f"memory-sync-{session_id}"))

    async def flush(self, *, timeout: float = 10.0) -> None:
        """Wait for all currently scheduled background memory tasks to finish."""
        snapshot = [task for task in list(self._tasks) if not task.done()]
        if not snapshot:
            return
        await asyncio.wait_for(asyncio.gather(*snapshot, return_exceptions=True), timeout=timeout)

    async def shutdown(self, *, timeout: float = 5.0) -> None:
        """Flush pending tasks gracefully, cancelling any that exceed ``timeout``."""
        try:
            await self.flush(timeout=timeout)
        except TimeoutError:
            for task in list(self._tasks):
                if not task.done():
                    task.cancel()
