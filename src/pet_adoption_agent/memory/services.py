"""ADK SessionService and MemoryService factories (SQLite, Vertex AI, and in-memory)."""

from __future__ import annotations

import asyncio
from pathlib import Path

from google.adk.memory import InMemoryMemoryService, VertexAiMemoryBankService
from google.adk.memory.base_memory_service import BaseMemoryService, SearchMemoryResponse
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.sessions import (
    BaseSessionService,
    DatabaseSessionService,
    InMemorySessionService,
    Session,
    VertexAiSessionService,
)
from google.genai import types

from ..config import Settings
from ..observability.logging import get_logger
from .store import PersistentMemoryStore

_logger = get_logger("memory.services")


class SqliteVectorMemoryService(BaseMemoryService):
    """ADK ``BaseMemoryService`` backed by the persistent, PII-scrubbed SQLite TF-IDF store."""

    def __init__(self, store: PersistentMemoryStore) -> None:
        self.store = store

    async def add_session_to_memory(self, session: Session) -> None:
        """Extract user/agent text from a completed ADK session and persist scrubbed memories."""
        user_id = str(getattr(session, "user_id", "default"))
        session_id = str(getattr(session, "id", ""))
        events = list(getattr(session, "events", None) or [])

        snippets: list[str] = []
        for event in events:
            author = getattr(event, "author", None)
            if author != "user":
                continue
            content = getattr(event, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                text = getattr(part, "text", None)
                if text and text.strip():
                    snippets.append(text.strip())

        if not snippets:
            return

        def _write_all() -> None:
            for snippet in snippets[-10:]:
                self.store.add_memory(
                    user_id=user_id,
                    session_id=session_id,
                    category="session_event",
                    content=snippet[:500],
                    metadata={"app_name": getattr(session, "app_name", "pet_adoption_agent")},
                )

        await asyncio.to_thread(_write_all)

    async def search_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
    ) -> SearchMemoryResponse:
        """Search persisted SQLite memories using TF-IDF cosine similarity."""
        _ = app_name
        records = await asyncio.to_thread(
            self.store.search_memories,
            user_id=user_id,
            query=query,
            top_k=5,
        )
        entries = [
            MemoryEntry(
                id=rec.memory_id,
                author="user",
                timestamp=rec.created_at,
                content=types.Content(role="user", parts=[types.Part(text=rec.content)]),
                custom_metadata={
                    "category": rec.category,
                    "similarity_score": rec.similarity_score,
                },
            )
            for rec in records
        ]
        return SearchMemoryResponse(memories=entries)


def build_session_service(settings: Settings) -> BaseSessionService:
    """Instantiate the configured ADK ``SessionService`` (default: persistent SQLite)."""
    if settings.session_backend == "in_memory":
        _logger.debug("session_service_initialized", backend="in_memory")
        return InMemorySessionService()

    if settings.session_backend == "vertex_ai":
        _logger.debug(
            "session_service_initialized",
            backend="vertex_ai",
            project=settings.google_cloud_project,
            location=settings.google_cloud_location,
        )
        return VertexAiSessionService(
            project=settings.google_cloud_project,
            location=settings.google_cloud_location,
            agent_engine_id=settings.agent_engine_id,
        )

    Path(settings.data_dir).mkdir(parents=True, exist_ok=True)
    db_url = settings.resolved_session_db_url
    _logger.debug("session_service_initialized", backend="sqlite", is_sqlite=db_url.startswith("sqlite"))
    return DatabaseSessionService(db_url=db_url)


def build_memory_service(
    settings: Settings,
    store: PersistentMemoryStore,
) -> BaseMemoryService:
    """Instantiate the configured ADK ``MemoryService`` (default: SQLite TF-IDF vector)."""
    if settings.memory_backend == "in_memory":
        _logger.info("memory_service_initialized", backend="in_memory")
        return InMemoryMemoryService()

    if settings.memory_backend == "vertex_memory_bank":
        if not settings.agent_engine_id:
            _logger.warning(
                "memory_service_fallback",
                requested="vertex_memory_bank",
                reason="AGENT_ENGINE_ID is not set; falling back to sqlite_vector.",
            )
            return SqliteVectorMemoryService(store)
        _logger.info(
            "memory_service_initialized",
            backend="vertex_memory_bank",
            project=settings.google_cloud_project,
            location=settings.google_cloud_location,
        )
        return VertexAiMemoryBankService(
            project=settings.google_cloud_project,
            location=settings.google_cloud_location,
            agent_engine_id=settings.agent_engine_id,
        )

    _logger.info("memory_service_initialized", backend="sqlite_vector")
    return SqliteVectorMemoryService(store)
