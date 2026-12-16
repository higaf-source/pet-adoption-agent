"""Category 2 tests: persistent SQLite store, TF-IDF recall, compaction, and async memory."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from google.genai import types

from pet_adoption_agent.config import Settings
from pet_adoption_agent.memory import (
    AsyncMemoryConsolidator,
    PersistentMemoryStore,
    SqliteVectorMemoryService,
    TokenBudgetHistoryCompactor,
    build_adk_compaction_config,
    build_adk_context_cache_config,
)


class TestPersistentMemoryAndCompaction(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "memory.sqlite3"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_sqlite_store_persists_across_reopen_deduplicates_and_scrubs_pii(self) -> None:
        store1 = PersistentMemoryStore(self.db_path)
        store1.save_session_state(
            session_id="s1",
            user_id="u1",
            preferences={"location": "Austin, TX 78701", "species": "cat", "email": "x@y.com"},
            summary="Email x@y.com wants a calm cat.",
        )
        m1 = store1.add_memory(user_id="u1", content="Allergic to heavy shedding, lives in quiet apartment.")
        m2 = store1.add_memory(user_id="u1", content="Allergic to heavy shedding, lives in quiet apartment.")
        self.assertEqual(m1.memory_id, m2.memory_id)
        store1.add_memory(user_id="u1", content="Loves weekend trail hikes and energetic golden retrievers.")
        store1.add_memory(user_id="u1", content="Contact me at x@y.com for follow up.")

        # Reopen fresh instance to prove persistence on disk
        store2 = PersistentMemoryStore(self.db_path)
        session = store2.load_session_state("s1")
        assert session is not None
        self.assertNotIn("x@y.com", session["summary"])
        self.assertEqual(session["preferences"]["email"], "[REDACTED_EMAIL]")

        results = store2.search_memories(user_id="u1", query="quiet apartment allergic shedding", top_k=2)
        self.assertGreaterEqual(len(results), 1)
        self.assertIn("apartment", results[0].content.lower())

        pii_results = store2.search_memories(user_id="u1", query="contact follow", top_k=3)
        self.assertTrue(all("x@y.com" not in r.content for r in pii_results))

    def test_adk_sqlite_vector_memory_service(self) -> None:
        store = PersistentMemoryStore(self.db_path)
        svc = SqliteVectorMemoryService(store)
        fake_session = SimpleNamespace(
            id="s1",
            user_id="u1",
            app_name="pet_adoption_agent",
            events=[
                SimpleNamespace(
                    author="user",
                    content=types.Content(
                        role="user",
                        parts=[types.Part(text="We want a gentle senior beagle who loves naps.")],
                    ),
                )
            ],
        )

        async def _run() -> None:
            await svc.add_session_to_memory(fake_session)  # type: ignore[arg-type]
            resp = await svc.search_memory(app_name="pet_adoption_agent", user_id="u1", query="senior beagle")
            self.assertEqual(len(resp.memories), 1)
            self.assertIn("beagle", resp.memories[0].content.parts[0].text.lower())

        asyncio.run(_run())

    def test_token_budget_compactor_reduces_tokens_and_scrubs_summary(self) -> None:
        compactor = TokenBudgetHistoryCompactor(max_tokens=150, retain_recent=2)
        messages = [
            {"role": "user", "content": f"Turn {i}: email user{i}@example.com wants a cuddly indoor cat in Austin. " * 2}
            for i in range(6)
        ]
        outcome = compactor.compact(messages)
        self.assertTrue(outcome.compacted)
        self.assertEqual(outcome.dropped_count, 4)
        self.assertLess(outcome.estimated_tokens_after, outcome.estimated_tokens_before)
        self.assertNotIn("user0@example.com", outcome.summary)
        self.assertEqual(len(outcome.messages), 3)  # summary + 2 retained

    def test_adk_compaction_and_context_cache_configs_build_cleanly(self) -> None:
        settings = Settings(enable_context_cache=True, compaction_interval=5, compaction_overlap_size=2)
        comp = build_adk_compaction_config(settings)
        self.assertEqual(comp.compaction_interval, 5)
        self.assertEqual(comp.overlap_size, 2)
        self.assertIsNotNone(comp.summarizer)

        cache = build_adk_context_cache_config(settings)
        self.assertIsNotNone(cache)
        self.assertEqual(cache.min_tokens, 2048)

    def test_async_memory_consolidator_is_non_blocking_and_isolates_errors(self) -> None:
        store = PersistentMemoryStore(self.db_path)
        started = asyncio.Event()
        release = asyncio.Event()

        async def _slow_extractor(user_msg: str, reply: str, prefs: dict) -> list[tuple[str, str]]:
            _ = (user_msg, reply, prefs)
            started.set()
            await release.wait()
            return [("preference", "Prefers quiet senior dogs for apartment living.")]

        async def _run() -> None:
            consolidator = AsyncMemoryConsolidator(store, extractor=_slow_extractor)
            task = consolidator.schedule_turn_consolidation(
                user_id="u1",
                session_id="s1",
                user_message="Hi",
                agent_reply="Hello",
                preferences={"location": "78701", "species": "dog"},
            )
            assert task is not None
            await started.wait()
            # Must still be pending right after scheduling (proves UI is not blocked)
            self.assertFalse(task.done())
            self.assertEqual(consolidator.pending_count, 1)
            release.set()
            await consolidator.flush(timeout=5.0)
            self.assertEqual(consolidator.pending_count, 0)
            self.assertEqual(store.count_memories("u1"), 1)

            # Error isolation: failing extractor must not crash caller
            async def _boom(u: str, r: str, p: dict) -> list[tuple[str, str]]:
                _ = (u, r, p)
                raise RuntimeError("transient LLM failure")

            bad = AsyncMemoryConsolidator(store, extractor=_boom)
            bad.schedule_turn_consolidation(
                user_id="u1", session_id="s1", user_message="x", agent_reply="y", preferences={}
            )
            await bad.flush(timeout=5.0)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
