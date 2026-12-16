"""Persistent SQLite storage for sessions, vector-indexed memories, shortlists, and drafts.

Uses WAL-mode SQLite (stdlib ``sqlite3``) so state survives restarts with zero external
services required. Long-term memories are scrubbed by ``PiiScrubber`` *before* insertion
and indexed with persisted TF-IDF-weighted term vectors for fast cosine-similarity recall.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..security.pii import PiiScrubber, RegexPiiScrubber

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have",
        "i", "in", "is", "it", "me", "my", "of", "on", "or", "our", "so", "that", "the",
        "their", "them", "they", "this", "to", "us", "was", "we", "were", "with", "you", "your",
    }
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _tokenize(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) >= 2 and tok not in _STOPWORDS]


def _term_freq(text: str) -> dict[str, float]:
    tokens = _tokenize(text)
    if not tokens:
        return {}
    counts = Counter(tokens)
    total = float(len(tokens))
    return {tok: count / total for tok, count in counts.items()}


def _cosine_similarity(
    vec_a: dict[str, float],
    vec_b: dict[str, float],
    idf: dict[str, float],
) -> float:
    if not vec_a or not vec_b:
        return 0.0
    shared = set(vec_a).intersection(vec_b)
    if not shared:
        return 0.0
    dot = sum((vec_a[t] * idf.get(t, 1.0)) * (vec_b[t] * idf.get(t, 1.0)) for t in shared)
    norm_a = math.sqrt(sum((val * idf.get(t, 1.0)) ** 2 for t, val in vec_a.items()))
    norm_b = math.sqrt(sum((val * idf.get(t, 1.0)) ** 2 for t, val in vec_b.items()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


@dataclass(frozen=True)
class MemoryRecord:
    """A persisted, PII-scrubbed long-term memory entry."""

    memory_id: str
    user_id: str
    category: str
    content: str
    created_at: str
    similarity_score: float = 0.0
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class ShortlistItem:
    """A saved favorite pet in the adopter's shortlist."""

    pet_id: str
    user_id: str
    pet_name: str
    shelter_name: str | None
    listing_url: str | None
    reason: str
    created_at: str


@dataclass(frozen=True)
class InquiryDraft:
    """A staged shelter adoption inquiry awaiting explicit human confirmation."""

    draft_id: str
    user_id: str
    session_id: str
    pet_id: str
    pet_name: str
    shelter_name: str
    subject: str
    body: str
    contact_channel: str
    contact_masked: str
    is_sample: bool
    created_at: str
    status: str = "draft"


class PersistentMemoryStore:
    """Thread-safe SQLite store for cross-session preferences, memories, and outreach state."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        scrubber: PiiScrubber | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.scrubber = scrubber or RegexPiiScrubber()
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS adopter_sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    preferences_json TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS adopter_memories (
                    memory_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    session_id TEXT,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tf_vector_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memories_user ON adopter_memories(user_id);

                CREATE TABLE IF NOT EXISTS adopter_shortlist (
                    user_id TEXT NOT NULL,
                    pet_id TEXT NOT NULL,
                    pet_name TEXT NOT NULL,
                    shelter_name TEXT,
                    listing_url TEXT,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, pet_id)
                );

                CREATE TABLE IF NOT EXISTS inquiry_drafts (
                    draft_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    pet_id TEXT NOT NULL,
                    pet_name TEXT NOT NULL,
                    shelter_name TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    body TEXT NOT NULL,
                    contact_channel TEXT NOT NULL,
                    contact_masked TEXT NOT NULL,
                    is_sample INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'draft',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS inquiry_outbox (
                    submission_id TEXT PRIMARY KEY,
                    draft_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    shelter_name TEXT NOT NULL,
                    pet_name TEXT NOT NULL,
                    delivery_mode TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS meet_and_greet_requests (
                    request_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    pet_id TEXT NOT NULL,
                    pet_name TEXT NOT NULL,
                    shelter_name TEXT NOT NULL,
                    preferred_date TEXT NOT NULL,
                    preferred_time_window TEXT NOT NULL,
                    visitor_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    # -- Sessions -------------------------------------------------------------

    def save_session_state(
        self,
        *,
        session_id: str,
        user_id: str,
        preferences: dict[str, Any],
        summary: str = "",
    ) -> None:
        safe_prefs = self.scrubber.redact_structure(preferences)
        safe_summary = self.scrubber.redact_text(summary)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO adopter_sessions (session_id, user_id, preferences_json, summary, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    user_id = excluded.user_id,
                    preferences_json = excluded.preferences_json,
                    summary = excluded.summary,
                    updated_at = excluded.updated_at
                """,
                (session_id, user_id, json.dumps(safe_prefs), safe_summary, _utc_now()),
            )

    def load_session_state(self, session_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT session_id, user_id, preferences_json, summary, updated_at "
                "FROM adopter_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "session_id": row["session_id"],
            "user_id": row["user_id"],
            "preferences": json.loads(row["preferences_json"]),
            "summary": row["summary"],
            "updated_at": row["updated_at"],
        }

    # -- Long-term semantic memories -----------------------------------------

    def add_memory(
        self,
        *,
        user_id: str,
        content: str,
        category: str = "preference",
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryRecord:
        """Scrub PII, compute a term-frequency vector, deduplicate, and persist a memory."""
        scrubbed = self.scrubber.redact_text(content).strip()
        if not scrubbed:
            raise ValueError("Cannot persist an empty memory record.")
        safe_meta = self.scrubber.redact_structure(metadata or {})
        now = _utc_now()

        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT memory_id, created_at FROM adopter_memories "
                "WHERE user_id = ? AND category = ? AND content = ? LIMIT 1",
                (user_id, category, scrubbed),
            ).fetchone()
            if existing is not None:
                return MemoryRecord(
                    memory_id=existing["memory_id"],
                    user_id=user_id,
                    category=category,
                    content=scrubbed,
                    created_at=existing["created_at"],
                    metadata=safe_meta,
                )

            memory_id = f"mem_{uuid.uuid4().hex[:12]}"
            tf_vec = _term_freq(f"{category} {scrubbed}")
            conn.execute(
                """
                INSERT INTO adopter_memories
                    (memory_id, user_id, session_id, category, content, tf_vector_json, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory_id,
                    user_id,
                    session_id,
                    category,
                    scrubbed,
                    json.dumps(tf_vec),
                    json.dumps(safe_meta),
                    now,
                ),
            )

        return MemoryRecord(
            memory_id=memory_id,
            user_id=user_id,
            category=category,
            content=scrubbed,
            created_at=now,
            metadata=safe_meta,
        )

    def search_memories(
        self,
        *,
        user_id: str,
        query: str,
        top_k: int = 5,
        min_score: float = 0.05,
    ) -> list[MemoryRecord]:
        """Retrieve the most relevant persisted memories using TF-IDF cosine similarity."""
        query_vec = _term_freq(query)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT memory_id, user_id, category, content, tf_vector_json, metadata_json, created_at "
                "FROM adopter_memories WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()

        if not rows:
            return []

        doc_vectors: list[tuple[sqlite3.Row, dict[str, float]]] = [
            (row, json.loads(row["tf_vector_json"])) for row in rows
        ]
        doc_count = len(doc_vectors)
        df: Counter[str] = Counter()
        for _, vec in doc_vectors:
            for term in vec:
                df[term] += 1
        idf = {term: math.log((doc_count + 1.0) / (freq + 1.0)) + 1.0 for term, freq in df.items()}

        scored: list[MemoryRecord] = []
        for row, vec in doc_vectors:
            score = _cosine_similarity(query_vec, vec, idf) if query_vec else 0.0
            if score >= min_score or (not query_vec and len(scored) < top_k):
                scored.append(
                    MemoryRecord(
                        memory_id=row["memory_id"],
                        user_id=row["user_id"],
                        category=row["category"],
                        content=row["content"],
                        created_at=row["created_at"],
                        similarity_score=round(score, 4),
                        metadata=json.loads(row["metadata_json"]),
                    )
                )

        scored.sort(key=lambda rec: (-rec.similarity_score, rec.created_at), reverse=False)
        return scored[: max(1, top_k)]

    def count_memories(self, user_id: str) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM adopter_memories WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def delete_user_profile(self, user_id: str) -> tuple[int, int]:
        """Permanently delete a user's memories, shortlist, sessions, and drafts."""
        with self._lock, self._connect() as conn:
            mem_cur = conn.execute("DELETE FROM adopter_memories WHERE user_id = ?", (user_id,))
            sl_cur = conn.execute("DELETE FROM adopter_shortlist WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM adopter_sessions WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM inquiry_drafts WHERE user_id = ?", (user_id,))
            return mem_cur.rowcount, sl_cur.rowcount

    # -- Shortlist ------------------------------------------------------------

    def save_shortlist_item(
        self,
        *,
        user_id: str,
        pet_id: str,
        pet_name: str,
        shelter_name: str | None,
        listing_url: str | None,
        reason: str,
    ) -> int:
        safe_reason = self.scrubber.redact_text(reason)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO adopter_shortlist (user_id, pet_id, pet_name, shelter_name, listing_url, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, pet_id) DO UPDATE SET
                    pet_name = excluded.pet_name,
                    shelter_name = excluded.shelter_name,
                    listing_url = excluded.listing_url,
                    reason = excluded.reason,
                    created_at = excluded.created_at
                """,
                (user_id, pet_id, pet_name, shelter_name, listing_url, safe_reason, _utc_now()),
            )
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM adopter_shortlist WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return int(row["cnt"]) if row else 1

    def list_shortlist(self, user_id: str) -> list[ShortlistItem]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT pet_id, user_id, pet_name, shelter_name, listing_url, reason, created_at "
                "FROM adopter_shortlist WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
        return [ShortlistItem(**dict(row)) for row in rows]

    # -- Outreach drafts & submissions ---------------------------------------

    def save_inquiry_draft(
        self,
        *,
        user_id: str,
        session_id: str,
        pet_id: str,
        pet_name: str,
        shelter_name: str,
        subject: str,
        body: str,
        contact_channel: str,
        contact_masked: str,
        is_sample: bool,
    ) -> InquiryDraft:
        draft_id = f"draft_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        # Persist only scrubbed body & masked contact handle so raw PII isn't stored at rest.
        safe_body = self.scrubber.redact_text(body)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO inquiry_drafts
                    (draft_id, user_id, session_id, pet_id, pet_name, shelter_name, subject, body,
                     contact_channel, contact_masked, is_sample, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', ?)
                """,
                (
                    draft_id,
                    user_id,
                    session_id,
                    pet_id,
                    pet_name,
                    shelter_name,
                    subject,
                    safe_body,
                    contact_channel,
                    contact_masked,
                    1 if is_sample else 0,
                    now,
                ),
            )
        return InquiryDraft(
            draft_id=draft_id,
            user_id=user_id,
            session_id=session_id,
            pet_id=pet_id,
            pet_name=pet_name,
            shelter_name=shelter_name,
            subject=subject,
            body=safe_body,
            contact_channel=contact_channel,
            contact_masked=contact_masked,
            is_sample=is_sample,
            created_at=now,
            status="draft",
        )

    def get_inquiry_draft(self, draft_id: str) -> InquiryDraft | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM inquiry_drafts WHERE draft_id = ?",
                (draft_id,),
            ).fetchone()
        if row is None:
            return None
        return InquiryDraft(
            draft_id=row["draft_id"],
            user_id=row["user_id"],
            session_id=row["session_id"],
            pet_id=row["pet_id"],
            pet_name=row["pet_name"],
            shelter_name=row["shelter_name"],
            subject=row["subject"],
            body=row["body"],
            contact_channel=row["contact_channel"],
            contact_masked=row["contact_masked"],
            is_sample=bool(row["is_sample"]),
            created_at=row["created_at"],
            status=row["status"],
        )

    def record_inquiry_submission(
        self,
        *,
        draft: InquiryDraft,
        delivery_mode: str,
    ) -> str:
        submission_id = f"sub_{uuid.uuid4().hex[:10]}"
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE inquiry_drafts SET status = 'submitted' WHERE draft_id = ?",
                (draft.draft_id,),
            )
            conn.execute(
                """
                INSERT INTO inquiry_outbox
                    (submission_id, draft_id, user_id, shelter_name, pet_name, delivery_mode, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    submission_id,
                    draft.draft_id,
                    draft.user_id,
                    draft.shelter_name,
                    draft.pet_name,
                    delivery_mode,
                    _utc_now(),
                ),
            )
        return submission_id

    def record_meet_and_greet(
        self,
        *,
        user_id: str,
        pet_id: str,
        pet_name: str,
        shelter_name: str,
        preferred_date: str,
        preferred_time_window: str,
        visitor_count: int,
    ) -> str:
        request_id = f"visit_{uuid.uuid4().hex[:10]}"
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO meet_and_greet_requests
                    (request_id, user_id, pet_id, pet_name, shelter_name,
                     preferred_date, preferred_time_window, visitor_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    user_id,
                    pet_id,
                    pet_name,
                    shelter_name,
                    preferred_date,
                    preferred_time_window,
                    visitor_count,
                    _utc_now(),
                ),
            )
        return request_id
