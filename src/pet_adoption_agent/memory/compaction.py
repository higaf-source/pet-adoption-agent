"""Context-bloat management: ADK event compaction, context caching, and token sliding window.

Combines:
1. ADK's native ``EventsCompactionConfig`` + ``LlmEventSummarizer`` (backed by the fast
   Gemini tier so compaction stays inexpensive).
2. Optional ADK ``ContextCacheConfig`` for caching the shared constitution and tool prefix.
3. ``TokenBudgetHistoryCompactor`` — a deterministic sliding-window + summarization helper
   used for offline/local compaction and direct unit-test verification.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..config import Settings
from ..security.pii import PiiScrubber, RegexPiiScrubber

COMPACTION_PROMPT_TEMPLATE = (
    "Summarize the following pet adoption conversation history concisely for future turns. "
    "Preserve: coarse location/ZIP, travel radius, species, age/size, household constraints "
    "(kids/dogs/cats), desired personality traits, any emotional context (e.g., adopting after "
    "a loss), shortlisted or rejected pets with exact names/URLs, and pending confirmations. "
    "Omit any raw personal contact details (emails, phone numbers, street addresses).\n\n"
    "{conversation_history}"
)


def estimate_tokens(text: str) -> int:
    """Fast, model-agnostic token estimate (~4 characters per token for English prose)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def estimate_messages_tokens(messages: list[dict[str, str]]) -> int:
    return sum(estimate_tokens(msg.get("content", "")) + 4 for msg in messages)


def build_adk_compaction_config(settings: Settings) -> Any:
    """Create ADK's ``EventsCompactionConfig`` using the fast-tier Gemini summarizer."""
    from google.adk.apps.app import EventsCompactionConfig
    from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
    from google.adk.models import Gemini

    summarizer_llm = Gemini(model=settings.fast_model)
    summarizer = LlmEventSummarizer(
        llm=summarizer_llm,
        prompt_template=COMPACTION_PROMPT_TEMPLATE,
    )
    return EventsCompactionConfig(
        summarizer=summarizer,
        compaction_interval=settings.compaction_interval,
        overlap_size=settings.compaction_overlap_size,
        token_threshold=settings.compaction_token_threshold,
        event_retention_size=settings.compaction_event_retention_size,
    )


def build_adk_context_cache_config(settings: Settings) -> Any | None:
    """Create ADK's ``ContextCacheConfig`` when Gemini prefix caching is enabled."""
    if not settings.enable_context_cache:
        return None
    from google.adk.agents.context_cache_config import ContextCacheConfig

    return ContextCacheConfig(
        min_tokens=settings.context_cache_min_tokens,
        ttl_seconds=settings.context_cache_ttl_seconds,
        cache_intervals=settings.compaction_interval,
    )


@dataclass(frozen=True)
class CompactionOutcome:
    """Result of running ``TokenBudgetHistoryCompactor`` over a message list."""

    messages: list[dict[str, str]]
    summary: str
    compacted: bool
    dropped_count: int
    estimated_tokens_before: int
    estimated_tokens_after: int


def _default_extractive_summarizer(
    dropped: list[dict[str, str]],
    prior_summary: str,
    *,
    max_chars: int = 800,
) -> str:
    lines: list[str] = []
    if prior_summary:
        lines.append(prior_summary.strip())
    per_item = max(24, min(90, (max_chars - 24) // max(1, len(dropped)) - 8))
    for msg in dropped:
        role = msg.get("role", "user")
        snippet = " ".join(msg.get("content", "").split())
        if len(snippet) > per_item:
            snippet = snippet[: max(12, per_item - 3)].rstrip() + "..."
        lines.append(f"- {role}: {snippet}")
    combined = "\n".join(lines)
    if len(combined) > max_chars:
        return combined[: max(32, max_chars - 3)].rstrip() + "..."
    return combined


class TokenBudgetHistoryCompactor:
    """Sliding-window history compactor enforcing a token ceiling with overlap preservation."""

    def __init__(
        self,
        *,
        max_tokens: int = 4000,
        retain_recent: int = 4,
        summarizer: Callable[[list[dict[str, str]], str], str] | None = None,
        scrubber: PiiScrubber | None = None,
    ) -> None:
        self.max_tokens = max(128, max_tokens)
        self.retain_recent = max(1, retain_recent)
        self._summarizer = summarizer or _default_extractive_summarizer
        self._scrubber = scrubber or RegexPiiScrubber()

    def compact(
        self,
        messages: list[dict[str, str]],
        *,
        prior_summary: str = "",
    ) -> CompactionOutcome:
        """Compact older messages into a PII-scrubbed summary when exceeding ``max_tokens``."""
        before_tokens = estimate_messages_tokens(messages) + estimate_tokens(prior_summary)
        if before_tokens <= self.max_tokens or len(messages) <= self.retain_recent:
            return CompactionOutcome(
                messages=list(messages),
                summary=prior_summary,
                compacted=False,
                dropped_count=0,
                estimated_tokens_before=before_tokens,
                estimated_tokens_after=before_tokens,
            )

        split_idx = len(messages) - self.retain_recent
        dropped = messages[:split_idx]
        kept = list(messages[split_idx:])

        # If kept window alone still exceeds budget, trim further down to at least 1 message.
        while len(kept) > 1 and estimate_messages_tokens(kept) > int(self.max_tokens * 0.75):
            dropped.append(kept.pop(0))

        dropped_chars = sum(len(msg.get("content", "")) for msg in dropped)
        summary_budget = max(64, min(1000, dropped_chars // 2, int(self.max_tokens * 4 * 0.35)))
        if self._summarizer is _default_extractive_summarizer:
            raw_summary = _default_extractive_summarizer(dropped, prior_summary, max_chars=summary_budget)
        else:
            raw_summary = self._summarizer(dropped, prior_summary)
        safe_summary = self._scrubber.redact_text(raw_summary).strip()
        if len(safe_summary) > summary_budget:
            safe_summary = safe_summary[: max(32, summary_budget - 3)].rstrip() + "..."
        summary_msg = {"role": "system", "content": f"Summary:\n{safe_summary}"}
        compacted_messages = [summary_msg, *kept]
        after_tokens = estimate_messages_tokens(compacted_messages)

        return CompactionOutcome(
            messages=compacted_messages,
            summary=safe_summary,
            compacted=True,
            dropped_count=len(dropped),
            estimated_tokens_before=before_tokens,
            estimated_tokens_after=after_tokens,
        )
