"""Strategic model routing across fast, balanced, and reasoning Gemini tiers.

Uses current Gemini 3.x models (no legacy 1.5/2.0/2.5 identifiers). Sub-agents are
assigned a default tier matching their cognitive load, and the router can dynamically
upgrade a request when complex, emotionally sensitive, or multi-constraint input appears.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

ModelTier = Literal["fast", "balanced", "reasoning"]

# Current recommended Gemini 3.x models
DEFAULT_FAST_MODEL = "gemini-3.5-flash-lite"
DEFAULT_BALANCED_MODEL = "gemini-3.8-flash"
DEFAULT_REASONING_MODEL = "gemini-3.1-pro-preview"

_COMPLEXITY_SIGNALS = re.compile(
    r"\b(?:passed away|euthaniz|griev|grief|rainbow bridge|lost my (?:dog|cat|pet)|"
    r"special needs|blind|deaf|diabet|seizure|reactive|separation anxiety|"
    r"allerg|asthma|compare|trade-?off|three-legged|tripod|medication|foster-to-adopt|"
    r"trauma|behavioral|aggressive|mobility|wheelchair|elderly parent|newborn|autis)\b",
    re.IGNORECASE,
)

AGENT_DEFAULT_TIERS: dict[str, ModelTier] = {
    "adoption_coordinator_agent": "reasoning",
    "match_advisor_agent": "reasoning",
    "intake_specialist_agent": "balanced",
    "structured_catalog_search_agent": "balanced",
    "web_grounding_search_agent": "balanced",
    "shelter_outreach_agent": "balanced",
    "grounding_evaluator_agent": "fast",
    "history_compactor": "fast",
    "memory_consolidator": "fast",
}


@dataclass(frozen=True)
class ModelRoutingDecision:
    """Explains which model tier and ID were selected and why (for structured logs)."""

    agent_name: str
    tier: ModelTier
    model: str
    reason: str
    escalated: bool = False


@dataclass(frozen=True)
class ModelRouter:
    """Routes each agent role or request to the most cost- and quality-appropriate model."""

    fast_model: str = DEFAULT_FAST_MODEL
    balanced_model: str = DEFAULT_BALANCED_MODEL
    reasoning_model: str = DEFAULT_REASONING_MODEL

    def model_for_tier(self, tier: ModelTier) -> str:
        if tier == "fast":
            return self.fast_model
        if tier == "reasoning":
            return self.reasoning_model
        return self.balanced_model

    def default_model_for_agent(self, agent_name: str) -> str:
        tier = AGENT_DEFAULT_TIERS.get(agent_name, "balanced")
        return self.model_for_tier(tier)

    def route(
        self,
        agent_name: str,
        *,
        user_text: str = "",
        constraint_count: int = 0,
        candidate_count: int = 0,
        force_tier: ModelTier | None = None,
    ) -> ModelRoutingDecision:
        """Select a model for a given invocation, escalating when complexity warrants it."""
        if force_tier is not None:
            return ModelRoutingDecision(
                agent_name=agent_name,
                tier=force_tier,
                model=self.model_for_tier(force_tier),
                reason=f"explicitly pinned to '{force_tier}' tier",
            )

        base_tier: ModelTier = AGENT_DEFAULT_TIERS.get(agent_name, "balanced")

        # Never downgrade reasoning-tier agents; allow upward escalation for balanced/fast
        # agents when nuance, grief support, or dense multi-constraint comparisons arise.
        if base_tier != "reasoning":
            match = _COMPLEXITY_SIGNALS.search(user_text) if user_text else None
            if match and agent_name in {"intake_specialist_agent", "shelter_outreach_agent", "grounding_evaluator_agent"}:
                return ModelRoutingDecision(
                    agent_name=agent_name,
                    tier="reasoning",
                    model=self.reasoning_model,
                    reason=f"escalated for sensitive/complex context ('{match.group(0)}')",
                    escalated=True,
                )
            if constraint_count >= 6 or candidate_count >= 12 or len(user_text) >= 800:
                target_tier: ModelTier = "reasoning" if base_tier == "balanced" else "balanced"
                return ModelRoutingDecision(
                    agent_name=agent_name,
                    tier=target_tier,
                    model=self.model_for_tier(target_tier),
                    reason=(
                        f"escalated for high complexity (constraints={constraint_count}, "
                        f"candidates={candidate_count}, chars={len(user_text)})"
                    ),
                    escalated=True,
                )

        return ModelRoutingDecision(
            agent_name=agent_name,
            tier=base_tier,
            model=self.model_for_tier(base_tier),
            reason=f"default '{base_tier}' tier for {agent_name}",
        )
