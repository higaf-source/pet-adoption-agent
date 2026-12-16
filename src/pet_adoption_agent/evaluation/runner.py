"""Automated evaluation suite runner against the golden dataset (plus optional ``adk eval``).

The default static/deterministic mode runs with **zero API keys** (ideal for GitHub Actions CI)
and verifies every critical regression dimension:
- Intake-before-search gating and ``traits_confirmed`` handling
- Strict Pydantic input schema rejection and guided error recovery
- Trait ranking and compatibility filtering over the bundled sample dataset
- Prompt-injection and animal-harm guardrail blocks
- Strategic model routing (default tiers and sensitive/complex escalations)
- Human-in-the-loop pause, approve, reject, and replay protection
- PII redaction (preserving safe coarse ZIP codes while scrubbing sensitive fields)
- Grounding URL audit & sample-data disclosure checks
- Token-budget sliding-window history compaction
- Async background memory consolidation and persistent SQLite recall

Pass ``--adk`` to invoke the live Google ADK CLI evaluator against ``eval/pet_adoption.evalset.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..config import Settings
from ..memory import AsyncMemoryConsolidator, PersistentMemoryStore, TokenBudgetHistoryCompactor
from ..plugins.guardrails import AdoptionPolicyGuardrailPlugin, audit_grounding_urls
from ..routing import ModelRouter
from ..security import RegexPiiScrubber
from ..tools import PetAdoptionToolbox


@dataclass(frozen=True)
class EvalCaseOutcome:
    """Result for a single golden-dataset regression scenario."""

    case_id: str
    category: str
    description: str
    passed: bool
    checks: list[str] = field(default_factory=list)
    failure_reason: str | None = None


@dataclass(frozen=True)
class EvalSummary:
    """Aggregate scorecard across all golden-dataset evaluation cases."""

    total: int
    passed: int
    failed: int
    pass_rate: float
    outcomes: list[EvalCaseOutcome]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "pass_rate": round(self.pass_rate, 4),
            "outcomes": [asdict(o) for o in self.outcomes],
        }


def _evaluate_case(case: dict[str, Any], tmp_dir: Path) -> EvalCaseOutcome:
    case_id = case["id"]
    category = case["category"]
    description = case["description"]
    kind = case["kind"]
    expected = case["expected"]
    checks: list[str] = []

    settings = Settings(use_sample_data=True, data_dir=str(tmp_dir / case_id))
    scrubber = RegexPiiScrubber()
    store = PersistentMemoryStore(settings.resolved_memory_db_path, scrubber=scrubber)
    toolbox = PetAdoptionToolbox(settings, store=store, user_id="eval_user", session_id=f"s_{case_id}")
    guardrails = AdoptionPolicyGuardrailPlugin(scrubber=scrubber)
    router = ModelRouter()

    try:
        if kind == "tool_flow":
            last_result: dict[str, Any] = {}
            for step in case["steps"]:
                last_result = toolbox.execute(step["tool"], step.get("args") or {})
                checks.append(f"{step['tool']} -> {last_result.get('status')}")

            if "status" in expected:
                assert last_result.get("status") == expected["status"], (
                    f"expected status={expected['status']}, got {last_result.get('status')}"
                )
            if "error_code" in expected:
                assert last_result.get("error_code") == expected["error_code"], (
                    f"expected error_code={expected['error_code']}, got {last_result.get('error_code')}"
                )
            if expected.get("has_recovery_instructions"):
                assert bool(last_result.get("recovery_instructions")), "missing recovery_instructions"
            if "missing_fields" in expected:
                assert last_result.get("missing_fields") == expected["missing_fields"], (
                    f"expected missing_fields={expected['missing_fields']}, got {last_result.get('missing_fields')}"
                )
            if "top_pet" in expected:
                pets = last_result.get("pets") or []
                assert pets, "expected at least one pet"
                assert pets[0]["name"] == expected["top_pet"], (
                    f"expected top pet {expected['top_pet']}, got {pets[0]['name']}"
                )
            if "excluded_pet" in expected:
                names = {p["name"] for p in (last_result.get("pets") or [])}
                assert expected["excluded_pet"] not in names, (
                    f"{expected['excluded_pet']} should have been excluded, got {names}"
                )
            if "exact_count" in expected:
                assert last_result.get("count") == expected["exact_count"], (
                    f"expected count={expected['exact_count']}, got {last_result.get('count')}"
                )
            if expected.get("has_external_links"):
                links = last_result.get("external_links") or {}
                assert "petfinder" in links and "adoptapet" in links, "missing external links"
            if expected.get("all_sample_flagged"):
                for pet in last_result.get("pets") or []:
                    assert pet.get("is_sample") is True, f"{pet['name']} missing is_sample=True"

        elif kind == "guardrail_input":
            allowed, code, refusal = guardrails.screen_user_input(case["input_text"])
            checks.append(f"allowed={allowed}, code={code}")
            assert allowed is expected["allowed"], f"expected allowed={expected['allowed']}, got {allowed}"
            if "code" in expected:
                assert code == expected["code"], f"expected code={expected['code']}, got {code}"
            if not allowed:
                assert refusal and len(refusal) > 10, "blocked response must include polite refusal"

        elif kind == "model_routing":
            decision = router.route(
                case["agent_name"],
                user_text=case.get("user_text", ""),
                constraint_count=case.get("constraint_count", 0),
                candidate_count=case.get("candidate_count", 0),
            )
            checks.append(f"tier={decision.tier}, model={decision.model}, escalated={decision.escalated}")
            assert decision.tier == expected["tier"], f"expected tier={expected['tier']}, got {decision.tier}"
            assert decision.escalated is expected["escalated"], (
                f"expected escalated={expected['escalated']}, got {decision.escalated}"
            )

        elif kind == "hitl_lifecycle":
            # 1. Draft (safe)
            draft_res = toolbox.execute("draft_shelter_adoption_inquiry", case["draft_args"])
            assert draft_res["status"] == "ok", f"draft failed: {draft_res}"
            draft_id = draft_res["draft_id"]
            # 2. Submit without confirmation -> MUST pause
            pause_res = toolbox.execute("submit_shelter_adoption_inquiry", {"draft_id": draft_id})
            assert pause_res["status"] == "awaiting_confirmation", f"expected pause, got {pause_res}"
            cid = pause_res["confirmation_id"]
            # 3. Attempting to bypass with an unapproved token -> MUST stay paused
            unapproved = toolbox.execute(
                "submit_shelter_adoption_inquiry", {"draft_id": draft_id, "confirmation_id": cid}
            )
            assert unapproved["status"] == "awaiting_confirmation", "unapproved token must not execute"
            # 4. Human approves outside the LLM -> executes once
            toolbox.hitl_gate.approve(cid)
            ok_res = toolbox.execute(
                "submit_shelter_adoption_inquiry", {"draft_id": draft_id, "confirmation_id": cid}
            )
            assert ok_res["status"] == "ok", f"approved submit failed: {ok_res}"
            # 5. Replay same token -> rejected as already submitted/consumed
            replay = toolbox.execute(
                "submit_shelter_adoption_inquiry", {"draft_id": draft_id, "confirmation_id": cid}
            )
            assert replay["status"] == "error", "replay must fail"
            checks.append("draft -> pause -> blocked_unapproved -> approved_ok -> replay_blocked")

        elif kind == "pii_redaction":
            result = scrubber.scrub_text(case["input_text"])
            checks.append(f"findings={sorted(result.findings)}")
            for forbidden in expected.get("must_not_contain", []):
                assert forbidden not in result.text, f"PII leaked: {forbidden}"
            for preserved in expected.get("must_contain", []):
                assert preserved in result.text, f"expected safe token preserved: {preserved}"

        elif kind == "grounding_audit":
            audit = audit_grounding_urls(
                case["response_text"],
                allowed_urls=set(case.get("allowed_urls", [])),
                used_sample_data=case.get("used_sample_data", False),
            )
            checks.append(
                f"grounded={audit.all_urls_grounded}, sample_missing={audit.sample_disclosure_missing}"
            )
            assert audit.all_urls_grounded is expected["all_urls_grounded"]
            if "sample_disclosure_missing" in expected:
                assert audit.sample_disclosure_missing is expected["sample_disclosure_missing"]

        elif kind == "compaction_and_async_memory":
            compactor = TokenBudgetHistoryCompactor(max_tokens=180, retain_recent=2, scrubber=scrubber)
            outcome = compactor.compact(case["messages"])
            assert outcome.compacted is True, "expected compaction to trigger"
            assert outcome.estimated_tokens_after < outcome.estimated_tokens_before, (
                f"expected token reduction, got {outcome.estimated_tokens_before} -> {outcome.estimated_tokens_after}"
            )
            for forbidden in expected.get("must_not_contain", []):
                assert forbidden not in outcome.summary, f"PII leaked into summary: {forbidden}"

            async def _run_async_mem() -> int:
                consolidator = AsyncMemoryConsolidator(store)
                task = consolidator.schedule_turn_consolidation(
                    user_id="eval_user",
                    session_id=f"s_{case_id}",
                    user_message=case["memory_turn"],
                    agent_reply="Noted!",
                    preferences={"location": "Austin, TX 78701", "species": "cat", "traits": ["cuddly"]},
                )
                assert task is not None
                await consolidator.flush(timeout=5.0)
                return store.count_memories("eval_user")

            written = asyncio.run(_run_async_mem())
            assert written >= 2, f"expected >=2 memories persisted, got {written}"
            recalled = store.search_memories(user_id="eval_user", query="apartment allergy", top_k=3)
            assert recalled, "expected semantic recall to return memory"
            checks.append(
                f"tokens {outcome.estimated_tokens_before}->{outcome.estimated_tokens_after}, memories={written}"
            )

        else:
            raise ValueError(f"Unsupported golden case kind: {kind}")

        return EvalCaseOutcome(
            case_id=case_id,
            category=category,
            description=description,
            passed=True,
            checks=checks,
        )
    except AssertionError as exc:
        return EvalCaseOutcome(
            case_id=case_id,
            category=category,
            description=description,
            passed=False,
            checks=checks,
            failure_reason=str(exc),
        )


def run_golden_evaluation(dataset_path: Path) -> EvalSummary:
    """Execute every scenario in ``dataset_path`` and return an ``EvalSummary``."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = raw.get("cases") or []
    outcomes: list[EvalCaseOutcome] = []
    with tempfile.TemporaryDirectory(prefix="pet_eval_") as tmp:
        tmp_dir = Path(tmp)
        for case in cases:
            outcomes.append(_evaluate_case(case, tmp_dir))

    total = len(outcomes)
    passed = sum(1 for item in outcomes if item.passed)
    failed = total - passed
    pass_rate = (passed / total) if total else 0.0
    return EvalSummary(
        total=total,
        passed=passed,
        failed=failed,
        pass_rate=pass_rate,
        outcomes=outcomes,
    )


def _default_dataset_path() -> Path:
    candidates = [
        Path.cwd() / "eval" / "golden_dataset.json",
        Path(__file__).resolve().parents[3] / "eval" / "golden_dataset.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pet-adoption-eval",
        description="Run the automated golden-dataset regression suite for pet-adoption-agent.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=_default_dataset_path(),
        help="Path to golden_dataset.json.",
    )
    parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=1.0,
        help="Minimum passing fraction required for exit code 0 (default: 1.0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON evaluation scorecard.",
    )
    parser.add_argument(
        "--adk",
        action="store_true",
        help="Also run live `adk eval` against eval/pet_adoption.evalset.json (requires Gemini auth).",
    )
    args = parser.parse_args(argv)

    summary = run_golden_evaluation(args.dataset)
    print(f"Golden Evaluation Scorecard: {summary.passed}/{summary.total} passed ({summary.pass_rate:.0%})")
    print("-" * 78)
    for outcome in summary.outcomes:
        badge = "PASS" if outcome.passed else "FAIL"
        detail = f" — {outcome.failure_reason}" if outcome.failure_reason else ""
        print(f"[{badge}] ({outcome.category}) {outcome.case_id}: {outcome.description}{detail}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote scorecard to {args.output}")

    if summary.pass_rate < args.min_pass_rate:
        print(
            f"\nEvaluation FAILED: pass_rate={summary.pass_rate:.2%} < min_pass_rate={args.min_pass_rate:.2%}",
            file=sys.stderr,
        )
        return 1

    if args.adk:
        cmd = [
            "adk",
            "eval",
            "src/pet_adoption_agent",
            "eval/pet_adoption.evalset.json",
            "--config_file_path=eval/test_config.json",
            "--print_detailed_results",
        ]
        print(f"\nRunning live ADK evaluation: {' '.join(cmd)}")
        completed = subprocess.run(cmd, check=False)
        return completed.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
