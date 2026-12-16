"""Automated evaluation harness for measuring pet-adoption-agent regressions."""

from .runner import EvalCaseOutcome, EvalSummary, run_golden_evaluation

__all__ = ["EvalCaseOutcome", "EvalSummary", "run_golden_evaluation"]
