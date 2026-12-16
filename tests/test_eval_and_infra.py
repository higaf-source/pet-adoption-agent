"""Category 5 tests: golden evaluation suite, ADK evalset schema, Terraform, and CI artifacts."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from google.adk.evaluation.eval_set import EvalSet

from pet_adoption_agent.evaluation import run_golden_evaluation

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestEvaluationAndInfrastructure(unittest.TestCase):
    def test_golden_evaluation_suite_passes_100_percent(self) -> None:
        summary = run_golden_evaluation(REPO_ROOT / "eval" / "golden_dataset.json")
        failures = [f"{o.case_id}: {o.failure_reason}" for o in summary.outcomes if not o.passed]
        self.assertEqual(failures, [], f"Golden eval failures: {failures}")
        self.assertGreaterEqual(summary.total, 14)
        self.assertEqual(summary.pass_rate, 1.0)

    def test_adk_evalset_validates_against_adk_schema(self) -> None:
        raw = json.loads((REPO_ROOT / "eval" / "pet_adoption.evalset.json").read_text(encoding="utf-8"))
        eval_set = EvalSet.model_validate(raw)
        self.assertEqual(eval_set.eval_set_id, "pet_adoption_agent_core_eval")
        self.assertGreaterEqual(len(eval_set.eval_cases), 2)

        cfg = json.loads((REPO_ROOT / "eval" / "test_config.json").read_text(encoding="utf-8"))
        self.assertIn("tool_trajectory_avg_score", cfg["criteria"])

    def test_iac_dockerfile_and_ci_files_exist(self) -> None:
        tf_dir = REPO_ROOT / "infra" / "terraform"
        for filename in ("versions.tf", "variables.tf", "main.tf", "outputs.tf", "terraform.tfvars.example", "README.md"):
            self.assertTrue((tf_dir / filename).is_file(), f"Missing {filename}")

        main_tf = (tf_dir / "main.tf").read_text(encoding="utf-8")
        for expected in (
            "google_service_account",
            "google_secret_manager_secret",
            "google_secret_manager_secret_iam_member",
            "google_cloud_run_v2_service",
            "google_logging_metric",
        ):
            self.assertIn(expected, main_tf)
        # Ensure plaintext secret versions are not managed inside Terraform state.
        self.assertNotIn("google_secret_manager_secret_version", main_tf)

        self.assertTrue((REPO_ROOT / "Dockerfile").is_file())
        self.assertTrue((REPO_ROOT / ".github" / "workflows" / "ci.yml").is_file())


if __name__ == "__main__":
    unittest.main()
