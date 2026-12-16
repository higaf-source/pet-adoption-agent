"""ADK multi-agent topology, App configuration, auth settings, and loop-exit tests."""

from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from google.adk.agents import LlmAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.sessions import DatabaseSessionService

import pet_adoption_agent
from pet_adoption_agent.agent import (
    EvalLoopExitAgent,
    PetAdoptionAgent,
    app,
    build_agent_runtime,
    root_agent,
)
from pet_adoption_agent.config import Settings
from pet_adoption_agent.memory import SqliteVectorMemoryService
from pet_adoption_agent.plugins import AdoptionPolicyGuardrailPlugin, ObservabilityPlugin
from pet_adoption_agent.schemas import SelfEvalVerdict
from pet_adoption_agent.tools import HIGH_STAKES_TOOLS


class TestAdkMultiAgentArchitecture(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.settings = Settings(
            use_google_cloud=True,
            google_cloud_project="demo-proj",
            data_dir=self._tmp.name,
            enable_web_search=True,
            enable_self_eval_loop=True,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_module_exports_required_by_adk_cli(self) -> None:
        self.assertTrue(hasattr(pet_adoption_agent, "agent"))
        self.assertIsInstance(root_agent, LlmAgent)
        self.assertEqual(app.root_agent.name, "adoption_coordinator_agent")

    def test_runtime_wires_multi_agent_patterns_plugins_and_persistence(self) -> None:
        runtime = build_agent_runtime(self.settings, init_telemetry=False)
        self.assertIsInstance(runtime.session_service, DatabaseSessionService)
        self.assertIsInstance(runtime.memory_service, SqliteVectorMemoryService)
        self.assertIsNotNone(runtime.app.events_compaction_config)
        self.assertIsNotNone(runtime.app.context_cache_config)
        self.assertIsNotNone(runtime.app.resumability_config)
        self.assertTrue(runtime.app.resumability_config.is_resumable)

        plugin_types = {type(p) for p in runtime.app.plugins}
        self.assertEqual(plugin_types, {ObservabilityPlugin, AdoptionPolicyGuardrailPlugin})

        coord = runtime.root_agent
        self.assertEqual(coord.name, "adoption_coordinator_agent")
        self.assertEqual(coord.model.model, "gemini-3.1-pro-preview")
        sub_names = [a.name for a in coord.sub_agents]
        self.assertEqual(
            sub_names,
            ["intake_specialist_agent", "pet_discovery_pipeline", "shelter_outreach_agent"],
        )

        intake, pipeline, outreach = coord.sub_agents
        self.assertIsInstance(intake, LlmAgent)
        self.assertIsInstance(pipeline, SequentialAgent)
        self.assertIsInstance(outreach, LlmAgent)

        parallel, loop = pipeline.sub_agents
        self.assertIsInstance(parallel, ParallelAgent)
        self.assertEqual(
            [a.name for a in parallel.sub_agents],
            ["structured_catalog_search_agent", "web_grounding_search_agent"],
        )

        self.assertIsInstance(loop, LoopAgent)
        self.assertEqual(
            [a.name for a in loop.sub_agents],
            ["match_advisor_agent", "grounding_evaluator_agent", "eval_loop_exit_agent"],
        )
        evaluator = loop.sub_agents[1]
        self.assertIs(evaluator.output_schema, SelfEvalVerdict)
        self.assertEqual(evaluator.model.model, "gemini-3.5-flash-lite")

        # Verify all 3 high-stakes tools enforce ADK `require_confirmation=True`
        confirmed_tools = {
            t.name
            for t in outreach.tools
            if getattr(t, "_require_confirmation", False) is True
        }
        self.assertEqual(confirmed_tools, set(HIGH_STAKES_TOOLS))

    def test_eval_loop_exit_agent_escalates_only_when_approved(self) -> None:
        exit_agent = EvalLoopExitAgent(name="eval_loop_exit_agent")

        async def _collect(verdict: object) -> list[object]:
            ctx = SimpleNamespace(session=SimpleNamespace(state={"self_eval_verdict": verdict}))
            return [ev async for ev in exit_agent._run_async_impl(ctx)]  # type: ignore[arg-type]

        self.assertEqual(asyncio.run(_collect({"approved": False})), [])
        events = asyncio.run(_collect({"approved": True}))
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0].actions.escalate)

    def test_agent_rejects_unconfigured_auth_and_resets_cleanly(self) -> None:
        with self.assertRaisesRegex(ValueError, "No Gemini credentials configured"):
            PetAdoptionAgent(Settings(data_dir=self._tmp.name))

        agent = PetAdoptionAgent(self.settings, session_id="sess-init")
        agent.preferences.update(location="78701", species="dog", traits=["active"])
        old_id = agent.session_id
        agent.reset()
        self.assertNotEqual(agent.session_id, old_id)
        self.assertFalse(agent.preferences.is_ready_to_search())


class TestSettingsAuthPrecedence(unittest.TestCase):
    def test_from_env_prefers_adc_when_flag_set(self) -> None:
        env = {
            "GOOGLE_GENAI_USE_ENTERPRISE": "true",
            "GOOGLE_CLOUD_PROJECT": "demo-proj",
            "GOOGLE_CLOUD_LOCATION": "global",
            "GEMINI_API_KEY": "ignored-key",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = Settings.from_env(load_env_file=False)
        self.assertEqual(settings.auth_mode, "google_cloud_adc")

        with patch.dict(os.environ, {"GOOGLE_GENAI_USE_VERTEXAI": "true"}, clear=True):
            legacy = Settings.from_env(load_env_file=False)
        self.assertEqual(legacy.auth_mode, "google_cloud_adc")

    def test_from_env_defaults_to_adc_when_only_project_set(self) -> None:
        with patch.dict(os.environ, {"GOOGLE_CLOUD_PROJECT": "demo-proj"}, clear=True):
            settings = Settings.from_env(load_env_file=False)
        self.assertEqual(settings.auth_mode, "google_cloud_adc")

    def test_from_env_uses_api_key_when_gcp_disabled(self) -> None:
        env = {"GOOGLE_GENAI_USE_ENTERPRISE": "false", "GEMINI_API_KEY": "secret"}
        with patch.dict(os.environ, env, clear=True):
            settings = Settings.from_env(load_env_file=False)
        self.assertEqual(settings.auth_mode, "api_key")


if __name__ == "__main__":
    unittest.main()
