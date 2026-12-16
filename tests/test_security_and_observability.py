"""Category 4 & 5.3 tests: PII redaction, Secret Manager, JSON logging, intent/outcome, OTel."""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pet_adoption_agent.config import Settings
from pet_adoption_agent.observability import (
    IntentOutcomeLogger,
    SpanRecorder,
    configure_logging,
    configure_tracing,
    get_logger,
    start_span,
)
from pet_adoption_agent.plugins import ObservabilityPlugin
from pet_adoption_agent.security import (
    CloudDlpPiiScrubber,
    RegexPiiScrubber,
    SecretResolver,
    SecretValue,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestPiiRedaction(unittest.TestCase):
    def test_regex_scrubber_redacts_pii_and_preserves_zip(self) -> None:
        scrubber = RegexPiiScrubber()
        fake_token = "AIza" + "SyDummyExampleKey1234567890"
        sample = (
            "Reach me at jane.doe@example.com or (512) 555-0142. "
            "Address: 123 Oak Lane Apt 4B, Austin, TX 78701. "
            f"SSN 123-45-6789, IP 192.168.1.42, token {fake_token}."
        )
        result = scrubber.scrub_text(sample)
        self.assertTrue(result.had_pii)
        for leaked in ("jane.doe@example.com", "555-0142", "123 Oak Lane", "123-45-6789", "192.168.1.42", "AIzaSy"):
            self.assertNotIn(leaked, result.text)
        self.assertIn("Austin, TX 78701", result.text)

    def test_luhn_check_avoids_false_positive_card_numbers(self) -> None:
        scrubber = RegexPiiScrubber()
        # 4111-1111-1111-1111 passes Luhn; 4111-1111-1111-1112 fails Luhn.
        valid_res = scrubber.scrub_text("Card 4111-1111-1111-1111")
        invalid_res = scrubber.scrub_text("Order 4111-1111-1111-1112")
        self.assertIn("[REDACTED_CREDIT_CARD]", valid_res.text)
        self.assertIn("4111-1111-1111-1112", invalid_res.text)

    def test_cloud_dlp_scrubber_uses_client_and_falls_back_safely(self) -> None:
        class _FakeDlp:
            def deidentify_content(self, *, request: dict) -> SimpleNamespace:
                val = request["item"]["value"].replace("SecretName", "[PERSON_NAME]")
                return SimpleNamespace(item=SimpleNamespace(value=val))

        scrubber = CloudDlpPiiScrubber("proj", dlp_client=_FakeDlp())
        res = scrubber.scrub_text("SecretName email a@b.com")
        self.assertIn("[PERSON_NAME]", res.text)
        self.assertIn("[REDACTED_EMAIL]", res.text)

        class _BrokenDlp:
            def deidentify_content(self, *, request: dict) -> None:
                _ = request
                raise RuntimeError("DLP offline")

        fallback_scrubber = CloudDlpPiiScrubber("proj", dlp_client=_BrokenDlp())
        fb = fallback_scrubber.scrub_text("Email a@b.com SSN 123-45-6789")
        self.assertNotIn("a@b.com", fb.text)
        self.assertNotIn("123-45-6789", fb.text)


class TestSecretManagement(unittest.TestCase):
    def test_secret_value_and_settings_repr_mask_credentials(self) -> None:
        raw = "super-secret-token-value"
        sv = SecretValue(raw)
        self.assertEqual(str(sv), "***")
        self.assertEqual(repr(sv), "SecretValue('***')")
        self.assertEqual(sv.get_secret_value(), raw)

        settings = Settings(gemini_api_key=raw, rescuegroups_api_key="rg-secret-xyz")
        rendered = repr(settings)
        self.assertNotIn(raw, rendered)
        self.assertNotIn("rg-secret-xyz", rendered)

    def test_secret_resolver_fetches_and_caches_from_secret_manager(self) -> None:
        calls: list[str] = []

        class _FakeSmClient:
            def access_secret_version(self, *, request: dict) -> SimpleNamespace:
                calls.append(request["name"])
                return SimpleNamespace(payload=SimpleNamespace(data=b"fetched-key-42\n"))

        resolver = SecretResolver(
            project_id="demo-proj",
            enable_secret_manager=True,
            cache_ttl_seconds=60.0,
            sm_client=_FakeSmClient(),
        )
        with patch.dict(os.environ, {}, clear=True):
            first = resolver.resolve("RESCUEGROUPS_API_KEY", secret_name="rescuegroups-api-key")
            second = resolver.resolve("RESCUEGROUPS_API_KEY", secret_name="rescuegroups-api-key")
        self.assertIsNotNone(first)
        assert first is not None and second is not None
        self.assertEqual(first.get_secret_value(), "fetched-key-42")
        self.assertEqual(second.get_secret_value(), "fetched-key-42")
        self.assertEqual(calls, ["projects/demo-proj/secrets/rescuegroups-api-key/versions/latest"])

        with patch.dict(os.environ, {"MY_KEY": "sm://projects/p2/secrets/custom/versions/3"}, clear=True):
            sm_uri = resolver.resolve("MY_KEY")
        self.assertIsNotNone(sm_uri)
        assert sm_uri is not None
        self.assertEqual(sm_uri.get_secret_value(), "fetched-key-42")
        self.assertIn("projects/p2/secrets/custom/versions/3", calls)

    def test_repo_contains_no_hardcoded_api_keys_or_library_prints(self) -> None:
        key_pattern = re.compile(r"(?:AIza[0-9A-Za-z\-_]{30,}|sk-[A-Za-z0-9]{24,}|ghp_[A-Za-z0-9]{24,})")
        for folder in (REPO_ROOT / "src", REPO_ROOT / "infra"):
            for path in folder.rglob("*"):
                if not path.is_file() or "__pycache__" in path.parts:
                    continue
                content = path.read_text(encoding="utf-8", errors="ignore")
                self.assertIsNone(key_pattern.search(content), f"Possible hardcoded key in {path}")

        for py_file in (REPO_ROOT / "src" / "pet_adoption_agent").rglob("*.py"):
            if py_file.name in {"cli.py", "runner.py"}:
                continue
            text = py_file.read_text(encoding="utf-8")
            self.assertNotRegex(text, r"(?m)^\s*print\(", f"Found raw print() in library module {py_file}")


class TestLoggingAndTracing(unittest.TestCase):
    def test_structured_json_logs_correlate_trace_and_redact_pii(self) -> None:
        buf = io.StringIO()
        recorder = SpanRecorder()
        configure_tracing(in_memory_recorder=recorder)
        configure_logging(level="INFO", stream=buf, project_id="demo-proj")

        with start_span("test.root", attributes={"session.id": "s1"}), start_span("test.child"):
            get_logger("test").info("hello_event", email="user@example.com", postal_code="78701")

        lines = [json.loads(line) for line in buf.getvalue().strip().splitlines()]
        self.assertEqual(len(lines), 1)
        record = lines[0]
        self.assertEqual(record["event"], "hello_event")
        self.assertEqual(record["severity"], "INFO")
        self.assertEqual(record["postal_code"], "78701")
        self.assertNotIn("user@example.com", json.dumps(record))
        self.assertTrue(record["logging.googleapis.com/trace"].startswith("projects/demo-proj/traces/"))
        self.assertIn("span_id", record)
        self.assertEqual(set(recorder.names()), {"test.root", "test.child"})

    def test_intent_outcome_logger_and_observability_plugin(self) -> None:
        buf = io.StringIO()
        recorder = SpanRecorder()
        configure_tracing(in_memory_recorder=recorder)
        configure_logging(level="INFO", stream=buf)

        io_logger = IntentOutcomeLogger()
        intent = io_logger.log_intent(
            action_type="tool_call",
            target="query_rescuegroups_adoptable_pets",
            intended_goal="Find matching dogs",
            arguments={"postal_code": "78701"},
        )
        io_logger.log_outcome(intent, status="success", intent_matched=True, summary="Found 3 dogs")

        plugin = ObservabilityPlugin()
        fake_tool = SimpleNamespace(name="save_adopter_shortlist_note")
        fake_ctx = SimpleNamespace(
            function_call_id="fc-1",
            agent_name="shelter_outreach_agent",
            invocation_id="inv-1",
            _invocation_context=SimpleNamespace(session=SimpleNamespace(id="sess-9")),
        )

        async def _run_callbacks() -> None:
            await plugin.before_tool_callback(tool=fake_tool, tool_args={"pet_name": "Maple"}, tool_context=fake_ctx)  # type: ignore[arg-type]
            await plugin.after_tool_callback(
                tool=fake_tool,
                tool_args={"pet_name": "Maple"},
                tool_context=fake_ctx,  # type: ignore[arg-type]
                result={"status": "saved"},
            )

        asyncio.run(_run_callbacks())

        events = [json.loads(line) for line in buf.getvalue().strip().splitlines()]
        by_type = [(e["event"], e["action_id"]) for e in events]
        self.assertIn(("action_intent", intent.action_id), by_type)
        self.assertIn(("action_outcome", intent.action_id), by_type)
        self.assertIn(("action_intent", "fc-1"), by_type)
        self.assertIn(("action_outcome", "fc-1"), by_type)
        self.assertIn("tool.save_adopter_shortlist_note", recorder.names())


if __name__ == "__main__":
    unittest.main()
