"""Category 1 tests: tool docstrings, descriptive naming, strict JSON schemas, and guided errors."""

from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path

from pet_adoption_agent.config import Settings
from pet_adoption_agent.models import PetListing, UserPreferences
from pet_adoption_agent.schemas import (
    TOOL_SCHEMA_REGISTRY,
    export_tool_json_schemas,
    write_tool_schemas_file,
)
from pet_adoption_agent.tools import HIGH_STAKES_TOOLS, PetAdoptionToolbox, RescueGroupsError


class _FakeRescueGroups:
    def __init__(self, pets: list[PetListing], *, fail: bool = False) -> None:
        self.pets = pets
        self.fail = fail
        self.calls = 0

    def search(self, preferences: UserPreferences, *, limit: int = 8) -> list[PetListing]:
        _ = preferences
        self.calls += 1
        if self.fail:
            raise RescueGroupsError("RescueGroups API returned HTTP 503: Service Unavailable")
        return self.pets[:limit]


class TestToolDesignAndSchemas(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.settings = Settings(use_sample_data=True, data_dir=self._tmp.name)
        self.toolbox = PetAdoptionToolbox(self.settings, user_id="u1", session_id="s1")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_all_tools_have_descriptive_names_and_complete_docstrings(self) -> None:
        adk_tools = self.toolbox.build_adk_tools()
        self.assertEqual(set(adk_tools), set(TOOL_SCHEMA_REGISTRY))
        for name, fn_tool in adk_tools.items():
            # Descriptive snake_case naming with at least 3 segments (verb_domain_object)
            self.assertGreaterEqual(len(name.split("_")), 3, f"Tool name too generic: {name}")
            func = fn_tool.func
            doc = inspect.getdoc(func) or ""
            self.assertIn("Args:", doc, f"{name} docstring missing Args section")
            self.assertIn("Returns:", doc, f"{name} docstring missing Returns section")
            for param_name in inspect.signature(func).parameters:
                if param_name == "tool_context":
                    continue
                self.assertIn(f"{param_name}:", doc, f"{name} docstring missing param `{param_name}`")

    def test_export_tool_json_schemas_contains_strict_input_and_output(self) -> None:
        exported = export_tool_json_schemas()
        self.assertEqual(set(exported), set(TOOL_SCHEMA_REGISTRY))
        for name, entry in exported.items():
            self.assertEqual(entry["input_schema"].get("additionalProperties"), False, name)
            self.assertEqual(entry["output_schema"].get("additionalProperties"), False, name)
            self.assertEqual(entry["high_stakes"], name in HIGH_STAKES_TOOLS)

        out_file = write_tool_schemas_file(Path(self._tmp.name) / "schemas.json")
        self.assertTrue(out_file.is_file())

    def test_strict_schema_rejects_unknown_and_out_of_range_args(self) -> None:
        bad = self.toolbox.execute("record_adopter_intake_preferences", {"unknown_key": 123})
        self.assertEqual(bad["status"], "error")
        self.assertEqual(bad["error_code"], "INVALID_TOOL_ARGUMENTS")
        self.assertTrue(bad["recovery_instructions"])

        bad_limit = self.toolbox.execute("query_rescuegroups_adoptable_pets", {"limit": 99})
        self.assertEqual(bad_limit["status"], "error")
        self.assertEqual(bad_limit["error_code"], "INVALID_TOOL_ARGUMENTS")

    def test_unknown_tool_returns_guided_recovery(self) -> None:
        res = self.toolbox.execute("nonexistent_tool")
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["error_code"], "UNKNOWN_TOOL")
        self.assertIn("record_adopter_intake_preferences", res["recovery_instructions"])

    def test_blocks_search_until_intake_is_complete(self) -> None:
        res = self.toolbox.execute("query_rescuegroups_adoptable_pets")
        self.assertEqual(res["status"], "needs_more_info")
        self.assertEqual(res["error_code"], "INTAKE_INCOMPLETE")
        self.assertEqual(res["missing_fields"], ["location", "species", "traits"])
        self.assertEqual(res["suggested_next_tool"], "record_adopter_intake_preferences")

        self.toolbox.execute("record_adopter_intake_preferences", {"location": "78701", "species": "cat"})
        res2 = self.toolbox.execute("query_rescuegroups_adoptable_pets")
        self.assertEqual(res2["missing_fields"], ["traits"])

    def test_sample_data_ranks_matching_traits_first(self) -> None:
        saved = self.toolbox.execute(
            "record_adopter_intake_preferences",
            {
                "location": "78701",
                "species": "cat",
                "indoor_outdoor": "indoor_only",
                "traits": ["cuddly", "calm", "loving"],
            },
        )
        self.assertTrue(saved["ready_to_search"])

        result = self.toolbox.execute("query_rescuegroups_adoptable_pets")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["source"], "sample_data")
        self.assertEqual(result["pets"][0]["name"], "Mochi")
        self.assertTrue(result["pets"][0]["is_sample"])
        self.assertIn("petfinder", result["external_links"])

    def test_guided_errors_for_missing_key_missing_zip_and_upstream_failure(self) -> None:
        live_settings = Settings(use_sample_data=False, data_dir=self._tmp.name)
        tb = PetAdoptionToolbox(live_settings)
        tb.preferences.update(location="Austin, TX 78701", species="dog", traits=["loving"])

        no_key = tb.execute("query_rescuegroups_adoptable_pets")
        self.assertEqual(no_key["status"], "no_api_key")
        self.assertEqual(no_key["error_code"], "RESCUEGROUPS_API_KEY_MISSING")
        self.assertIn("petfinder", no_key["external_links"])

        fake_rg = _FakeRescueGroups([])
        tb_zip = PetAdoptionToolbox(live_settings, rescuegroups_client=fake_rg)  # type: ignore[arg-type]
        tb_zip.preferences.update(location="Austin, TX", species="dog", traits=["loving"])
        no_zip = tb_zip.execute("query_rescuegroups_adoptable_pets")
        self.assertEqual(no_zip["status"], "needs_postal_code")
        self.assertEqual(fake_rg.calls, 0)

        failing_rg = _FakeRescueGroups([], fail=True)
        tb_fail = PetAdoptionToolbox(live_settings, rescuegroups_client=failing_rg)  # type: ignore[arg-type]
        tb_fail.preferences.update(location="78701", species="dog", traits=["loving"])
        err = tb_fail.execute("query_rescuegroups_adoptable_pets")
        self.assertEqual(err["status"], "error")
        self.assertTrue(err["retryable"])
        self.assertEqual(err["error_code"], "RESCUEGROUPS_UPSTREAM_ERROR")
        self.assertIn("adoptapet", err["external_links"])

    def test_shortlist_recall_and_external_links_tools(self) -> None:
        links = self.toolbox.execute(
            "generate_external_adoption_search_links", {"species": "dog", "postal_code": "98101"}
        )
        self.assertEqual(links["status"], "ok")
        self.assertIn("98101", links["external_links"]["petfinder"])

        saved = self.toolbox.execute(
            "save_adopter_shortlist_note",
            {"pet_id": "sample-dog-001", "pet_name": "Maple", "reason": "Loves hiking trails!"},
        )
        self.assertEqual(saved["total_shortlisted"], 1)

        recalled = self.toolbox.execute("recall_adopter_long_term_memory", {"query": "Maple hiking"})
        self.assertEqual(recalled["status"], "ok")
        self.assertGreaterEqual(recalled["count"], 1)
        self.assertIn("Maple", recalled["memories"][0]["content"])

    def test_draft_invalid_email_and_missing_draft_guided_errors(self) -> None:
        bad_email = self.toolbox.execute(
            "draft_shelter_adoption_inquiry",
            {
                "pet_id": "p1",
                "pet_name": "Maple",
                "shelter_name": "Oakridge",
                "adopter_first_name": "Alex",
                "contact_channel": "email",
                "contact_value": "not-an-email",
            },
        )
        self.assertEqual(bad_email["error_code"], "INVALID_EMAIL_FORMAT")

        missing = self.toolbox.execute("submit_shelter_adoption_inquiry", {"draft_id": "draft_missing"})
        self.assertEqual(missing["error_code"], "DRAFT_NOT_FOUND")
        self.assertEqual(missing["suggested_next_tool"], "draft_shelter_adoption_inquiry")

    def test_high_stakes_delete_memory_requires_confirmation(self) -> None:
        self.toolbox.store.add_memory(user_id="u1", content="Likes calm senior dogs.")
        paused = self.toolbox.execute("delete_adopter_memory_profile", {"reason": "Found a pet!"})
        self.assertEqual(paused["status"], "awaiting_confirmation")
        self.assertEqual(self.toolbox.store.count_memories("u1"), 1)

        cid = paused["confirmation_id"]
        self.toolbox.hitl_gate.approve(cid)
        done = self.toolbox.execute(
            "delete_adopter_memory_profile", {"reason": "Found a pet!", "confirmation_id": cid}
        )
        self.assertEqual(done["status"], "ok")
        self.assertEqual(done["deleted_memories"], 1)
        self.assertEqual(self.toolbox.store.count_memories("u1"), 0)


if __name__ == "__main__":
    unittest.main()
