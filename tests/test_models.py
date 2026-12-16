"""Tests for preference tracking, normalization, and intake gating."""

from __future__ import annotations

import unittest

from pet_adoption_agent.models import UserPreferences, extract_postal_code, normalize_species


class TestUserPreferences(unittest.TestCase):
    def test_starts_incomplete(self) -> None:
        prefs = UserPreferences()
        self.assertFalse(prefs.is_ready_to_search())
        self.assertEqual(prefs.missing_required_fields(), ["location", "species", "traits"])

    def test_extracts_zip_and_normalizes_aliases(self) -> None:
        prefs = UserPreferences()
        prefs.update(
            location="Austin, TX 78701-1234",
            species="Kittens",
            indoor_outdoor="Indoor-Only",
            activity_level="energetic",
            radius_miles=999,
            traits=["Cuddly", "cuddly", "Loving"],
        )
        self.assertEqual(prefs.postal_code, "78701")
        self.assertEqual(prefs.species, "cat")
        self.assertEqual(prefs.indoor_outdoor, "indoor_only")
        self.assertEqual(prefs.activity_level, "high")
        self.assertEqual(prefs.radius_miles, 500)
        self.assertEqual(prefs.traits, ["cuddly", "loving"])
        self.assertTrue(prefs.is_ready_to_search())

    def test_traits_confirmed_allows_no_personality_preference(self) -> None:
        prefs = UserPreferences()
        prefs.update(location="Denver, CO", species="dog", traits_confirmed=True)
        self.assertTrue(prefs.is_ready_to_search())
        self.assertEqual(prefs.missing_required_fields(), [])

    def test_indoor_only_trait_sets_environment_when_unset(self) -> None:
        prefs = UserPreferences()
        prefs.update(traits=["indoor-only", "quiet"])
        self.assertEqual(prefs.indoor_outdoor, "indoor_only")

    def test_replace_traits_overwrites_existing(self) -> None:
        prefs = UserPreferences()
        prefs.update(traits=["cuddly", "calm"])
        prefs.update(traits=["outdoorsy"], replace_traits=True)
        self.assertEqual(prefs.traits, ["outdoorsy"])

    def test_helpers(self) -> None:
        self.assertEqual(extract_postal_code("Seattle 98101"), "98101")
        self.assertIsNone(extract_postal_code("Seattle, WA"))
        self.assertEqual(normalize_species("puppies"), "dog")
        self.assertEqual(normalize_species("no preference"), "any")


if __name__ == "__main__":
    unittest.main()
