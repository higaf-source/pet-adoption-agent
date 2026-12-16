"""Tests for RescueGroups v5 payload building, response parsing, and external links."""

from __future__ import annotations

import unittest

from pet_adoption_agent.models import UserPreferences
from pet_adoption_agent.tools.links import build_external_search_links
from pet_adoption_agent.tools.rescuegroups import (
    build_search_payload,
    build_search_url,
    parse_animals_response,
)


class TestRescueGroupsHelpers(unittest.TestCase):
    def test_build_url_and_payload_with_postal_code(self) -> None:
        prefs = UserPreferences()
        prefs.update(
            location="Austin, TX 78701",
            radius_miles=30,
            species="dog",
            age_group="adult",
            size_group="medium",
            good_with_kids=True,
            housetrained=True,
        )
        url = build_search_url(prefs, fetch_limit=24)
        self.assertIn("/public/animals/search/available/dogs?", url)
        self.assertIn("limit=24", url)
        self.assertIn("sort=animals.distance", url)

        payload = build_search_payload(prefs)
        self.assertEqual(payload["data"]["filterRadius"], {"postalcode": "78701", "miles": 30})
        field_names = {f["fieldName"] for f in payload["data"]["filters"]}
        self.assertEqual(
            field_names,
            {"animals.ageGroup", "animals.sizeGroup", "animals.isKidsOk", "animals.isHousetrained"},
        )

    def test_build_url_omits_distance_sort_without_postal_code(self) -> None:
        prefs = UserPreferences()
        prefs.update(location="Austin, TX", species="cat")
        url = build_search_url(prefs)
        self.assertNotIn("sort=animals.distance", url)
        payload = build_search_payload(prefs)
        self.assertNotIn("filterRadius", payload["data"])

    def test_parse_animals_response_joins_included_resources(self) -> None:
        raw = {
            "data": [
                {
                    "id": "42",
                    "type": "animals",
                    "attributes": {
                        "name": "Milo",
                        "breedString": "Tabby / Domestic Short Hair",
                        "ageGroup": "Adult",
                        "sizeGroup": "Medium",
                        "sex": "Male",
                        "activityLevel": "Slightly Active",
                        "indoorOutdoor": "Indoor Only",
                        "isKidsOk": True,
                        "isDogsOk": False,
                        "isCatsOk": True,
                        "isHousetrained": True,
                        "qualities": ["Affectionate", "Gentle"],
                        "descriptionText": "Loves warm laps and afternoon naps.",
                        "distance": "4.27",
                        "url": "https://example.org/milo",
                    },
                    "relationships": {
                        "orgs": {"data": [{"type": "orgs", "id": "org-1"}]},
                        "locations": {"data": [{"type": "locations", "id": "loc-1"}]},
                        "species": {"data": [{"type": "species", "id": "sp-cat"}]},
                    },
                }
            ],
            "included": [
                {"type": "orgs", "id": "org-1", "attributes": {"name": "Happy Tails Rescue"}},
                {
                    "type": "locations",
                    "id": "loc-1",
                    "attributes": {"city": "Austin", "state": "TX", "postalcode": "78701"},
                },
                {"type": "species", "id": "sp-cat", "attributes": {"singular": "Cat"}},
            ],
        }
        pets = parse_animals_response(raw)
        self.assertEqual(len(pets), 1)
        pet = pets[0]
        self.assertEqual(pet.name, "Milo")
        self.assertEqual(pet.species, "cat")
        self.assertEqual(pet.activity_level, "low")
        self.assertEqual(pet.indoor_outdoor, "indoor_only")
        self.assertEqual(pet.shelter_name, "Happy Tails Rescue")
        self.assertEqual(pet.location, "Austin, TX 78701")
        self.assertEqual(pet.distance_miles, 4.3)
        self.assertFalse(pet.is_sample)


class TestExternalLinks(unittest.TestCase):
    def test_builds_petfinder_and_adoptapet_links(self) -> None:
        prefs = UserPreferences()
        prefs.update(location="Austin, TX 78701", radius_miles=30, species="cat", age_group="senior")
        links = build_external_search_links(prefs)
        self.assertIn("petfinder.com/search/cats-for-adoption/us/", links["petfinder"])
        self.assertIn("postal_code=78701", links["petfinder"])
        self.assertIn("distance=50", links["petfinder"])
        self.assertIn("age=senior", links["petfinder"])
        self.assertIn("adoptapet.com/pet-search?", links["adoptapet"])
        self.assertIn("species=cat", links["adoptapet"])
        self.assertIn("city_or_zip=78701", links["adoptapet"])


if __name__ == "__main__":
    unittest.main()
