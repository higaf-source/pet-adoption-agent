"""Offline sample pet store used for demos and tests without live API keys."""

from __future__ import annotations

import json
from importlib import resources

from ..models import PetListing, UserPreferences
from .matching import rank_pets


def load_sample_pets() -> list[PetListing]:
    """Load the bundled sample listings and mark each clearly as sample data."""
    data_file = resources.files("pet_adoption_agent.data").joinpath("sample_pets.json")
    raw_items = json.loads(data_file.read_text(encoding="utf-8"))
    return [
        PetListing(
            **item,
            source="sample_data",
            is_sample=True,
        )
        for item in raw_items
    ]


def search_sample_pets(preferences: UserPreferences, *, limit: int = 8) -> list[PetListing]:
    """Filter and rank bundled sample pets against `preferences`."""
    candidates = load_sample_pets()

    if preferences.species and preferences.species != "any":
        candidates = [pet for pet in candidates if pet.species.lower() == preferences.species.lower()]

    if preferences.age_group and preferences.age_group != "any":
        candidates = [pet for pet in candidates if pet.age_group == preferences.age_group]

    if preferences.size_group and preferences.size_group != "any":
        candidates = [pet for pet in candidates if pet.size_group == preferences.size_group]

    if preferences.sex and preferences.sex != "any":
        candidates = [pet for pet in candidates if pet.sex == preferences.sex]

    if preferences.indoor_outdoor == "indoor_only":
        candidates = [pet for pet in candidates if pet.indoor_outdoor != "outdoor_only"]
    elif preferences.indoor_outdoor == "outdoor_only":
        candidates = [pet for pet in candidates if pet.indoor_outdoor != "indoor_only"]

    if preferences.good_with_kids is True:
        candidates = [pet for pet in candidates if pet.good_with_kids is not False]
    if preferences.good_with_dogs is True:
        candidates = [pet for pet in candidates if pet.good_with_dogs is not False]
    if preferences.good_with_cats is True:
        candidates = [pet for pet in candidates if pet.good_with_cats is not False]
    if preferences.housetrained is True:
        candidates = [pet for pet in candidates if pet.housetrained is not False]

    return rank_pets(candidates, preferences, limit=limit)
