"""Trait matching and candidate ranking shared across pet data sources."""

from __future__ import annotations

from ..models import PetListing, UserPreferences

# Lightweight synonym map to surface strong matches for common adopter wording.
# The LLM still performs the final, nuanced reading of each shelter bio.
TRAIT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "cuddly": ("cuddly", "cuddle", "snuggl", "affectionate", "lap", "sweet", "belly rub"),
    "loving": ("loving", "affectionate", "sweet", "devoted", "loyal", "warm"),
    "active": ("active", "energetic", "playful", "brisk", "walk", "exercise", "athletic"),
    "energetic": ("energetic", "high energy", "highly active", "playful", "lively", "zoomies"),
    "outdoorsy": ("outdoorsy", "outdoor", "hike", "hiking", "trail", "park", "running", "yard"),
    "indoor only": ("indoor only", "indoor-only", "strictly indoor", "indoors"),
    "indoor-only": ("indoor only", "indoor-only", "strictly indoor", "indoors"),
    "calm": ("calm", "gentle", "quiet", "peaceful", "relaxed", "chill", "low energy", "mellow"),
    "gentle": ("gentle", "sweet", "calm", "soft", "patient", "tender"),
    "quiet": ("quiet", "calm", "peaceful", "apartment"),
    "playful": ("playful", "play", "toy", "fetch", "curious", "silly", "fun"),
    "shy": ("shy", "timid", "gentle", "quiet", "slow to warm"),
    "smart": ("smart", "bright", "intelligent", "eager to please", "trainable"),
    "apartment": ("apartment", "quiet", "indoor", "small"),
}


def find_matched_traits(pet: PetListing, traits: list[str]) -> list[str]:
    """Return the subset of user traits supported by the listing's text or metadata."""
    haystack_parts = [
        pet.description,
        " ".join(pet.qualities),
        pet.activity_level or "",
        (pet.indoor_outdoor or "").replace("_", " "),
        pet.breed,
    ]
    haystack = " ".join(haystack_parts).lower()

    matched: list[str] = []
    for trait in traits:
        key = trait.strip().lower()
        if not key or key in {"any", "no preference", "open"}:
            continue
        keywords = TRAIT_SYNONYMS.get(key, (key,))
        if any(kw in haystack for kw in keywords):
            matched.append(trait)
    return matched


def _activity_matches(pet_level: str | None, wanted: str | None) -> bool:
    if not pet_level or not wanted or wanted == "any":
        return False
    return pet_level.strip().lower() == wanted.strip().lower()


def _indoor_matches(pet_env: str | None, wanted: str | None) -> bool:
    if not pet_env or not wanted or wanted == "any":
        return False
    return pet_env.strip().lower() == wanted.strip().lower()


def rank_pets(
    pets: list[PetListing],
    preferences: UserPreferences,
    *,
    limit: int | None = None,
) -> list[PetListing]:
    """Annotate each listing with matched traits and sort best matches first."""
    scored: list[tuple[int, float, PetListing]] = []
    for pet in pets:
        matched = find_matched_traits(pet, preferences.traits)
        pet.matched_traits = matched
        score = len(matched) * 3
        if _indoor_matches(pet.indoor_outdoor, preferences.indoor_outdoor):
            score += 4
        if _activity_matches(pet.activity_level, preferences.activity_level):
            score += 3
        if preferences.breed and preferences.breed.lower() in pet.breed.lower():
            score += 2
        if preferences.good_with_kids is True and pet.good_with_kids is True:
            score += 2
        if preferences.good_with_dogs is True and pet.good_with_dogs is True:
            score += 2
        if preferences.good_with_cats is True and pet.good_with_cats is True:
            score += 2
        distance = pet.distance_miles if pet.distance_miles is not None else float("inf")
        scored.append((score, distance, pet))

    scored.sort(key=lambda item: (-item[0], item[1], item[2].name.lower()))
    ranked = [item[2] for item in scored]
    return ranked[:limit] if limit is not None else ranked
