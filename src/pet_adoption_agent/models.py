"""Domain models for user preferences, pet listings, and agent turns."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

_US_ZIP_RE = re.compile(r"\b(\d{5})(?:-\d{4})?\b")

SPECIES_ALIASES: dict[str, str] = {
    "dog": "dog",
    "dogs": "dog",
    "puppy": "dog",
    "puppies": "dog",
    "pup": "dog",
    "cat": "cat",
    "cats": "cat",
    "kitten": "cat",
    "kittens": "cat",
    "kitty": "cat",
    "rabbit": "rabbit",
    "rabbits": "rabbit",
    "bunny": "rabbit",
    "bunnies": "rabbit",
    "bird": "bird",
    "birds": "bird",
    "small & furry": "small_furry",
    "small and furry": "small_furry",
    "small animal": "small_furry",
    "small_furry": "small_furry",
    "hamster": "small_furry",
    "guinea pig": "small_furry",
    "reptile": "reptile",
    "reptiles": "reptile",
    "horse": "horse",
    "horses": "horse",
    "any": "any",
    "no preference": "any",
    "open": "any",
}

INDOOR_OUTDOOR_ALIASES: dict[str, str] = {
    "indoor": "indoor_only",
    "indoor only": "indoor_only",
    "indoor-only": "indoor_only",
    "indoor_only": "indoor_only",
    "inside": "indoor_only",
    "inside only": "indoor_only",
    "indoor/outdoor": "indoor_outdoor",
    "indoor outdoor": "indoor_outdoor",
    "indoor_outdoor": "indoor_outdoor",
    "both": "indoor_outdoor",
    "outdoor": "outdoor_only",
    "outdoor only": "outdoor_only",
    "outdoor-only": "outdoor_only",
    "outdoor_only": "outdoor_only",
    "outside": "outdoor_only",
    "any": "any",
}

ACTIVITY_ALIASES: dict[str, str] = {
    "low": "low",
    "calm": "low",
    "chill": "low",
    "relaxed": "low",
    "not active": "low",
    "slightly active": "low",
    "couch potato": "low",
    "moderate": "moderate",
    "medium": "moderate",
    "moderately active": "moderate",
    "balanced": "moderate",
    "high": "high",
    "active": "high",
    "energetic": "high",
    "very high": "high",
    "highly active": "high",
    "athletic": "high",
    "any": "any",
}


def normalize_species(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().lower()
    if not cleaned:
        return None
    return SPECIES_ALIASES.get(cleaned, cleaned)


def extract_postal_code(text: str | None) -> str | None:
    if not text:
        return None
    match = _US_ZIP_RE.search(text)
    return match.group(1) if match else None


@dataclass
class UserPreferences:
    """Structured preferences collected from the user prior to searching."""

    location: str | None = None
    postal_code: str | None = None
    radius_miles: int = 25
    species: str | None = None
    age_group: str | None = None
    size_group: str | None = None
    breed: str | None = None
    sex: str | None = None
    indoor_outdoor: str | None = None
    activity_level: str | None = None
    good_with_kids: bool | None = None
    good_with_dogs: bool | None = None
    good_with_cats: bool | None = None
    housetrained: bool | None = None
    traits: list[str] = field(default_factory=list)
    traits_confirmed: bool = False
    notes: str | None = None

    def update(
        self,
        *,
        location: str | None = None,
        postal_code: str | None = None,
        radius_miles: int | None = None,
        species: str | None = None,
        age_group: str | None = None,
        size_group: str | None = None,
        breed: str | None = None,
        sex: str | None = None,
        indoor_outdoor: str | None = None,
        activity_level: str | None = None,
        good_with_kids: bool | None = None,
        good_with_dogs: bool | None = None,
        good_with_cats: bool | None = None,
        housetrained: bool | None = None,
        traits: list[str] | None = None,
        traits_confirmed: bool | None = None,
        replace_traits: bool = False,
        notes: str | None = None,
    ) -> UserPreferences:
        """Merge newly provided preferences into the current profile."""
        if location is not None and location.strip():
            self.location = location.strip()
            if postal_code is None:
                detected = extract_postal_code(self.location)
                if detected:
                    self.postal_code = detected

        if postal_code is not None and postal_code.strip():
            self.postal_code = postal_code.strip()
            if not self.location:
                self.location = self.postal_code

        if radius_miles is not None:
            self.radius_miles = max(1, min(500, int(radius_miles)))

        if species is not None:
            normalized = normalize_species(species)
            if normalized:
                self.species = normalized

        if age_group is not None and age_group.strip():
            self.age_group = age_group.strip().lower()

        if size_group is not None and size_group.strip():
            self.size_group = size_group.strip().lower()

        if breed is not None and breed.strip():
            self.breed = breed.strip()

        if sex is not None and sex.strip():
            self.sex = sex.strip().lower()

        if indoor_outdoor is not None and indoor_outdoor.strip():
            key = indoor_outdoor.strip().lower()
            self.indoor_outdoor = INDOOR_OUTDOOR_ALIASES.get(key, key)

        if activity_level is not None and activity_level.strip():
            key = activity_level.strip().lower()
            self.activity_level = ACTIVITY_ALIASES.get(key, key)

        if good_with_kids is not None:
            self.good_with_kids = good_with_kids
        if good_with_dogs is not None:
            self.good_with_dogs = good_with_dogs
        if good_with_cats is not None:
            self.good_with_cats = good_with_cats
        if housetrained is not None:
            self.housetrained = housetrained

        if traits is not None:
            base = [] if replace_traits else list(self.traits)
            seen = {item.lower() for item in base}
            for raw in traits:
                cleaned = raw.strip().lower()
                if not cleaned or cleaned in seen:
                    continue
                base.append(cleaned)
                seen.add(cleaned)
            self.traits = base
            if self.traits:
                self.traits_confirmed = True
                if self.indoor_outdoor is None and "indoor only" in seen:
                    self.indoor_outdoor = "indoor_only"
                if self.indoor_outdoor is None and "indoor-only" in seen:
                    self.indoor_outdoor = "indoor_only"

        if traits_confirmed is not None:
            self.traits_confirmed = traits_confirmed

        if notes is not None and notes.strip():
            self.notes = notes.strip()

        return self

    def missing_required_fields(self) -> list[str]:
        """Return core intake fields still needed before searching."""
        missing: list[str] = []
        if not self.location and not self.postal_code:
            missing.append("location")
        if not self.species:
            missing.append("species")
        if not self.traits and not self.traits_confirmed:
            missing.append("traits")
        return missing

    def is_ready_to_search(self) -> bool:
        """True once location, species preference, and desired traits are captured."""
        return not self.missing_required_fields()

    def constraint_count(self) -> int:
        """Count explicit preferences/traits to inform strategic model routing."""
        scalar_fields = (
            self.age_group,
            self.size_group,
            self.breed,
            self.sex,
            self.indoor_outdoor,
            self.activity_level,
            self.good_with_kids,
            self.good_with_dogs,
            self.good_with_cats,
            self.housetrained,
            self.notes,
        )
        return sum(1 for item in scalar_fields if item is not None) + len(self.traits)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> UserPreferences:
        """Rehydrate ``UserPreferences`` from serialized session state or SQLite."""
        prefs = cls()
        if not data:
            return prefs
        prefs.update(
            location=data.get("location"),
            postal_code=data.get("postal_code"),
            radius_miles=data.get("radius_miles"),
            species=data.get("species"),
            age_group=data.get("age_group"),
            size_group=data.get("size_group"),
            breed=data.get("breed"),
            sex=data.get("sex"),
            indoor_outdoor=data.get("indoor_outdoor"),
            activity_level=data.get("activity_level"),
            good_with_kids=data.get("good_with_kids"),
            good_with_dogs=data.get("good_with_dogs"),
            good_with_cats=data.get("good_with_cats"),
            housetrained=data.get("housetrained"),
            traits=data.get("traits"),
            traits_confirmed=data.get("traits_confirmed"),
            notes=data.get("notes"),
        )
        return prefs

    def to_dict(self) -> dict[str, Any]:
        """Serialize populated preferences along with intake readiness."""
        data = {k: v for k, v in asdict(self).items() if v is not None and v != []}
        data["ready_to_search"] = self.is_ready_to_search()
        data["missing_required_fields"] = self.missing_required_fields()
        return data


@dataclass
class PetListing:
    """Normalized representation of an adoptable pet from an external or sample source."""

    id: str
    name: str
    species: str
    breed: str
    age_group: str | None = None
    size_group: str | None = None
    sex: str | None = None
    activity_level: str | None = None
    indoor_outdoor: str | None = None
    good_with_kids: bool | None = None
    good_with_dogs: bool | None = None
    good_with_cats: bool | None = None
    housetrained: bool | None = None
    qualities: list[str] = field(default_factory=list)
    description: str = ""
    shelter_name: str | None = None
    location: str | None = None
    distance_miles: float | None = None
    url: str | None = None
    photo_url: str | None = None
    source: str = "rescuegroups"
    is_sample: bool = False
    matched_traits: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Citation:
    """A grounded web source referenced during an agent turn."""

    title: str
    url: str


@dataclass
class SearchResult:
    """Outcome returned by the pet search tool."""

    status: str
    source: str
    pets: list[PetListing] = field(default_factory=list)
    external_links: dict[str, str] = field(default_factory=dict)
    message: str | None = None
    missing_fields: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "source": self.source,
            "count": len(self.pets),
            "pets": [pet.to_dict() for pet in self.pets],
            "external_links": self.external_links,
            "message": self.message,
            "missing_fields": self.missing_fields,
        }


@dataclass(frozen=True)
class AgentTurn:
    """Final response returned to the caller after a single user message."""

    text: str
    citations: list[Citation] = field(default_factory=list)
    invocation_id: str | None = None
    trace_id: str | None = None
    tool_calls_made: list[str] = field(default_factory=list)
    pending_confirmations: list[dict[str, Any]] = field(default_factory=list)
