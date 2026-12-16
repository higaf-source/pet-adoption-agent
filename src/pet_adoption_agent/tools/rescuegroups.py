"""RescueGroups.org API v5 client for live, structured adoptable pet searches.

Docs: https://api.rescuegroups.org/v5/public/docs (free public API key required).
Uses only the Python standard library for HTTP requests to keep dependencies lean.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from ..models import PetListing, UserPreferences
from ..observability.logging import get_logger
from ..observability.tracing import start_span
from .matching import rank_pets

_logger = get_logger("tools.rescuegroups")

DEFAULT_BASE_URL = "https://api.rescuegroups.org/v5"

_SPECIES_VIEW_PATH: dict[str, str] = {
    "dog": "/public/animals/search/available/dogs",
    "cat": "/public/animals/search/available/cats",
    "rabbit": "/public/animals/search/available/rabbits",
    "bird": "/public/animals/search/available/birds",
    "horse": "/public/animals/search/available/horses",
}

_AGE_MAP: dict[str, str] = {
    "baby": "Baby",
    "young": "Young",
    "adult": "Adult",
    "senior": "Senior",
}

_SIZE_MAP: dict[str, str] = {
    "small": "Small",
    "medium": "Medium",
    "large": "Large",
    "extra large": "X-Large",
    "x-large": "X-Large",
    "xlarge": "X-Large",
}

_SEX_MAP: dict[str, str] = {
    "male": "Male",
    "female": "Female",
}


class RescueGroupsError(RuntimeError):
    """Raised when the RescueGroups API returns an HTTP or network error."""


def _normalize_activity(raw: str | None) -> str | None:
    if not raw:
        return None
    lower = raw.strip().lower()
    if lower in {"not active", "slightly active", "low"}:
        return "low"
    if lower in {"moderately active", "moderate", "medium"}:
        return "moderate"
    if lower in {"highly active", "high", "very high"}:
        return "high"
    return lower


def _normalize_indoor_outdoor(raw: str | None) -> str | None:
    if not raw:
        return None
    lower = raw.strip().lower()
    if "indoor only" in lower or lower == "indoor":
        return "indoor_only"
    if "indoor" in lower and "outdoor" in lower:
        return "indoor_outdoor"
    if "outdoor" in lower:
        return "outdoor_only"
    return lower


def _coerce_qualities(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item).strip()]
    if isinstance(raw, str) and raw.strip():
        return [part.strip() for part in raw.split(",") if part.strip()]
    return []


def build_search_url(
    preferences: UserPreferences,
    *,
    base_url: str = DEFAULT_BASE_URL,
    fetch_limit: int = 25,
) -> str:
    """Build the RescueGroups API v5 endpoint URL with query parameters."""
    species_key = preferences.species or "any"
    path = _SPECIES_VIEW_PATH.get(species_key, "/public/animals/search/available")
    params: dict[str, str] = {
        "include": "orgs,locations,species",
        "limit": str(max(1, min(100, fetch_limit))),
    }
    if preferences.postal_code:
        params["sort"] = "animals.distance"
    return f"{base_url.rstrip('/')}{path}?{urlencode(params)}"


def build_search_payload(preferences: UserPreferences) -> dict[str, Any]:
    """Build the JSON:API v5 `POST` payload for searching available animals.

    Hard demographic/compatibility filters are sent to the API. Soft personality
    traits (like "cuddly" or "outdoorsy") are scored locally against full bios
    and then evaluated by the LLM so shelter wording differences don't hide pets.
    """
    filters: list[dict[str, Any]] = []

    if preferences.species and preferences.species not in _SPECIES_VIEW_PATH and preferences.species != "any":
        species_label = "Small & Furry" if preferences.species == "small_furry" else preferences.species.title()
        filters.append({"fieldName": "species.singular", "operation": "equals", "criteria": species_label})

    if preferences.age_group and preferences.age_group in _AGE_MAP:
        filters.append(
            {"fieldName": "animals.ageGroup", "operation": "equals", "criteria": _AGE_MAP[preferences.age_group]}
        )

    if preferences.size_group and preferences.size_group in _SIZE_MAP:
        filters.append(
            {"fieldName": "animals.sizeGroup", "operation": "equals", "criteria": _SIZE_MAP[preferences.size_group]}
        )

    if preferences.sex and preferences.sex in _SEX_MAP:
        filters.append({"fieldName": "animals.sex", "operation": "equals", "criteria": _SEX_MAP[preferences.sex]})

    if preferences.good_with_kids is True:
        filters.append({"fieldName": "animals.isKidsOk", "operation": "equals", "criteria": "true"})
    if preferences.good_with_dogs is True:
        filters.append({"fieldName": "animals.isDogsOk", "operation": "equals", "criteria": "true"})
    if preferences.good_with_cats is True:
        filters.append({"fieldName": "animals.isCatsOk", "operation": "equals", "criteria": "true"})
    if preferences.housetrained is True:
        filters.append({"fieldName": "animals.isHousetrained", "operation": "equals", "criteria": "true"})

    data: dict[str, Any] = {}
    if preferences.postal_code:
        data["filterRadius"] = {
            "postalcode": preferences.postal_code,
            "miles": preferences.radius_miles,
        }
    if filters:
        data["filters"] = filters

    return {"data": data}


def _first_related_id(relationships: dict[str, Any], key: str) -> str | None:
    rel = relationships.get(key) or {}
    rel_data = rel.get("data")
    if isinstance(rel_data, list) and rel_data:
        return str(rel_data[0].get("id")) if isinstance(rel_data[0], dict) and rel_data[0].get("id") else None
    if isinstance(rel_data, dict) and rel_data.get("id"):
        return str(rel_data["id"])
    return None


def parse_animals_response(
    payload: dict[str, Any],
    *,
    default_species: str = "pet",
) -> list[PetListing]:
    """Parse a RescueGroups v5 JSON:API response into normalized `PetListing` items."""
    included_index: dict[tuple[str, str], dict[str, Any]] = {}
    for item in payload.get("included") or []:
        if isinstance(item, dict) and item.get("type") and item.get("id"):
            included_index[(str(item["type"]), str(item["id"]))] = item.get("attributes") or {}

    listings: list[PetListing] = []
    for item in payload.get("data") or []:
        if not isinstance(item, dict):
            continue
        attrs = item.get("attributes") or {}
        rels = item.get("relationships") or {}

        org_id = _first_related_id(rels, "orgs")
        org_attrs = included_index.get(("orgs", org_id), {}) if org_id else {}

        loc_id = _first_related_id(rels, "locations")
        loc_attrs = included_index.get(("locations", loc_id), {}) if loc_id else {}
        city = str(loc_attrs.get("city") or "").strip()
        state = str(loc_attrs.get("state") or "").strip()
        postal = str(loc_attrs.get("postalcode") or "").strip()
        city_state = str(loc_attrs.get("citystate") or "").strip() or ", ".join(p for p in (city, state) if p)
        parts = [city_state] if city_state else []
        if postal and postal not in city_state:
            parts.append(postal)
        location_str = " ".join(parts) or None

        species_id = _first_related_id(rels, "species")
        species_attrs = included_index.get(("species", species_id), {}) if species_id else {}
        species = str(species_attrs.get("singular") or default_species).strip().lower()

        raw_distance = attrs.get("distance")
        distance: float | None = None
        if raw_distance is not None:
            try:
                distance = round(float(raw_distance), 1)
            except (TypeError, ValueError):
                distance = None

        description = str(attrs.get("descriptionText") or "").strip()
        if len(description) > 1200:
            description = description[:1197].rstrip() + "..."

        listings.append(
            PetListing(
                id=str(item.get("id", "")),
                name=str(attrs.get("name") or "Unnamed Pet").strip(),
                species=species,
                breed=str(attrs.get("breedString") or attrs.get("breedPrimary") or "Mixed").strip(),
                age_group=str(attrs["ageGroup"]).strip().lower() if attrs.get("ageGroup") else None,
                size_group=str(attrs["sizeGroup"]).strip().lower() if attrs.get("sizeGroup") else None,
                sex=str(attrs["sex"]).strip().lower() if attrs.get("sex") else None,
                activity_level=_normalize_activity(attrs.get("activityLevel")),
                indoor_outdoor=_normalize_indoor_outdoor(attrs.get("indoorOutdoor")),
                good_with_kids=attrs.get("isKidsOk"),
                good_with_dogs=attrs.get("isDogsOk"),
                good_with_cats=attrs.get("isCatsOk"),
                housetrained=attrs.get("isHousetrained"),
                qualities=_coerce_qualities(attrs.get("qualities")),
                description=description,
                shelter_name=str(org_attrs.get("name")).strip() if org_attrs.get("name") else None,
                location=location_str,
                distance_miles=distance,
                url=attrs.get("url") or org_attrs.get("url") or None,
                photo_url=attrs.get("pictureThumbnailUrl") or None,
                source="rescuegroups",
                is_sample=False,
            )
        )

    return listings


class RescueGroupsClient:
    """Thin client for RescueGroups.org API v5 public animal search."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds

    def search(self, preferences: UserPreferences, *, limit: int = 8) -> list[PetListing]:
        """Fetch available animals matching `preferences` and rank them by trait fit."""
        fetch_limit = max(limit * 3, 25)
        url = build_search_url(preferences, base_url=self.base_url, fetch_limit=fetch_limit)
        body = json.dumps(build_search_payload(preferences)).encode("utf-8")

        request = Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/vnd.api+json",
                "Accept": "application/vnd.api+json",
                "Authorization": self.api_key,
                "User-Agent": "pet-adoption-agent/0.1.0",
            },
        )

        try:
            with start_span(
                "rescuegroups.search_animals",
                attributes={
                    "pet.species": preferences.species or "any",
                    "pet.radius_miles": preferences.radius_miles,
                    "pet.has_postal_code": bool(preferences.postal_code),
                    "pet.fetch_limit": fetch_limit,
                },
            ), urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read().decode("utf-8")
        except HTTPError as exc:
            _logger.warning("rescuegroups_http_error", status_code=exc.code, reason=str(exc.reason))
            raise RescueGroupsError(f"RescueGroups API returned HTTP {exc.code}: {exc.reason}") from exc
        except URLError as exc:
            _logger.warning("rescuegroups_network_error", reason=str(exc.reason))
            raise RescueGroupsError(f"Could not reach RescueGroups API: {exc.reason}") from exc

        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RescueGroupsError("RescueGroups API returned invalid JSON.") from exc

        default_species = preferences.species if preferences.species and preferences.species != "any" else "pet"
        candidates = parse_animals_response(payload, default_species=default_species)

        # Avoid recommending strictly outdoor-only pets to indoor-only households.
        if preferences.indoor_outdoor == "indoor_only":
            candidates = [pet for pet in candidates if pet.indoor_outdoor != "outdoor_only"]

        return rank_pets(candidates, preferences, limit=limit)
