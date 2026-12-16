"""Helpers for building pre-filled external adoption search URLs.

These links let users open matching searches directly on popular adoption
sites without scraping their pages. Note that third-party URL schemas can
change over time.
"""

from __future__ import annotations

from urllib.parse import urlencode

from ..models import UserPreferences

_PETFINDER_SPECIES_SLUGS: dict[str, str] = {
    "dog": "dogs",
    "cat": "cats",
    "rabbit": "rabbits",
    "bird": "birds",
    "small_furry": "small-and-furry",
    "reptile": "scales-fins-other",
    "horse": "horses",
    "any": "pets",
}

_ADOPTAPET_SPECIES: dict[str, str] = {
    "dog": "dog",
    "cat": "cat",
    "rabbit": "rabbit",
    "bird": "bird",
    "small_furry": "small_animal",
    "reptile": "reptile",
    "horse": "horse",
}

_PETFINDER_DISTANCES = (5, 10, 25, 50, 100)


def _nearest_petfinder_distance(miles: int) -> str:
    if miles > 100:
        return "Anywhere"
    for bucket in _PETFINDER_DISTANCES:
        if miles <= bucket:
            return str(bucket)
    return "100"


def build_external_search_links(preferences: UserPreferences) -> dict[str, str]:
    """Build convenient, URL-encoded search links for Petfinder and Adopt-a-Pet."""
    species_key = preferences.species or "any"
    links: dict[str, str] = {}

    # Petfinder search link
    pf_slug = _PETFINDER_SPECIES_SLUGS.get(species_key, "pets")
    pf_params: dict[str, str] = {}
    if preferences.postal_code:
        pf_params["postal_code"] = preferences.postal_code
    if preferences.radius_miles:
        pf_params["distance"] = _nearest_petfinder_distance(preferences.radius_miles)
    if preferences.age_group and preferences.age_group in {"baby", "young", "adult", "senior"}:
        pf_params["age"] = preferences.age_group
    pf_base = f"https://www.petfinder.com/search/{pf_slug}-for-adoption/us/"
    links["petfinder"] = f"{pf_base}?{urlencode(pf_params)}" if pf_params else pf_base

    # Adopt-a-Pet search link
    ap_params: dict[str, str] = {}
    ap_species = _ADOPTAPET_SPECIES.get(species_key)
    if ap_species:
        ap_params["species"] = ap_species
    city_or_zip = preferences.postal_code or preferences.location
    if city_or_zip:
        ap_params["city_or_zip"] = city_or_zip
    if preferences.radius_miles:
        ap_params["geo_range"] = str(preferences.radius_miles)
    ap_base = "https://www.adoptapet.com/pet-search"
    links["adoptapet"] = f"{ap_base}?{urlencode(ap_params)}" if ap_params else ap_base

    return links
