"""Extract the treatment site independently of plan names and travel history."""

import re
from dataclasses import dataclass
from functools import lru_cache

from geonamescache import GeonamesCache

from app.rag.chunk import product_pattern


@lru_cache(maxsize=1)
def regions():
    data = GeonamesCache()
    names = {
        "uk": "foreign",
        "uae": "foreign",
        "usa": "foreign",
        "mysuru": "domestic",
        "bengaluru": "domestic",
    }
    for city in data.get_cities().values():
        name = city["name"].casefold()
        region = "domestic" if city["countrycode"] == "IN" else "foreign"
        names[name] = region if names.get(name, region) == region else "unknown"
    for country in data.get_countries().values():
        names[country["name"].casefold()] = (
            "domestic" if country["iso"] == "IN" else "foreign"
        )
    return names


CARE = r"(?:surgery|treatment|treated|care|hospitalisation|hospitalization|admitted|operation|dialysis|chemotherapy)"
PLACE = r"(?P<place>[a-z]+(?:[ -][a-z]+){0,6}?)"


def site_patterns():
    return [
        re.compile(
            rf"\b{CARE}(?: (?:(?:was |is |will be )?(?:carried out|performed|received|done|provided|planned|scheduled)|is|was|will be))? (?:in|at) (?:the )?{PLACE}(?=[?.!,;:]|$| (?:under|covered|reimbursed|with|for|on|by|if|when|and|or|instead|not|but|while|eligible|be|qualify)\b)",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\bin (?:the )?{PLACE},? (?:is |would |will |can )?(?:{product_pattern(short=True)} (?:cover|pay for|reimburse) )?(?:my )?{CARE}\b",
            re.IGNORECASE,
        ),
    ]


@dataclass(frozen=True)
class Site:
    place: str
    region: str


# A preposition can introduce a care setting, a timeframe or a location.
# Only geographic candidates should trigger country clarification.
SETTINGS = {
    "hospital",
    "hospitals",
    "clinic",
    "clinics",
    "icu",
    "icus",
    "ward",
    "wards",
    "room",
    "rooms",
    "theatre",
    "theater",
    "facility",
    "facilities",
    "centre",
    "center",
    "department",
    "unit",
    "network",
    "opd",
    "home",
    "ambulance",
}


def geographic_candidate(phrase):
    # Keep the city in "a private hospital in Pune", without interpreting
    # a hospital or an ICU as an unknown country.
    phrase = re.split(r"\s+in\s+", phrase, flags=re.IGNORECASE)[-1]
    key = phrase.casefold()
    if key in regions():
        return phrase
    words = key.replace("-", " ").split()
    if SETTINGS.intersection(words) or words[0] in {
        "a",
        "an",
        "my",
        "our",
        "your",
        "this",
        "that",
    }:
        return None
    # Unrecognized common nouns alone aren't sufficient evidence of a place.
    return phrase if phrase[0].isupper() else None


def treatment_site(question):
    matches = [
        site
        for pattern in site_patterns()
        for m in pattern.finditer(question)
        if (site := geographic_candidate(m["place"])) is not None
    ]
    if not matches:
        return (
            Site("here", "unknown")
            if re.search(rf"\b{CARE} here\b", question, re.IGNORECASE)
            else None
        )
    place = matches[0]
    if len(matches) > 1 or re.search(
        r"\b(?:not|instead|rather than|except|or)\b", question, re.IGNORECASE
    ):
        return Site(place, "unknown")
    key = place.casefold()
    region = regions().get(key, "unknown")
    if region == "unknown":
        qualifier = re.search(
            re.escape(place) + r",\s*([a-z ]+?)(?=[?.!]|$| under | for )",
            question,
            re.IGNORECASE,
        )
        if qualifier:
            country = qualifier[1].casefold()
            countries = {
                c["name"].casefold() for c in GeonamesCache().get_countries().values()
            }
            if country in countries:
                region = regions()[country]
    return Site(place, region)


def overseas(question):
    site = treatment_site(question)
    if site:
        return site.region == "foreign"
    return bool(
        re.search(r"\b(?:abroad|overseas|outside india)\b", question, re.IGNORECASE)
    )
