"""Extract the treatment site independently of plan names and travel history."""

import re
from dataclasses import dataclass

FOREIGN = {
    "singapore",
    "nepal",
    "thailand",
    "malaysia",
    "sri lanka",
    "bangladesh",
    "bhutan",
    "dubai",
    "uae",
    "united arab emirates",
    "united states",
    "usa",
    "uk",
    "united kingdom",
    "canada",
    "australia",
    "germany",
    "france",
    "japan",
    "china",
    "london",
}
DOMESTIC = {"bengaluru", "bangalore", "mumbai", "delhi", "chennai", "india"}
CARE = r"(?:surgery|treatment|treated|care|hospitalisation|hospitalization|admitted|operation|dialysis|chemotherapy)"
PLACE = r"(?P<place>[a-z]+(?:[ -][a-z]+){0,3}?)"
PATTERNS = [
    re.compile(
        rf"\b{CARE}(?: (?:(?:was |is |will be )?(?:carried out|performed|received|done|provided|planned|scheduled)|is|was|will be))? (?:in|at) (?:the )?{PLACE}(?=[?.!,;:]|$| (?:under|covered|reimbursed|with|for|on|by|if|when|and|or|instead|not|but|while|eligible|be|qualify)\b)",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bin (?:the )?{PLACE},? (?:is |would |will |can )?(?:(?:setu )?(?:basic|family|senior) (?:cover|pay for|reimburse) )?(?:my )?{CARE}\b",
        re.IGNORECASE,
    ),
]


@dataclass(frozen=True)
class Site:
    place: str
    region: str


def treatment_site(question):
    matches = [m for pattern in PATTERNS for m in pattern.finditer(question)]
    if not matches:
        return (
            Site("here", "unknown")
            if re.search(rf"\b{CARE} here\b", question, re.IGNORECASE)
            else None
        )
    match = matches[0]
    place = match["place"]
    if len(matches) > 1 or re.search(
        r"\b(?:not|instead|rather than|except|or)\b", question, re.IGNORECASE
    ):
        return Site(place, "unknown")
    key = place.casefold()
    if key in FOREIGN:
        return Site(place, "foreign")
    if key in DOMESTIC:
        return Site(place, "domestic")
    return Site(place, "unknown")


def overseas(question):
    site = treatment_site(question)
    if site:
        return site.region == "foreign"
    return bool(
        re.search(r"\b(?:abroad|overseas|outside india)\b", question, re.IGNORECASE)
    )
