"""Recognize questions about filing a claim independently of the incident described."""

import re
from typing import Literal

from app.rag.location import geographic_candidate, treatment_site

# Match the requested action. The caller's description is context, never a
# diagnosis, a list of covered events, or authorization to look up a claim.
_FILING = re.compile(
    r"\b(?:(?:can|could|may) (?:i|we)|am i (?:able|eligible) to|is it possible (?:for me )?to) "
    r"(?:claim|(?:make|file|submit|raise|lodge|register) (?:an? |the )?(?:insurance |health )?claim)"
    r"(?=$|[?.!,;]| (?:if|for|after|when|under|on|with|in|because|due to|now|here|or|and)\b)",
    re.IGNORECASE,
)
_ABROAD = re.compile(r"\b(?:abroad|overseas|outside india)\b", re.IGNORECASE)
_PLACE = re.compile(
    r"\bin (?:the )?([a-z]+(?:[ -][a-z]+){0,3}?)(?=[,.!?;]|$| (?:under|and|but|can|could|while)\b)",
    re.IGNORECASE,
)


def claim_scenario(question: str) -> Literal["filing", "location"] | None:
    if not _FILING.search(question):
        return None
    if _ABROAD.search(question) or treatment_site(question):
        return "location"
    # A country mentioned only as the accident site calls for clarification.
    # Do not treat phrases like "in my leg" or "in a fall" as places.
    for match in _PLACE.finditer(question):
        place = match[1]
        if re.search(r"\b(?:city|country|town)\b", place, re.IGNORECASE):
            return "location"
        if not place.casefold().startswith("setu ") and geographic_candidate(place):
            return "location"
    return "filing"


def claim_treatment_region(question):
    """Use only the explicit care clause of a matched location question."""
    care = re.search(
        r"\b(?:treated|treatment|surgery|hospitali[sz]ation|admitted|operation)\b",
        question,
        re.IGNORECASE,
    )
    if not care:
        return None
    clause = question[care.start() :]
    if re.match(r"\w+ (?:abroad|overseas|outside india)\b", clause, re.IGNORECASE):
        return "foreign"
    site = treatment_site(clause)
    return site.region if site else "unknown"
