"""Resolve missing referents and independently requested rules within one index."""

import re

from .documents import terms
from .hybrid import asks_definition, definition
from .vocabulary import concepts

GENERIC = terms("period limit policy waiting cover benefit")
REFERENTS = {
    "it",
    "this",
    "that",
    "these",
    "those",
    "they",
    "other",
    "both",
    "them",
    "one",
    "its",
}
UNSPECIFIC = terms(
    "before after limit time period deadline percentage amount day month year hour "
    "rule apply stop again use included include pay same cover get too figure box cost option charge"
) | terms(" ".join(REFERENTS))


def public_coordination(question):
    """Disambiguate a generic second policy without allowing account requests."""
    return (
        re.fullmatch(
            r"[ :]*can (?:the )?(?:outstanding |unpaid |remaining )?(?:balance|remainder) "
            r"be (?:claimed|recovered) (?:under|from) another policy[?.! ]*",
            question.casefold(),
        )
        is not None
    )


def public_consent(question, hits):
    """Present a single explicit consent provision verbatim, without inferring waivers."""
    if len(hits) != 1:
        return False
    subject = terms(question)
    clause = terms(hits[0].text)
    required = {"medical", "record", "consent"}
    return (
        required <= subject
        and required <= clause
        and bool(subject & {"insurer", "company", "provider"})
        and bool(subject & clause & {"inspect", "review", "examine"})
        and " | " not in hits[0].text
    )


def unresolved(question, indices):
    words = set(re.findall(r"[a-z]+", question.casefold()))
    if not words.intersection(REFERENTS) or concepts(question):
        return False
    anchors = terms(question) - UNSPECIFIC
    # Ordinary verbs occurring in clause bodies do not resolve a pronoun.
    for index in indices:
        for c in index.chunks:
            if anchors.intersection(terms(c.heading)):
                return False
            if " | " in c.text and anchors.intersection(
                terms(c.text.splitlines()[-1].partition(" | ")[0])
            ):
                return False
            if ";" in c.text and anchors.intersection(terms(c.text.partition(":")[2])):
                return False
    return True


def requested(question, index):
    """Resolve each concept separately, even if no clause matches the whole query."""
    if asks_definition(question):
        return []
    if re.search(r"\b[a-z]+-h\d+\b", question, re.IGNORECASE):
        return []
    labels = {frozenset(terms(label)) for label in concepts(question)}
    query = terms(question)
    rules = []

    for c in index.chunks:
        if " | " in c.text or definition(c) or not c.applicable(question):
            continue
        heading = frozenset(terms(c.heading))
        if not heading:
            continue
        # Enumerated exceptions can be named in the question without their heading.
        named = False
        if (
            ";" in c.text
            and ":" in c.text
            and query.intersection({"wait", "waiting", "exception", "exclusion"})
        ):
            items = c.text.partition(":")[2].split(";")
            named = any(terms(item) and terms(item) <= query for item in items)
        explicit = len(heading) >= 2 and heading <= query and bool(heading - GENERIC)
        if heading in labels or named or explicit:
            rules.append(c)
    return rules


def schedule_rules(row, index, question):
    """Look past the lexical shortlist, preferring the most specific heading."""
    label = terms(row.text.splitlines()[-1].split(" | ")[0])
    candidates = []
    for c in index.chunks:
        if " | " in c.text or definition(c) or not c.applicable(question):
            continue
        heading = terms(c.heading)
        overlap = len(label & heading)
        if overlap and (heading == label or (label & heading) - GENERIC):
            candidates.append((overlap / len(label | heading), c))
    if not candidates:
        return []
    best = max(score for score, _ in candidates)
    matches = [c for score, c in candidates if score == best]
    return matches if len(matches) == 1 else []


def complete(question, index, hits):
    """Keep exact table constraints. For prose, put each requested rule first."""
    schedule = hits and hits[0].text.startswith("Item |")
    rules = requested(question, index)
    if hits and not schedule and " | " in hits[0].text:
        # A table can rank on generic terms such as age or rates even
        # when it contains none of the named benefits.
        cells = [line for line in hits[0].text.splitlines() if " | " in line]
        table = terms(hits[0].heading + " " + " ".join(cells[-2:]))
        if (
            not rules
            or any(ch.isdigit() for ch in question)
            or any(terms(c.heading) <= table for c in rules)
        ):
            return hits, []
        return rules, rules
    if schedule:
        rules.extend(schedule_rules(hits[0], index, question))
    elif len(rules) > 1 or (
        rules
        and (
            not hits or not terms(rules[0].heading).intersection(terms(hits[0].heading))
        )
    ):
        hits = list(dict.fromkeys([*rules, *hits]))
    else:
        rules = []
    return hits, list(dict.fromkeys(rules))
