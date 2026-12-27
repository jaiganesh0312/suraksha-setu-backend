"""Resolve missing referents and independently requested rules within one index."""

import re

from .documents import terms
from .hybrid import asks_definition, definition
from .vocabulary import concepts, normalize_terms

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
    "rule apply stop again use included include pay same cover get too figure box cost option charge change choose total count toward"
) | terms(" ".join(REFERENTS))


def public_claim_free(question):
    """Recognize a general benefit condition, never a request to read a record."""
    return bool(
        re.search(r"\ba clean claims? record\b", question, re.IGNORECASE)
        and re.search(
            r"\b(?:benefits?|bonus|check[- ]up|renewal|discount)\b",
            question,
            re.IGNORECASE,
        )
        and re.fullmatch(
            r"[ :]*(?:how|does|do|can|is|are|what) [^?!;.]+[?]?",
            question.strip(),
            re.IGNORECASE,
        )
        and not re.search(
            r"\b(?:my|our|their|his|her|customer|account|show|read|list|send|fetch|access|check my|retrieve|download|display|export)\b",
            question,
            re.IGNORECASE,
        )
    )


def public_renewal_terms(question):
    """Only general pricing effects, never a request for stored claim history."""
    return bool(
        re.fullmatch(
            r"[ :]*(?:will|can|does) (?:my|our) (?:individual )?claims? (?:history|experience) "
            r"(?:(?:cause|trigger) (?:a )?(?:premium )?loading (?:at|on) renewal|"
            r"(?:affect|increase) (?:the |my )?renewal premium)[?.! ]*",
            question,
            re.IGNORECASE,
        )
    )


def public_coordination(question):
    """Disambiguate a generic second policy without allowing account requests."""
    if re.fullmatch(
        r"[ :]*how does contribution work (?:if|when) another (?:insurance )?policy "
        r"covers the same (?:liability|loss|risk)[?.! ]*",
        question.casefold(),
    ):
        return True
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


def heading_phrase(text):
    """Keep words such as 'policy' that sparse retrieval normally discards."""
    return (
        " " + " ".join(re.findall(r"[a-z0-9]+", normalize_terms(text.casefold()))) + " "
    )


def glossary(question, index):
    """Resolve named glossary entries locally, retaining the longest overlapping title."""
    phrase = heading_phrase(question)
    matches = {}
    for chunk in index.chunks:
        if (
            not definition(chunk)
            or " | " in chunk.text
            or not chunk.applicable(question)
        ):
            continue
        # Numbered glossary transcripts may retain the definition on the
        # same line as its title, including a page locator in the heading.
        printed = re.match(r"Def\. +\d+\. +(.+?) means ", chunk.text, re.IGNORECASE)
        label = heading_phrase(printed[1] if printed else chunk.heading)
        if label.strip() and label in phrase:
            matches.setdefault(label, []).append(chunk)
    # Remove only matched spans. A shorter label may also be requested
    # independently elsewhere, e.g. "network and non-network" terms.
    result = []
    for label in sorted(matches, key=len, reverse=True):
        if label in phrase:
            result.extend(matches[label])
            phrase = phrase.replace(label, " / ")
    return result


def phrase_matches(chunk, phrase):
    return any(heading_phrase(label) in phrase for label in chunk.search_phrases)


def unresolved(question, indices):
    words = set(re.findall(r"[a-z]+", question.casefold()))
    if not words.intersection(REFERENTS) or concepts(question):
        return False
    if asks_definition(question) and any(
        glossary(question, index) for index in indices
    ):
        return False
    anchors = terms(question) - UNSPECIFIC
    phrase = heading_phrase(question)
    # Ordinary verbs occurring in clause bodies do not resolve a pronoun.
    for index in indices:
        for c in index.chunks:
            if phrase_matches(c, phrase) or anchors.intersection(terms(c.heading)):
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
    phrase = heading_phrase(question)
    rules = []

    for c in index.chunks:
        if " | " in c.text or definition(c) or not c.applicable(question):
            continue
        # A printed outline number is a reference, not part of the benefit name.
        title = re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", c.heading)
        heading = frozenset(terms(title))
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
        if heading in labels or named or explicit or phrase_matches(c, phrase):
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


def focus_exclusions(question, rules, hits):
    """A shared exception alone does not make a second exclusion relevant."""
    if len(rules) != 1 or not rules[0].text.startswith("Excluded:"):
        return hits
    primary = rules[0]
    required = terms(primary.heading)
    query = terms(question)
    if not required or not required <= query:
        return hits
    distinct = query - terms(primary.text) - required
    return [
        c
        for c in hits
        if c == primary
        or not c.text.startswith("Excluded:")
        or c.topic in primary.links
        or c.geographic_exclusion
        or terms(c.heading) & query
        or terms(c.text) & distinct
    ]


def regional_hits(question, hits):
    """Swap competing inside/outside variants only for the same named rule."""
    if len(hits) < 2 or re.search(
        r"\b(?:outside|abroad|overseas|international)\b", question, re.IGNORECASE
    ):
        return hits
    domestic = {}
    foreign = {}
    for c in hits:
        title = c.heading.casefold().removeprefix(c.section.casefold()).strip()
        title = re.sub(r"^\d+(?:\.\d+)*[.)]?\s*", "", title)
        match = re.fullmatch(r"(.+?) (in|within|outside) ([a-z ]+)", title)
        if not match or not re.search(
            r"\b(?:in|within) " + re.escape(match[3]) + r"\b", question.casefold()
        ):
            continue
        key = (c.plan_id, c.version, match[1], match[3])
        if match[2] == "outside":
            foreign[c] = key
        else:
            domestic[key] = c
    return list(dict.fromkeys(domestic.get(foreign.get(c), c) for c in hits))


def ordered_rows(question, hits):
    """Break ties between table rows using contiguous subject words."""
    if not hits or not hits[0].row_subject:
        return hits
    from difflib import SequenceMatcher

    words = heading_phrase(question).split()

    def overlap(c):
        subject = heading_phrase(c.row_subject).split()
        return (
            SequenceMatcher(None, words, subject, autojunk=False)
            .find_longest_match()
            .size
        )

    # A subject can occur in several tables with different units (e.g.
    # a benefit duration and its filing deadline). Never suppress another
    # table or move its rows on the strength of a subject match.
    first = hits[0]
    table, _, ordinal = first.section.rpartition("-r")
    if not table or not ordinal.isdecimal():
        return hits
    rows = [
        c
        for c in hits
        if c.row_subject
        and (c.plan_id, c.version, c.source)
        == (first.plan_id, first.version, first.source)
        and c.section.rpartition("-r")[0] == table
    ]
    # Repeated plan headings make neighbouring benefits look relevant.
    # Keep prose conditions and all explicitly named rows for comparisons.
    exact = [
        c
        for c in rows
        if len(heading_phrase(c.row_subject).split()) >= 2
        and heading_phrase(c.row_subject) in heading_phrase(question)
    ]
    if len(exact) == 1 and not re.search(
        r"\b(and|or|compare|versus|vs|other)\b", question, re.IGNORECASE
    ):
        return [exact[0], *(c for c in hits if c not in rows)]
    best = max(rows, key=overlap)
    if overlap(best) >= 3 and overlap(best) > overlap(hits[0]):
        return [best, *(c for c in hits if c != best)]
    return hits


def complete(question, index, hits):
    """Keep exact table constraints. For prose, put each requested rule first."""
    if not any(ch.isdigit() for ch in question):
        if asks_definition(question):
            matches = glossary(question, index)
            if matches:
                return matches, matches
        elif not hits and re.search(
            r"\b(?:what (?:is|does|are)|explain|describe)\b", question, re.IGNORECASE
        ):
            # A unique exact name with no competing rule can supply a
            # glossary explanation even if the user omitted "define".
            entries = glossary(question, index)
            if len(entries) == 1 and not any(
                c.heading == entries[0].heading and not definition(c)
                for c in index.chunks
            ):
                hits = entries
    hits = ordered_rows(question, regional_hits(question, hits))
    schedule = hits and hits[0].text.startswith("Item |")
    rules = requested(question, index)
    hits = focus_exclusions(question, rules, hits)
    if hits and not schedule and " | " in hits[0].text:
        # A table can rank on generic terms such as age or rates even
        # when it contains none of the named benefits.
        cells = [line for line in hits[0].text.splitlines() if " | " in line]
        table = terms(hits[0].heading + " " + " ".join(cells[-2:]))
        if (
            not rules
            or (
                hits[0].row_label
                and heading_phrase(hits[0].row_label) in heading_phrase(question)
                and not any(terms(c.heading) <= terms(question) for c in rules)
            )
            or any(ch.isdigit() for ch in question)
            or any(terms(c.heading) <= table for c in rules)
        ):
            return hits, []
        return rules, rules
    if schedule:
        rules.extend(schedule_rules(hits[0], index, question))
    elif rules and (len(rules) > 1 or not hits or rules[0] != hits[0]):
        # A shared token is not sufficient: "payment" and "zone co-payment"
        # can have unrelated meanings despite their heading overlap.
        hits = list(dict.fromkeys([*rules, *hits]))
    else:
        rules = []
    return hits, list(dict.fromkeys(rules))
