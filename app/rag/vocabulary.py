"""Shared offline vocabulary normalized independently of product and section."""

import re
from functools import lru_cache

from .chunk import metadata, registry


@lru_cache(maxsize=8)
def vocabulary(current):
    aliases = {
        label.casefold(): term
        for term, labels in current.data["vocabulary"].items()
        for label in labels
    }
    pattern = (
        re.compile(
            r"\b(?:"
            + "|".join(map(re.escape, sorted(aliases, key=len, reverse=True)))
            + r")\b",
            re.IGNORECASE,
        )
        if aliases
        else None
    )
    return aliases, pattern


def normalize_terms(text):
    aliases, pattern = vocabulary(registry())
    return pattern.sub(lambda m: aliases[m[0].casefold()], text) if pattern else text


def concepts(question):
    """Match a direct synonym or all independent groups of contextual cues."""
    text = (
        " "
        + " ".join(re.findall(r"[a-z]+", normalize_terms(question.casefold())))
        + " "
    )

    def matches(phrases):
        return any(f" {phrase} " in text for phrase in phrases)

    return [
        label
        for label, (direct, *context) in metadata()["concepts"].items()
        if matches(direct) or (context and all(map(matches, context)))
    ]
