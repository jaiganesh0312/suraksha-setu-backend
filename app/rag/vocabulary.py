"""Shared offline vocabulary normalized independently of product and section."""

import re

from .chunk import METADATA

_ALIASES = {
    label.casefold(): term
    for term, labels in METADATA["vocabulary"].items()
    for label in labels
}
_PATTERN = re.compile(
    r"\b(?:"
    + "|".join(map(re.escape, sorted(_ALIASES, key=len, reverse=True)))
    + r")\b",
    re.IGNORECASE,
)


def normalize_terms(text):
    return _PATTERN.sub(lambda m: _ALIASES[m[0].casefold()], text)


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
        for label, (direct, *context) in METADATA["concepts"].items()
        if matches(direct) or (context and all(map(matches, context)))
    ]
