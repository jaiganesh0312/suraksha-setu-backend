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
