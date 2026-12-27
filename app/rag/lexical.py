"""Remove complete product mentions without dropping benefit words."""

import re


def without_labels(question, labels):
    names = sorted({name.casefold() for name in labels if name}, key=len, reverse=True)
    if not names:
        return question
    pattern = "|".join(
        r"[ _-]+".join(map(re.escape, re.split("[ _-]+", name))) for name in names
    )
    return re.sub(rf"(?<!\w)(?:{pattern})(?!\w)", " ", question, flags=re.IGNORECASE)
