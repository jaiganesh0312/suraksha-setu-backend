"""Local token estimate for ingestion, independent of hosted model credentials."""

import re
from dataclasses import dataclass

# Bound long words, IDs and whitespace runs even without a provider tokenizer.
TOKEN = re.compile(r"[A-Za-z0-9_]{1,4}|[ \t]{1,8}|.", re.DOTALL)
BREAKS = (re.compile(r"\n[ \t]*\n+"), re.compile(r"[.!?](?=\s)"), re.compile(r"\s+"))


def count_tokens(text: str) -> int:
    return sum(1 for _ in TOKEN.finditer(text))


@dataclass(frozen=True)
class SplitConfig:
    max_tokens: int = 400
    overlap: int = 50

    def __post_init__(self):
        if not 0 <= self.overlap < self.max_tokens:
            raise ValueError("Require 0 <= overlap < max_tokens")

    def spans(self, text: str, prefix: str):
        # The metadata prefix ends in a newline, a separate token.
        capacity = self.max_tokens - count_tokens(prefix)
        if capacity <= self.overlap:
            raise ValueError("Metadata leaves insufficient space for body and overlap")
        offsets = [0] + [m.end() for m in TOKEN.finditer(text)]
        start = 0
        last = len(offsets) - 1
        while start < last:
            end = min(start + capacity, last)
            if end < last:
                # Avoid tiny fragments and guarantee progress past the overlap.
                lower = start + max(capacity // 2, self.overlap + 1)
                positions = {offsets[i]: i for i in range(lower, end + 1)}
                for boundary in BREAKS:
                    cuts = [
                        positions[m.end()]
                        for m in boundary.finditer(
                            text, offsets[start], offsets[end] + 1
                        )
                        if m.end() in positions
                    ]
                    if cuts:
                        end = cuts[-1]
                        break
            yield offsets[start], offsets[end]
            if end == last:
                break
            start = end - self.overlap
