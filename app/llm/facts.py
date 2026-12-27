"""Conservative quote and numeric checks for the current fictional policy wording.

Parse whole statements, never isolated numbers embedded in arbitrary prose.
Unknown source templates require an exact quote.
"""

import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from app.rag.chunk import PolicyChunk

NUMBER = r"(?:[0-9]{1,3}(?:,[0-9]{3}){1,3}|[0-9]{1,2}(?:,[0-9]{2}){1,3},[0-9]{3}|[0-9]{1,12})(?:\.[0-9]{1,2})?"
MONEY = rf"(?:inr\s*|₹\s*)({NUMBER})"
WORDS = {"ten": 10, "twenty": 20, "thirty": 30}
RATE = r"([0-9]{1,3}|ten|twenty|thirty)\s*(?:%|percent|per cent)"
COPAY = r"co[- ]?pay(?:ment)?"
# Section, units and rate period must agree. Compound conditions stay verbatim.
LIMITS = {
    "sum_insured": (
        rf"the sum insured is {MONEY} per policy year",
        rf"(?:(?:annual )?sum insured(?: is|:)? )?{MONEY} (?:per policy year|annually)",
    ),
    "room": (
        rf"room rent is covered up to: {MONEY} per day",
        rf"(?:(?:room rent|room cap)(?: is|:)? )?(?:up to )?{MONEY}\s*(?:per day|/day|a day)",
    ),
    "ambulance": (
        rf"road ambulance is covered up to {MONEY} per hospitalisation",
        rf"(?:road ambulance(?: limit)?(?: is|:)? )?(?:up to )?{MONEY} per hospitali[sz]ation",
    ),
}

# Match the entire source before allowing any capture to stand alone. An added
# sentence (e.g. a new exception) requires review before we can shorten it.
STANDALONE = {
    "definitions": (
        r"(Hospitalisation means [^.]+\.) "
        r"(Pre-existing disease means [^.]+\.) "
        r"(Co-payment means [^.]+\.)"
    ),
    "eligibility": r"(Entry age is [^.]+\.) (The policy term is [^.]+\.)",
    "wait": (
        r"No illness is covered in the first \d+ days\. This does not apply to accidents\. "
        r"(Pre-existing diseases are covered after \d+ months of continuous cover\.)"
    ),
    "claims": r"(Cashless: [^.]+\.) (Reimbursement: [^.]+\.)",
    "premium": (
        r"You can pay [^.]+\. For new purchases, [^.]+\. For each [^.]+\. "
        r"Scale each payment [^.]+\. Existing schedules stay unchanged\. "
        r"(If you miss a premium payment, [^.]+\.) "
        r"(You can change the payment frequency [^.]+\.)"
    ),
}


def normalize(text):
    return " ".join(text.casefold().split()).removesuffix(".")


def amount(number):
    return Decimal(number.replace(",", ""))


def room_rent_comparison(clauses: list[PolicyChunk]) -> str | None:
    """Rank only comparable daily caps selected and verified for this question."""
    daily = []
    rooms = []
    for clause in clauses:
        if clause.topic != "room":
            return None
        text = normalize(clause.text)
        match = re.fullmatch(LIMITS["room"][0], text)
        if match:
            daily.append((amount(match[1]), clause))
        elif text == "room rent is covered up to: single private room":
            rooms.append(clause)
        else:
            return None
    daily.sort(key=lambda item: item[0], reverse=True)
    if len(daily) < 2 or daily[0][0] == daily[1][0]:
        return None
    cap, top = daily[0]
    summary = [
        f"{top.citation} has the highest stated room rent limit at ₹{cap:,} per day."
    ]
    summary.extend(
        f"{c.citation} covers up to ₹{value:,} per day." for value, c in daily[1:]
    )
    summary.extend(
        f"{c.citation} covers a single private room. Its benefit depends on the room type, "
        "so it can’t be ranked directly against the daily limits."
        for c in rooms
    )
    return " ".join(summary)


def admissible_base(question):
    """One unambiguous INR amount explicitly identified as admissible."""
    q = normalize(question).rstrip("?")
    if not re.search(rf"\b{COPAY}\b", q) or len(re.findall(r"[0-9][0-9,.]*", q)) != 1:
        return None
    match = re.search(
        rf"\b(?:on|for|of) (?:an? )?{MONEY} admissible(?: claim| amount| bill)?$", q
    )
    if not match:
        match = re.search(
            rf"\b(?:on|for|of) (?:an? )?admissible (?:claim|amount|bill)(?: of)? {MONEY}$",
            q,
        )
    return amount(match[1]) if match else None


@dataclass(frozen=True)
class Copay:
    rate: int
    base: Decimal | None

    @property
    def share(self):
        if self.base is None:
            return None
        return (self.base * self.rate / 100).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )

    def matches(self, text):
        if self.base is not None:
            value = re.fullmatch(rf"(?:you pay |your share is )?{MONEY}", text)
            if value:
                return amount(value[1]) == self.share
        for template in (
            rf"you pay {RATE} of (?:each|every|the) admissible claim",
            rf"(?:the )?{COPAY}(?: is|:)? {RATE}(?: per admissible claim)?",
            rf"(?:a )?{COPAY} of {RATE} applies to (?:each|every) admissible claim",
            rf"{RATE}(?: {COPAY}| per admissible claim)?",
        ):
            match = re.fullmatch(template, text)
            if match:
                return int(WORDS.get(match[1], match[1])) == self.rate
        return False


def verified_text(question: str, chunk: PolicyChunk, candidate: str) -> str | None:
    """Return trusted wording and any computed share, never model-generated prose."""
    quote = " ".join(candidate.split())
    wording = " ".join(chunk.text.split())
    exact = quote == wording
    source = normalize(chunk.text)
    text = normalize(candidate).removeprefix(chunk.plan_name.casefold() + ": ")
    if chunk.topic == "copay":
        rate = re.fullmatch(
            r"a co-payment of ([0-9]{1,3})% applies to every admissible claim", source
        )
        if rate and int(rate[1]) <= 100:
            fact = Copay(int(rate[1]), admissible_base(question))
            if not exact and not fact.matches(text):
                return None
            if fact.base is not None:
                return f"{chunk.text} On INR {fact.base:,.2f} admissible, your {fact.rate}% share is INR {fact.share:,.2f}."
            return chunk.text
    if exact:
        return chunk.text
    if chunk.topic in STANDALONE:
        match = re.fullmatch(STANDALONE[chunk.topic], wording)
        if match:
            return next((s for s in match.groups() if s == quote), None)
    if chunk.topic in LIMITS:
        original, paraphrase = LIMITS[chunk.topic]
        actual = re.fullmatch(original, source)
        proposed = re.fullmatch(paraphrase, text) or re.fullmatch(original, text)
        if actual and proposed and amount(actual[1]) == amount(proposed[1]):
            return chunk.text
    return None
