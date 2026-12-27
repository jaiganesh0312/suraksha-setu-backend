"""Local answers for public wording where one search result could be misleading."""

import re

from app.llm.policy import PolicyAnswer, location_rule
from app.rag.chunk import metadata, product_pattern


def public_rule(question, scope, corpus):
    sources = [c for c in corpus if (c.plan_id, c.version) == scope]
    if not sources:
        return None
    location = location_rule(question, sources)
    if location:
        return location
    q = question.casefold()
    if re.fullmatch(
        rf"(?:what(?: is|'s) (?:the )?)?(?:entry age|age limits?|age range)(?: for| of| in) {product_pattern(short=True)}[?.! ]*",
        q,
    ):
        topics = {"eligibility"}
        intro = "The published eligibility rule is:"
        rule = "entry_age"
    elif re.search(
        rf"\bwhat does (?:my )?{product_pattern(short=True)}(?: policy| plan)? cover[?.! ]*$",
        q,
    ):
        topics = {
            "sum_insured",
            "room",
            "hospitalisation",
            "ambulance",
            "day_care",
            "maternity",
            "wait",
            "copay",
            "exclusion",
        }
        intro = "Here are the published benefits and conditions. Individual claims require review."
        rule = "benefits_overview"
    elif re.search(
        r"\b(?:when|why|under what circumstances)\b.*\b(?:reject|deny|decline) (?:a|an|the) claim",
        q,
    ):
        topics = {"wait", "exclusion"}
        intro = "Waiting periods and exclusions can affect a claim. These are policy conditions, not a decision on a claim."
        rule = "claim_conditions"
    elif re.search(r"\b(?:injur\w*|fall|fell|hurt)\b", q) and not re.search(
        r"\b(?:treatment|surgery|hospital\w*|dental|ambulance)\b", q
    ):
        return PolicyAnswer(
            "What treatment did the injury require, and in which country? The accident location alone doesn’t establish coverage.",
            (),
            False,
            None,
            "clarification",
            "injury_details",
        )
    elif (
        re.search(r"\bdental\b", q)
        and re.search(r"\baccident\b", q)
        and not re.search(r"\b(?:abroad|overseas|outside India)\b", q, re.IGNORECASE)
    ):
        topics = {"exclusion"}
        intro = "Dental treatment has an accident exception. The exception alone does not guarantee reimbursement."
        rule = "dental_exception"
    else:
        return None
    selected = tuple(c for c in sources if c.topic in topics)
    if rule == "dental_exception":
        selected = tuple(
            c for c in selected if c.text.casefold() in metadata()["dental_exceptions"]
        )
    if not topics.issubset({c.topic for c in selected}):
        return None
    lines = [f"{c.citation} — {c.heading}: {c.text}" for c in selected]
    return PolicyAnswer(
        "\n".join([intro, *lines]),
        tuple(dict.fromkeys(c.citation for c in selected)),
        False,
        None,
        "rule_answered",
        rule,
        evidence=selected,
    )
