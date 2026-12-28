"""Extract relevant published clauses when remote retrieval is unavailable."""

import re
from collections import Counter
from difflib import SequenceMatcher
from math import log

from app.llm.facts import verified_text
from app.llm.policy import PolicyAnswer, abstain, grounding_error
from app.rag.chunk import product_pattern
from app.rag.hybrid import SYNONYMS
from app.rag.vocabulary import normalize_terms

# Normalize the customer's vocabulary to words used in the source documents.
ALIASES = {
    **SYNONYMS,
    r"\b(?:hospital room|room charges?|room fees?)\b": "room rent",
    r"\b(?:annual cover|coverage amount|coverage limit|insurance amount)\b": "sum insured",
    r"\b(?:pregnan\w*|childbirth|delivery)\b": "maternity",
    r"\b(?:emergency transport|ambulances?)\b": "ambulance",
    r"\b(?:teeth|tooth|dentist)\b": "dental",
    r"\b(?:glasses|eyeglasses)\b": "spectacles",
    r"\b(?:claim form|file a claim|claim process|claim documents?)\b": "reimbursement cashless",
    r"\b(?:cancel\w*|free look)\b": "cancellation",
    r"\b(?:first (?:week|month)|accidents?|initial wait)\b": "waiting periods",
    r"\b(?:copays?|co pay|copayment|co-pay)\b": "co-payment",
    r"\b(?:ped|preexisting|pre existing)\b": "pre-existing",
}
# General insurance vocabulary alone is insufficient evidence for an answer.
STOP = set(
    """what which when where could should does have that there need policy policies
plan plans benefit benefits insurance health coverage covered cover
covers eligible limit limits amount cost costs fees charges days year years months hospitals
hospital care every only applies treatment expenses surgery claim claims payment payments
admissible much before after without with under from about tell explain include included
includes details please would reimburse paid rules compare between these outside india""".split()  # noqa: SIM905
)


def ped_pattern():
    return re.compile(
        rf"(?:{product_pattern()}: )?"
        r"(?:(?:what (?:is|are|counts as|qualifies as)|what's|explain|define|tell me about) (?:the )?)?"
        r"(?:ped|pre[- ‐‑]?([a-z]{7,9}) (?:medical )?(?:conditions?|diseases?|illness(?:es)?))"
        rf"(?: (?:of|under|for|in|on) (?:the )?(?:policy )?(?:{product_pattern()}(?: plan| policy)?|my (?:current )?(?:policy|plan|coverage)))?"
    )


def preexisting_question(text):
    """Allow minor spelling errors only in the policy term, never in an identity or plan."""
    match = ped_pattern().fullmatch(text.casefold().replace("’", "'").rstrip("?.! "))
    return bool(
        match
        and (
            not match[1] or SequenceMatcher(None, "existing", match[1]).ratio() >= 0.875
        )
    )


def terms(text):
    text = text.casefold().replace("hospitalization", "hospitalisation")
    text = re.sub(r"\bco[- ]?payment\b", "copayment", text)
    text = text.replace("day care", "daycare")
    return set(re.findall(r"[a-z]{4,}", text)) - STOP


def ranked_clauses(question, clauses):
    q = re.sub(rf"\b{product_pattern(short=True)}\b", " ", question.casefold())
    expanded = (
        q
        + " "
        + " ".join(value for pattern, value in ALIASES.items() if re.search(pattern, q))
    )
    query = terms(expanded) | terms(normalize_terms(q))
    docs = [(c, terms(c.heading), terms(c.text)) for c in clauses]
    counts = Counter(t for _, heading, body in docs for t in heading | body)
    weights = {t: log((len(docs) + 1) / counts[t]) for t in query if counts[t]}
    scores = []
    for c, heading, body in docs:
        score = sum(
            w * (3 if t in heading else 1)
            for t, w in weights.items()
            if t in heading or t in body
        )
        if score:
            scores.append((score, c))
    scores.sort(key=lambda pair: -pair[0])
    if not scores:
        return []
    # Preserve section boundaries, including split clauses and exclusion exceptions.
    strongest = scores[0][0]
    keys = []
    for score, c in scores:
        key = c.clause_id or c.section
        if score >= strongest * 0.6 and key not in keys and len(keys) < 3:
            keys.append(key)
    return [c for key in keys for c in clauses if (c.clause_id or c.section) == key]


def render(question, evidence):
    if grounding_error(question, evidence):
        return abstain("no_evidence", "insufficient_local_evidence")
    lines = []
    for c in evidence:
        wording = verified_text(question, c, c.text)
        label = f"{c.plan_name} (§{c.section})"
        if c.topic == "exclusion":
            label += " · Exclusions"
        lines.append(f"{label}\n{wording}")
    return PolicyAnswer(
        "\n\n".join(lines),
        tuple(c.citation for c in evidence),
        False,
        None,
        "rule_answered",
        "local_search",
        evidence=evidence,
    )


def benefit_sections(text):
    """Recognize free-look and cataract waiting-period questions."""
    q = text.casefold().replace("’", "'").strip(" :?.!")
    q = re.sub(r" (?:for|in|under|on)(?: the)?$", "", q)
    if re.fullmatch(
        r"(?:can i|will i|do i) get (?:(?:my )?money back|a (?:full )?refund)"
        r" if i (?:change my mind|cancel(?: my policy)?)"
        r"|(?:what is |what's )?(?:the )?free[- ]look period",
        q,
    ):
        return "Free look"
    if re.fullmatch(
        r"how long (?:before|until) cataract surgery is covered"
        r"|(?:what is|what's) the waiting period for cataract(?: surgery)?"
        r"|how long (?:must|do) i (?:have to )?wait for cataract surgery",
        q,
    ):
        return "Specified Diseases and Procedures"
    return None
