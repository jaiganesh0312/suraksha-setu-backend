"""Plan-scoped retrieval for redacted questions and precomputed query vectors."""

import re
from collections import defaultdict
from dataclasses import dataclass

from app.rag.chunk import PolicyChunk
from app.rag.embed import MODEL
from app.rag.resolver import resolve_plans, retrieve

SYNONYMS = {
    r"\b(abroad|overseas|foreign|international)\b": "treatment outside India",
    r"\b(patient share|my share|out of pocket)\b": "co-payment",
    r"\b(existing illness|prior condition)\b": "pre-existing disease",
    r"\b(overnight|hospital stay)\b": "hospitalisation",
    r"\b(follow.up|after discharge)\b": "post hospitalisation",
    r"\b(ceiling|cap)\b": "limit",
}


def lexical_chunks(conn, question, scope, synonyms=False):
    text = re.sub(r"\b(setu|basic|family|senior)\b", "", question.casefold())
    if synonyms:
        text += " " + " ".join(
            value for pattern, value in SYNONYMS.items() if re.search(pattern, text)
        )
    terms = list(dict.fromkeys(re.findall(r"[a-z0-9]+", text)))
    if not terms:
        return []
    rows = conn.execute(
        """
        WITH q AS (SELECT websearch_to_tsquery('english',%s) AS query),
        docs AS (SELECT *,
            to_tsvector('english',heading || ' ' || body) AS doc
            FROM chunks WHERE plan_id=%s AND version=%s AND model=%s)
        SELECT plan_id,plan_name,version,section,heading,body,source,part,start_offset,clause_id FROM docs,q WHERE doc @@ query
        ORDER BY ts_rank_cd(doc,query) DESC,section,part
    """,
        (" OR ".join(terms), *scope, MODEL),
    )
    return [PolicyChunk(*row) for row in rows]


def fuse(*rankings):
    weights = defaultdict(float)
    for ranking in rankings:
        for rank, label in enumerate(dict.fromkeys(ranking), 1):
            weights[label] += 1 / (60 + rank)
    return sorted(weights, key=weights.get, reverse=True)


# Explicit, conservative location cues for the fictional India-only wordings.
# These select evidence only. They do not decide whether treatment qualifies.
FOREIGN = re.compile(
    r"\b(?:in|to|at)\s+(?:the\s+)?(?:singapore|nepal|thailand|malaysia|sri lanka|"
    r"bangladesh|bhutan|dubai|uae|united arab emirates|united states|usa|uk|"
    r"united kingdom|canada|australia|germany|france|japan|china)\b",
    re.IGNORECASE,
)
CARE = re.compile(
    r"\b(?:surgery|treatment|treated|care|hospital\w*|admitted|operation|dialysis|chemotherapy)\b",
    re.IGNORECASE,
)


SITE_PREFIX = re.compile(
    r"\b(?:surgery|treatment|treated|care|hospital\w*|admitted|operation|dialysis|chemotherapy)(?: (?:carried out|performed|received))?\s+$",
    re.IGNORECASE,
)


def foreign_site(question):
    for match in FOREIGN.finditer(question):
        if SITE_PREFIX.search(question[: match.start()]):
            return match
    return None


def overseas(question):
    return bool(
        re.search(r"\b(?:abroad|overseas|outside india)\b", question, re.IGNORECASE)
        or foreign_site(question)
    )


@dataclass(frozen=True)
class Evidence:
    ranked: tuple[PolicyChunk, ...]
    supporting: tuple[PolicyChunk, ...]


def support(question, primary, candidates):
    """Append up to two directly relevant rules without altering the ranking."""
    wanted = []
    if overseas(question):
        wanted.append("7")
    if any(c.section.startswith("4.") for c in primary):
        if re.search(
            r"\b(?:share|pay|pocket|co[- ]?pay\w*)\b", question, re.IGNORECASE
        ):
            wanted.append("6")
        if re.search(
            r"\b(?:wait\w*|first|accident\w*|pre[- ]?existing|existing illness)\b",
            question,
            re.IGNORECASE,
        ):
            wanted.append("5")
    return tuple(
        c
        for rule in wanted
        for c in candidates
        if c.section == rule
        and c not in primary
        and (rule != "7" or "treatment outside india" in c.text.casefold())
    )[:2]


def hybrid_search(conn, question, vector, catalog, *, owned=None, limit=3):
    """Return independent evidence groups. Supply owned only from verified policy data."""
    if not 1 <= limit <= 100:
        raise ValueError("Invalid result limit")
    scopes = resolve_plans(question, catalog, owned=owned)
    dense = retrieve(conn, vector, scopes, limit=100)
    query = question + " treatment outside India" if overseas(question) else question
    groups = {}
    for scope, hits in dense.items():
        words = lexical_chunks(conn, query, scope, synonyms=True)
        if any((c.plan_id, c.version) != scope for c in words):
            raise ValueError("Lexical result outside requested scope")
        ranked = fuse([c for c, _ in hits], words)
        primary = tuple(ranked[:limit])
        groups[scope] = Evidence(primary, support(question, primary, ranked))
    return groups
