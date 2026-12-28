"""Plan-scoped retrieval for redacted questions and precomputed query vectors."""

import re
from collections import defaultdict
from dataclasses import dataclass

from app.rag.chunk import PolicyChunk, load_chunks
from app.rag.embed import MODEL
from app.rag.location import overseas
from app.rag.resolver import resolve_plans, retrieve
from app.rag.vocabulary import concepts, normalize_terms

from .lexical import without_labels
from .settings import settings

MIN_COSINE = settings.min_cosine

SYNONYMS = {
    r"\b(abroad|overseas|foreign|international)\b": "treatment outside India",
    r"\b(patient share|my share|out of pocket)\b": "co-payment",
    r"\b(existing illness|prior condition)\b": "pre-existing disease",
    r"\b(overnight|hospital stay)\b": "hospitalisation",
    r"\b(follow.up|after discharge)\b": "post hospitalisation",
    r"\b(ceiling|cap)\b": "limit",
}


def lexical_chunks(conn, question, scope, synonyms=False):
    from . import documents
    from .metadata import descriptor

    labels = {c.plan_name for c in load_chunks() if (c.plan_id, c.version) == scope}
    if not labels:
        code, version = scope
        path = documents.catalog().get(code)
        if path:
            spec = descriptor(path)
            if not spec or spec.version == version:
                labels.update(documents.names_for(path, code))
    text = without_labels(question, labels).casefold()
    if synonyms:
        text += " " + " ".join(
            value for pattern, value in SYNONYMS.items() if re.search(pattern, text)
        )
    text = normalize_terms(text)
    terms = list(dict.fromkeys(re.findall(r"[a-z0-9]+", text)))
    terms = [
        t
        for t in terms
        if t not in {"policy", "cover", "covered", "plan", "claim", "day", "days"}
    ]
    if not terms:
        return []
    rows = conn.execute(
        """
        WITH q AS (SELECT websearch_to_tsquery('english',%s) AS query),
        docs AS (SELECT *,
            fts AS doc
            FROM chunks WHERE plan_id=%s AND version=%s AND model=%s)
        SELECT plan_id,plan_name,version,section,heading,body,source,part,start_offset,clause_id FROM docs,q WHERE doc @@ query
        ORDER BY ts_rank_cd(doc,query) DESC,section,part LIMIT 30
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


@dataclass(frozen=True)
class Evidence:
    ranked: tuple[PolicyChunk, ...]
    supporting: tuple[PolicyChunk, ...]
    recovered: bool = False


def support(question, primary, candidates):
    """Append up to two directly relevant rules without altering the ranking."""
    wanted = []
    if overseas(question):
        wanted.append("exclusion")
    if any(c.related_topics for c in primary):
        if re.search(
            r"\b(?:share|pay|pocket|co[- ]?pay\w*)\b", question, re.IGNORECASE
        ):
            wanted.append("copay")
        if re.search(
            r"\b(?:wait\w*|first|accident\w*|pre[- ]?existing|existing illness)\b",
            question,
            re.IGNORECASE,
        ):
            wanted.append("wait")
    for c in primary:
        for topic in c.related_topics:
            if c.links and topic not in wanted:
                wanted.append(topic)
    return tuple(
        c
        for rule in wanted
        for c in candidates
        if c.applicable(question)
        and c.topic == rule
        and c not in primary
        and (
            rule != "exclusion"
            or c.geographic_exclusion
            or any(x.links for x in primary)
        )
    )[:2]


def hybrid_search(conn, question, vector, catalog, *, owned=None, limit=3):
    """Return independent evidence groups. Supply owned only from verified policy data."""
    scopes = resolve_plans(question, catalog, owned=owned)
    return search_scopes(conn, question, vector, scopes, limit=limit)


def asks_definition(question):
    return bool(
        re.search(
            r"\b(?:define|definition|meaning)\b|\bwhat\b[^?!.]*\bmeans?\b|\bmeans?\s*[?.!]*$",
            question,
            re.IGNORECASE,
        )
    )


def definition(chunk):
    return chunk.is_definition


def rerank_document(question, ranked, corpus):
    """Recover direct heading matches missed by both candidate generators."""
    from .documents import terms

    labels = [terms(label) for label in concepts(question)]
    definitions = asks_definition(question)

    # A dense match to a definition can point to an otherwise missing rule.
    # Transfer only a matching heading in the same document, never a broad topic.
    if not labels and ranked and definition(ranked[0]) != definitions:
        label = terms(ranked[0].heading)
        if label:
            labels.append(label)
    if not labels:
        return ranked
    preferred = [
        c
        for c in corpus
        if c.applicable(question)
        and definition(c) == definitions
        and terms(c.heading) in labels
    ]
    # Preserve fusion order within each tier.
    return list(
        dict.fromkeys([c for c in ranked if c in preferred] + preferred + ranked)
    )


def combine(
    question, scope, words, hits, *, limit=5, corpus=None, threshold=MIN_COSINE
):
    """Rank independent lexical and cosine lists inside a single verified scope."""
    if any((c.plan_id, c.version) != scope for c in words) or any(
        (c.plan_id, c.version) != scope for c, _ in hits
    ):
        raise ValueError("Evidence outside requested scope")
    if corpus is not None:
        if any((c.plan_id, c.version) != scope for c in corpus):
            raise ValueError("Corpus outside requested scope")
        known = {c: c for c in corpus}
        if any(c not in known for c in words) or any(c not in known for c, _ in hits):
            raise ValueError("Stale policy index")
        hits = [(known[c], score) for c, score in hits]
    ranked = fuse(
        [
            c
            for c, similarity in hits
            if similarity >= threshold and c.applicable(question)
        ],
        [c for c in words if c.applicable(question)],
    )
    if corpus and hits and corpus[0].source.lower().endswith(".pdf"):
        if any(c.source != corpus[0].source for c in corpus):
            raise ValueError("Mixed document sources")
        ranked = rerank_document(question, ranked, corpus)
    # A patient share is a claim co-payment. Do not let "payment" alone
    # promote premium schedules over claim clauses in a single-topic query.
    if re.search(
        r"\b(?:patient share|my share|out of pocket|co[- ]?pay\w*)\b",
        question,
        re.IGNORECASE,
    ) and not re.search(
        r"\b(?:premiums?|install?ments?|monthly|quarterly|grace period|renewal)\b",
        question,
        re.IGNORECASE,
    ):
        ranked.sort(key=lambda c: c.topic == "premium")
    primary = tuple(ranked[:limit])
    return Evidence(
        primary, support(question, primary, corpus if corpus is not None else ranked)
    )


def search_scopes(
    conn,
    question,
    vector,
    scopes,
    *,
    limit=3,
    corpora=None,
    lexical=None,
    threshold=MIN_COSINE,
    reserve=None,
):
    """Search only the plan versions resolved and checked by the caller."""
    if not 1 <= limit <= 100:
        raise ValueError("Invalid result limit")
    dense = retrieve(conn, vector, scopes, limit=max(20, limit))
    query = question + " treatment outside India" if overseas(question) else question
    groups = {}
    for scope, hits in dense.items():
        words = (
            lexical[scope]
            if lexical is not None
            else lexical_chunks(conn, query, scope, synonyms=True)
        )
        groups[scope] = combine(
            question,
            scope,
            words,
            hits,
            limit=limit,
            corpus=corpora[scope] if corpora else None,
            threshold=threshold,
        )
        if reserve is not None and not groups[scope].ranked and corpora:
            # combine has checked the snapshot and scope. Use canonical metadata.
            known = {c: c for c in corpora[scope]}
            reserve[scope] = tuple(
                known[c] for c, _ in hits[:20] if known[c].applicable(question)
            )
    return groups
