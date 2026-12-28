"""Scoped evidence retrieval for Markdown, PDFs and reviewed transcripts."""

import logging

import psycopg
from psycopg_pool import PoolTimeout, TooManyRequests

from app.db import policies
from app.llm.router import ModelError

from . import document_rules, embed, recovery, rerank
from .hybrid import Evidence, combine, search_scopes
from .settings import settings


def ready(conn, candidates):
    """Require exact source hashes before making a paid query."""
    if not candidates:
        return False
    first = candidates[0]
    keys = {
        (c.section, c.part, c.source, embed.key(c.embedding_text)) for c in candidates
    }
    rows = conn.execute(
        """SELECT section,part,source,cache_key FROM chunks
           WHERE plan_id=%s AND version=%s AND model=%s""",
        (first.plan_id, first.version, embed.MODEL),
    )
    return keys == set(rows)


def scoped(indices):
    result = {}
    for index in indices:
        if not index.chunks:
            raise ValueError("Empty document scope")
        first = index.chunks[0]
        scope = first.plan_id, first.version
        if scope in result or any(
            (c.plan_id, c.version, c.source) != (*scope, first.source)
            for c in index.chunks
        ):
            raise ValueError("Mixed document scope")
        result[scope] = index
    return result


def validate(groups, sources):
    if groups.keys() != sources.keys() or any(
        not group.ranked
        or any(
            (c.plan_id, c.version) != scope or c not in sources[scope].chunks
            for c in group.ranked + group.supporting
        )
        for scope, group in groups.items()
    ):
        raise ModelError("Policy index needs a refresh")


def hybrid(
    backend,
    query,
    sources,
    *,
    lexical=None,
    limit=5,
    already_redacted=False,
    for_selection=False,
):
    """One vector per turn, with exact snapshot checks before inference."""
    corpora = {
        scope: [c for c in index.chunks if " | " not in c.text]
        for scope, index in sources.items()
    }
    with policies.connect() as conn:
        if not all(ready(conn, clauses) for clauses in corpora.values()):
            raise ValueError("Incomplete document index")
    redacted = query if already_redacted else backend.redact(query)
    if not redacted.strip():
        raise ValueError("Empty redacted query")
    result = backend.embed_query(redacted)
    embed.validate(result)
    router = getattr(backend, "router", None)
    reserve = {} if for_selection and len(sources) == 1 and router is not None else None
    with policies.connect() as conn:
        if conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE:
            conn.execute("SET TRANSACTION READ ONLY")
        groups = search_scopes(
            conn,
            redacted,
            result["embedding"],
            tuple(corpora),
            limit=rerank.window(backend, corpora, limit),
            corpora=corpora,
            lexical=lexical,
            reserve=reserve,
            threshold=settings.selection_min_cosine
            if for_selection
            else settings.min_cosine,
        )
    if reserve:
        for scope, candidates in reserve.items():
            groups[scope] = recovery.recover(
                router, redacted, scope, candidates, corpora[scope], limit
            )
    else:
        groups = rerank.rerank(backend, redacted, groups, corpora, limit)
    if reserve is not None:
        scope = next(iter(sources))
        groups[scope] = recovery.expand(
            router, redacted, scope, corpora[scope], groups[scope], limit
        )
    return groups


def offline(question, sources, *, sections=False):
    from .local import ranked_clauses
    from .location import overseas

    groups = {}
    for scope, index in sources.items():
        clauses = index.chunks
        if sections:
            hits = ranked_clauses(question, clauses)
            if overseas(question):
                hits = [c for c in clauses if c.geographic_exclusion] + hits
        else:
            hits = index.search(question, limit=20)
        groups[scope] = combine(
            question, scope, hits, [], limit=len(hits), corpus=clauses
        )
    return groups


def exact_only(question, groups):
    return any(ch.isdigit() for ch in question) or any(
        group.ranked and " | " in group.ranked[0].text for group in groups.values()
    )


def prose(groups):
    return {
        scope: [c for c in group.ranked if " | " not in c.text]
        for scope, group in groups.items()
    }


def complete(question, sources, groups):
    """Keep mandatory clauses scoped and available to both selection and fallback."""
    prepared = {}
    required = []
    for scope, index in sources.items():
        group = groups[scope]
        hits, rules = document_rules.complete(
            question, index, list(group.ranked + group.supporting)
        )
        hits = tuple(hits[: max(5, len(rules))])
        linked = {topic for hit in hits for topic in hit.links}
        support = tuple(
            c
            for c in index.chunks
            if c.topic in linked and c not in hits and c.applicable(question)
        )
        prepared[scope] = Evidence(hits, support, recovered=group.recovered)
        required.extend(rules)
    return prepared, tuple(dict.fromkeys(required))


def retrieve(query, sources, backend, *, for_selection=False):
    groups = offline(query, sources)
    if getattr(backend, "pdf_vectors", False) is True and not exact_only(query, groups):
        try:
            return hybrid(
                backend,
                query,
                sources,
                lexical=prose(groups),
                for_selection=for_selection,
            )
        except (
            OSError,
            ModelError,
            ValueError,
            psycopg.Error,
            PoolTimeout,
            TooManyRequests,
        ) as exc:
            logging.getLogger(__name__).warning(
                "Document fallback (%s)", type(exc).__name__
            )
            backend.trace.pdf_fallback = True
            backend.trace.fallback = type(exc).__name__
    return {s: Evidence(g.ranked, ()) for s, g in groups.items()}


def retrieve_documents(query, indices, backend):
    """Compatibility entry point for direct index searches outside chat."""
    if not any(i.chunks for i in indices):
        return [[] for _ in indices]
    sources = scoped(indices)
    groups = retrieve(query, sources, backend)
    return [list(groups[s].ranked + groups[s].supporting) for s in sources]
