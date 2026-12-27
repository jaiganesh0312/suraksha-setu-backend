"""Optional Titan reranking of PDF clauses, with a cache-only default."""

import argparse
import logging

import psycopg
from psycopg_pool import PoolTimeout, TooManyRequests

from app.db import policies
from app.llm.router import ModelError
from app.rag import documents, embed
from app.rag.chunk import load_chunks
from app.rag.hybrid import fuse

log = logging.getLogger(__name__)


def clauses():
    paths = documents.catalog()
    if not paths:
        raise ValueError(f"No policies in {documents.ROOT}")
    if paths.keys() & {c.plan_id for c in load_chunks()}:
        raise ValueError("PDF product code overlaps the Setu catalog")
    for path in paths.values():
        chunks = [c for c in documents.extract(path) if " | " not in c.text]
        if not chunks:
            raise ValueError(f"No prose in {path.name}")
        yield from chunks


def ready(conn, candidates):
    """Require exact source hashes before making a paid query."""
    first = candidates[0]
    keys = {embed.key(c.embedding_text) for c in candidates}
    rows = conn.execute(
        """SELECT cache_key FROM chunks
           WHERE plan_id=%s AND version=%s AND model=%s AND source=%s
           AND cache_key=ANY(%s)""",
        (first.plan_id, first.version, embed.MODEL, first.source, list(keys)),
    )
    return keys == {row[0] for row in rows}


def rerank(query, hits, backend):
    """Only reorder vetted prose. Preserve abstentions and exact table lookups."""
    if len(hits) < 2 or " | " in hits[0].text:
        return hits
    candidates = [c for c in hits if " | " not in c.text]
    if len(candidates) < 2:
        return hits
    first = candidates[0]
    if any(
        (c.plan_id, c.version, c.source) != (first.plan_id, first.version, first.source)
        for c in candidates
    ):
        raise ValueError("Mixed PDF retrieval scopes")
    try:
        with policies.connect() as conn:
            if not ready(conn, candidates):
                backend.trace.pdf_fallback = True
                log.warning("PDF rerank skipped because the index is incomplete")
                return hits
        redacted = backend.redact(query)
        if not redacted.strip():
            backend.trace.pdf_fallback = True
            return hits
        result = backend.embed_query(redacted)
        embed.validate(result)
        with policies.connect() as conn:
            dense = policies.search(
                conn,
                result["embedding"],
                plan_id=first.plan_id,
                version=first.version,
                limit=20,
            )
    except (
        OSError,
        ModelError,
        ValueError,
        psycopg.Error,
        PoolTimeout,
        TooManyRequests,
    ) as exc:
        backend.trace.pdf_fallback = True
        log.warning("PDF rerank unavailable (%s)", type(exc).__name__)
        return hits
    allowed = set(candidates)
    ranked = fuse(
        candidates,
        [c for c, similarity in dense if c in allowed and similarity >= 0.25],
    )
    ordered = iter(ranked)
    return [next(ordered) if c in allowed else c for c in hits]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--max-calls", type=int, default=0, help="Approved missing Titan calls"
    )
    action.add_argument(
        "--import-cache",
        action="store_true",
        help="Import complete cached vectors into PostgreSQL",
    )
    args = parser.parse_args()
    chunks = list(clauses())
    if not args.import_cache:
        embed.build(chunks, limit=args.max_calls)
        return
    rows = policies.cached_rows(chunks)
    with policies.connect() as conn, conn.transaction():
        policies.load_snapshot(conn, rows)
        for scope in {(c.plan_id, c.version) for c in chunks}:
            if not ready(conn, [c for c in chunks if (c.plan_id, c.version) == scope]):
                raise ValueError("PDF vector import verification failed")
    print(f"Verified {len(rows)} PDF clauses")


if __name__ == "__main__":
    main()
