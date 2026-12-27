"""Plan-scoped hybrid retrieval and public document ingestion, with a cache-only default."""

import argparse
import logging
from pathlib import Path

import psycopg
from psycopg_pool import PoolTimeout, TooManyRequests

from app.db import policies
from app.llm.router import ModelError
from app.rag import documents, embed, rerank
from app.rag.chunk import load_chunks
from app.rag.hybrid import combine, search_scopes

log = logging.getLogger(__name__)


def clauses():
    paths = documents.catalog()
    if not paths:
        raise ValueError(f"No policies in {documents.ROOT}")
    if paths.keys() & {c.plan_id for c in load_chunks()}:
        raise ValueError("PDF product code overlaps the Setu catalog")
    for path in paths.values():
        chunks = [c for c in documents.index(path).chunks if " | " not in c.text]
        if not chunks:
            raise ValueError(f"No prose in {path.name}")
        yield from chunks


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


def retrieve_documents(query, indices, backend):
    """Obtain one redacted query vector for all plans. Keep exact table constraints local."""
    results = []
    for index in indices:
        if not index.chunks:
            results.append([])
            continue
        first = index.chunks[0]
        scope = (first.plan_id, first.version)
        if any(
            (c.plan_id, c.version, c.source) != (*scope, first.source)
            for c in index.chunks
        ):
            raise ValueError("Mixed document scope")
        local = combine(
            query,
            scope,
            index.search(query, limit=20),
            [],
            limit=20,
            corpus=index.chunks,
        )
        results.append(list(local.ranked))
    if (
        getattr(backend, "pdf_vectors", False) is not True
        or any((hits and " | " in hits[0].text) for hits in results)
        or any(ch.isdigit() for ch in query)
    ):
        return results
    corpora = {}
    lexical = {}
    for index, hits in zip(indices, results, strict=True):
        prose = [c for c in index.chunks if " | " not in c.text]
        if not prose:
            return results
        scope = (prose[0].plan_id, prose[0].version)
        if scope in corpora:
            raise ValueError("Duplicate document scope")
        corpora[scope] = prose
        lexical[scope] = [c for c in hits if " | " not in c.text]
    try:
        with policies.connect() as conn:
            if not all(ready(conn, clauses) for clauses in corpora.values()):
                raise ValueError("Incomplete document index")
        redacted = backend.redact(query)
        if not redacted.strip():
            raise ValueError("Empty redacted query")
        result = backend.embed_query(redacted)
        embed.validate(result)
        with policies.connect() as conn:
            groups = search_scopes(
                conn,
                redacted,
                result["embedding"],
                tuple(corpora),
                limit=rerank.window(backend, corpora, 5),
                corpora=corpora,
                lexical=lexical,
            )
        groups = rerank.rerank(backend, redacted, groups, corpora, 5)
        return [list(groups[s].ranked + groups[s].supporting) for s in corpora]
    except (
        OSError,
        ModelError,
        ValueError,
        psycopg.Error,
        PoolTimeout,
        TooManyRequests,
    ) as exc:
        backend.trace.pdf_fallback = True
        backend.trace.fallback = type(exc).__name__
        log.warning("Document retrieval fallback (%s)", type(exc).__name__)
        return results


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
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=embed.CACHE,
        help="Separate vector cache for an isolated document catalog",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0,
        help="Seconds to wait between missing Titan embeddings",
    )
    args = parser.parse_args()
    cache = args.cache_dir.resolve()
    chunks = list(clauses())
    if not args.import_cache:
        embed.build(
            chunks, directory=cache, limit=args.max_calls, interval=args.interval
        )
        return
    rows = policies.cached_rows(chunks, cache / "vectors.sqlite3")
    with policies.connect() as conn, conn.transaction():
        policies.load_snapshot(conn, rows)
        for scope in {(c.plan_id, c.version) for c in chunks}:
            if not ready(conn, [c for c in chunks if (c.plan_id, c.version) == scope]):
                raise ValueError("PDF vector import verification failed")
    print(f"Verified {len(rows)} PDF clauses")


if __name__ == "__main__":
    main()
