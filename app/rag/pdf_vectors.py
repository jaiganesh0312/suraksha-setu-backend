"""Plan-scoped hybrid retrieval and public document ingestion, with a cache-only default."""

import argparse
from pathlib import Path

from app.db import policies
from app.rag import documents, embed
from app.rag.chunk import load_chunks
from app.rag.pipeline import ready, retrieve_documents

__all__ = ["clauses", "ready", "retrieve_documents"]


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
