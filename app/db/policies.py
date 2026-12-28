"""Import cached policy vectors and search one plan/version using exact cosine distance."""

import atexit
import json
import os
import sqlite3
from pathlib import Path
from threading import Lock

import psycopg
from psycopg_pool import ConnectionPool
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.rag.chunk import PolicyChunk, load_chunks
from app.rag.embed import CACHE, MODEL, key, validate
from app.rag.settings import settings

SOCKET = Path.home() / ".local/share/suraksha-setu"


class _DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    suraksha_database_url: str | None = None


_pool = None
_pool_lock = Lock()


def close_pool():
    global _pool
    with _pool_lock:
        if _pool is not None:
            _pool.close()
            _pool = None


atexit.register(close_pool)


def connect():
    """One lazy pool per process, with a bounded wait under load."""
    global _pool
    with _pool_lock:
        if _pool is None:
            dsn = (
                os.getenv("SURAKSHA_DATABASE_URL")
                or _DatabaseSettings().suraksha_database_url
                or psycopg.conninfo.make_conninfo(
                    host=str(SOCKET), dbname="suraksha_setu"
                )
            )
            _pool = ConnectionPool(
                dsn,
                min_size=0,
                max_size=12,
                timeout=5,
                max_waiting=48,
                check=ConnectionPool.check_connection,
                open=True,
            )
        return _pool.connection()


def cached_rows(chunks, cache=CACHE / "vectors.sqlite3"):
    db = sqlite3.connect(f"{cache.as_uri()}?mode=ro", uri=True)
    try:
        rows = []
        for c in chunks:
            digest = key(c.embedding_text)
            row = db.execute(
                "SELECT result FROM vectors WHERE id=?", (digest,)
            ).fetchone()
            if not row:
                raise ValueError(
                    f"Missing cached embedding for {c.citation}, part {c.part}"
                )
            result = json.loads(row[0])
            validate(result)
            rows.append((c, digest, result["embedding"]))
        return rows
    finally:
        db.close()


def load_snapshot(conn, rows):
    """Replace only the supplied plan versions, atomically. Supply complete versions."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                plan_id text NOT NULL, version text NOT NULL, section text NOT NULL,
                part integer NOT NULL, plan_name text NOT NULL, heading text NOT NULL,
                body text NOT NULL, source text NOT NULL, start_offset integer NOT NULL,
                model text NOT NULL, cache_key text NOT NULL, embedding vector(1024) NOT NULL,
                PRIMARY KEY (plan_id, version, section, part)
            )
        """)
        cur.execute("ALTER TABLE chunks ADD COLUMN IF NOT EXISTS clause_id text")
        cur.execute("""ALTER TABLE chunks ADD COLUMN IF NOT EXISTS fts tsvector
            GENERATED ALWAYS AS (to_tsvector('english', heading || ' ' || body)) STORED""")
        cur.execute("CREATE INDEX IF NOT EXISTS chunks_fts ON chunks USING gin(fts)")
        if settings.hnsw:
            cur.execute(
                "CREATE INDEX IF NOT EXISTS chunks_cosine ON chunks USING hnsw(embedding vector_cosine_ops)"
            )
        cur.executemany(
            "DELETE FROM chunks WHERE plan_id=%s AND version=%s",
            sorted({(c.plan_id, c.version) for c, _, _ in rows}),
        )
        cur.executemany(
            """
            INSERT INTO chunks (plan_id,version,section,part,plan_name,heading,body,
                source,start_offset,clause_id,model,cache_key,embedding)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector)
        """,
            [
                (
                    c.plan_id,
                    c.version,
                    c.section,
                    c.part,
                    c.plan_name,
                    c.heading,
                    c.text,
                    c.source,
                    c.start,
                    c.clause_id,
                    MODEL,
                    digest,
                    json.dumps(vector),
                )
                for c, digest, vector in rows
            ],
        )


def search(conn, vector, *, plan_id: str, version: str, limit: int = 5):
    if not plan_id or not version or not 1 <= limit <= 100:
        raise ValueError("Supply a plan, version and limit from 1 to 100")
    # Iterative scans refill filtered nearest-neighbour results on pgvector 0.8+.
    if settings.hnsw:
        conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
    # An explicit materialized scope prevents a pre-existing ANN index from
    # changing exact-mode results when a deployment switches back.
    query = """
        SELECT plan_id,plan_name,version,section,heading,body,source,part,start_offset,clause_id,
               embedding <=> %s::vector AS distance
        FROM chunks WHERE plan_id=%s AND version=%s AND model=%s
        ORDER BY distance LIMIT %s
    """
    params = (json.dumps(vector, allow_nan=False), plan_id, version, MODEL, limit)
    if not settings.hnsw:
        query = """WITH scoped AS MATERIALIZED (
              SELECT * FROM chunks WHERE plan_id=%s AND version=%s AND model=%s)
              SELECT plan_id,plan_name,version,section,heading,body,source,part,start_offset,clause_id,
                     embedding <=> %s::vector AS distance
              FROM scoped ORDER BY distance,section,part LIMIT %s"""
        params = (plan_id, version, MODEL, params[0], limit)
    results = conn.execute(query, params)
    return [(PolicyChunk(*row[:-1]), 1 - row[-1]) for row in results]


if __name__ == "__main__":
    rows = cached_rows(load_chunks())
    with connect() as conn, conn.transaction():
        load_snapshot(conn, rows)
        for chunk, _, vector in rows:
            hits = search(conn, vector, plan_id=chunk.plan_id, version=chunk.version)
            if not hits or hits[0][0] != chunk or hits[0][1] < 0.99999:
                raise ValueError(f"Round-trip failed for {chunk.citation}")
    print(f"Loaded and verified {len(rows)} policy embeddings")
