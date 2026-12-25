import os
import sqlite3

import pytest

from app.db.policies import cached_rows, connect, load_snapshot, search
from app.rag.chunk import load_chunks


def test_missing_vector_stops_import(tmp_path):
    path = tmp_path / "test.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE vectors(id TEXT, result TEXT)")
    with pytest.raises(ValueError, match="Missing cached"):
        cached_rows(load_chunks(), path)


@pytest.mark.skipif(
    os.getenv("TEST_PGVECTOR") != "1",
    reason="requires imported local pgvector database",
)
def test_filtered_search_and_reimport():
    rows = cached_rows(load_chunks())
    with connect() as conn, conn.transaction(force_rollback=True):
        conn.execute("CREATE TEMP TABLE chunks (LIKE public.chunks INCLUDING ALL)")
        load_snapshot(conn, rows)
        load_snapshot(conn, rows)
        assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == len(rows)
        vector = rows[0][2]
        hits = search(conn, vector, plan_id="FAMILY", version="1.0")
        assert len(hits) == 5
        assert all(c.plan_id == "FAMILY" and c.version == "1.0" for c, _ in hits)
        assert search(conn, vector, plan_id="FAMILY", version="unknown") == []
