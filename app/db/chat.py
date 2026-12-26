"""Short transactions for AI allowance and optional member conversation history."""

from hashlib import sha256
from uuid import uuid4

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb


def reserve(conn, subject, limit):
    """One atomic reservation for all inference stages in a single turn."""
    if limit == 0:
        return False
    conn.execute(
        "DELETE FROM chat_usage WHERE window_start <= now()-interval '10 minutes'"
    )
    return (
        conn.execute(
            """INSERT INTO chat_usage(bucket) VALUES (%s)
           ON CONFLICT(bucket) DO UPDATE SET requests=chat_usage.requests+1
           WHERE chat_usage.requests < %s RETURNING requests""",
            (sha256(subject.encode()).digest(), limit),
        ).fetchone()
        is not None
    )


def list_threads(conn, owner):
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            """SELECT id, updated_at, left(turns->0->>'message',100) AS title
               FROM chat_threads WHERE customer_id=%s
               AND updated_at > now()-interval '30 days'
               ORDER BY updated_at DESC LIMIT 30""",
            (owner,),
        ).fetchall()


def read_thread(conn, owner, thread):
    row = conn.execute(
        """SELECT turns FROM chat_threads WHERE customer_id=%s AND id=%s
           AND updated_at > now()-interval '30 days'""",
        (owner, thread),
    ).fetchone()
    return row[0] if row else None


def save_turn(conn, owner, thread, turn):
    if thread:
        # Never recreate a conversation removed during an in-flight answer.
        row = conn.execute(
            """UPDATE chat_threads SET updated_at=clock_timestamp(),
                    turns=(CASE WHEN jsonb_array_length(turns)>=40 THEN turns-0 ELSE turns END) || %s
               WHERE id=%s AND customer_id=%s AND updated_at > now()-interval '30 days'
               RETURNING id""",
            (Jsonb([turn]), thread, owner),
        ).fetchone()
        return row[0] if row else None
    thread = uuid4()
    conn.execute(
        "INSERT INTO chat_threads(id,customer_id,turns) VALUES(%s,%s,%s)",
        (thread, owner, Jsonb([turn])),
    )
    conn.execute(
        """DELETE FROM chat_threads WHERE customer_id=%s AND id IN
           (SELECT id FROM chat_threads WHERE customer_id=%s ORDER BY updated_at DESC OFFSET 30)""",
        (owner, owner),
    )
    return thread


def purge_expired():
    from app.db.policies import connect

    with connect() as conn:
        conn.execute(
            "DELETE FROM chat_threads WHERE updated_at <= now()-interval '30 days'"
        )
        conn.execute(
            "DELETE FROM chat_usage WHERE window_start <= now()-interval '10 minutes'"
        )
