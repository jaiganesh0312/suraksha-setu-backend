"""Fictional customer snapshot and owner-scoped reads. No vector imports."""

import argparse
import csv
import json
from pathlib import Path

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.db.payments import seed_payments
from app.db.plan_scope import plan_ids
from app.db.policies import connect

DATA = Path(__file__).resolve().parents[2] / "data"


def migrate(conn):
    conn.execute(Path(__file__).with_name("operations.sql").read_text())


def publish_document_plans(conn):
    """Explicitly switch the demo storefront, leaving owned policies intact."""
    from app.rag.documents import wording_version

    for item in json.loads((DATA / "document_plans.json").read_text()):
        code, name = item.pop("id"), item.pop("name")
        if not wording_version(code, name):
            raise ValueError(f"Missing or mismatched wording for {code}")
        conn.execute(
            """INSERT INTO plans(id,name,si,base,rules) VALUES (%s,%s,%s,%s,%s)
            ON CONFLICT(id) DO UPDATE SET si=excluded.si,base=excluded.base,
            rules=excluded.rules WHERE plans.name=excluded.name""",
            (code, name, item.pop("si"), item.pop("base"), Jsonb(item)),
        )
        if (
            conn.execute("SELECT name FROM plans WHERE id=%s", (code,)).fetchone()[0]
            != name
        ):
            raise ValueError(f"Existing plan identity differs for {code}")


def seed(conn):
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS customers (
                id text PRIMARY KEY, name text, email text, phone text UNIQUE NOT NULL,
                city text, dob date
            );
            CREATE TABLE IF NOT EXISTS checkouts (
                id text PRIMARY KEY, customer_id text NOT NULL REFERENCES customers,
                policy text NOT NULL, plan text NOT NULL, installment integer NOT NULL,
                amount integer NOT NULL, link text UNIQUE NOT NULL, url text NOT NULL,
                paid boolean NOT NULL DEFAULT false
            );
            ALTER TABLE checkouts ADD COLUMN IF NOT EXISTS gateway_key_hash bytea;
            CREATE TABLE IF NOT EXISTS plans (
                id text PRIMARY KEY, name text NOT NULL, si integer NOT NULL,
                base integer NOT NULL, rules jsonb NOT NULL
            );
            CREATE TABLE IF NOT EXISTS policies (
                id text PRIMARY KEY, customer_id text NOT NULL REFERENCES customers,
                plan_id text NOT NULL REFERENCES plans, start_date date NOT NULL,
                end_date date NOT NULL, premium integer NOT NULL, status text NOT NULL
            );
            ALTER TABLE policies ADD COLUMN IF NOT EXISTS wording_version text
                NOT NULL DEFAULT '1.0';
            CREATE INDEX IF NOT EXISTS policies_owner ON policies(customer_id);
            CREATE TABLE IF NOT EXISTS claims (
                id text PRIMARY KEY, policy_id text NOT NULL REFERENCES policies,
                admitted_on date NOT NULL, billed integer NOT NULL, approved integer,
                status text NOT NULL, note text
            );
            CREATE INDEX IF NOT EXISTS claims_policy ON claims(policy_id);
            CREATE TABLE IF NOT EXISTS tickets (
                id text PRIMARY KEY, customer_id text NOT NULL REFERENCES customers,
                summary text NOT NULL, status text NOT NULL DEFAULT 'open',
                created_at timestamptz NOT NULL DEFAULT clock_timestamp()
            );
            CREATE UNIQUE INDEX IF NOT EXISTS open_ticket_topic
                ON tickets(customer_id, summary) WHERE status='open';
            CREATE TABLE IF NOT EXISTS mock_inbox (
                phone text PRIMARY KEY, code text NOT NULL, attempts integer NOT NULL,
                issued_at timestamptz NOT NULL DEFAULT clock_timestamp()
            );
            CREATE TABLE IF NOT EXISTS customer_sessions (
                digest bytea PRIMARY KEY, customer_id text NOT NULL REFERENCES customers,
                expires_at timestamptz NOT NULL
            );
        """)
        cur.execute(Path(__file__).with_name("email_auth.sql").read_text())
        cur.execute(Path(__file__).with_name("checkout_frequency.sql").read_text())
        migrate(conn)
        for plan in json.loads((DATA / "plans.json").read_text()):
            cur.execute(
                """INSERT INTO plans (id,name,si,base,rules)
                   VALUES (%s,%s,%s,%s,%s) ON CONFLICT (id) DO NOTHING""",
                (
                    plan.pop("id"),
                    plan.pop("name"),
                    plan.pop("si"),
                    plan.pop("base"),
                    Jsonb(plan),
                ),
            )
        for filename, statement in [
            (
                "customers",
                """INSERT INTO customers (id,name,email,phone,city,dob)
                 VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (id) DO NOTHING""",
            ),
            (
                "policies",
                """INSERT INTO policies (id,customer_id,plan_id,start_date,end_date,premium,status)
                 VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (id) DO NOTHING""",
            ),
            (
                "claims",
                """INSERT INTO claims (id,policy_id,admitted_on,billed,approved,status,note)
                 VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (id) DO NOTHING""",
            ),
        ]:
            with (DATA / f"{filename}.csv").open(newline="", encoding="utf8") as f:
                rows = csv.reader(f)
                next(rows)
                cur.executemany(statement, ([v or None for v in row] for row in rows))
        seed_payments(cur, DATA)


def policies_for(conn, owner, *, limit=None, offset=0):
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            """
            SELECT p.id, p.plan_id, s.name AS plan_name, s.si AS sum_insured,
                   p.start_date, p.end_date, p.premium, p.status, p.frequency, p.wording_version
            FROM policies p JOIN plans s ON s.id=p.plan_id
            WHERE p.customer_id=%s AND (%s::text[] IS NULL OR p.plan_id=ANY(%s)) ORDER BY p.start_date DESC, p.id
        LIMIT %s OFFSET %s
        """,
            (owner, plan_ids(), plan_ids(), limit, offset),
        ).fetchall()


def claims_for(conn, owner, claim_id=None, *, limit=None, offset=0):
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            """
            SELECT c.id, c.policy_id, c.admitted_on, c.billed, c.approved, c.status, c.note
            FROM claims c JOIN policies p ON p.id=c.policy_id
            WHERE p.customer_id=%s AND (%s::text IS NULL OR c.id=%s)
            AND (%s::text[] IS NULL OR p.plan_id=ANY(%s))
            ORDER BY c.admitted_on DESC, c.id
        LIMIT %s OFFSET %s
        """,
            (owner, claim_id, claim_id, plan_ids(), plan_ids(), limit, offset),
        ).fetchall()


def ticket_statuses_for(conn, owner):
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            """SELECT id, topic, status FROM tickets
            WHERE customer_id=%s ORDER BY created_at DESC, id""",
            (owner,),
        ).fetchall()


def open_ticket(conn, owner, topic, reference="", description=""):
    from uuid import uuid4

    summary = (
        topic
        + (" · " + reference if reference else "")
        + (" — " + description if description else "")
    )

    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            """
            INSERT INTO tickets (id,customer_id,summary,topic,reference,description) VALUES (%s,%s,%s,%s,%s,%s)
            ON CONFLICT (customer_id,summary) WHERE status='open'
            DO UPDATE SET summary=excluded.summary
            RETURNING id, summary, status, created_at, topic, reference, description
        """,
            (
                f"TKT{uuid4().hex[:12].upper()}",
                owner,
                summary,
                topic,
                reference or None,
                description or None,
            ),
        ).fetchone()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["seed", "inbox", "migrate", "document-plans"]
    )
    args = parser.parse_args()
    with connect() as conn:
        if args.action == "migrate":
            migrate(conn)
        elif args.action == "document-plans":
            publish_document_plans(conn)
        elif args.action == "seed":
            seed(conn)
        else:
            phone = input("Fictional phone number: ").strip()
            row = conn.execute(
                """SELECT code FROM mock_inbox WHERE phone=%s AND attempts>0
                AND issued_at > clock_timestamp() - interval '5 minutes'""",
                (phone,),
            ).fetchone()
            print(row[0] if row else "No active code")
