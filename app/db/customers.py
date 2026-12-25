"""Fictional customer snapshot and owner-scoped reads. No vector imports."""

import argparse
import csv
import json
from pathlib import Path

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.db.policies import connect

DATA = Path(__file__).resolve().parents[2] / "data"


def seed(conn):
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS customers (
                id text PRIMARY KEY, name text, email text, phone text UNIQUE NOT NULL,
                city text, dob date
            );
            CREATE TABLE IF NOT EXISTS plans (
                id text PRIMARY KEY, name text NOT NULL, si integer NOT NULL,
                base integer NOT NULL, rules jsonb NOT NULL
            );
            CREATE TABLE IF NOT EXISTS policies (
                id text PRIMARY KEY, customer_id text NOT NULL REFERENCES customers,
                plan_id text NOT NULL REFERENCES plans, start_date date NOT NULL,
                end_date date NOT NULL, premium integer NOT NULL, status text NOT NULL
            );
            CREATE INDEX IF NOT EXISTS policies_owner ON policies(customer_id);
            CREATE TABLE IF NOT EXISTS claims (
                id text PRIMARY KEY, policy_id text NOT NULL REFERENCES policies,
                admitted_on date NOT NULL, billed integer NOT NULL, approved integer,
                status text NOT NULL, note text
            );
            CREATE INDEX IF NOT EXISTS claims_policy ON claims(policy_id);
            CREATE TABLE IF NOT EXISTS mock_inbox (
                phone text PRIMARY KEY, code text NOT NULL, attempts integer NOT NULL,
                issued_at timestamptz NOT NULL DEFAULT clock_timestamp()
            );
            CREATE TABLE IF NOT EXISTS customer_sessions (
                digest bytea PRIMARY KEY, customer_id text NOT NULL REFERENCES customers,
                expires_at timestamptz NOT NULL
            );
        """)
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


def policies_for(conn, owner):
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            """
            SELECT p.id, p.plan_id, s.name AS plan_name, s.si AS sum_insured,
                   p.start_date, p.end_date, p.premium, p.status
            FROM policies p JOIN plans s ON s.id=p.plan_id
            WHERE p.customer_id=%s ORDER BY p.start_date DESC, p.id
        """,
            (owner,),
        ).fetchall()


def claims_for(conn, owner):
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            """
            SELECT c.id, c.policy_id, c.admitted_on, c.billed, c.approved, c.status, c.note
            FROM claims c JOIN policies p ON p.id=c.policy_id
            WHERE p.customer_id=%s ORDER BY c.admitted_on DESC, c.id
        """,
            (owner,),
        ).fetchall()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["seed", "inbox"])
    args = parser.parse_args()
    with connect() as conn:
        if args.action == "seed":
            seed(conn)
        else:
            phone = input("Fictional phone number: ").strip()
            row = conn.execute(
                """SELECT code FROM mock_inbox WHERE phone=%s AND attempts>0
                AND issued_at > clock_timestamp() - interval '5 minutes'""",
                (phone,),
            ).fetchone()
            print(row[0] if row else "No active code")
