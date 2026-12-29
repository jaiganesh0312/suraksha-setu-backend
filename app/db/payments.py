"""Owner-scoped, read-only premium reporting in whole INR."""

import csv
import json
from calendar import monthrange
from datetime import date, datetime
from zoneinfo import ZoneInfo

from psycopg.rows import dict_row

from app.db.plan_scope import plan_ids

COUNTS = {"annual": 1, "half_yearly": 2, "quarterly": 4, "monthly": 12}


def today():
    return datetime.now(ZoneInfo("Asia/Kolkata")).date()


def schedule(start, premium, frequency):
    count = COUNTS[frequency]
    base, extra = divmod(premium, count)
    for i in range(count):
        years, month = divmod(start.month - 1 + i * (12 // count), 12)
        year = start.year + years
        day = min(start.day, monthrange(year, month + 1)[1])
        yield i + 1, date(year, month + 1, day), base + (i < extra)


def seed_payments(cur, data):
    cur.execute("""
        ALTER TABLE policies ADD COLUMN IF NOT EXISTS frequency text NOT NULL DEFAULT 'annual'
            CHECK (frequency IN ('annual','monthly','quarterly','half_yearly'));
        CREATE TABLE IF NOT EXISTS installments (
            policy_id text NOT NULL REFERENCES policies, number integer NOT NULL CHECK(number>0),
            due_date date NOT NULL, amount integer NOT NULL CHECK(amount>0),
            PRIMARY KEY(policy_id,number)
        );
        CREATE TABLE IF NOT EXISTS payments (
            id text PRIMARY KEY, policy_id text NOT NULL, installment_no integer NOT NULL,
            amount integer NOT NULL CHECK(amount>0), status text NOT NULL
                CHECK(status IN ('paid','pending','failed')), paid_on date,
            CHECK((status='paid') = (paid_on IS NOT NULL)),
            FOREIGN KEY(policy_id,installment_no) REFERENCES installments(policy_id,number)
        );
        CREATE INDEX IF NOT EXISTS payments_installment ON payments(policy_id,installment_no);
    """)
    examples = json.loads((data / "installment_examples.json").read_text())
    with (data / "policies.csv").open(newline="") as file:
        policies = list(csv.DictReader(file))
    with (data / "payments.csv").open(newline="") as file:
        receipts = [
            (r["id"], r["policy_id"], 1, r["amount"], r["status"], r["paid_on"])
            for r in csv.DictReader(file)
        ]
    for p in examples:
        cur.execute(
            """INSERT INTO policies
            (id, customer_id, plan_id, start_date, end_date, premium, status, frequency)
            VALUES (%(id)s,%(customer_id)s,%(plan_id)s,%(start_date)s,
                %(start_date)s::date+364,%(premium)s,'active',%(frequency)s)
            ON CONFLICT (id) DO NOTHING""",
            p,
        )
        receipts.extend(
            (key, p["id"], n, amount, "paid", day)
            for key, n, amount, day in p["receipts"]
        )
    for p in policies + examples:
        rows = schedule(
            date.fromisoformat(p["start_date"]),
            int(p["premium"]),
            p.get("frequency", "annual"),
        )
        cur.executemany(
            """INSERT INTO installments (policy_id,number,due_date,amount)
            VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING""",
            ((p["id"], *row) for row in rows),
        )
    cur.executemany(
        """INSERT INTO payments (id,policy_id,installment_no,amount,status,paid_on)
        VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (id) DO NOTHING""",
        receipts,
    )


def history_for(conn, owner, policy_id=None, *, payment_id=None, limit=None, offset=0):
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            """
            SELECT s.name AS plan_name,t.id,t.policy_id,t.installment_no,t.amount,t.status,t.paid_on
            FROM payments t JOIN policies p ON p.id=t.policy_id
            JOIN plans s ON s.id=p.plan_id
            WHERE p.customer_id=%s AND (%s::text IS NULL OR t.id=%s) AND (%s::text IS NULL OR p.id=%s)
            AND (%s::text[] IS NULL OR p.plan_id=ANY(%s))
              AND (t.paid_on IS NULL OR t.paid_on<=%s)
            ORDER BY t.paid_on DESC NULLS LAST,t.id
        LIMIT %s OFFSET %s
        """,
            (
                owner,
                payment_id,
                payment_id,
                policy_id,
                policy_id,
                plan_ids(),
                plan_ids(),
                today(),
                limit,
                offset,
            ),
        ).fetchall()


def summarize(rows, as_of):
    first = rows[0]
    if (
        len(rows) != COUNTS[first["frequency"]]
        or sum(r["amount"] or 0 for r in rows) != first["premium"]
    ):
        raise ValueError("Incomplete installment schedule")
    items = []
    for r in rows:
        balance = r["amount"] - r["paid"]
        if balance < 0:
            raise ValueError("Payment reconciliation required")
        status = "paid" if not balance else "partial" if r["paid"] else "pending"
        items.append(
            {
                "number": r["number"],
                "due_date": r["due_date"],
                "amount": r["amount"],
                "paid": r["paid"],
                "balance": balance,
                "status": status,
                "overdue": bool(balance and r["due_date"] < as_of),
            }
        )
    remaining = [i for i in items if i["balance"]]
    upcoming = next((i for i in remaining if i["due_date"] > as_of), None)
    return {
        "policy_id": first["policy_id"],
        "plan_name": first["plan_name"],
        "frequency": first["frequency"],
        "as_of": as_of,
        "premium": first["premium"],
        "currency": "INR",
        "total_installments": len(items),
        "paid_installments": len(items) - len(remaining),
        "remaining_installments": len(remaining),
        "total_paid": sum(i["paid"] for i in items),
        "outstanding": sum(i["balance"] for i in remaining),
        "due_now": sum(i["balance"] for i in remaining if i["due_date"] <= as_of),
        "overdue": sum(i["balance"] for i in remaining if i["overdue"]),
        "next_due_date": upcoming["due_date"] if upcoming else None,
        "next_amount": upcoming["balance"] if upcoming else 0,
        "installments": items,
    }


def summaries_for(conn, owner, policy_id=None):
    as_of = today()
    with conn.cursor(row_factory=dict_row) as cur:
        rows = cur.execute(
            """
            SELECT s.name AS plan_name,p.id AS policy_id,p.premium,p.frequency,i.number,i.due_date,i.amount,
                COALESCE(sum(t.amount),0) AS paid
            FROM policies p JOIN plans s ON s.id=p.plan_id
            LEFT JOIN installments i ON p.id=i.policy_id
            LEFT JOIN payments t ON t.policy_id=i.policy_id AND t.installment_no=i.number
                AND t.status='paid' AND t.paid_on<=%s
            WHERE p.customer_id=%s AND (%s::text IS NULL OR p.id=%s)
            AND (%s::text[] IS NULL OR p.plan_id=ANY(%s))
            GROUP BY p.id,s.name,i.policy_id,i.number ORDER BY p.id,i.number
        """,
            (as_of, owner, policy_id, policy_id, plan_ids(), plan_ids()),
        ).fetchall()
    groups = {}
    for row in rows:
        groups.setdefault(row["policy_id"], []).append(row)
    return [summarize(group, as_of) for group in groups.values()]
