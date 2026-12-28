"""Read-only gateway observations. Only signed webhook processing can credit a policy."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from psycopg.rows import dict_row

from app.api import auth
from app.db.customers import open_ticket

_workers = ThreadPoolExecutor(max_workers=6, thread_name_prefix="gateway-status")


def short_owner(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(auth.bearer)],
):
    # Release the authentication connection before any network call.
    with auth.connect() as conn:
        return auth.owner(conn, credentials)


Customer = Annotated[str, Depends(short_owner)]


def key_hash(config):
    return hashlib.sha256(config.razorpay_key_id.encode()).digest()


# Expiry only retires an unpaid checkout from interactive lookup/reuse.
# Its order ID remains addressable forever for delayed signed captures.
OPEN = """NOT c.paid AND starts_with(c.link,'order_')
          AND NOT EXISTS (SELECT 1 FROM payment_captures g WHERE g.checkout_id=c.id)"""
RECENT = """(c.created_at>now()-interval '24 hours'
             OR c.reported_at>now()-interval '24 hours' OR c.received_at IS NOT NULL)"""


def probe(config, rows, lookup):
    """Bound parallelism across all callers and isolate unavailable orders."""

    def one(row):
        details = {}
        try:
            paid = lookup(config, row["id"], row["link"], row["amount"], details)
        except (HTTPException, TimeoutError):
            return row["id"], None, None
        timestamp = details.get("paid_at")
        if type(timestamp) is not int or not 0 < timestamp < 10000000000:
            timestamp = None
        return row["id"], paid, timestamp

    leases = {r["id"]: r.get("probe_until") for r in rows}
    result = list(_workers.map(one, rows))
    if result:
        with auth.connect() as conn, conn.cursor() as cur:
            cur.executemany(
                """UPDATE checkouts SET checked_at=clock_timestamp(),lookup_failed=%s,
                received_at=CASE WHEN %s THEN COALESCE(received_at,to_timestamp(%s),clock_timestamp())
                            ELSE received_at END
                ,probe_until=CASE WHEN %s::timestamptz IS NULL THEN probe_until ELSE NULL END
                WHERE id=%s AND NOT paid AND (%s::timestamptz IS NULL OR probe_until=%s)""",
                [
                    (
                        paid is None,
                        paid,
                        timestamp,
                        leases[ref],
                        ref,
                        leases[ref],
                        leases[ref],
                    )
                    for ref, paid, timestamp in sorted(result)
                ],
            )
    return result


def escalate(conn, customer=None):
    rows = conn.execute(
        f"""SELECT c.id,c.customer_id FROM checkouts c
        WHERE {OPEN} AND c.received_at < now()-interval '10 minutes'
        AND c.recovery_ticket IS NULL AND (%s::text IS NULL OR c.customer_id=%s)
        ORDER BY c.received_at LIMIT 50 FOR UPDATE SKIP LOCKED""",
        (customer, customer),
    ).fetchall()
    for ref, owner in rows:
        ticket = open_ticket(
            conn,
            owner,
            "Payment confirmation",
            ref,
            "Gateway payment received without a signed confirmation. Check event delivery and request replay.",
        )
        conn.execute(
            "UPDATE checkouts SET recovery_ticket=%s WHERE id=%s", (ticket["id"], ref)
        )


def reconcile(config, lookup, customer=None):
    interactive = customer is not None
    if config.configured:
        # A final sweep includes abandoned orders that expired before their first check.
        scope = (
            f"""c.customer_id=%s AND {RECENT}
                   AND (c.checked_at IS NULL OR c.checked_at < now()-interval '15 seconds'
                        OR c.lookup_failed OR c.reported_at>c.checked_at)"""
            if interactive
            else """
                   (c.checked_at IS NULL OR c.checked_at < now()-interval '5 minutes')
                   AND (c.checked_at IS NULL OR c.checked_at<c.created_at+interval '24 hours'
                        OR c.reported_at>c.checked_at)"""
        )
        args = (key_hash(config), customer) if interactive else (key_hash(config),)
        with auth.connect() as conn, conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(
                f"""WITH batch AS (
                SELECT c.id FROM checkouts c
                WHERE {OPEN} AND c.gateway_key_hash=%s AND c.received_at IS NULL AND {scope}
                  AND (c.probe_until IS NULL OR c.probe_until<clock_timestamp())
                ORDER BY c.reported_at DESC NULLS LAST,c.checked_at NULLS FIRST,c.created_at DESC
                LIMIT 12 FOR UPDATE OF c SKIP LOCKED)
                UPDATE checkouts AS target SET probe_until=clock_timestamp()+interval '2 minutes'
                FROM batch WHERE target.id=batch.id
                RETURNING target.id,target.link,target.amount,target.probe_until""",
                args,
            ).fetchall()
        probe(config, rows, lookup)
    with auth.connect() as conn:
        escalate(conn, customer)
        if not interactive:
            return
        unavailable = [
            r[0]
            for r in conn.execute(
                f"""SELECT c.id FROM checkouts c
            WHERE {OPEN} AND {RECENT} AND c.customer_id=%s AND c.gateway_key_hash=%s
            AND c.received_at IS NULL AND c.lookup_failed""",
                (customer, key_hash(config)),
            ).fetchall()
        ]
        with conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(
                f"""SELECT c.id AS reference,c.amount,s.name AS plan,c.policy,
                EXTRACT(epoch FROM c.received_at)::bigint AS paid_at,c.recovery_ticket AS ticket
                FROM checkouts c LEFT JOIN plans s ON s.id=c.plan
                WHERE {OPEN} AND c.customer_id=%s AND c.received_at IS NOT NULL
                ORDER BY c.received_at DESC""",
                (customer,),
            ).fetchall()
        return {
            "pending": rows,
            **({"unavailable": unavailable} if unavailable else {}),
        }
