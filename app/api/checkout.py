"""Test-only hosted checkout. Only signed events can post receipts."""

import hashlib
import hmac
import json
from uuid import uuid4
import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field
from app.api.auth import DB, Owner, AuthSettings, demo_only
from app.db.payments import summaries_for, today

router = APIRouter()


class Gateway(AuthSettings):
    razorpay_key_id: str = ""
    razorpay_key_secret: str = ""
    razorpay_webhook_secret: str = ""


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid")
    policy: str = ""
    plan: str = ""
    age: int = Field(default=0, ge=0, le=120)


def quote(base, age):
    return (
        base * (10 if age <= 35 else 14 if age <= 50 else 19 if age <= 60 else 25) // 10
    )


@router.post("/me/checkout", dependencies=[Depends(demo_only)])
def checkout(body: Order, conn: DB, customer: Owner):
    config = Gateway()
    if not (
        config.razorpay_key_id.startswith("rzp_test_")
        and config.razorpay_key_secret
        and config.razorpay_webhook_secret
    ):
        raise HTTPException(
            503, "Razorpay test checkout is not configured. No payment was taken."
        )
    if bool(body.plan) == bool(body.policy):
        raise HTTPException(422, "Choose a plan or an installment.")
    reference = uuid4().hex
    conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (customer,))
    if body.policy:
        rows = summaries_for(conn, customer, body.policy)
        item = (
            next((i for i in rows[0]["installments"] if i["balance"]), None)
            if rows
            else None
        )
        if not item:
            raise HTTPException(409, "No open installment found.")
        number, amount = item["number"], item["balance"]
    else:
        plan = conn.execute(
            "SELECT base,rules FROM plans WHERE id=%s", (body.plan,)
        ).fetchone()
        if not plan or not plan[1]["min_age"] <= body.age <= plan[1]["max_age"]:
            raise HTTPException(422, "Check your age and plan.")
        number, amount = 1, quote(plan[0], body.age)
    previous = conn.execute(
        """SELECT url,amount FROM checkouts WHERE customer_id=%s AND policy=%s AND plan=%s
        AND installment=%s AND paid=false""",
        (customer, body.policy, body.plan, number),
    ).fetchone()
    if previous:
        if previous[1] != amount:
            raise HTTPException(409, "An earlier checkout is pending. Contact support.")
        return {"url": previous[0]}
    try:
        result = httpx.post(
            "https://api.razorpay.com/v1/payment_links",
            auth=(config.razorpay_key_id, config.razorpay_key_secret),
            timeout=10,
            json={
                "amount": amount * 100,
                "currency": "INR",
                "reference_id": reference,
                "description": "SurakshaSetu test premium",
            },
        )
        result.raise_for_status()
        link = result.json()
    except (httpx.HTTPError, ValueError):
        raise HTTPException(502, "Could not create checkout. Try again.") from None
    conn.execute(
        """INSERT INTO checkouts (id,customer_id,policy,plan,installment,amount,link,url)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
        (
            reference,
            customer,
            body.policy,
            body.plan,
            number,
            amount,
            link["id"],
            link["short_url"],
        ),
    )
    return {"url": link["short_url"]}


@router.post("/webhooks/razorpay")
async def webhook(request: Request, conn: DB):
    secret = Gateway().razorpay_webhook_secret
    raw = await request.body()
    if not secret or not hmac.compare_digest(
        hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest(),
        request.headers.get("x-razorpay-signature", ""),
    ):
        raise HTTPException(403, "Invalid signature.")
    event = json.loads(raw)
    if event.get("event") != "payment_link.paid":
        return {"ignored": True}
    link = event["payload"]["payment_link"]["entity"]
    with conn.cursor(row_factory=dict_row) as cur:
        row = cur.execute(
            "SELECT * FROM checkouts WHERE id=%s AND link=%s FOR UPDATE",
            (link["reference_id"], link["id"]),
        ).fetchone()
    if (
        not row
        or link["status"] != "paid"
        or link["currency"] != "INR"
        or link["amount_paid"] != row["amount"] * 100
    ):
        raise HTTPException(409, "Unmatched checkout.")
    if row["paid"]:
        return {"ok": True}
    day = today()
    policy = row["policy"] or "POL" + row["id"]
    if row["plan"]:
        conn.execute(
            """INSERT INTO policies(id,customer_id,plan_id,start_date,end_date,premium,status)
            VALUES (%s,%s,%s,%s,%s::date+364,%s,'active')""",
            (policy, row["customer_id"], row["plan"], day, day, row["amount"]),
        )
        conn.execute(
            "INSERT INTO installments VALUES (%s,1,%s,%s)", (policy, day, row["amount"])
        )
    else:
        summary = summaries_for(conn, row["customer_id"], policy)
        if (
            not summary
            or summary[0]["installments"][row["installment"] - 1]["balance"]
            != row["amount"]
        ):
            raise HTTPException(409, "Payment requires reconciliation.")
    conn.execute(
        """INSERT INTO payments(id,policy_id,installment_no,amount,status,paid_on)
        VALUES (%s,%s,%s,%s,'paid',%s)""",
        (row["id"], policy, row["installment"], row["amount"], day),
    )
    conn.execute("UPDATE checkouts SET paid=true WHERE id=%s", (row["id"],))
    return {"ok": True}
