"""Test-only Standard Checkout. Only signed events can post receipts."""

import hashlib
import hmac
import json
from typing import Literal
from uuid import uuid4

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field

from app.api.auth import DB, AuthSettings, Owner, demo_only
from app.db.payments import COUNTS, schedule, summaries_for, today

router = APIRouter()


class Gateway(AuthSettings):
    razorpay_key_id: str = ""
    razorpay_key_secret: str = ""
    razorpay_webhook_secret: str = ""


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid")
    policy: str = ""
    installment: int | None = Field(default=None, ge=1)
    balance: int | None = Field(default=None, ge=1)
    advance: bool = False
    plan: str = ""
    frequency: Literal["annual", "half_yearly", "quarterly", "monthly"] = "annual"
    age: int = Field(default=0, ge=0, le=120)


def quote(base, age):
    return (
        base * (10 if age <= 35 else 14 if age <= 50 else 19 if age <= 60 else 25) // 10
    )


def installment_price(annual, frequency):
    rate = {"annual": 11000, "half_yearly": 5750, "quarterly": 2900, "monthly": 1000}[
        frequency
    ]
    return (annual * rate + 5500) // 11000


@router.get("/plans")
def catalog(conn: DB):
    """Public per-payment prices, calculated by the same functions as checkout."""
    plans = []
    for plan_id, name, si, base, rules in conn.execute(
        "SELECT id,name,si,base,rules FROM plans ORDER BY base,id"
    ).fetchall():
        prices = {
            age: {
                frequency: installment_price(quote(base, age), frequency)
                for frequency in COUNTS
            }
            for age in range(rules["min_age"], rules["max_age"] + 1)
        }
        plans.append(
            {
                "id": plan_id,
                "name": name,
                "si": si,
                **{
                    key: rules[key]
                    for key in (
                        "min_age",
                        "max_age",
                        "copay",
                        "room",
                        "ped",
                        "ambulance",
                        "maternity",
                    )
                },
                "prices": prices,
            }
        )
    return {"plans": plans}


def check_overlap(conn, customer, plan, day):
    # Serialize checkouts and webhook activations across distinct orders.
    conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (customer,))
    if conn.execute(
        """SELECT 1 FROM policies WHERE customer_id=%s AND plan_id=%s
        AND status='active' AND start_date<=%s::date+364 AND end_date>=%s LIMIT 1""",
        (customer, plan, day, day),
    ).fetchone():
        raise HTTPException(
            409, "You already have this plan for the selected period. View My policies."
        )


def gateway_paid(config, reference, order_id, amount, details=None):
    """Read-only status for the UI. Only the signed webhook can post a payment."""
    try:
        response = httpx.get(
            "https://api.razorpay.com/v1/orders/" + order_id,
            auth=(config.razorpay_key_id, config.razorpay_key_secret),
            timeout=5,
        )
        response.raise_for_status()
        order = response.json()
        if (
            order["id"] != order_id
            or order["receipt"] != reference
            or order["currency"] != "INR"
            or order["amount"] != amount * 100
        ):
            raise ValueError()
        if order["status"] == "paid" and order["amount_paid"] == amount * 100:
            if details is not None:
                # A missing timestamp must never hide a confirmed gateway payment.
                try:
                    payments = httpx.get(
                        f"https://api.razorpay.com/v1/orders/{order_id}/payments",
                        auth=(config.razorpay_key_id, config.razorpay_key_secret),
                        timeout=3,
                    )
                    payments.raise_for_status()
                    for payment in payments.json()["items"]:
                        if (
                            payment["status"] == "captured"
                            and payment["order_id"] == order_id
                        ):
                            details["paid_at"] = payment.get("created_at")
                            break
                except (httpx.HTTPError, ValueError, KeyError, TypeError):
                    pass
            return True
        if order["status"] in ("created", "attempted") and order["amount_paid"] == 0:
            return False
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        pass
    raise HTTPException(
        503, "Unable to check this order. Check payment status before retrying."
    )


@router.get("/me/checkout/pending", dependencies=[Depends(demo_only)])
def pending(conn: DB, customer: Owner):
    config = Gateway()
    if (
        not config.razorpay_key_id.startswith("rzp_test_")
        or not config.razorpay_key_secret
    ):
        return {"pending": []}
    rows = conn.execute(
        """SELECT c.id,c.link,c.amount,s.name,c.policy FROM checkouts c
        LEFT JOIN plans s ON s.id=c.plan
        WHERE c.customer_id=%s AND NOT c.paid AND starts_with(c.link,'order_')
        AND c.gateway_key_hash=%s""",
        (customer, hashlib.sha256(config.razorpay_key_id.encode()).digest()),
    ).fetchall()
    result = []
    for ref, order_id, amount, name, policy in rows:
        details = {"reference": ref}
        if gateway_paid(config, ref, order_id, amount, details):
            result.append({**details, "plan": name, "policy": policy, "amount": amount})
    return {"pending": result}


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
    if body.policy:
        if body.frequency != "annual":
            raise HTTPException(
                422, "Existing billing schedules cannot be changed at checkout."
            )
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (customer,))
        name = conn.execute(
            "SELECT s.name FROM policies p JOIN plans s ON s.id=p.plan_id WHERE p.id=%s AND p.customer_id=%s FOR UPDATE OF p",
            (body.policy, customer),
        ).fetchone()
        rows = summaries_for(conn, customer, body.policy)
        item = (
            next((i for i in rows[0]["installments"] if i["balance"]), None)
            if rows
            else None
        )
        if not item:
            raise HTTPException(409, "No open installment found.")
        number, amount = item["number"], item["balance"]
        if (number, amount) != (body.installment, body.balance):
            raise HTTPException(
                409, "This schedule changed. Refresh and review the next installment."
            )
        if item["due_date"] > today() and not body.advance:
            raise HTTPException(409, "Confirm the early payment before continuing.")
        description = f"{name[0]} · Installment {number}"
    else:
        plan = conn.execute(
            "SELECT base,rules,name FROM plans WHERE id=%s", (body.plan,)
        ).fetchone()
        if not plan or not plan[1]["min_age"] <= body.age <= plan[1]["max_age"]:
            raise HTTPException(422, "Check your age and plan.")
        check_overlap(conn, customer, body.plan, today())
        number, amount = 1, installment_price(quote(plan[0], body.age), body.frequency)
        label = body.frequency.replace("_", "-")
        description = f"{plan[2]} · {label} premium (1/{COUNTS[body.frequency]})"

    def options(receipt, order_id):
        return {
            "key": config.razorpay_key_id,
            "order_id": order_id,
            "receipt": receipt,
            "amount": amount * 100,
            "currency": "INR",
            "description": description,
        }

    # The gateway identifier column holds both legacy plink_ and new order_ IDs.
    key_hash = hashlib.sha256(config.razorpay_key_id.encode()).digest()
    orders = conn.execute(
        """SELECT id,amount,link,frequency FROM checkouts WHERE customer_id=%s AND policy=%s AND plan=%s
        AND installment=%s AND gateway_key_hash=%s AND paid=false AND starts_with(link, 'order_')""",
        (customer, body.policy, body.plan, number, key_hash),
    ).fetchall()
    previous = None
    for ref, cost, order_id, frequency in orders:
        if gateway_paid(config, ref, order_id, cost):
            raise HTTPException(
                409,
                "Razorpay already received this payment. We are updating your account. Do not pay again.",
            )
        if cost == amount and frequency == body.frequency:
            previous = options(ref, order_id)
    if previous:
        return previous
    try:
        result = httpx.post(
            "https://api.razorpay.com/v1/orders",
            auth=(config.razorpay_key_id, config.razorpay_key_secret),
            timeout=10,
            json={
                "amount": amount * 100,
                "currency": "INR",
                "receipt": reference,
            },
        )
        result.raise_for_status()
        order = result.json()
        if not (
            order["id"].startswith("order_")
            and order["amount"] == amount * 100
            and order["currency"] == "INR"
            and order["receipt"] == reference
        ):
            raise ValueError("Mismatched order")
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        raise HTTPException(502, "Could not create checkout. Try again.") from None
    conn.execute(
        """INSERT INTO checkouts (id,customer_id,policy,plan,installment,amount,link,url,gateway_key_hash,frequency)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
        (
            reference,
            customer,
            body.policy,
            body.plan,
            number,
            amount,
            order["id"],
            "",
            key_hash,
            body.frequency,
        ),
    )
    return options(reference, order["id"])


class Confirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    receipt: str = Field(pattern=r"^[0-9a-f]{32}$")
    razorpay_order_id: str = Field(pattern=r"^order_[a-zA-Z0-9]+$", max_length=80)
    razorpay_payment_id: str = Field(pattern=r"^pay_[a-zA-Z0-9]+$", max_length=80)
    razorpay_signature: str = Field(pattern=r"^[0-9a-f]{64}$")


@router.post("/me/checkout/verify", dependencies=[Depends(demo_only)])
def verify_checkout(body: Confirmation, conn: DB, customer: Owner):
    config = Gateway()
    row = conn.execute(
        "SELECT link,paid FROM checkouts WHERE id=%s AND customer_id=%s AND gateway_key_hash=%s",
        (
            body.receipt,
            customer,
            hashlib.sha256(config.razorpay_key_id.encode()).digest(),
        ),
    ).fetchone()
    if not row or not config.razorpay_key_secret or row[0] != body.razorpay_order_id:
        raise HTTPException(404, "Order not found.")
    expected = hmac.new(
        config.razorpay_key_secret.encode(),
        f"{row[0]}|{body.razorpay_payment_id}".encode(),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(expected, body.razorpay_signature):
        raise HTTPException(403, "Payment signature did not match.")
    # Browser proof alone must never post a receipt.
    return {"paid": row[1]}


@router.post("/webhooks/razorpay")
async def webhook(request: Request, conn: DB):
    secret = Gateway().razorpay_webhook_secret
    raw = await request.body()
    if not secret or not hmac.compare_digest(
        hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest(),
        request.headers.get("x-razorpay-signature", ""),
    ):
        raise HTTPException(403, "Invalid signature.")
    try:
        event = json.loads(raw)
        if event["event"] == "payment.captured":
            payment = event["payload"]["payment"]["entity"]
            gateway_id = payment.get("order_id")
            if not gateway_id or not gateway_id.startswith("order_"):
                return {"ignored": True}
            valid = payment["status"] == "captured" and payment["captured"] is True
            currency, amount = payment["currency"], payment["amount"]
            reference = None
        elif event["event"] == "payment_link.paid":
            link = event["payload"]["payment_link"]["entity"]
            gateway_id = link["id"]
            reference = link["reference_id"]
            valid = gateway_id.startswith("plink_") and link["status"] == "paid"
            currency, amount = link["currency"], link["amount_paid"]
        else:
            return {"ignored": True}
    except (KeyError, TypeError, ValueError, AttributeError):
        raise HTTPException(400, "Invalid webhook payload.") from None
    with conn.cursor(row_factory=dict_row) as cur:
        row = cur.execute(
            "SELECT * FROM checkouts WHERE link=%s FOR UPDATE", (gateway_id,)
        ).fetchone()
    if (
        not row
        or not valid
        or (reference is not None and row["id"] != reference)
        or currency != "INR"
        or amount != row["amount"] * 100
    ):
        raise HTTPException(409, "Unmatched checkout.")
    if row["paid"]:
        return {"ok": True}
    day = today()
    policy = row["policy"] or "POL" + row["id"]
    if row["plan"]:
        check_overlap(conn, row["customer_id"], row["plan"], day)
        frequency = row["frequency"]
        total = row["amount"] * COUNTS[frequency]
        conn.execute(
            """INSERT INTO policies(id,customer_id,plan_id,start_date,end_date,premium,status,frequency)
            VALUES (%s,%s,%s,%s,%s::date+364,%s,'active',%s)""",
            (policy, row["customer_id"], row["plan"], day, day, total, frequency),
        )
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO installments(policy_id,number,due_date,amount) VALUES (%s,%s,%s,%s)",
                ((policy, *item) for item in schedule(day, total, frequency)),
            )
    else:
        conn.execute("SELECT id FROM policies WHERE id=%s FOR UPDATE", (policy,))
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
