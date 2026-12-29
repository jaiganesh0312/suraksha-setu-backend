"""Standard Checkout. Only signed events can post receipts."""

import hashlib
import hmac
import json
from typing import Literal
from uuid import uuid4

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from app.api import auth
from app.api.auth import DB, AuthSettings, Owner, accounts_only
from app.api.body_limit import bounded
from app.api.reconciliation import OPEN, RECENT, Customer, key_hash, probe, reconcile
from app.db.customers import open_ticket
from app.db.payments import COUNTS, schedule, summaries_for, today
from app.db.plan_scope import plan_ids
from app.rag import documents
from app.resources import gateway_client

router = APIRouter()


class Gateway(AuthSettings):
    razorpay_live_enabled: bool = False
    razorpay_key_id: str = ""
    razorpay_key_secret: str = ""
    razorpay_webhook_secret: str = ""

    @property
    def configured(self):
        if self.razorpay_live_enabled and self.deployment_environment != "production":
            return False
        prefix = "rzp_live_" if self.razorpay_live_enabled else "rzp_test_"
        return bool(
            self.accounts_enabled
            and self.razorpay_key_id.startswith(prefix)
            and self.razorpay_key_secret
            and self.razorpay_webhook_secret
        )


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
        "SELECT id,name,si,base,rules FROM plans "
        "WHERE COALESCE((rules->>'hidden')::boolean, false) = false "
        "AND (%s::text[] IS NULL OR id=ANY(%s)) ORDER BY base,id",
        (plan_ids(), plan_ids()),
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


def overlapping_plans(conn, customer, day):
    return {
        row[0]
        for row in conn.execute(
            """SELECT plan_id FROM policies WHERE customer_id=%s
            AND status='active' AND start_date<=%s::date+364 AND end_date>=%s
            AND (%s::text[] IS NULL OR plan_id=ANY(%s))""",
            (customer, day, day, plan_ids(), plan_ids()),
        ).fetchall()
    }


def check_overlap(conn, customer, plan, day):
    # Serialize checkouts and webhook activations across distinct orders.
    conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (customer,))
    if plan in overlapping_plans(conn, customer, day):
        raise HTTPException(
            409, "You already have this plan for the selected period. View My policies."
        )


def gateway_paid(config, reference, order_id, amount, details=None):
    """Read-only status for the UI. Only the signed webhook can post a payment."""
    try:
        response = gateway_client().get(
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
                    payments = gateway_client().get(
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


@router.get("/me/checkout/pending", dependencies=[Depends(accounts_only)])
def pending(customer: Customer):
    return reconcile(Gateway(), gateway_paid, customer)


def snapshot(conn, customer, body, config):
    conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (customer,))
    version = None
    if body.policy:
        if body.frequency != "annual":
            raise HTTPException(
                422, "Existing billing schedules cannot be changed at checkout."
            )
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
            "SELECT base,rules,name FROM plans WHERE id=%s "
            "AND COALESCE((rules->>'hidden')::boolean, false) = false",
            (body.plan,),
        ).fetchone()
        if not plan or not plan[1]["min_age"] <= body.age <= plan[1]["max_age"]:
            raise HTTPException(422, "Check your age and plan.")
        version = documents.wording_version(body.plan, plan[2])
        if not version:
            raise HTTPException(409, "Plan wording unavailable. Refresh the catalog.")
        check_overlap(conn, customer, body.plan, today())
        number, amount = 1, installment_price(quote(plan[0], body.age), body.frequency)
        label = body.frequency.replace("_", "-")
        description = f"{plan[2]} · {label} premium (1/{COUNTS[body.frequency]})"

    with conn.cursor(row_factory=dict_row) as cur:
        orders = cur.execute(
            f"""SELECT c.id,c.link,c.amount,c.frequency,c.received_at,c.wording_version FROM checkouts c
          WHERE {OPEN} AND {RECENT} AND c.customer_id=%s AND c.policy=%s AND c.plan=%s
          AND c.installment=%s AND (c.gateway_key_hash=%s OR c.received_at IS NOT NULL) ORDER BY c.id""",
            (customer, body.policy, body.plan, number, key_hash(config)),
        ).fetchall()
    allocating = conn.execute(
        """SELECT 1 FROM checkouts c JOIN payment_captures g ON g.checkout_id=c.id
        WHERE c.customer_id=%s AND c.policy=%s AND c.plan=%s AND c.installment=%s AND g.status='received'""",
        (customer, body.policy, body.plan, number),
    ).fetchone()
    if allocating or any(o["received_at"] for o in orders):
        raise HTTPException(
            409, "Payment received. Check payment history before trying again."
        )
    return number, amount, description, orders, version


@router.post("/me/checkout", dependencies=[Depends(accounts_only)])
def checkout(body: Order, customer: Customer):
    config = Gateway()
    if not config.configured:
        raise HTTPException(
            503, "Razorpay checkout is not configured. No payment was taken."
        )
    if bool(body.plan) == bool(body.policy):
        raise HTTPException(422, "Choose a plan or an installment.")
    reference = uuid4().hex
    with auth.connect() as conn:
        before = snapshot(conn, customer, body, config)
    number, amount, description, orders, version = before

    def options(receipt, order_id):
        return {
            "key": config.razorpay_key_id,
            "order_id": order_id,
            "receipt": receipt,
            "amount": amount * 100,
            "currency": "INR",
            "description": description,
        }

    results = probe(config, orders, gateway_paid)
    if any(paid for _, paid, _ in results):
        raise HTTPException(
            409, "Payment received. Check payment history before trying again."
        )
    if any(paid is None for _, paid, _ in results):
        raise HTTPException(
            503,
            "We could not confirm the previous order for this payment. Check its status before retrying.",
        )
    previous = next(
        (
            o
            for o in orders
            if o["amount"] == amount
            and o["frequency"] == body.frequency
            and o["wording_version"] == version
        ),
        None,
    )
    new_id = None if previous else create_order(config, amount, reference)
    # Compare again under the customer lock. A webhook or competing checkout
    # may have completed while the gateway was responding.
    with auth.connect() as conn:
        if snapshot(conn, customer, body, config) != before:
            raise HTTPException(
                409, "Your payment details changed. Refresh before continuing."
            )
        if previous:
            return options(previous["id"], previous["link"])
        conn.execute(
            """INSERT INTO checkouts (id,customer_id,policy,plan,installment,amount,link,url,gateway_key_hash,frequency,wording_version)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (
                reference,
                customer,
                body.policy,
                body.plan,
                number,
                amount,
                new_id,
                "",
                key_hash(config),
                body.frequency,
                version,
            ),
        )
    return options(reference, new_id)


def create_order(config, amount, reference):
    try:
        result = gateway_client().post(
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
    return order["id"]


class Confirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    receipt: str = Field(pattern=r"^[0-9a-f]{32}$")
    razorpay_order_id: str = Field(pattern=r"^order_[a-zA-Z0-9]+$", max_length=80)
    razorpay_payment_id: str = Field(pattern=r"^pay_[a-zA-Z0-9]+$", max_length=80)
    razorpay_signature: str = Field(pattern=r"^[0-9a-f]{64}$")


@router.post("/me/checkout/verify", dependencies=[Depends(accounts_only)])
def verify_checkout(body: Confirmation, conn: DB, customer: Owner):
    config = Gateway()
    if not config.configured:
        raise HTTPException(503, "Checkout unavailable.")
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
    # A proof prioritizes a status lookup but cannot apply money.
    review = conn.execute(
        "SELECT ticket_id FROM payment_captures WHERE checkout_id=%s AND payment_id=%s AND status='review'",
        (body.receipt, body.razorpay_payment_id),
    ).fetchone()
    if review:
        return {"paid": False, "review": True, "ticket": review[0]}
    if not row[1]:
        conn.execute(
            "UPDATE checkouts SET reported_at=coalesce(reported_at,now()) WHERE id=%s",
            (body.receipt,),
        )
    return {"paid": row[1]}


@router.post("/webhooks/razorpay")
async def webhook(request: Request):
    raw = await bounded(request, 1024 * 1024)
    return await run_in_threadpool(
        process_webhook, raw, request.headers.get("x-razorpay-signature", "")
    )


def process_webhook(raw, signature):
    config = Gateway()
    if config.deployment_environment == "production" and not config.configured:
        raise HTTPException(503, "Checkout unavailable.")
    secret = config.razorpay_webhook_secret
    if not secret or not hmac.compare_digest(
        hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest(), signature
    ):
        raise HTTPException(403, "Invalid signature.")
    try:
        event = json.loads(raw)
        reference = None
        method = None
        if event["event"] in ("payment.captured", "order.paid"):
            payment = event["payload"]["payment"]["entity"]
            gateway_id = payment.get("order_id")
            if not gateway_id or not gateway_id.startswith("order_"):
                return {"ignored": True}
            valid = payment["status"] == "captured" and payment["captured"] is True
            currency, amount = payment["currency"], payment["amount"]
            payment_id = payment["id"]
            value = payment.get("method")
            if isinstance(value, str) and value in {
                "upi",
                "card",
                "netbanking",
                "wallet",
                "emi",
                "paylater",
                "bank_transfer",
                "cardless_emi",
            }:
                method = value.replace("_", " ").upper()
        elif event["event"] == "payment_link.paid":
            link = event["payload"]["payment_link"]["entity"]
            gateway_id, reference = link["id"], link["reference_id"]
            valid = gateway_id.startswith("plink_") and link["status"] == "paid"
            currency, amount = link["currency"], link["amount_paid"]
            payment_id = gateway_id
        else:
            return {"ignored": True}
        if (
            not valid
            or not isinstance(payment_id, str)
            or not payment_id
            or not isinstance(currency, str)
            or type(amount) is not int
            or amount <= 0
        ):
            raise ValueError()
    except (KeyError, TypeError, ValueError, AttributeError):
        raise HTTPException(400, "Invalid webhook payload.") from None
    # Commit the signed receipt before trying to allocate it. A retry can resume
    # after a crash without creating a second receipt or policy.
    with auth.connect() as conn:
        match = conn.execute(
            "SELECT id FROM checkouts WHERE link=%s AND (%s OR gateway_key_hash=%s)",
            (
                gateway_id,
                config.deployment_environment != "production",
                key_hash(config),
            ),
        ).fetchone()
        ref = match[0] if match and reference in (None, match[0]) else None
        conn.execute(
            """INSERT INTO payment_captures(payment_id,checkout_id,gateway_order,amount_minor,currency,status,reason,method)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(payment_id) DO NOTHING""",
            (
                payment_id,
                ref,
                gateway_id,
                amount,
                currency,
                "received" if ref else "review",
                None if ref else "Unknown checkout",
                method,
            ),
        )
        stored = conn.execute(
            "SELECT gateway_order,amount_minor,currency FROM payment_captures WHERE payment_id=%s",
            (payment_id,),
        ).fetchone()
        if stored != (gateway_id, amount, currency):
            raise HTTPException(409, "Conflicting payment identity.")
    return allocate(payment_id)


def allocate(payment_id):
    with auth.connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        capture = cur.execute(
            "SELECT * FROM payment_captures WHERE payment_id=%s FOR UPDATE",
            (payment_id,),
        ).fetchone()
        if capture["status"] != "received":
            return {"ok": True, "status": capture["status"]}
        row = cur.execute(
            "SELECT * FROM checkouts WHERE id=%s FOR UPDATE", (capture["checkout_id"],)
        ).fetchone()
        reason = None
        if (
            capture["currency"] != "INR"
            or capture["amount_minor"] != row["amount"] * 100
        ):
            reason = "Amount or currency differs from checkout"
        elif row["paid"]:
            if conn.execute(
                "SELECT 1 FROM payment_captures WHERE checkout_id=%s AND status='applied'",
                (row["id"],),
            ).fetchone():
                reason = "Order already credited"
            # A replay of a pre-migration payment already posted to this order.
        else:
            try:
                with conn.transaction():
                    apply_payment(conn, row)
            except HTTPException as exc:
                if exc.status_code != 409:
                    raise
                reason = (
                    "Overlapping coverage"
                    if row["plan"]
                    else "Installment balance changed"
                )
            except ValueError:
                reason = "Schedule requires review"
        ticket = None
        if reason:
            ticket = open_ticket(
                conn,
                row["customer_id"],
                "Payment review",
                row["id"],
                reason + " · " + payment_id,
            )["id"]
        if row["recovery_ticket"]:
            conn.execute(
                "UPDATE tickets SET status='closed' WHERE id=%s",
                (row["recovery_ticket"],),
            )
        status = "review" if reason else "applied"
        conn.execute(
            "UPDATE payment_captures SET status=%s,reason=%s,ticket_id=%s WHERE payment_id=%s",
            (status, reason, ticket, payment_id),
        )
        return {"ok": True, "status": status}


def apply_payment(conn, row):
    day = today()
    policy = row["policy"] or "POL" + uuid4().hex
    if row["plan"]:
        check_overlap(conn, row["customer_id"], row["plan"], day)
        frequency = row["frequency"]
        total = row["amount"] * COUNTS[frequency]
        conn.execute(
            """INSERT INTO policies(id,customer_id,plan_id,start_date,end_date,premium,status,frequency,wording_version)
            VALUES (%s,%s,%s,%s,%s::date+364,%s,'active',%s,%s)""",
            (
                policy,
                row["customer_id"],
                row["plan"],
                day,
                day,
                total,
                frequency,
                row["wording_version"] or "unverified",
            ),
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
            or not 1 <= row["installment"] <= len(summary[0]["installments"])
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


def recover():
    # Retry durable, signed captures interrupted between receipt and allocation.
    # An API observation can only escalate a missing event, never activate cover.
    config = Gateway()
    if not config.accounts_enabled or not config.razorpay_webhook_secret:
        return
    with auth.connect() as conn:
        rows = conn.execute("""SELECT payment_id FROM payment_captures
            WHERE status='received' ORDER BY received_at LIMIT 50""").fetchall()
    for (payment_id,) in rows:
        allocate(payment_id)
    reconcile(config, gateway_paid)
