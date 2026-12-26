"""Local demo login. The mock inbox is only accessible via the database CLI."""

import hashlib
import secrets
from typing import Annotated, Literal
from uuid import uuid4

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.db.customers import claims_for, open_ticket, policies_for
from app.db.payments import history_for, summaries_for
from app.db.policies import connect


class AuthSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    mock_auth_enabled: bool = False
    deployment_environment: str = "development"

    @property
    def demo_enabled(self):
        return self.mock_auth_enabled and self.deployment_environment in (
            "development",
            "test",
        )


class Phone(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    phone: str = Field(pattern=r"^000[0-9]{7}$", max_length=10)


class Verification(Phone):
    code: str = Field(pattern=r"^[0-9]{6}$", max_length=6)


def demo_only(request: Request):
    settings = AuthSettings()
    if not settings.demo_enabled:
        raise HTTPException(404, "Demo login is disabled.")
    if request.query_params:
        raise HTTPException(422, "Query parameters are not accepted.")


router = APIRouter(dependencies=[Depends(demo_only)])
bearer = HTTPBearer(auto_error=False)


def database():
    try:
        with connect() as conn:
            yield conn
    except psycopg.Error:
        raise HTTPException(503, "Customer service unavailable.") from None


DB = Annotated[psycopg.Connection, Depends(database, scope="function")]


@router.post("/auth/otp", status_code=202)
def issue(body: Phone, conn: DB):
    conn.execute(
        "DELETE FROM mock_inbox WHERE issued_at <= clock_timestamp() - interval '5 minutes'"
    )
    conn.execute("DELETE FROM customer_sessions WHERE expires_at <= clock_timestamp()")
    code = f"{secrets.randbelow(1000000):06d}"
    row = conn.execute(
        """
        INSERT INTO mock_inbox (phone,code,attempts) VALUES (%s,%s,5)
        ON CONFLICT (phone) DO UPDATE SET code=excluded.code, attempts=5,
            issued_at=clock_timestamp()
        WHERE mock_inbox.issued_at <= clock_timestamp() - interval '60 seconds'
        RETURNING phone
    """,
        (body.phone, code),
    ).fetchone()
    if not row:
        raise HTTPException(429, "Wait before requesting another code.")
    return {"expires_in": 300}


def digest(token):
    return hashlib.sha256(token.encode()).digest()


class Access(Verification):
    mode: str = Field(pattern="^(register|login)$")
    name: str = Field(default="", max_length=80)


@router.post("/auth/verify")
def verify(body: Verification, conn: DB, response: Response):
    return authenticate(body, conn, response)


@router.post("/auth/access")
def access(body: Access, conn: DB, response: Response):
    if body.mode == "register" and not body.name.strip():
        raise HTTPException(422, "Enter your name.")
    return authenticate(body, conn, response)


def authenticate(body, conn, response):
    # Lock the challenge until consumption and session creation commit together.
    row = conn.execute(
        """
        SELECT code FROM mock_inbox WHERE phone=%s AND attempts>0
          AND issued_at > clock_timestamp() - interval '5 minutes' FOR UPDATE
    """,
        (body.phone,),
    ).fetchone()
    if not row or not secrets.compare_digest(row[0], body.code):
        if row:
            conn.execute(
                "UPDATE mock_inbox SET attempts=attempts-1 WHERE phone=%s",
                (body.phone,),
            )
        # Returning normally commits the failed attempt.
        response.status_code = 401
        return {"detail": "Invalid or expired code."}
    if isinstance(body, Access):
        exists = conn.execute(
            "SELECT 1 FROM customers WHERE phone=%s", (body.phone,)
        ).fetchone()
        if bool(exists) != (body.mode == "login"):
            response.status_code = 409
            return {
                "detail": "Account exists. Sign in with this code."
                if exists
                else "Register with this code first."
            }
    conn.execute(
        "UPDATE mock_inbox SET attempts=0, code='' WHERE phone=%s", (body.phone,)
    )
    conn.execute(
        """INSERT INTO customers (id,phone,name) VALUES (%s,%s,%s)
        ON CONFLICT (phone) DO NOTHING""",
        (
            str(uuid4()),
            body.phone,
            body.name.strip() if isinstance(body, Access) else None,
        ),
    )
    token = secrets.token_urlsafe(32)
    conn.execute(
        """INSERT INTO customer_sessions (digest,customer_id,expires_at)
        SELECT %s,id,clock_timestamp()+interval '1 hour' FROM customers WHERE phone=%s""",
        (digest(token), body.phone),
    )
    return {"access_token": token, "token_type": "bearer", "expires_in": 3600}


def owner(
    conn: DB,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
):
    if credentials:
        row = conn.execute(
            """SELECT customer_id FROM customer_sessions
            WHERE digest=%s AND expires_at>clock_timestamp()""",
            (digest(credentials.credentials),),
        ).fetchone()
        if row:
            return row[0]
    raise HTTPException(401, "Sign in again.", headers={"WWW-Authenticate": "Bearer"})


Owner = Annotated[str, Depends(owner)]


@router.get("/me/policy")
def my_policy(conn: DB, customer: Owner):
    return {"policies": policies_for(conn, customer)}


@router.get("/me/claims")
def my_claims(conn: DB, customer: Owner):
    return {"claims": claims_for(conn, customer)}


@router.get("/me/payments/summary")
def payment_summary(conn: DB, customer: Owner):
    try:
        return {"summaries": summaries_for(conn, customer)}
    except ValueError:
        raise HTTPException(503, "Payment summary unavailable.") from None


@router.get("/me/payments/history")
def payment_history(conn: DB, customer: Owner):
    from psycopg.rows import dict_row

    with conn.cursor(row_factory=dict_row) as cur:
        reviews = cur.execute(
            """SELECT c.id AS reference, g.payment_id, g.amount_minor,
            g.currency,g.received_at,g.status,g.reason,g.ticket_id,c.policy,s.name AS plan
            FROM payment_captures g JOIN checkouts c ON c.id=g.checkout_id
            LEFT JOIN plans s ON s.id=c.plan
            WHERE c.customer_id=%s AND g.status IN ('review','refunded')
            ORDER BY g.received_at DESC""",
            (customer,),
        ).fetchall()
    return {"payments": history_for(conn, customer), "reviews": reviews}


@router.get("/me/profile")
def profile(conn: DB, customer: Owner):
    from psycopg.rows import dict_row

    with conn.cursor(row_factory=dict_row) as cur:
        member = cur.execute(
            "SELECT name,phone,city,email FROM customers WHERE id=%s", (customer,)
        ).fetchone()
        tickets = cur.execute(
            "SELECT id,summary,status,created_at,topic,reference,description FROM tickets WHERE customer_id=%s ORDER BY created_at DESC",
            (customer,),
        ).fetchall()
    return {"member": member, "tickets": tickets}


@router.post("/auth/logout")
def logout(
    conn: DB, credentials: Annotated[HTTPAuthorizationCredentials, Depends(bearer)]
):
    if credentials:
        conn.execute(
            "DELETE FROM customer_sessions WHERE digest=%s",
            (digest(credentials.credentials),),
        )
    return {"ok": True}


class SupportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic: Literal["claim", "policy", "installment"]
    reference: str = Field(default="", max_length=80)
    description: str = Field(min_length=1, max_length=500, pattern=r"\S")


@router.post("/me/tickets")
def submit_ticket(body: SupportRequest, conn: DB, customer: Owner):
    labels = {
        "claim": "Claim status",
        "policy": "Policy wording",
        "installment": "Premium payments",
    }
    queries = {
        "claim": "SELECT 1 FROM claims c JOIN policies p ON p.id=c.policy_id WHERE p.customer_id=%s AND c.id=%s",
        "policy": "SELECT 1 FROM policies WHERE customer_id=%s AND id=%s",
        "installment": """SELECT 1 FROM (
            SELECT p.customer_id,t.id FROM payments t JOIN policies p ON p.id=t.policy_id
            UNION ALL SELECT customer_id,id FROM checkouts
            UNION ALL SELECT customer_id,id FROM policies
            ) records WHERE customer_id=%s AND id=%s""",
    }
    summary = labels[body.topic]
    if (
        body.reference
        and not conn.execute(queries[body.topic], (customer, body.reference)).fetchone()
    ):
        raise HTTPException(404, "Select a record from your account.")
    return {
        "ticket": open_ticket(
            conn, customer, summary, body.reference, " ".join(body.description.split())
        )
    }
