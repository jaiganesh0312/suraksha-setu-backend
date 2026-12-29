"""Email OTP delivery and single-use verification for the customer portal."""

import hashlib
import secrets
import smtplib
import ssl
from email.message import EmailMessage
from ipaddress import ip_address
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, EmailStr, Field, SecretStr, field_validator

from app.api import auth
from app.api.auth import DB, AuthSettings, accounts_only, digest


def email_only(request: Request):
    if not AuthSettings().email_auth_enabled:
        raise HTTPException(404, "Email login is disabled.")
    accounts_only(request)


router = APIRouter(prefix="/auth/email", dependencies=[Depends(email_only)])


class MailSettings(AuthSettings):
    email_user: str = ""
    email_pass: SecretStr = SecretStr("")
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 465
    otp_proxy_secret: SecretStr = SecretStr("")
    otp_requests_per_10_minutes: int = Field(default=10, ge=1)
    otp_email_requests_per_10_minutes: int = Field(default=5, ge=1)
    otp_shared_requests_per_10_minutes: int = Field(default=300, ge=1)


class Address(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    email: EmailStr

    @field_validator("email", mode="before")
    @classmethod
    def plain_address(cls, value):
        if (
            not isinstance(value, str)
            or not value.isascii()
            or any(c in value for c in "<>\r\n")
        ):
            raise ValueError("Enter a plain email address")
        return value.strip().lower()


class Verification(Address):
    mode: Literal["login", "register"]
    code: str = Field(pattern=r"^[0-9]{6}$", max_length=6)
    name: str = Field(default="", max_length=80)


def deliver(address, code):
    settings = MailSettings()
    password = settings.email_pass.get_secret_value()
    if not settings.email_user or not password:
        raise HTTPException(503, "Email delivery is not configured.")
    msg = EmailMessage()
    msg["From"] = settings.email_user
    msg["To"] = address
    msg["Subject"] = "Your SurakshaSetu verification code"
    msg.set_content(
        f"Your verification code is {code}. It expires in five minutes.\n\nDo not share this code. If you did not request it, ignore this email."
    )
    try:
        with smtplib.SMTP_SSL(
            settings.smtp_host,
            settings.smtp_port,
            context=ssl.create_default_context(),
            timeout=10,
        ) as server:
            server.login(settings.email_user, password)
            server.send_message(msg)
    except (OSError, smtplib.SMTPException, UnicodeError):
        raise HTTPException(503, "Could not send the code. Please try again.") from None


def fingerprint(code, salt):
    return hashlib.pbkdf2_hmac("sha256", code.encode(), salt, 200000)


def source_limit(request: Request, settings: MailSettings):
    client = request.client.host if request.client else "unknown"
    secret = settings.otp_proxy_secret.get_secret_value()
    if not secret:
        # In the default deployment the peer is Next.js, shared by all users.
        return f"shared:{client}", settings.otp_shared_requests_per_10_minutes

    # A missing or invalid assertion must not grant a higher allowance.
    supplied = request.headers.get("x-setu-proxy", "")
    if secrets.compare_digest(secret.encode(), supplied.encode()):
        try:
            client = str(ip_address(request.headers.get("x-setu-client", "")))
        except ValueError:
            pass
    return f"ip:{client}", settings.otp_requests_per_10_minutes


def limit_requests(request: Request, body: Address) -> Address:
    settings = MailSettings()
    limits = (
        (f"email:{body.email}", settings.otp_email_requests_per_10_minutes),
        source_limit(request, settings),
    )
    # Commit both counters before SMTP, or roll both back on a throttle.
    # A blocked address cannot drain the shared bucket and vice versa.
    with auth.transaction() as conn:
        conn.execute(
            "DELETE FROM otp_limits WHERE window_start <= now()-interval '10 minutes'"
        )
        for key, limit in limits:
            count, retry = conn.execute(
                """INSERT INTO otp_limits(client_hash) VALUES(%s)
                ON CONFLICT(client_hash) DO UPDATE SET requests=otp_limits.requests+1
                RETURNING requests, ceil(extract(epoch FROM
                    window_start + interval '10 minutes' - clock_timestamp()))::int""",
                (hashlib.sha256(key.encode()).digest(),),
            ).fetchone()
            if count > limit:
                seconds = max(1, retry)
                minutes = (seconds + 59) // 60
                wait = "one minute" if minutes == 1 else f"{minutes} minutes"
                raise HTTPException(
                    429,
                    f"Too many code requests. Try again in {wait}.",
                    headers={"Retry-After": str(seconds)},
                )
    return body


@router.post("/otp", status_code=202)
def issue(body: Annotated[Address, Depends(limit_requests)]):
    code = f"{secrets.randbelow(1000000):06d}"
    salt = secrets.token_bytes(16)
    hashed = fingerprint(code, salt)
    with auth.transaction() as conn:
        conn.execute(
            "DELETE FROM email_challenges WHERE issued_at < clock_timestamp()-interval '5 minutes'"
        )
        issued = conn.execute(
            """INSERT INTO email_challenges(email,salt,code_hash,environment) VALUES(%s,%s,%s,%s)
            ON CONFLICT(email) DO UPDATE SET salt=excluded.salt,code_hash=excluded.code_hash,
            attempts=5,issued_at=clock_timestamp(),environment=excluded.environment
            WHERE email_challenges.issued_at<=clock_timestamp()-interval '60 seconds'
            RETURNING attempts""",
            (
                body.email,
                salt,
                hashed,
                AuthSettings().deployment_environment,
            ),
        ).fetchone()
        if not issued:
            cooldown = conn.execute(
                """SELECT greatest(1,ceil(extract(epoch FROM
                issued_at+interval '60 seconds'-clock_timestamp())))::int
                FROM email_challenges WHERE email=%s""",
                (body.email,),
            ).fetchone()
            remaining = cooldown[0] if cooldown else 1
            raise HTTPException(
                429,
                f"Please wait {remaining} seconds before requesting another code.",
                headers={"Retry-After": str(remaining)},
            )
    try:
        deliver(body.email, code)
    except Exception:
        # Only invalidate this attempt. A newer challenge may already exist.
        with auth.transaction() as conn:
            conn.execute(
                "DELETE FROM email_challenges WHERE email=%s AND salt=%s",
                (body.email, salt),
            )
        raise
    return {"expires_in": 300}


@router.post("/access")
def access(body: Verification, conn: DB, response: Response):
    if body.mode == "register" and not body.name.strip():
        raise HTTPException(422, "Enter your name.")
    row = conn.execute(
        """SELECT salt,code_hash FROM email_challenges WHERE email=%s AND environment=%s AND attempts>0
    AND issued_at>clock_timestamp()-interval '5 minutes' FOR UPDATE""",
        (body.email, AuthSettings().deployment_environment),
    ).fetchone()
    if not row or not secrets.compare_digest(row[1], fingerprint(body.code, row[0])):
        if row:
            conn.execute(
                "UPDATE email_challenges SET attempts=attempts-1 WHERE email=%s",
                (body.email,),
            )
        response.status_code = 401
        return {"detail": "Invalid or expired code."}
    member = conn.execute(
        "SELECT id FROM customers WHERE lower(email)=%s", (body.email,)
    ).fetchone()
    if bool(member) != (body.mode == "login"):
        response.status_code = 409
        return {
            "detail": "Account exists. Sign in with this code."
            if member
            else "No account yet. Register with this code."
        }
    if not member:
        member = conn.execute(
            "INSERT INTO customers(id,name,email) VALUES(%s,%s,%s) RETURNING id",
            (str(uuid4()), body.name.strip(), body.email),
        ).fetchone()
    conn.execute(
        "UPDATE email_challenges SET attempts=0,code_hash='' WHERE email=%s",
        (body.email,),
    )
    token = secrets.token_urlsafe(32)
    conn.execute("DELETE FROM customer_sessions WHERE expires_at<=clock_timestamp()")
    conn.execute(
        "INSERT INTO customer_sessions(digest,customer_id,environment,expires_at) VALUES(%s,%s,%s,clock_timestamp()+interval '1 hour')",
        (digest(token), member[0], AuthSettings().deployment_environment),
    )
    return {"access_token": token, "token_type": "bearer", "expires_in": 3600}
