"""Opt-in checks for a disposable portfolio created by ten real test-mode checkouts."""

import argparse
import base64
from contextlib import ExitStack, closing, contextmanager
from contextvars import ContextVar
from getpass import getpass
from unittest.mock import patch
from uuid import uuid4

import boto3
from fastapi.testclient import TestClient
from psycopg.rows import dict_row

from app.api import auth, claim_files
from app.api.checkout import Gateway
from app.api.claim_files import Settings, pdf_text
from app.db.payments import today
from app.db.policies import connect
from app.main import app
from app.rag import documents
from evals.live_claim import require


@contextmanager
def temporary_claims(s3):
    """Roll back only this test's transactions and remove its successful PUTs."""
    bucket = Settings().claim_bucket
    require(
        not s3.get_bucket_versioning(Bucket=bucket).get("Status"),
        "Use an unversioned test bucket",
    )
    storage = claim_files.storage
    pool_connection = auth.connect
    # The TestClient portal copies the caller context into each request. Its
    # lifespan sweep runs independently and must never join a request savepoint.
    in_run = ContextVar("in_claim_evaluation", default=False)

    def remove(key):
        s3.delete_object(Bucket=bucket, Key=key)
        require(
            s3.list_objects_v2(Bucket=bucket, Prefix=key)["KeyCount"] == 0,
            "Could not verify test upload cleanup",
        )

    with ExitStack() as cleanup, connect() as db, db.transaction(force_rollback=True):

        @contextmanager
        def session():
            if not in_run.get():
                with pool_connection() as connection:
                    yield connection
                return
            with db.transaction():
                yield db

        def tracked(operation, key, data=None):
            result = storage(operation, key, data)
            if operation == "put" and in_run.get():
                cleanup.callback(remove, key)
            return result

        with (
            patch.object(auth, "connect", session),
            patch.object(claim_files, "storage", tracked),
        ):
            token = in_run.set(True)
            try:
                yield
            finally:
                in_run.reset(token)


def verify(http, member, reviewer, s3, policy):
    code = policy["plan_id"]
    pid = policy["id"]

    def get(path):
        response = http.get("/me/" + path, headers=member)
        require(
            response.status_code == 200, "Member read failed: " + path.split("/")[0]
        )
        return response

    require(
        policy["status"] == "active" and policy["frequency"] == "quarterly",
        "Expected active quarterly cover",
    )
    payments = [
        p for p in get("payments/history").json()["payments"] if p["policy_id"] == pid
    ]
    require(
        len(payments) == 1 and payments[0]["status"] == "paid",
        "Expected one paid installment",
    )
    payment = payments[0]
    ref = payment["id"]
    require(
        get("payments/" + ref).json()["payment"] == payment, "Payment detail mismatch"
    )
    require(
        http.get("/me/payments/" + ref, headers=reviewer).status_code == 404,
        "Cross-account payment disclosure",
    )
    summary = next(
        s for s in get("payments/summary").json()["summaries"] if s["policy_id"] == pid
    )
    require(
        summary["total_paid"] == payment["amount"]
        and summary["remaining_installments"] == 3
        and summary["outstanding"] + payment["amount"] == policy["premium"],
        "Schedule mismatch",
    )
    with connect() as conn:
        capture = conn.execute(
            """SELECT g.payment_id,g.gateway_order,g.method,g.amount_minor
          FROM payment_captures g JOIN checkouts c ON c.id=g.checkout_id
          WHERE c.id=%s AND c.paid AND g.status='applied'""",
            (ref,),
        ).fetchone()
    require(
        capture
        and capture[2] == "NETBANKING"
        and capture[3] == 100 * payment["amount"],
        "Missing applied netbanking capture",
    )
    receipt = pdf_text(get("documents/receipt/" + ref).content)
    require(
        all(
            v in receipt
            for v in (
                pid,
                ref,
                capture[0],
                capture[1],
                "Net banking",
                policy["plan_name"],
            )
        ),
        "Receipt identifiers or method missing",
    )
    require(
        pid in pdf_text(get("documents/certificate/" + pid).content),
        "Certificate mismatch",
    )
    pdf = get("documents/wording/" + pid).content
    require(pdf == documents.catalog()[code].read_bytes(), "Wording mismatch")
    payload = {
        "request_id": str(uuid4()),
        "policy_id": pid,
        "kind": "reimbursement",
        "admission": "emergency",
        "patient": "Fictional member",
        "relationship": "Self",
        "hospital": "Example Hospital",
        "treatment": "Example treatment",
        "admitted_on": str(today()),
        "discharged_on": str(today()),
        "billed": 10000,
        "attachments": [
            {"category": "Claim form", "data": base64.b64encode(pdf).decode()}
        ],
    }
    submitted = http.post("/me/cases", headers=member, json=payload)
    require(submitted.status_code == 200, f"Filing HTTP {submitted.status_code}")
    cid = submitted.json()["id"]
    url = "/me/cases/" + cid
    with auth.transaction() as conn, conn.cursor(row_factory=dict_row) as cur:
        file = cur.execute(
            "SELECT id,object_key,content IS NULL AS external FROM claim_files WHERE claim_id=%s",
            (cid,),
        ).fetchone()
    require(
        file and file["external"] and file["object_key"] == "claims/" + file["id"],
        "S3 storage required",
    )
    metadata = s3.head_object(Bucket=Settings().claim_bucket, Key=file["object_key"])
    require(
        metadata["ContentLength"] == len(pdf)
        and metadata["ServerSideEncryption"] == "AES256",
        "Storage integrity mismatch",
    )
    file_url = url + "/files/" + file["id"]
    require(http.get(file_url).status_code == 401, "Anonymous file access")
    for headers in (member, reviewer):
        require(
            http.get(file_url, headers=headers).content == pdf, "File download mismatch"
        )
    require(
        http.post(url + "/check", headers=member).status_code == 403,
        "Member could run a reviewer check",
    )
    check = http.post(url + "/check", headers=reviewer)
    require(
        check.status_code == 200 and check.json()["ai"] and check.json()["evidence"],
        "Bedrock checklist unavailable",
    )
    for revision, action in enumerate(("review", "request_info"), 1):
        state = http.get(url, headers=reviewer).json()
        if state["revision"] > revision:
            continue
        result = http.post(
            url + "/action",
            headers=reviewer,
            json={
                "revision": revision,
                "action": action,
                "note": "Please attach the itemised bill." if revision == 2 else "",
            },
        )
        require(result.status_code == 200, "Reviewer action failed")
    require(
        http.get(url, headers=member).json()["status"] == "needs_info",
        "Reviewer update missing",
    )


def run(member_token, reviewer_token, only=None):
    config = Gateway()
    require(
        config.deployment_environment == "test"
        and not config.mock_auth_enabled
        and config.email_auth_enabled
        and config.configured
        and config.razorpay_key_id.startswith("rzp_test_")
        and Settings().claim_bucket
        and Settings().claim_ai_enabled,
        "Requires test mode, email authentication, S3 and claim AI",
    )
    with connect() as conn:
        require(
            conn.info.host.startswith("/")
            and conn.execute("SELECT current_schema()")
            .fetchone()[0]
            .startswith("flow_"),
            "Use an isolated local flow_ schema",
        )
    member = {"Authorization": "Bearer " + member_token}
    reviewer = {"Authorization": "Bearer " + reviewer_token}
    errors = []
    with TestClient(app) as http, closing(boto3.client("s3")) as s3:
        plans = documents.catalog()
        policies = http.get("/me/policy", headers=member).json()["policies"]
        require(
            http.get("/me/cases", headers=reviewer).json()["role"] == "officer",
            "Separate reviewer required",
        )
        for code in sorted(only or plans):
            try:
                matches = [p for p in policies if p["plan_id"] == code]
                require(len(matches) == 1, "Missing or duplicate enrollment")
                with temporary_claims(s3):
                    verify(http, member, reviewer, s3, matches[0])
                print(code, "verified", flush=True)
            except RuntimeError as exc:
                errors.append(code)
                print(code, str(exc), flush=True)
    if errors:
        raise SystemExit("Failed: " + ", ".join(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        required=True,
        help="File fictional claims, upload PDFs, invoke paid Bedrock and request documents",
    )
    parser.parse_args()
    run(getpass("Test member token: "), getpass("Test reviewer token: "))
