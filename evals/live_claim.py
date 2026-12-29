"""Opt-in live development smoke test. Use only with an isolated local database."""

import argparse
import base64
import json
from contextlib import ExitStack, contextmanager
from getpass import getpass
from threading import Lock
from unittest.mock import patch
from uuid import uuid4

import boto3
from fastapi.testclient import TestClient

from app.api import auth, claim_files
from app.api.email_auth import MailSettings
from app.db.customers import DATA, seed
from app.db.payments import today
from app.db.policies import connect
from app.main import app
from app.rag import documents


def require(condition, step):
    if not condition:
        raise RuntimeError(step)


def check(http, conn, bucket, cleanup):
    def request(method, path, headers=None, status=200, **kwargs):
        response = http.request(method, path, headers=headers, **kwargs)
        require(
            response.status_code == status,
            f"{method} {path.split('/')[1]} returned {response.status_code}, expected {status}",
        )
        return response

    address = MailSettings().email_user.strip().lower()
    require(address and "@" in address, "Configure SMTP sender")
    request("POST", "/auth/email/otp", status=202, json={"email": address})
    print("SMTP accepted the verification email.", flush=True)
    login = {
        "email": address,
        "mode": "register",
        "name": "Fictional Member",
        "code": getpass("Code sent to the configured sender: "),
    }
    session = request("POST", "/auth/email/access", json=login).json()
    request("POST", "/auth/email/access", status=401, json=login)
    member = {"Authorization": "Bearer " + session["access_token"]}
    request("GET", "/me/profile", member)
    print("Email registration, session and replay protection passed.", flush=True)
    pid = "POL" + uuid4().hex
    day = str(today())
    code = "AAR01"
    conn.execute(
        """INSERT INTO policies(id,customer_id,plan_id,start_date,end_date,premium,status,wording_version)
      SELECT %s,id,%s,current_date-15,current_date+340,4000,'active','1.2' FROM customers WHERE email=%s""",
        (pid, code, address),
    )
    pdf = documents.catalog()[code].read_bytes()
    filing = {
        "request_id": str(uuid4()),
        "policy_id": pid,
        "kind": "reimbursement",
        "admission": "emergency",
        "patient": "Fictional Member",
        "relationship": "Self",
        "hospital": "Example Hospital",
        "treatment": "Example treatment",
        "admitted_on": day,
        "discharged_on": day,
        "billed": 10000,
        "attachments": [
            {"category": "Claim form", "data": base64.b64encode(pdf).decode()}
        ],
    }
    cid = request("POST", "/me/cases", member, json=filing).json()["id"]
    url = "/me/cases/" + cid
    fid, key, content = conn.execute(
        "SELECT id,object_key,content FROM claim_files WHERE claim_id=%s", (cid,)
    ).fetchone()
    require(key == "claims/" + fid and content is None, "Expected private S3 storage")

    def remove():
        bucket.delete_object(Bucket=claim_files.Settings().claim_bucket, Key=key)
        remaining = bucket.list_objects_v2(
            Bucket=claim_files.Settings().claim_bucket, Prefix=key
        )
        require(remaining["KeyCount"] == 0, "S3 cleanup failed")
        print("S3 test object removed.", flush=True)

    cleanup.callback(remove)
    file_url = url + "/files/" + fid
    request("GET", file_url, status=401)
    require(request("GET", file_url, member).content == pdf, "Attachment mismatch")
    request("POST", url + "/check", member, status=403)
    print(
        "S3 upload, owner download, byte integrity and access checks passed.",
        flush=True,
    )
    # The reviewer exists only in the rollback-only fixture schema.
    conn.execute("INSERT INTO claim_staff VALUES ('CUST0003','officer')")
    phone = "0000000003"
    request("POST", "/auth/otp", status=202, json={"phone": phone})
    otp = conn.execute(
        "SELECT code FROM mock_inbox WHERE phone=%s", (phone,)
    ).fetchone()[0]
    staff = request("POST", "/auth/verify", json={"phone": phone, "code": otp}).json()
    reviewer = {"Authorization": "Bearer " + staff["access_token"]}
    result = request("POST", url + "/check", reviewer).json()
    require(
        result["ai"] and result["evidence"],
        "Bedrock checklist unavailable or missing local evidence",
    )
    print("Reviewer PDF extraction and live Bedrock checklist passed.", flush=True)
    request("POST", url + "/action", reviewer, json={"revision": 1, "action": "review"})
    request(
        "POST",
        url + "/action",
        reviewer,
        json={
            "revision": 2,
            "action": "request_info",
            "note": "Please attach the itemised bill.",
        },
    )
    require(
        request("GET", url, member).json()["status"] == "needs_info",
        "Missing reviewer update",
    )
    result = request(
        "POST",
        "/chat",
        member,
        json={"message": "What is the road ambulance limit for Aarogya Essential?"},
    ).json()
    require(
        result["status"] == "answered"
        and any(c["plan_id"] == code for c in result["citations"]),
        "Hosted chat did not return grounded evidence",
    )
    print("Reviewer update and cited hosted chat passed.", flush=True)
    for headers in (member, reviewer):
        request("POST", "/auth/logout", headers)
        request("GET", "/me/profile", headers, status=401)
    print("Logout and session revocation passed.", flush=True)


def run():
    settings = claim_files.Settings()
    require(
        settings.demo_enabled
        and settings.email_auth_enabled
        and settings.claim_ai_enabled
        and settings.claim_bucket,
        "Require development/test, mock phone, email, claim AI and private S3",
    )
    bucket = boto3.client("s3")
    flags = bucket.get_public_access_block(Bucket=settings.claim_bucket)[
        "PublicAccessBlockConfiguration"
    ]
    require(
        len(flags) == 4 and all(flags.values()), "Block all public bucket access first"
    )
    require(
        not bucket.get_bucket_versioning(Bucket=settings.claim_bucket).get("Status"),
        "Use an unversioned development bucket for cleanup",
    )
    with connect() as conn, conn.transaction(force_rollback=True):
        require(
            conn.info.host.startswith("/")
            or conn.info.host in ("localhost", "127.0.0.1", "::1"),
            "Local PostgreSQL required",
        )
        conn.execute("CREATE SCHEMA live_claim_fixture")
        conn.execute("SET LOCAL search_path TO live_claim_fixture")
        seed(conn)
        plan = next(
            p
            for p in json.loads((DATA / "document_plans.json").read_text())
            if p["id"] == "AAR01"
        )
        conn.execute(
            "INSERT INTO plans VALUES (%s,%s,%s,%s,'{}')",
            (plan["id"], plan["name"], plan["si"], plan["base"]),
        )
        lock = Lock()

        @contextmanager
        def session():
            with lock, conn.transaction():
                yield conn

        with (
            patch.object(auth, "connect", session),
            TestClient(app) as http,
            ExitStack() as cleanup,
        ):
            check(http, conn, bucket, cleanup)
    print("Fixture transaction rolled back.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        required=True,
        action="store_true",
        help="Send one email and incur S3 and hosted inference charges",
    )
    parser.parse_args()
    run()
