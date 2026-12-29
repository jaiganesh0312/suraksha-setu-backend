"""Exercise scripted claim decisions on fictional test enrollments only."""

import argparse
import base64
from contextlib import closing
from datetime import timedelta
from getpass import getpass
from io import BytesIO
from uuid import uuid4

import boto3
from fastapi.testclient import TestClient
from reportlab.pdfgen.canvas import Canvas

from app.api.claim_files import Settings, pdf_text
from app.db.payments import today
from app.db.policies import connect
from app.main import app
from app.rag import documents
from evals.live_claim import require
from evals.live_portfolio import temporary_claims

ROLES = ("member", "other", "officer", "senior", "finance")


def attachment(category):
    out = BytesIO()
    pdf = Canvas(out)
    pdf.drawString(50, 750, "Fictional test only - " + category)
    pdf.drawString(50, 700, "Fictional Member - Example Hospital - INR 10,000")
    pdf.drawString(50, 650, uuid4().hex)
    pdf.save()
    return {"category": category, "data": base64.b64encode(out.getvalue()).decode()}


class Lifecycle:
    def __init__(self, http, tokens):
        self.http = http
        self.headers = {
            role: {"Authorization": "Bearer " + tokens[role]} for role in ROLES
        }
        for role in ROLES:
            expected = None if role in ("member", "other") else role
            require(
                self.get(role, "cases")["role"] == expected, "Incorrect role: " + role
            )
        self.get("member", "review/0", 403)

    def get(self, role, path, status=200):
        res = self.http.get("/me/" + path, headers=self.headers[role])
        require(
            res.status_code == status,
            f"{role} read {path.split('/')[0]}: expected {status}, got {res.status_code}",
        )
        return res.json() if status == 200 else None

    def post(self, role, path, body, status=200):
        res = self.http.post("/me/" + path, headers=self.headers[role], json=body)
        require(
            res.status_code == status,
            f"{role} {body.get('action', path.split('/')[-1])}: expected {status}, got {res.status_code}",
        )
        return res.json()

    def change(self, role, action, expected, **fields):
        rev = self.state["revision"]
        result = self.post(
            role, self.path + "/action", dict(revision=rev, action=action, **fields)
        )
        self.state = self.get("member", self.path)
        events = self.state["events"]
        require(
            result["status"] == self.state["status"] == expected
            and self.state["revision"] == rev + 1
            and len(events) == rev + 1
            and events[0]["action"] == action,
            action + " state or history mismatch",
        )

    def letter(self, revision, title):
        url = "/me/" + self.path + "/letter/" + str(revision)
        require(
            self.http.get(url, headers=self.headers["other"]).status_code == 404,
            "Cross-member letter disclosure",
        )
        res = self.http.get(url, headers=self.headers["member"])
        require(
            res.status_code == 200
            and res.content.startswith(b"%PDF-")
            and res.headers.get("x-content-type-options") == "nosniff",
            "Missing protected PDF",
        )
        text = pdf_text(res.content)
        require(
            all(
                v in text
                for v in (
                    title,
                    self.state["id"],
                    self.state["policy_id"],
                    self.state["plan_name"],
                )
            ),
            "Wrong decision letter",
        )
        return text

    def file(self, p, index):
        cashless = index == 1
        day = str(today() - timedelta(days=index))
        payload = {
            "request_id": str(uuid4()),
            "policy_id": p["id"],
            "kind": "cashless" if cashless else "reimbursement",
            "admission": "planned" if cashless else "emergency",
            "patient": "Fictional Member",
            "relationship": "Self",
            "hospital": "Example Hospital",
            "treatment": "Fictional test case",
            "admitted_on": day,
            "discharged_on": None if cashless else day,
            "billed": 10000,
            "attachments": [attachment("Claim form")],
        }
        if cashless:
            payload["attachments"].append(attachment("Pre-authorisation"))
        cid = self.post("member", "cases", payload)["id"]
        require(
            self.post("member", "cases", payload)["id"] == cid, "Non-idempotent claim"
        )
        self.path = "cases/" + cid
        self.state = self.get("member", self.path)
        require(self.state["status"] == "submitted", "Incorrect filing state")
        self.get("other", self.path, 404)
        self.get("finance", self.path, 404)
        self.post(
            "member", self.path + "/action", {"action": "approve", "revision": 1}, 403
        )
        self.change("officer", "review", "under_review")
        self.post(
            "officer", self.path + "/action", {"action": "review", "revision": 1}, 409
        )

    def decide(self, role, approve, partial=False):
        options = self.get(role, self.path)["clauses"]
        clause = next(k for k in options if k != "deductible")
        decision = {"clause": clause, "note": "Fictional test decision"}
        if approve:
            if partial:
                decision["deductions"] = [{"reason": "Test deduction", "amount": 1500}]
            self.change(
                role,
                "approve",
                "partially_approved" if partial else "approved",
                **decision,
            )
            title = "Partial claim approval" if partial else "Claim approval"
        else:
            self.change(role, "reject", "rejected", **decision)
            title = "Claim rejection"
        text = self.letter(self.state["revision"], title)
        require(decision["note"] in text, "Missing decision explanation")

    def settle(self, amount, duplicate=None):
        state = self.get("finance", self.path)
        require(
            state["approved"] == amount and state["actions"] == ["settle"],
            "Wrong finance amount",
        )
        require(
            all(f["category"] == "Bank proof" for f in state["files"]),
            "Finance attachment leak",
        )
        rev = state["revision"]
        body = {"revision": rev, "action": "settle"}
        self.post("member", self.path + "/action", body, 403)
        self.post("finance", self.path + "/action", body, 422)
        if duplicate:
            self.post(
                "finance", self.path + "/action", {**body, "reference": duplicate}, 409
            )
        ref = "TEST-" + uuid4().hex
        self.change("finance", "settle", "settled", reference=ref)
        self.post("finance", self.path + "/action", {**body, "reference": ref}, 409)
        text = self.letter(rev + 1, "Settlement receipt")
        recipient = "Hospital" if duplicate else "Claimant"
        require(
            ref in text and recipient in text and f"{amount:,}" in text,
            "Incorrect settlement PDF",
        )
        self.change("member", "close", "closed")
        require(
            self.state["approved"] == amount and self.state["settlement_ref"] == ref,
            "Settlement lost",
        )
        return ref

    def verify(self, p):
        cover = "claim-cover/" + p["id"]
        before = self.get("member", cover)["remaining"]
        self.file(p, 0)
        check = self.post("officer", self.path + "/check", {})
        require(
            check["ai"]
            and "Itemised bill" in check["missing"]
            and len(check["evidence"][0]["matches"]) == 3,
            "Bedrock or evidence check failed",
        )
        self.change(
            "officer",
            "request_info",
            "needs_info",
            note="Please supply remaining evidence",
        )
        self.change(
            "member",
            "respond",
            "under_review",
            note="Test evidence attached",
            attachments=[
                attachment(k)
                for k in (
                    "Itemised bill",
                    "Bank proof",
                    "Discharge summary",
                    "Receipts",
                )
            ],
        )
        self.decide("officer", True)
        ref = self.settle(10000)
        self.file(p, 1)
        self.decide("officer", False)
        rejected = self.state["revision"]
        self.change(
            "member",
            "appeal",
            "appealed",
            note="Fictional appeal",
            attachments=[attachment("Reports")],
        )
        self.get("officer", self.path, 404)
        self.change("senior", "review", "under_review")
        self.decide("senior", True, partial=True)
        self.settle(8500, ref)
        require(
            "Approved" not in self.letter(rejected, "Claim rejection"),
            "Rejection changed after appeal",
        )
        self.file(p, 2)
        self.change("officer", "escalate", "escalated", note="Senior review requested")
        self.change("senior", "review", "under_review")
        self.decide("senior", False)
        self.change("member", "appeal", "appealed", note="Fictional appeal")
        self.change("senior", "review", "under_review")
        self.decide("senior", False)
        note = self.state["note"]
        self.change("member", "grievance", "rejected", note="Test grievance")
        require(
            self.state["note"] == note
            and any(
                t["reference"] == self.state["id"]
                for t in self.get("member", "profile")["tickets"]
            ),
            "Grievance mismatch",
        )
        self.get("finance", self.path, 404)
        require(
            self.get("member", cover)["remaining"] == before - 18500,
            "Incorrect remaining cover",
        )


def run(tokens):
    settings = Settings()
    require(
        settings.deployment_environment == "test"
        and not settings.mock_auth_enabled
        and settings.email_auth_enabled
        and settings.claim_bucket
        and settings.claim_ai_enabled,
        "Requires email auth, test mode, S3 and claim AI",
    )
    with connect() as db:
        require(
            db.info.host.startswith("/")
            and db.execute("select current_schema()")
            .fetchone()[0]
            .startswith("flow_claims_"),
            "Use isolated local flow_claims_ schema",
        )
    with TestClient(app) as http, closing(boto3.client("s3")) as s3:
        suite = Lifecycle(http, tokens)
        policies = suite.get("member", "policy")["policies"]
        require(
            len(policies) == 10
            and {p["plan_id"] for p in policies} == set(documents.catalog()),
            "Expected ten enrolled plans",
        )
        for policy in policies:
            with temporary_claims(s3):
                suite.verify(policy)
            print(policy["plan_id"], "passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        required=True,
        help="Upload synthetic files and run paid Bedrock calls on disposable policies",
    )
    parser.parse_args()
    run({role: getpass(role + " test token: ") for role in ROLES})
