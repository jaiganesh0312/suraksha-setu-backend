import os
from contextlib import contextmanager

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.api import auth
from app.db.customers import seed
from app.db.policies import connect
from app.main import app


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("MOCK_AUTH_ENABLED", raising=False)
    assert not auth.AuthSettings(_env_file=None).mock_auth_enabled
    monkeypatch.setenv("MOCK_AUTH_ENABLED", "false")
    with TestClient(app) as http:
        assert http.get("/me/policy").status_code == 404
        assert http.post("/auth/otp", json={"phone": "0000000004"}).status_code == 404


def test_customer_service_failure(monkeypatch):
    def unavailable():
        raise psycopg.OperationalError("private diagnostic")

    monkeypatch.setenv("MOCK_AUTH_ENABLED", "true")
    monkeypatch.setattr(auth, "connect", unavailable)
    with TestClient(app) as http:
        response = http.get("/me/claims", headers={"Authorization": "Bearer demo"})
        assert response.status_code == 503
        assert "private diagnostic" not in response.text
        assert response.headers["cache-control"] == "no-store"


@pytest.fixture
def client(monkeypatch):
    if os.getenv("TEST_PGVECTOR") != "1":
        pytest.skip("requires local PostgreSQL")
    monkeypatch.setenv("MOCK_AUTH_ENABLED", "true")
    with connect() as conn, conn.transaction(force_rollback=True):
        conn.execute("CREATE SCHEMA test_customer_api")
        conn.execute("SET LOCAL search_path TO test_customer_api")
        seed(conn)
        seed(conn)

        @contextmanager
        def session():
            with conn.transaction():
                yield conn

        monkeypatch.setattr(auth, "connect", session)
        with TestClient(app) as http:
            yield http, conn


def challenge(client, phone):
    http, conn = client
    response = http.post("/auth/otp", json={"phone": phone})
    assert response.status_code == 202
    assert response.json() == {"expires_in": 300}
    assert response.headers["cache-control"] == "no-store"
    code = conn.execute(
        "SELECT code FROM mock_inbox WHERE phone=%s", (phone,)
    ).fetchone()[0]
    return {"phone": phone, "code": code}


def login(client, phone):
    http, _ = client
    payload = challenge(client, phone)
    verified = http.post("/auth/verify", json=payload)
    assert verified.status_code == 200
    assert verified.headers["cache-control"] == "no-store"
    assert http.post("/auth/verify", json=payload).status_code == 401
    assert http.post("/auth/otp", json={"phone": phone}).status_code == 429
    return {"Authorization": "Bearer " + verified.json()["access_token"]}


def test_customer_isolation(client):
    http, conn = client
    for phone, policy, claim in [
        ("0000000004", "POL0004", "CLM0001"),
        ("0000000007", "POL0007", "CLM0002"),
    ]:
        headers = login(client, phone)
        for endpoint, key, expected in [
            ("/me/policy", "policies", policy),
            ("/me/claims", "claims", claim),
        ]:
            response = http.get(
                endpoint, headers={**headers, "X-Customer-ID": "CUST0008"}
            )
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-store"
            assert [r["id"] for r in response.json()[key]] == [expected]
            assert phone not in response.text and "customer_id" not in response.text
            assert (
                http.get(
                    endpoint + "?customer_id=CUST0008", headers=headers
                ).status_code
                == 422
            )
            assert http.get(endpoint).status_code == 401
            assert (
                http.get(
                    endpoint, headers={"Authorization": "Bearer invalid"}
                ).status_code
                == 401
            )
    conn.execute("UPDATE claims SET status='under_review' WHERE id='CLM0002'")
    assert (
        http.get("/me/claims", headers=headers).json()["claims"][0]["status"]
        == "under_review"
    )
    conn.execute("UPDATE customer_sessions SET expires_at=now()")
    assert http.get("/me/claims", headers=headers).status_code == 401


def test_fictional_signup(client):
    http, _ = client
    headers = login(client, "0001000000")
    assert http.get("/me/policy", headers=headers).json() == {"policies": []}
    assert http.get("/me/claims", headers=headers).json() == {"claims": []}


def test_code_limits_and_validation(client):
    http, conn = client
    phone = "0000000004"
    valid = challenge(client, phone)
    assert http.post("/auth/otp", json={"phone": phone}).status_code == 429
    invalid = {**valid, "code": "111111" if valid["code"] != "111111" else "222222"}
    for _ in range(5):
        assert http.post("/auth/verify", json=invalid).status_code == 401
    assert http.post("/auth/verify", json=valid).status_code == 401
    other = challenge(client, "0000000007")
    response = http.post("/auth/verify", json={**other, "customer_id": "CUST0004"})
    assert response.status_code == 422 and other["code"] not in response.text
    conn.execute("UPDATE mock_inbox SET issued_at=now()-interval '6 minutes'")
    assert http.post("/auth/verify", json=other).status_code == 401
    assert http.post("/auth/otp", json={"phone": "9999999999"}).status_code == 422


def rpc(http, headers, method, params):
    response = http.post(
        "/mcp",
        headers={
            **headers,
            "Host": "localhost:8000",
            "Accept": "application/json, text/event-stream",
        },
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
    )
    assert response.headers["cache-control"] == "no-store"
    assert response.status_code == 200, response.text
    return response.json()["result"]


def tool(http, headers, name, **arguments):
    return rpc(http, headers, "tools/call", {"name": name, "arguments": arguments})


def test_mcp_transport(client):
    http, conn = client
    assert http.post("/mcp").status_code == 401
    headers = login(client, "0000000004")
    init = rpc(
        http,
        headers,
        "initialize",
        {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    )
    assert "tools" in init["capabilities"]
    tools = rpc(http, headers, "tools/list", {})["tools"]
    assert {item["name"] for item in tools} == {
        "get_policy",
        "get_claim_status",
        "create_ticket",
    }
    for item in tools:
        assert "customer_id" not in item["inputSchema"]["properties"]
        result = tool(http, headers, item["name"], customer_id="CUST0007")
        assert result["isError"] and "CUST0007" not in str(result)
    assert tool(http, headers, "create_ticket", topic="claim", summary="private")[
        "isError"
    ]
    assert conn.execute("SELECT count(*) FROM tickets").fetchone() == (0,)
    conn.execute("UPDATE customer_sessions SET expires_at=now()")
    assert http.post("/mcp", headers=headers).status_code == 401


def test_mcp_owner_and_live_claims(client):
    http, conn = client
    a = login(client, "0000000004")
    b = login(client, "0000000007")
    for headers, policy, claim, other in [
        (a, "POL0004", "CLM0001", "CLM0002"),
        (b, "POL0007", "CLM0002", "CLM0001"),
    ]:
        policies = tool(http, headers, "get_policy")["structuredContent"]["policies"]
        assert [p["id"] for p in policies] == [policy]
        claims = tool(http, headers, "get_claim_status")["structuredContent"]["claims"]
        assert [c["id"] for c in claims] == [claim]
        for unavailable in (other, "CLM9999"):
            result = tool(http, headers, "get_claim_status", claim_id=unavailable)
            assert result["structuredContent"] == {"claims": []}
    conn.execute("UPDATE claims SET status='under_review' WHERE id='CLM0001'")
    fresh = tool(http, a, "get_claim_status", claim_id="CLM0001")
    assert fresh["structuredContent"]["claims"][0]["status"] == "under_review"
    conn.execute("ALTER TABLE claims RENAME TO missing_claims")
    failed = tool(http, a, "get_claim_status")
    assert failed["isError"] and "missing_claims" not in str(failed)


def test_mcp_ticket_retry_and_ownership(client):
    http, conn = client
    ids = []
    for phone, owner in [("0000000004", "CUST0004"), ("0000000007", "CUST0007")]:
        headers = login(client, phone)

        def create(headers=headers):
            return tool(http, headers, "create_ticket", topic="claim")[
                "structuredContent"
            ]["ticket"]

        ticket = create()
        assert ticket["status"] == "open" and create() == ticket
        ids.append(ticket["id"])
        assert conn.execute(
            "SELECT customer_id FROM tickets WHERE id=%s", (ticket["id"],)
        ).fetchone() == (owner,)
    assert len(set(ids)) == 2
    assert conn.execute("SELECT count(*) FROM tickets").fetchone() == (2,)
