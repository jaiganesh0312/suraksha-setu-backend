from datetime import date
from time import sleep
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.api import chat, chat_runtime, claim_files, email_auth, member_documents
from app.llm import traces
from app.main import app
from app.mcp_server import server
from app.safety import public


def test_generated_records(monkeypatch):
    uid = uuid4()
    claim = "CLM-" + uid.hex
    policy = "POL" + uid.hex
    assert server.ClaimInput(claim_id=claim).claim_id == claim
    assert server.SummaryInput(policy_id=policy).policy_id == policy
    detector = Mock(return_value=[])
    monkeypatch.setattr(public, "detect_entities", detector)
    for value in [
        claim,
        policy,
        uid.hex,
        str(uid),
        "TKT" + uid.hex[:12],
        "pay_demo12",
        "order_demo12",
        "plink_demo12",
        "SS-R-" + uid.hex,
    ]:
        assert public.PRIVATE.search(value)
        assert value not in public.redact("status " + value)
        assert value not in detector.call_args.args[0]


def test_disabled_mail_and_streamed_limits(monkeypatch):
    monkeypatch.setenv("MOCK_AUTH_ENABLED", "true")
    monkeypatch.setenv("DEPLOYMENT_ENVIRONMENT", "test")
    monkeypatch.setenv("EMAIL_AUTH_ENABLED", "false")
    delivery = Mock()
    monkeypatch.setattr(email_auth, "deliver", delivery)
    client = TestClient(app)
    for route in ["otp", "access"]:
        assert (
            client.post(
                "/auth/email/" + route, json={"email": "fixture@example.com"}
            ).status_code
            == 404
        )
    delivery.assert_not_called()
    path = "/me/cases/CLM-" + uuid4().hex + "/check"
    assert client.post(path, content=iter([])).status_code == 401
    for url, limit in [(path, 13000000), ("/webhooks/razorpay", 1048576)]:
        assert client.post(url, headers={"content-length": "bad"}).status_code == 400
        assert client.post(url, content=iter([b"x" * limit, b"x"])).status_code == 413


def test_stream_failure_is_measured(monkeypatch, caplog):
    def fail(*args):
        sleep(0.03)
        raise RuntimeError("private details")

    observe = Mock(return_value=42)
    monkeypatch.setattr(chat_runtime.latency, "observe", observe)
    monkeypatch.setattr(chat, "handle_chat", fail)
    response = TestClient(app).post(
        "/chat", headers={"accept": "text/event-stream"}, json={"message": "hello"}
    )
    assert "event: error" in response.text and "event: done" not in response.text
    assert "private details" not in response.text + caplog.text
    observe.assert_called_once()
    assert observe.call_args.args[0] >= 29


def test_optional_diagnostics(tmp_path, monkeypatch):
    monkeypatch.setattr(traces, "DIRECTORY", tmp_path)
    monkeypatch.setenv("LLM_DIAGNOSTICS_ENABLED", "false")
    traces.record({})
    assert not list(tmp_path.iterdir())
    monkeypatch.setenv("LLM_DIAGNOSTICS_ENABLED", "true")
    monkeypatch.setenv("LLM_DIAGNOSTICS_MAX_FILES", "2")
    for _ in range(4):
        traces.record({})
    assert len(list(tmp_path.iterdir())) == 2
    monkeypatch.setattr(traces, "DIRECTORY", next(tmp_path.iterdir()))
    traces.record({})


def test_long_receipt():
    row = {
        "plan_name": "Fictional plan",
        "name": "Long name " * 18,
        "email": "demo" * 54 + "@example.com",
        "customer_id": str(uuid4()),
        "id": "POL" + uuid4().hex,
        "start_date": date.today(),
        "end_date": date.today(),
        "frequency": "monthly",
        "premium": 1200,
        "plan_id": "Plan",
        "wording_version": "1.2",
    }
    payment = {
        "id": uuid4().hex,
        "amount": 100,
        "paid_on": date.today(),
        "installment_no": 1,
        "method": "netbanking",
        "gateway_order": "order_demo",
        "payment_id": "pay_fixture",
    }
    text = claim_files.pdf_text(member_documents.render(row, payment))
    assert "2 of 2" in text and "Annual premium" in text
    assert text.count("Electronic document") == 2


def test_production_transport_has_no_implicit_loopback():
    settings = server.auth.AuthSettings(
        deployment_environment="production",
        mcp_allowed_hosts=["portal.example.com"],
        mcp_allowed_origins=["https://portal.example.com"],
    )
    security = server.transport_security(settings)
    assert security.enable_dns_rebinding_protection
    assert security.allowed_hosts == ["portal.example.com"]
    assert security.allowed_origins == ["https://portal.example.com"]


def test_worker_and_gateway_lifetimes():
    from app import resources

    pool = resources.workers("fixture", 1)
    client = resources.gateway_client()
    assert resources.gateway_client() is client
    assert resources.workers("fixture", 1) is pool
    resources.close()
    assert client.is_closed
    with pytest.raises(RuntimeError):
        pool.submit(lambda: None)
    with TestClient(app):
        assert resources.workers("fixture", 1).submit(lambda: 42).result() == 42
        assert not resources.gateway_client().is_closed
