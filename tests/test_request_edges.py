import asyncio
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException, Request

from app import aws
from app.api import claims, email_auth
from app.api.body_limit import bounded
from app.rag import production


def test_disappearing_challenge(monkeypatch):
    db = Mock()
    db.execute.return_value.fetchone.return_value = None
    monkeypatch.setattr(email_auth.auth, "transaction", lambda: nullcontext(db))
    with pytest.raises(HTTPException) as error:
        email_auth.issue(SimpleNamespace(email="test@example.com"))
    assert error.value.status_code == 429
    assert error.value.headers["Retry-After"] == "1"


def test_aborted_body():
    async def receive():
        return {"type": "http.disconnect"}

    with pytest.raises(HTTPException) as error:
        asyncio.run(bounded(Request({"type": "http", "headers": []}, receive), 10))
    assert error.value.status_code == 400


def test_worker_disconnect(monkeypatch):
    flag = Event()
    flag.set()
    token = aws.disconnect.set(flag)
    monkeypatch.setattr(production.embed, "invoke", lambda _: {})
    monkeypatch.setattr(production.embed, "validate", lambda _: None)
    try:
        with pytest.raises(aws.Disconnected):
            production.search(
                SimpleNamespace(catalog={"a": 1}), "query", [], False, True, "region"
            )
    finally:
        aws.disconnect.reset(token)


@pytest.mark.parametrize(
    ("action", "revision", "status"),
    [("approve", 1, 422), ("approve", 2, 409), ("respond", 1, 403)],
)
def test_claim_preflight(monkeypatch, action, revision, status):
    monkeypatch.setattr(claims, "actions", lambda *_: ["approve"])
    with pytest.raises(HTTPException) as error:
        claims.validate_action(
            {"revision": 1},
            "officer",
            "test",
            SimpleNamespace(action=action, revision=revision, attachments=[1]),
        )
    assert error.value.status_code == status
