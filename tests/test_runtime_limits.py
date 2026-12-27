from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore, Event
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app import aws
from app.api import chat, chat_runtime
from app.main import app


def test_aws_backpressure_and_release(monkeypatch):
    slots = BoundedSemaphore(1)
    monkeypatch.setattr(aws, "_slots", slots)
    request = Mock(side_effect=[RuntimeError, {"ok": True}])
    monkeypatch.setattr(aws, "_request", request)
    with slots, pytest.raises(aws.ServiceUnavailable):
        aws.call("provider", "operation")
    request.assert_not_called()
    with pytest.raises(RuntimeError):
        aws.call("provider", "operation")
    assert aws.call("provider", "operation") == {"ok": True}


def test_slow_chat_does_not_block_health(monkeypatch):
    entered = Event()
    release = Event()
    monkeypatch.setenv("CHAT_CONCURRENCY", "1")

    def blocked(*args):
        entered.set()
        assert release.wait(5)
        return chat.ChatResponse(status="abstained", answer="No evidence")

    monkeypatch.setattr(chat, "handle_chat", blocked)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as pool:
        slow = pool.submit(client.post, "/chat", json={"message": "One request"})
        try:
            assert entered.wait(2)
            assert (
                pool.submit(client.get, "/health").result(timeout=2).status_code == 200
            )
            assert not slow.done()
        finally:
            release.set()
        assert "queue;dur=" in slow.result().headers["server-timing"]


def test_rolling_p95():
    window = chat_runtime.LatencyWindow(size=20)
    for ms in range(1, 22):
        value = window.observe(ms)
    assert value == 20
