import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from time import sleep
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app.api import chat, chat_runtime
from app.api.public_cache import TTL, PublicCache
from app.main import app
from app.rag import documents


def answer():
    return chat.ChatResponse(
        status="answered",
        path="local",
        answer="Public clause",
        citations=[
            chat.Citation(
                plan_id="DEMO",
                plan_name="Demo",
                version="1",
                section="1",
                heading="Cover",
                excerpt="Public clause",
            )
        ],
    )


def test_keys_invalidate_on_changed_content_and_configuration(tmp_path):
    path = tmp_path / "Policy.md"
    path.write_text("First")
    cache = PublicCache(namespace="test")
    key = cache.key("query", False, [path])
    assert key == PublicCache(namespace="test").key("query", False, [path])
    assert key != PublicCache(namespace="other").key("query", False, [path])
    assert key != cache.key("query", True, [path])
    path.write_text("Other")
    assert key != cache.key("query", False, [path])
    assert "query" not in key


def test_redis_failure_preserves_local_response():
    cache = PublicCache()
    cache.redis = Mock()
    for method in [cache.redis.get, cache.redis.set, cache.redis.lock]:
        method.side_effect = RedisConnectionError("connection unavailable")
    compute = Mock(return_value=answer())
    result = cache.resolve("key", compute, chat_runtime.Trace())
    result.answer = "changed"
    assert cache.resolve("key", compute, chat_runtime.Trace()).answer == "Public clause"
    compute.assert_called_once()


def test_ineligible_entries_rejected_on_both_boundaries():
    cache = PublicCache()
    cache.redis = Mock()
    for changes in [
        {"conversation_id": uuid4()},
        {"path": "mixed"},
        {"path": "fallback"},
        {"path": "payment"},
        {"status": "abstained"},
        {"citations": []},
        {"history_error": True},
    ]:
        obj = answer().model_copy(update=changes)
        cache.write("key", obj)
        cache.redis.get.return_value = obj.model_dump_json()
        assert cache.read("key") is None
    cache.redis.set.assert_not_called()
    cache.redis.get.return_value = b"broken"
    assert cache.read("key") is None


@pytest.fixture
def workers():
    url = os.getenv("TEST_REDIS_URL")
    if not url:
        pytest.skip("requires an isolated Redis test server")
    namespace = uuid4().hex
    caches = [PublicCache(url, namespace) for _ in range(2)]
    try:
        yield caches
    finally:
        for cache in caches:
            cache.close()


@pytest.mark.usefixtures("markdown_catalog")
def test_cross_worker_chat_and_private_bypass(workers, monkeypatch):
    first, second = workers
    message = "What is the room rent for Setu Family?"
    with TestClient(app) as http:
        monkeypatch.setattr(chat_runtime, "cache", first)
        original = http.post("/chat", json={"message": message})
        assert original.json()["status"] == "answered"
        monkeypatch.setattr(chat_runtime, "cache", second)
        with monkeypatch.context() as patch:
            patch.setattr(
                chat,
                "dispatch_question",
                Mock(side_effect=AssertionError("unexpected recomputation")),
            )
            assert (
                http.post("/chat", json={"message": message}).json() == original.json()
            )
        monkeypatch.setattr(
            second, "resolve", Mock(side_effect=AssertionError("private cache access"))
        )
        for text in [
            "Show my claims",
            "What is my policy room rent?",
            "Setu Family room rent and my payments",
            "user@example.org Setu Family room rent?",
        ]:
            http.post("/chat", json={"message": text})


def test_real_redis_concurrent_miss_and_expiry(workers):
    first, second = workers
    key = first.key("question", False)
    barrier = Barrier(2)

    def slow():
        sleep(0.25)
        return answer()

    compute = Mock(side_effect=slow)

    def request(worker):
        barrier.wait(timeout=3)
        return worker.resolve(key, compute, chat_runtime.Trace())

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(request, workers)) == [answer(), answer()]
    compute.assert_called_once()
    assert 0 < first.redis.ttl(key) <= TTL
    assert first.redis.exists(key + ":lock") == 0
    first.redis.pexpire(key, 1)
    sleep(0.02)
    assert second.read(key) is None
    with pytest.raises(RuntimeError):
        first.resolve(key, Mock(side_effect=RuntimeError), chat_runtime.Trace())
    assert first.redis.exists(key + ":lock") == 0


@pytest.mark.skipif(not documents.ROOT.exists(), reason="external PDF corpus")
def test_pdf_code_and_number_bypass(workers, monkeypatch):
    first, second = workers
    with TestClient(app) as http:
        monkeypatch.setattr(chat_runtime, "cache", first)
        message = "AAR01 room rent limit?"
        result = http.post("/chat", json={"message": message}).json()
        assert result["path"] == "documents"
        monkeypatch.setattr(chat_runtime, "cache", second)
        with monkeypatch.context() as patch:
            patch.setattr(
                chat,
                "document_answer",
                Mock(side_effect=AssertionError("PDF cache miss")),
            )
            assert http.post("/chat", json={"message": message}).json() == result
        monkeypatch.setattr(
            second, "resolve", Mock(side_effect=AssertionError("numeric access"))
        )
        assert (
            http.post(
                "/chat",
                json={
                    "message": "AAR01: Zone B annual premium at age 61 for INR 700,000?"
                },
            ).json()["status"]
            == "answered"
        )


def test_hosted_guest_cache_isolation(monkeypatch):
    from contextlib import nullcontext

    from app.agents import converse
    from app.api import auth

    monkeypatch.setenv("LLM_ENABLED", "true")
    monkeypatch.setenv("MOCK_AUTH_ENABLED", "true")
    reserve = Mock(return_value=True)
    monkeypatch.setattr(chat_runtime, "allow_ai", reserve)
    monkeypatch.setattr(auth, "connect", lambda: nullcontext(None))
    monkeypatch.setattr(auth, "owner", lambda *_: "member")

    def respond(body, turns, owner, backend, emit):
        result = answer()
        result.path = "policy"
        if owner:
            result.answer = "Account-specific reply"
        backend.redacted = "sensitive" in body.message
        return result, "restricted" in body.message

    mock = Mock(side_effect=respond)
    monkeypatch.setattr(converse, "respond", mock)
    with TestClient(app) as client:
        query = {"message": "What is covered by Aarogya Essential?"}
        assert client.post("/chat", json=query).json()["answer"] == "Public clause"
        stream = client.post(
            "/chat", json=query, headers={"Accept": "text/event-stream"}
        )
        assert "event: done" in stream.text and "Public clause" in stream.text
        assert reserve.call_count == mock.call_count == 1
        assert (
            client.post(
                "/chat", json=query, headers={"Authorization": "Bearer member"}
            ).json()["answer"]
            == "Account-specific reply"
        )
        assert client.post("/chat", json=query).json()["answer"] == "Public clause"
        assert mock.call_count == 2
        for message in [
            "my policy",
            "pay_fixture",
            "sensitive case",
            "restricted case",
        ]:
            before = mock.call_count
            for _ in range(2):
                assert (
                    client.post("/chat", json={"message": message}).status_code == 200
                )
            assert mock.call_count == before + 2


def test_slow_public_miss_has_one_compute_across_workers(workers):
    key = workers[0].key("slow public request", False)
    barrier = Barrier(6)
    traces = [chat_runtime.Trace() for _ in range(6)]

    def slow():
        sleep(5.5)  # Longer than the old lock acquisition timeout.
        return answer()

    compute = Mock(side_effect=slow)

    def request(i):
        barrier.wait(timeout=5)
        return workers[i % 2].resolve(key, compute, traces[i])

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert list(pool.map(request, range(6))) == [answer()] * 6
    compute.assert_called_once()
    assert sum(trace.cache == "hit" for trace in traces) == 5
    assert not workers[0].redis.exists(key + ":lock")


def test_wait_timeout_never_starts_duplicate_work(workers, monkeypatch):
    from fastapi import HTTPException

    from app.api import public_cache

    first, second = workers
    key = first.key("busy", False)
    monkeypatch.setattr(public_cache, "WAIT_SECONDS", 0.05)
    compute = Mock(return_value=answer())
    with first.redis.lock(key + ":lock", timeout=10) as owner:
        with pytest.raises(HTTPException) as caught:
            second.resolve(key, compute, chat_runtime.Trace())
        assert caught.value.status_code == 503
        assert owner.owned()
        compute.assert_not_called()
    assert second.resolve(key, compute, chat_runtime.Trace()) == answer()


def test_disconnected_follower_does_not_compute_or_unlock(workers):
    from threading import Event

    from app import aws

    first, second = workers
    key = first.key("cancelled", False)
    signal = Event()
    signal.set()
    compute = Mock()
    token = aws.disconnect.set(signal)
    try:
        with first.redis.lock(key + ":lock", timeout=10) as owner:
            with pytest.raises(aws.Disconnected):
                second.resolve(key, compute, chat_runtime.Trace())
            compute.assert_not_called()
            assert owner.owned()
    finally:
        aws.disconnect.reset(token)
