"""Keep tests offline even when the developer has enabled paid chat locally."""

import pytest


@pytest.fixture(autouse=True)
def disable_live_chat(monkeypatch):
    monkeypatch.setenv("LLM_ENABLED", "false")
    monkeypatch.setenv("CHAT_ENABLED", "true")
    monkeypatch.setenv("CHAT_INTENT_MODEL_ENABLED", "false")
    monkeypatch.setenv("CHAT_INTENT_MODEL_ALL_REQUESTS", "false")
