"""Keep tests offline even when the developer has enabled paid chat locally."""

import pytest


@pytest.fixture(autouse=True)
def disable_live_chat(monkeypatch):
    from app.api import chat_runtime

    monkeypatch.setattr(chat_runtime, "cache", chat_runtime.PublicCache())
    monkeypatch.setenv("EMAIL_AUTH_ENABLED", "false")
    monkeypatch.setenv("EMAIL_USER", "")
    monkeypatch.setenv("EMAIL_PASS", "")
    monkeypatch.setenv("CLAIM_BUCKET", "")
    monkeypatch.setenv("CLAIM_AI_ENABLED", "false")
    monkeypatch.setenv("CHAT_PDF_VECTORS", "false")
    monkeypatch.setenv("LLM_ENABLED", "false")
    monkeypatch.setenv("CHAT_ENABLED", "true")
    monkeypatch.setenv("CHAT_INTENT_MODEL_ENABLED", "false")
    monkeypatch.setenv("CHAT_INTENT_MODEL_ALL_REQUESTS", "false")


@pytest.fixture
def markdown_catalog(monkeypatch):
    """Exercise the original Markdown fixtures separately from the PDF storefront."""
    from app.rag.settings import settings

    monkeypatch.setattr(settings, "documents_only", False)
