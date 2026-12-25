import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.llm.bedrock import Bedrock
from app.llm.policy import answer_from_evidence, answer_policy
from app.llm.router import Completion, ModelError, Router, Settings, Target, Unavailable
from app.rag.chunk import load_chunks
from app.rag.hybrid import Evidence


def setup_router(text='{"ids":[1]}', **kwargs):
    provider = Mock()
    provider.generate.return_value = Completion(text, 100, 10)
    settings = Settings(
        _env_file=None,
        enabled=True,
        provider="fake",
        model_id="first",
        fallback=kwargs.get("fallback"),
        routes=kwargs.get("routes", {}),
    )
    return Router(settings, {"fake": provider}), provider


def evidence(plan):
    clause = next(
        c for c in load_chunks() if c.plan_id == plan and c.clause_id == "7.5"
    )
    return {(plan, "1.0"): Evidence((clause,), ())}


def test_disabled(monkeypatch):
    monkeypatch.delenv("LLM_ENABLED", raising=False)
    provider = Mock()
    with pytest.raises(ModelError, match="disabled"):
        Router(Settings(_env_file=None), {"bedrock": provider}).generate("", "")
    provider.generate.assert_not_called()


def test_route_cost_and_comparison():
    route = Target(
        provider="fake",
        model_id="second",
        input_usd_per_million=1,
        output_usd_per_million=2,
    )
    router, provider = setup_router('{"ids":[2,1]}', routes={"comparison": route})
    answer = answer_from_evidence(
        router, "compare", evidence("BASIC") | evidence("SENIOR")
    )
    assert answer.usage.model_id == "second"
    assert answer.usage.estimated_usd == pytest.approx(0.00012)
    assert answer.usage.latency_ms >= 0
    assert len(answer.citations) == 2 and not answer.abstained
    assert "Setu Senior v1.0 §7 — Exclusions: treatment outside India" in answer.text
    assert "7.5" not in answer.text
    assert provider.generate.call_count == 1


@pytest.mark.parametrize(
    "text",
    [
        '{"ids":[]}',
        '{"ids":[0]}',
        '{"ids":[1,1]}',
        '{"ids":[2]}',
        '{"ids":[true]}',
        '{"ids":[1],"answer":"Approved"}',
        "approved",
    ],
)
def test_invalid_selection_abstains(text):
    router, _ = setup_router(text)
    answer = answer_from_evidence(router, "question", evidence("BASIC"))
    assert answer.abstained and not answer.citations and "ticket" in answer.text


def test_missing_scope_and_empty_evidence():
    router, provider = setup_router()
    assert answer_from_evidence(router, "q", {}).abstained
    with pytest.raises(ValueError, match="scope"):
        answer_from_evidence(
            router, "q", {("FAMILY", "1.0"): next(iter(evidence("BASIC").values()))}
        )
    provider.generate.assert_not_called()
    assert answer_from_evidence(
        router, "q", evidence("BASIC") | evidence("FAMILY")
    ).abstained


def test_fallback_only_on_availability():
    router, provider = setup_router(fallback=Target(provider="fake", model_id="backup"))
    provider.generate.side_effect = [Unavailable(), Completion("ok", 1, 1)]
    _, usage = router.generate("", "")
    assert usage.fallback and usage.model_id == "backup" and usage.estimated_usd is None
    provider.generate.side_effect = ModelError("timeout")
    with pytest.raises(ModelError):
        router.generate("", "")
    assert provider.generate.call_count == 3


def test_cli_request(monkeypatch):
    def run(cmd, **kwargs):
        assert "private prompt" not in str(cmd)
        assert kwargs["env"]["AWS_MAX_ATTEMPTS"] == "1"
        path = Path(cmd[cmd.index("--cli-input-json") + 1].removeprefix("file://"))
        body = json.loads(path.read_text())
        assert (
            body["modelId"] == "alternate"
            and body["messages"][0]["content"][0]["text"] == "private prompt"
        )
        data = {
            "stopReason": "end_turn",
            "output": {"message": {"content": [{"text": "ok"}]}},
            "usage": {"inputTokens": 5, "outputTokens": 2},
        }
        return SimpleNamespace(returncode=0, stdout=json.dumps(data))

    monkeypatch.setattr("app.llm.bedrock.subprocess.run", run)
    assert Bedrock().generate("alternate", "system", "private prompt") == Completion(
        "ok", 5, 2
    )


@pytest.mark.skipif(
    os.getenv("TEST_PGVECTOR") != "1",
    reason="requires local pgvector and cached query vectors",
)
def test_policy_integration():
    from app.db.policies import connect
    from evals.challenge import cached_queries
    from evals.questions import cases
    from evals.retrieval import checked_catalog

    router, provider = setup_router()
    row, vector = next(cached_queries(cases()[:1]))
    with connect() as conn:
        answer = answer_policy(
            conn, router, row["question"], vector, checked_catalog(conn)
        )
    assert not answer.abstained
    assert answer.citations == ("Setu Basic v1.0 §3",)
    assert provider.generate.call_count == 1


def test_comparison_budget_and_shared_evidence(monkeypatch):
    from evals import generation

    router, provider = setup_router()
    routers = {"a": router, "b": router}
    rows = [{"question": "Setu Basic abroad?"}]
    with pytest.raises(ValueError, match="budget"):
        list(generation.compare_models(None, rows, routers, max_calls=1))
    provider.generate.assert_not_called()
    monkeypatch.setattr(generation, "checked_catalog", lambda conn: {})
    monkeypatch.setattr(generation, "cached_queries", lambda rows: [(rows[0], [])])
    lookup = Mock(return_value=evidence("BASIC"))
    monkeypatch.setattr(generation, "hybrid_search", lookup)
    answers = list(generation.compare_models(None, rows, routers, max_calls=2))
    assert len(answers) == 2 and lookup.call_count == 1
    assert provider.generate.call_args_list[0] == provider.generate.call_args_list[1]
