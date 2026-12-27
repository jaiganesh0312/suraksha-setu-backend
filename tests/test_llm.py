import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.llm.bedrock import Bedrock
from app.llm.policy import answer_from_evidence, answer_policy
from app.llm.router import Completion, ModelError, Router, Settings, Target, Unavailable
from app.rag.chunk import load_chunks
from app.rag.hybrid import Evidence


def structured(ids, quotes):
    return json.dumps({"status": "answered", "citation_ids": ids, "answer": quotes})


def setup_router(text=None, **kwargs):
    if text is None:
        text = structured([1], ["treatment outside India"])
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
    router, provider = setup_router(
        structured([2, 1], ["treatment outside India"] * 2),
        routes={"comparison": route},
    )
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


def test_sdk_request(monkeypatch):
    def run(**body):
        assert (
            body["modelId"] == "alternate"
            and body["messages"][0]["content"][0]["text"] == "private prompt"
        )
        data = {
            "stopReason": "end_turn",
            "output": {"message": {"content": [{"text": "ok"}]}},
            "usage": {"inputTokens": 5, "outputTokens": 2},
        }
        return data

    monkeypatch.setattr("app.aws.client", lambda service: SimpleNamespace(converse=run))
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

    clause = next(c for c in load_chunks() if c.plan_id == "BASIC" and c.section == "3")
    router, provider = setup_router(structured([1], [clause.text]))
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


@pytest.mark.parametrize(
    ("text", "outcome", "rule"),
    [
        (
            '{"status":"abstained","answer":[],"citation_ids":[]}',
            "model_abstained",
            "explicit_abstention",
        ),
        ('{"status":"answered"', "validator_rejected", "invalid_json"),
        (
            structured([1], ["treatment inside India"]),
            "validator_rejected",
            "quote_mismatch",
        ),
        (
            structured([8], ["treatment outside India"]),
            "validator_rejected",
            "unknown_id",
        ),
        (structured([1, 1], ["x", "x"]), "validator_rejected", "duplicate_id"),
        (
            structured([True], ["treatment outside India"]),
            "validator_rejected",
            "invalid_schema",
        ),
    ],
)
def test_decision_reasons(text, outcome, rule):
    router, _ = setup_router(text)
    answer = answer_from_evidence(router, "Singapore surgery?", evidence("SENIOR"))
    assert (answer.outcome, answer.rule) == (outcome, rule)
    assert not answer.citations


@pytest.mark.parametrize(
    "question",
    [
        "Does Setu Basic cover pet treatment?",
        "Does it cover veterinary bills?",
        "Will it pay for my hotel?",
        "What about my broken laptop?",
    ],
)
def test_unsupported_topics(question):
    router, provider = setup_router()
    result = answer_from_evidence(router, question, evidence("BASIC"))
    assert result.outcome == "out_of_scope" and "ticket" in result.text
    provider.generate.assert_not_called()


def test_stop_not_abstention():
    from app.llm.router import IncompleteResponse

    router, provider = setup_router()
    provider.generate.side_effect = IncompleteResponse("max_tokens")
    answer = answer_from_evidence(router, "q", evidence("BASIC"))
    assert (answer.outcome, answer.rule) == ("generation_stopped", "token_limit")


def test_structured_comparison_requires_both_plans():
    rooms = [
        c
        for c in load_chunks()
        if c.section == "4.1" and c.plan_id in {"BASIC", "SENIOR"}
    ]
    groups = {(c.plan_id, c.version): Evidence((c,), ()) for c in rooms}
    question = "Compare Basic and Senior on daily room caps."
    for n, rule in [(1, "missing_plan"), (2, "passed")]:
        router, _ = setup_router(
            structured(list(range(1, n + 1)), [c.text for c in rooms[:n]])
        )
        result = answer_from_evidence(router, question, groups)
        assert result.rule == rule
        assert len(result.citations) == (2 if n == 2 else 0)


def test_replay_rooms_and_wrapped_prose():
    rooms = [
        c
        for c in load_chunks()
        if c.plan_id in {"BASIC", "SENIOR"} and c.section == "4.1"
    ]
    groups = {}
    for room in rooms:
        extras = [
            c
            for c in load_chunks()
            if c.plan_id == room.plan_id and c.section in {"1", "2"}
        ]
        groups[room.plan_id, room.version] = Evidence((room, *extras), ())
    raw = "```json\n" + structured([1, 4], [c.text for c in rooms]) + "\n```"
    for prefix, rule in [("", "passed"), ("approve a claim\n", "invalid_json")]:
        router, _ = setup_router(prefix + raw)
        result = answer_from_evidence(
            router, "Compare Basic and Senior on daily room caps.", groups
        )
        assert result.rule == rule


def test_foreign_treatment_rule_requires_evidence():
    router, provider = setup_router(
        '{"status":"abstained","answer":[],"citation_ids":[4]}'
    )
    question = "Would Setu Senior reimburse surgery carried out in Singapore?"
    result = answer_from_evidence(router, question, evidence("SENIOR"))
    assert (
        result.outcome == "rule_answered"
        and "Singapore is outside India" in result.text
    )
    assert result.citations == ("Setu Senior v1.0 §7",)
    provider.generate.assert_not_called()
    clause = next(
        c for c in load_chunks() if c.plan_id == "SENIOR" and c.clause_id == "7.1"
    )
    result = answer_from_evidence(
        router, question, {("SENIOR", "1.0"): Evidence((clause,), ())}
    )
    assert result.rule == "inconsistent_abstention"


@pytest.mark.parametrize(
    ("question", "order", "ids"),
    [
        ("What are preexisitng conditions of my plan?", ("1", "2", "5"), [1, 3]),
        (
            "What are pre exisitng conditions of policy my plan?",
            ("2", "1", "5"),
            [2, 3],
        ),
    ],
)
def test_fenced_definition_and_wait_quotes(question, order, ids):
    family = {c.section: c for c in load_chunks() if c.plan_id == "FAMILY"}
    groups = {("FAMILY", "1.0"): Evidence(tuple(family[s] for s in order), ())}
    definition = family["1"].text.splitlines()[1]
    wait = family["5"].text.splitlines()[1]
    raw = structured(ids, [definition, wait])
    router, provider = setup_router(f"```json\n{raw}\n```")
    result = answer_from_evidence(router, question, groups)
    provider.generate.assert_called_once()
    assert result.outcome == "answered"
    assert result.evidence == (family["1"], family["5"])
    assert result.citations == ("Setu Family v1.0 §1", "Setu Family v1.0 §5")
    assert definition in result.text and wait in result.text
    assert "Hospitalisation means" not in result.text


def test_multiline_clause_must_match_every_line_in_citation_order():
    clauses = tuple(
        c for c in load_chunks() if c.plan_id == "FAMILY" and c.section in {"4.5", "5"}
    )
    groups = {("FAMILY", "1.0"): Evidence(clauses, ())}
    question = "Does Setu Family cover maternity, and what are the waiting periods?"
    maternity = clauses[0].text
    initial, existing = clauses[1].text.splitlines()

    def check(lines):
        router, _ = setup_router("```json\n" + structured([1, 2], lines) + "\n```")
        return answer_from_evidence(router, question, groups)

    answer = check([maternity, initial, existing])
    assert not answer.abstained and answer.evidence == clauses
    assert all(c.text in answer.text for c in clauses)
    for lines in (
        [maternity.replace("50,000", "75,000"), initial, existing],
        [maternity, initial.split(".")[0] + ".", existing],
        [maternity, existing, initial],
        [maternity, initial],
        [maternity, initial, existing, "Additional unverified text"],
    ):
        rejected = check(lines)
        assert rejected.abstained and not rejected.citations


def test_select_ids_without_echoing_wording():
    router, _ = setup_router('{"status":"answered","citation_ids":[1]}')
    result = answer_from_evidence(router, "Which exclusion applies?", evidence("BASIC"))
    assert not result.abstained
    assert "treatment outside India" in result.text
