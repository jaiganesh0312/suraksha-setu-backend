from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app import aws
from app.api.chat_runtime import Trace
from app.rag.chunk import load_chunks
from app.rag.hybrid import Evidence
from app.rag.rerank import rerank


@pytest.mark.parametrize(
    "mode", ["success", "duplicate", "timeout", "wrong_scope", "disabled", "oversized"]
)
def test_bounded_semantic_rerank(mode, monkeypatch):
    backend = SimpleNamespace(trace=Trace(), rerank_region="us-west-2")
    base = load_chunks()[0]
    scope = (base.plan_id, base.version)
    clauses = tuple(replace(base, section=str(i)) for i in range(23))
    groups = {scope: Evidence(clauses, ())}
    rows = [{"index": i, "relevanceScore": 0.5} for i in reversed(range(20))]
    request = Mock(return_value={"results": rows})
    monkeypatch.setattr(aws, "call", request)
    if mode == "duplicate":
        rows[-1]["index"] = 1
    if mode == "timeout":
        request.side_effect = OSError
    if mode == "disabled":
        backend.rerank_region = None
    if mode == "oversized":
        groups.update({(str(i), "2"): Evidence((), ()) for i in range(3)})
    if mode == "wrong_scope":
        groups[scope] = Evidence((replace(base, version="99"),), ())
        with pytest.raises(ValueError):
            rerank(backend, "masked", groups, {scope: clauses}, 3)
        request.assert_not_called()
        return
    result = rerank(backend, "masked", groups, {scope: clauses}, 3)
    if mode in {"disabled", "oversized"}:
        request.assert_not_called()
        assert result is groups
        return
    assert len(request.call_args.kwargs["sources"]) == 20
    assert request.call_args.kwargs["queries"][0]["textQuery"]["text"] == "masked"
    assert result[scope].ranked == (
        clauses[19:16:-1] if mode == "success" else clauses[:3]
    )


def test_throttling_reverts_whole_comparison_and_stops_spending(monkeypatch):
    backend = SimpleNamespace(trace=Trace(), rerank_region="us-west-2")
    chunks = load_chunks()
    scopes = sorted({(c.plan_id, c.version) for c in chunks})
    corpora = {
        scope: tuple(c for c in chunks if (c.plan_id, c.version) == scope)[:2]
        for scope in scopes
    }
    groups = {s: Evidence(cs, ()) for s, cs in corpora.items()}
    request = Mock(
        side_effect=[
            {
                "results": [
                    {"index": 1, "relevanceScore": 0.8},
                    {"index": 0, "relevanceScore": 0.2},
                ]
            },
            aws.ServiceUnavailable(),
        ]
    )
    monkeypatch.setattr(aws, "call", request)
    result = rerank(backend, "masked", groups, corpora, 1)
    assert len(result) == 3 and request.call_count == 2
    assert all(group.ranked == corpora[scope][:1] for scope, group in result.items())


def test_operative_clause_takes_priority_only_for_same_subject_and_source():
    from app.rag.rerank import prefer_rule

    definition = replace(
        load_chunks()[0],
        heading="Clinic Visit",
        text="Clinic visit means a consultation.",
    )
    rule = replace(
        definition, heading="Clinic Visits", text="Up to five consultations."
    )
    unrelated = replace(rule, heading="Clinic visits abroad")
    candidates = (definition, unrelated, rule)
    assert prefer_rule("How many visits can I claim?", candidates) == (
        rule,
        definition,
        unrelated,
    )
    assert prefer_rule("Define clinic visit", candidates) == candidates
    for other in (
        replace(rule, version="0"),
        replace(rule, source="other.pdf"),
        replace(rule, heading="Non-clinic visits"),
    ):
        assert prefer_rule("How many visits?", (definition, other)) == (
            definition,
            other,
        )
