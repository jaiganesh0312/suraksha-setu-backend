import json
from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import Mock

import pytest

from app.llm.router import ModelError
from app.rag import documents, hybrid, pipeline, recovery
from app.rag.chunk import PolicyChunk


def clause():
    return PolicyChunk(
        "OCEAN",
        "Example",
        "3",
        "17",
        "Extended cover",
        "A new limit applies.",
        "sample.txt",
    )


@pytest.mark.parametrize(
    "bad",
    [
        '{"ids":[0]}',
        '{"ids":[-1]}',
        '{"ids":[2]}',
        '{"ids":[1,1]}',
        '{"ids":[true]}',
        '{"ids":["1"]}',
        '{"ids":[1],"answer":"unsupported"}',
        '{"ids":[1,2,3,4]}',
        "invalid",
    ],
)
def test_reject_unverified_recovery(bad):
    router = Mock()
    router.generate.return_value = (bad, None)
    c = clause()
    with pytest.raises(ValueError):
        recovery.recover(router, "safe", ("OCEAN", "3"), [c], [c], 5)


def test_cross_scope_and_stale_sources_never_leave_worker():
    c = clause()
    router = Mock()
    for other in (
        replace(c, version="2"),
        replace(c, plan_id="Z"),
        replace(c, text="old"),
        replace(c, variants=("Restricted",)),
    ):
        with pytest.raises(ValueError):
            recovery.recover(router, "safe", ("OCEAN", "3"), [other], [c], 5)
    router.generate.assert_not_called()


def test_reserve_is_only_used_for_empty_hosted_search(monkeypatch):
    c = clause()
    clauses = [replace(c, section=str(i), text="word " * 160) for i in range(25)]
    sources = pipeline.scoped([documents.Index(clauses)])
    scope = next(iter(sources))
    backend = Mock(pdf_vectors=True, rerank_region=None)
    backend.redact.return_value = "safe query"
    backend.embed_query.return_value = {
        "embedding": [1.0] + [0.0] * 1023,
        "inputTextTokenCount": 1,
    }
    backend.router.generate.return_value = ('{"ids":[9]}', None)
    monkeypatch.setattr(pipeline.policies, "connect", lambda: nullcontext(Mock()))
    monkeypatch.setattr(pipeline, "ready", lambda *_: True)
    dense = Mock(return_value={scope: [(x, 0.12) for x in clauses]})
    monkeypatch.setattr(hybrid, "retrieve", dense)

    def lookup(hosted):
        return pipeline.retrieve("private", sources, backend, for_selection=hosted)[
            scope
        ].ranked

    assert not lookup(False)
    backend.router.generate.assert_not_called()
    assert lookup(True) == (clauses[8],)
    prompt = json.loads(backend.router.generate.call_args.args[1])
    assert prompt["question"] == "safe query" and len(prompt["clauses"]) == 20
    assert all(len(x["excerpt"]) <= 320 for x in prompt["clauses"])
    backend.router.generate.return_value = ('{"ids":[]}', None)
    assert not lookup(True)
    backend.router.generate.side_effect = ModelError("offline")
    assert not lookup(True)
    assert backend.trace.pdf_fallback is True
    backend.router.generate.reset_mock()
    dense.return_value = {scope: [(clauses[0], 0.9)]}
    assert lookup(True) == (clauses[0],)
    backend.router.generate.assert_not_called()


def test_complete_fence_only_and_recovery_context_survives_completion():
    c = clause()
    router = Mock()
    fenced = '```json\n{"ids":[1]}\n```'
    router.generate.return_value = (fenced, None)
    scope = c.plan_id, c.version
    group = recovery.recover(router, "extended cover", scope, [c], [c], 5)
    groups, _ = pipeline.complete(
        "extended cover", {scope: documents.Index([c])}, {scope: group}
    )
    assert groups[scope].recovered and groups[scope].ranked == (c,)
    router.generate.return_value = ("commentary\n" + fenced, None)
    with pytest.raises(ValueError):
        recovery.recover(router, "extended cover", scope, [c], [c], 5)


def test_no_recovery_across_plans(monkeypatch):
    one = clause()
    two = replace(one, plan_id="ALT", plan_name="Other", source="other.txt")
    sources = pipeline.scoped([documents.Index([c]) for c in [one, two]])
    monkeypatch.setattr(pipeline.policies, "connect", lambda: nullcontext(Mock()))
    monkeypatch.setattr(pipeline, "ready", lambda *_: True)
    monkeypatch.setattr(
        hybrid,
        "retrieve",
        lambda *a, **kw: {
            scope: [(index.chunks[0], 0.1)] for scope, index in sources.items()
        },
    )
    backend = Mock(pdf_vectors=True, rerank_region=None)
    backend.redact.return_value = "safe query"
    backend.embed_query.return_value = {
        "embedding": [1.0] + [0.0] * 1023,
        "inputTextTokenCount": 1,
    }
    groups = pipeline.retrieve("private", sources, backend, for_selection=True)
    assert not any(g.ranked for g in groups.values())
    backend.router.generate.assert_not_called()


@pytest.mark.skipif(not documents.ROOT.exists(), reason="external PDF corpus")
def test_checked_recovery_results():
    from evals import recovery as evaluation
    from evals.paired import cases

    rows = cases("recovery")
    results = json.loads(evaluation.RESULTS.read_text())
    evaluation.validate(rows, results)
    invalid = dict(results[0], version="unknown")
    with pytest.raises(ValueError):
        evaluation.validate(rows[:1], [invalid])
    invalid = dict(results[0], hybrid=[["invented", 1]], semantic=[])
    with pytest.raises(ValueError, match="reorder"):
        evaluation.validate(rows[:1], [invalid])
