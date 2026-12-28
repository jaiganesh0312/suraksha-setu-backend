import json
from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import Mock

import pytest

from app.llm.router import ModelError
from app.rag import documents, hybrid, pipeline, recovery
from app.rag.chunk import PolicyChunk


@pytest.fixture
def clauses():
    return tuple(
        PolicyChunk(
            "SEA", "Harbour", "4", str(i), heading, "Policy text " * 30, "test.pdf"
        )
        for i, heading in enumerate(
            ["Eligibility", "Extension", "Notices", "Cancellation", "Fees", "Procedure"]
        )
    )


@pytest.fixture
def router():
    client = Mock()
    client.settings.routes = {"directory": object()}
    client.generate.return_value = (
        '{"headings":["Unknown","Procedure","Procedure","Fees"]}',
        None,
    )
    return client


def expand(router, clauses, query="safe", limit=5):
    return recovery.expand(
        router, query, ("SEA", "4"), clauses, hybrid.Evidence(clauses[:1], ()), limit
    )


def test_directory_binds_to_existing_sources_only(router, clauses):
    result = expand(router, clauses)
    assert result.ranked == (clauses[0], clauses[5], clauses[4])
    assert result.ranked[1] is clauses[5]
    assert result.recovered
    assert expand(router, clauses, limit=2).ranked == result.ranked[:2]
    assert router.generate.call_args.kwargs == {"task": "directory"}
    payload = json.loads(router.generate.call_args.args[1])
    assert set(payload["index"]) == {c.heading for c in clauses}
    assert all(len(text) <= 140 for text in payload["index"].values())


def test_preserve_existing_results_on_failure(router, clauses):
    for raw in [
        "invalid",
        '{"headings":[1]}',
        '{"headings":["Procedure"],"answer":"no"}',
        '{"headings":["Unknown"]}',
        '{"headings":[]}',
    ]:
        router.generate.return_value = (raw, None)
        assert expand(router, clauses).ranked == clauses[:1]
    router.generate.side_effect = ModelError("unavailable")
    assert expand(router, clauses).ranked == clauses[:1]


def test_unsafe_or_ambiguous_directory_is_not_sent(router, clauses):
    for extra in [
        replace(clauses[0], section="77"),
        replace(clauses[0], version="5"),
        replace(clauses[0], source="other.pdf"),
        replace(clauses[0], plan_id="ELSE"),
        replace(clauses[0], heading="z" * 121),
    ]:
        assert expand(router, clauses + (extra,)).ranked == clauses[:1]
    large = tuple(replace(clauses[0], heading=str(i)) for i in range(129))
    expand(router, large)
    expand(router, clauses, "At age 34?")
    expand(router, clauses, "Define admission")
    router.settings.routes = {}
    expand(router, clauses)
    router.generate.assert_not_called()


def test_selection_path_uses_redacted_query_and_filters_variants(
    router, clauses, monkeypatch
):
    scope = ("SEA", "4")
    private = replace(clauses[1], variants=("Another option",))
    glossary = replace(clauses[2], text="A notice means a written request.")
    chunks = [clauses[0], private, glossary, *clauses[3:]]
    sources = pipeline.scoped([documents.Index(chunks)])
    backend = Mock(pdf_vectors=True, rerank_region=None, router=router)
    backend.redact.return_value = "safe query"
    backend.embed_query.return_value = {
        "embedding": [1.0] + [0.0] * 1023,
        "inputTextTokenCount": 1,
    }
    monkeypatch.setattr(pipeline.policies, "connect", lambda: nullcontext(Mock()))
    monkeypatch.setattr(pipeline, "ready", lambda *_: True)
    monkeypatch.setattr(
        hybrid, "retrieve", lambda *a, **kw: {scope: [(clauses[0], 0.9)]}
    )
    pipeline.hybrid(backend, "private", sources, lexical={scope: []})
    router.generate.assert_not_called()
    result = pipeline.hybrid(
        backend, "private", sources, lexical={scope: []}, for_selection=True
    )
    assert result[scope].ranked == (clauses[0], clauses[5], clauses[4])
    payload = json.loads(router.generate.call_args.args[1])
    assert payload["question"] == "safe query"
    assert private.heading not in payload["index"]
    assert glossary.heading not in payload["index"]


def test_empty_group_preserves_abstention(router, clauses):
    group = recovery.expand(
        router, "safe", ("SEA", "4"), clauses, hybrid.Evidence((), ()), 5
    )
    assert not group.ranked
    router.generate.assert_not_called()


@pytest.mark.skipif(not documents.ROOT.exists(), reason="external PDF corpus")
@pytest.mark.parametrize("split", ["misses", "directory"])
def test_recorded_directory_rankings(split):
    from pathlib import Path

    from evals import directory

    data = directory.rows(split)
    results = json.loads(Path(f"evals/paired_{split}.json").read_text())
    for row, result in zip(data, results, strict=True):
        directory.validate(row, result)
        if result["table"]:
            assert not result["usage"]
        if result["usage"]:
            [(model, inputs, outputs, latency)] = result["usage"]
            assert model and inputs > 0 and outputs > 0 and latency >= 0
    with pytest.raises(ValueError, match="Changed leader"):
        directory.validate(
            data[0], results[0] | {"hybrid": [[data[0][1], 1]], "semantic": []}
        )
    with pytest.raises(ValueError, match="Overrode empty retrieval"):
        directory.validate(data[0], results[0] | {"hybrid": []})
    with pytest.raises(ValueError, match="Invalid ranking"):
        directory.validate(data[0], results[0] | {"semantic": [["bogus", 1]]})
    with pytest.raises(ValueError, match="Missing reference"):
        directory.validate(data[0], results[0] | {"version": "unknown"})
