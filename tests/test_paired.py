import re
from collections import Counter
from pathlib import Path

import pytest

from app.rag import documents
from evals import paired


def test_question_sets_are_balanced_and_distinct():
    seen = set()

    def normalize(text):
        return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()

    previous = [
        p for p in Path("evals").glob("*.json") if not p.name.startswith("paired_")
    ]
    prior = normalize(" ".join(p.read_text() for p in previous))
    for split, n in (
        ("cases", 10),
        ("holdout", 4),
        ("recovery", 12),
        ("directory", 15),
    ):
        rows = paired.cases(split)
        counts = Counter(code for code, _, _ in rows)
        assert len(counts) == 10 and set(counts.values()) == {n}
        for _, _, q in rows:
            key = normalize(q)
            assert key not in seen and key not in prior
            seen.add(key)


def test_metrics_use_paired_section_ranks():
    a, b = ["1", 1], ["2", 1]
    rows = [
        {"expected": "1", "hybrid": [b, a], "semantic": [a, b]},
        {"expected": "1", "hybrid": [], "semantic": []},
        {"expected": "2", "hybrid": [a, b], "semantic": [a, b]},
    ]
    assert paired.metrics(rows, 1) == {
        "n": 3,
        "hybrid": 0,
        "semantic": 1,
        "wins": 1,
        "losses": 0,
        "p": 1,
    }
    assert paired.metrics(rows, 3)["hybrid"] == paired.metrics(rows, 3)["semantic"] == 2


def test_ranker_never_sees_labels(monkeypatch):
    from app.rag.chunk import PolicyChunk

    clauses = (
        PolicyChunk("X", "Example", "2", "A", "First", "Example text", "demo.pdf"),
        PolicyChunk("X", "Example", "2", "B", "Second", "Other text", "demo.pdf"),
    )
    monkeypatch.setattr(
        paired,
        "candidates",
        lambda code, q, selection: ("masked", ("X", "2"), clauses, False, clauses),
    )

    def order(query, candidates):
        assert query == "masked" and candidates == clauses
        return candidates[::-1]

    result = paired.run_case(("X", "B", "question"), order)
    assert result["state"] == "ranked"
    monkeypatch.setattr(documents, "catalog", lambda: {"X": "path"})
    monkeypatch.setattr(documents, "index", lambda path: documents.Index(clauses))
    paired.validate([("X", "B", "question")], [result])
    for replacement in (
        {"version": "3"},
        {"semantic": [["A", 1]]},
        {"state": "fallback"},
    ):
        with pytest.raises(ValueError):
            paired.validate([("X", "B", "question")], [result | replacement])


def test_quota_failure_cannot_turn_into_a_success(monkeypatch):
    from unittest.mock import Mock

    unavailable = Mock(side_effect=OSError)
    monkeypatch.setattr(paired.rerank, "order", unavailable)
    monkeypatch.setattr(paired.time, "sleep", lambda _: None)
    with pytest.raises(OSError):
        paired.PacedRanker("us-west-2", 31)("safe", ())
    assert unavailable.call_count == 3


def test_new_holdout_uses_different_plan_section_pairs():
    def pairs(split):
        return {(code, section) for code, section, _ in paired.cases(split)}

    assert not pairs("cases") & pairs("holdout")
    assert not pairs("recovery") & (pairs("cases") | pairs("holdout"))
    assert not pairs("directory") & (
        pairs("cases") | pairs("holdout") | pairs("recovery")
    )


@pytest.mark.skipif(not documents.ROOT.exists(), reason="external PDF corpus")
@pytest.mark.parametrize("split", ["cases", "holdout"])
def test_recorded_rankings_are_complete_and_source_checked(split):
    import json

    rows = paired.cases(split)
    results = json.loads(Path(f"evals/paired_{split}.json").read_text())
    paired.validate(rows, results)
    assert (
        paired.metrics(results, 20)["wins"]
        == paired.metrics(results, 20)["losses"]
        == 0
    )
    for row in results:
        if split == "cases":
            assert row["strict"] == row["hybrid"]
            assert row["raw"] == row["semantic"]
        if row["state"] != "ranked":
            assert row["hybrid"] == row["semantic"]
