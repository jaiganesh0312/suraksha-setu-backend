from dataclasses import replace
from itertools import pairwise

import pytest

from app.rag.chunk import chunk_policy, expand_context, load_chunks
from app.rag.split import SplitConfig, count_tokens


def test_snapshot_matches_baseline():
    assert load_chunks() == load_chunks(config=None)


@pytest.mark.parametrize(
    "body",
    [
        "Long clause. " * 400,
        "₹🙂" * 600,
        "a" * 5000,
        "First rule.\n\nAnother rule. " * 200,
    ],
)
def test_long_section(tmp_path, body):
    path = tmp_path / "TEST.md"
    path.write_text("# Test\nPlan code: TEST | Version: 1.0\n## 1. Terms\n" + body)
    parts = chunk_policy(path)
    assert len(parts) > 1
    assert len({p.citation for p in parts}) == 1
    assert parts[0].start == 0
    for i, p in enumerate(parts, 1):
        assert p.part == i
        assert count_tokens(p.embedding_text) <= 400
        assert body[p.start : p.start + len(p.text)] == p.text
    for a, b in pairwise(parts):
        assert b.start > a.start
        assert count_tokens(body[b.start : a.start + len(a.text)]) == 50
    assert parts[-1].start + len(parts[-1].text) == len(body.strip())


def test_paragraph_preferred():
    text = "a" * 240 + "\n\n" + "b" * 60 + ". " + "c" * 250
    assert next(SplitConfig(100, 10).spans(text, "")) == (0, 242)


def test_limits():
    with pytest.raises(ValueError):
        SplitConfig(50, 50)
    with pytest.raises(ValueError):
        load_chunks(config=SplitConfig(10, 1))


def test_related_rules_stay_in_plan_and_version():
    corpus = load_chunks()
    hit = next(c for c in corpus if c.plan_id == "FAMILY" and c.section == "4.4")
    corpus.extend([replace(c, version="2.0") for c in corpus])
    hits = [hit]
    result = expand_context(hits, corpus)
    assert hits == [hit]
    assert [c.section for c in result] == ["4.4", "5", "6"] + ["7"] * 6
    assert all(c.plan_id == "FAMILY" and c.version == "1.0" for c in result)
