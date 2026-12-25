import json
from collections import Counter

import pytest

from app.rag.chunk import POLICIES, chunk_policy, load_chunks


def test_policy_corpus():
    chunks = load_chunks()
    assert Counter(c.plan_id for c in chunks) == {
        "BASIC": 20,
        "FAMILY": 20,
        "SENIOR": 20,
    }
    assert len({(c.plan_id, c.version, c.section) for c in chunks}) == 45
    for c in chunks:
        assert c.source == f"{c.plan_id}.md"
        assert c.section != "4"
        assert c.text in (POLICIES / c.source).read_text()
        if c.section == "7":
            assert c.clause_id == f"7.{c.part}"
            if c.part in (1, 2):
                assert "unless needed after an accident" in c.text


def test_citation_and_context():
    c = next(c for c in load_chunks() if c.plan_id == "FAMILY" and c.section == "4.5")
    assert c.citation == "Setu Family v1.0 §4.5"
    assert "Benefits > Maternity" in c.embedding_text
    assert "50,000" in c.text and "24 months" in c.text


def test_eval_targets_exist():
    keys = {(c.plan_id, c.section) for c in load_chunks()}
    rows = json.loads((POLICIES.parent / "eval_questions.json").read_text())
    targets = [q for q in rows if q["section"] not in {"none", "security"}]
    assert len(targets) == 39
    assert all((q["plan_id"], q["section"]) in keys for q in targets)


@pytest.mark.parametrize(
    "change",
    [
        ("Plan code: BASIC", "Plan code: FAMILY"),
        ("### 4.1", "### 5.1"),
        ("### 4.2", "### 4.1"),
    ],
)
def test_reject_bad_source(tmp_path, change):
    path = tmp_path / "BASIC.md"
    path.write_text((POLICIES / path.name).read_text().replace(*change))
    with pytest.raises(ValueError):
        chunk_policy(path)
