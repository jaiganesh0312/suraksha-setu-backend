from dataclasses import replace

import pytest

from app.rag import hybrid
from app.rag.chunk import load_chunks


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Surgery in Singapore", True),
        ("Care in the United Kingdom", True),
        ("Dialysis overseas", True),
        ("Surgery in India", False),
        ("A flight to Singapore", False),
        ("Treatment in Singaporeville", False),
    ],
)
def test_geographic_cues(text, expected):
    assert hybrid.overseas(text) is expected


def test_selective_support():
    chunks = [c for c in load_chunks() if c.plan_id == "BASIC"]
    benefit = next(c for c in chunks if c.section == "4.4")
    assert not hybrid.support("Day care?", [benefit], chunks)
    assert [
        c.section
        for c in hybrid.support("What is my share and wait?", [benefit], chunks)
    ] == ["6", "5"]
    abroad = next(c for c in chunks if c.clause_id == "7.5")
    assert not hybrid.support("Treatment abroad?", [abroad], chunks)
    assert hybrid.support("Treatment abroad?", [benefit], chunks) == (abroad,)


def test_comparison_and_isolation(monkeypatch):
    plans = {"Setu Senior": ("SENIOR", "1.0"), "Setu Family": ("FAMILY", "1.0")}
    corpus = load_chunks()

    def dense(conn, vector, scopes, limit):
        return {
            scope: [(c, 1) for c in corpus if (c.plan_id, c.version) == scope]
            for scope in scopes
        }

    monkeypatch.setattr(hybrid, "retrieve", dense)
    monkeypatch.setattr(hybrid, "lexical_chunks", lambda *a, **kw: [])
    q = "Compare Senior and Family surgery in Nepal"
    evidence = hybrid.hybrid_search(None, q, [], plans)
    assert len(evidence) == 2
    for scope, group in evidence.items():
        assert len(group.ranked) == 3
        assert [c.clause_id for c in group.supporting] == ["7.5"]
        assert all(
            (c.plan_id, c.version) == scope for c in group.ranked + group.supporting
        )
    monkeypatch.setattr(
        hybrid, "lexical_chunks", lambda *a, **kw: [replace(corpus[0], version="0.9")]
    )
    with pytest.raises(ValueError, match="outside requested scope"):
        hybrid.hybrid_search(None, q, [], plans)


def test_premium_wording_does_not_displace_patient_share(monkeypatch):
    catalog = {"Setu Family": ("FAMILY", "1.0")}
    chunks = {c.section: c for c in load_chunks() if c.plan_id == "FAMILY"}
    order = [chunks[k] for k in ("4.5", "2", "11", "6")]
    monkeypatch.setattr(
        hybrid,
        "retrieve",
        lambda *a, **kw: {catalog["Setu Family"]: [(c, 1) for c in order]},
    )
    monkeypatch.setattr(hybrid, "lexical_chunks", lambda *a, **kw: order)

    def sections(q):
        group = hybrid.hybrid_search(None, "Setu Family " + q, [], catalog)[
            ("FAMILY", "1.0")
        ]
        return [c.section for c in group.ranked]

    assert sections("maternity ceiling and patient share?") == ["4.5", "2", "6"]
    assert "11" in sections("patient share and monthly premium?")


def test_document_lexical_scope(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from app.rag import documents
    from app.rag.metadata import manifest

    monkeypatch.setattr(documents, "ROOT", tmp_path)
    monkeypatch.setattr(documents.settings, "index_dir", tmp_path / "store")
    path = tmp_path / "terms.md"
    path.write_text("## 2. Dental\nCrowns are covered.")
    manifest(path).write_text(
        '{"plan_id":"CARE01","version":"2","plan_name":"Ocean Care","aliases":["Blue-Care"]}'
    )
    conn = Mock()
    conn.execute.return_value = []
    hybrid.lexical_chunks(
        conn, "CARE01 Ocean_Care Blue Care childcare dental", ("CARE01", "2")
    )
    assert conn.execute.call_args.args[1][:3] == ("childcare OR dental", "CARE01", "2")
    index = documents.index(path)
    assert index.search("Blue Care dental") == index.search("dental") != []
    assert not index.search("Ocean Care")
