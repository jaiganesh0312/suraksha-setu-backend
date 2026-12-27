from pathlib import Path

import pytest

from app.rag import documents
from app.rag.document_rules import heading_phrase, phrase_matches
from app.rag.metadata import Source, parse
from evals.pdf_independent import CASES, load, score

FIXTURES = CASES.parent / "wordings"
HEADER = "Care  Terms\n"
ROW = "Exam  Once\n"
WRAP = "      per year"


def read(raw, **kwargs):
    spec = Source(
        plan_id="XY",
        plan_name="Demo",
        version="1",
        table_headers=[["Care", "Terms"]],
        **kwargs,
    )
    return list(parse(spec, Path("demo.pdf"), raw))


def test_wrap_preserves_rows_and_repeated_headers():
    chunks = read(
        HEADER + ROW + WRAP + "\f" + HEADER + ROW + WRAP, wrap_last_column=True
    )
    assert [c.text for c in chunks] == ["Care | Terms\nExam | Once per year"] * 2


@pytest.mark.parametrize(
    "suffix", [" " + WRAP, "\f" + WRAP, HEADER + WRAP, WRAP + "|", "Test  free  extra"]
)
def test_reject_uncertain_wrap(suffix):
    with pytest.raises(ValueError, match="wrapped table"):
        read(HEADER + ROW + suffix, wrap_last_column=True)


@pytest.mark.parametrize("options", [{}, {"layout": "flow", "wrap_last_column": True}])
def test_wrapping_requires_opted_in_column_layout(options):
    with pytest.raises(ValueError, match="wrapped table"):
        read(HEADER + ROW + WRAP, **options)


def test_search_phrases_are_local_metadata():
    (chunk,) = read("Benefits", search_phrases={"page-1": ["suite"]})
    assert phrase_matches(chunk, heading_phrase("A suite?"))
    assert not phrase_matches(chunk, heading_phrase("suited"))
    assert "suite" not in chunk.embedding_text
    for phrases in [{"page-2": ["suite"]}, {"page-1": [" "]}, {"page-1": []}]:
        with pytest.raises(ValueError):
            read("Benefits", search_phrases=phrases)


@pytest.mark.parametrize(
    "code,condition",
    [("BAY21", "Excludes home visits."), ("CED22", "No home service.")],
)
def test_real_pdf_extraction(code, condition):
    chunks = list(documents.extract(FIXTURES / f"{code}.pdf"))
    assert len(chunks) == 16
    rows = [c.text for c in chunks if " | " in c.text]
    assert len(rows) == 6
    assert [r.splitlines()[1].split(" | ")[0] for r in rows] == [
        "MRI scan",
        "Physiotherapy",
        "Blood tests",
        "Eye exam",
        "Urgent care",
        "Video consultation",
    ]
    assert rows[4].endswith(condition)
    assert all(condition not in r for r in rows if r != rows[4])
    assert all("Fictional wording" not in c.text for c in chunks)


@pytest.mark.skipif(not documents.ROOT.exists(), reason="external PDF corpus")
@pytest.mark.parametrize("suite", ["layouts", "field"])
def test_customer_questions_offline(monkeypatch, tmp_path, suite):
    from fastapi.testclient import TestClient

    from app.api import chat_runtime
    from app.main import app

    for path in [*documents.ROOT.glob("*.pdf"), *FIXTURES.glob("*.pdf*")]:
        (tmp_path / path.name).symlink_to(path.resolve())
    monkeypatch.setattr(documents, "ROOT", tmp_path)
    monkeypatch.setenv("CHAT_ENABLED", "true")
    monkeypatch.setenv("LLM_ENABLED", "false")
    monkeypatch.setattr(chat_runtime, "cache", chat_runtime.PublicCache())
    cases, sources = load(CASES.with_name(f"pdf_{suite}.json"))
    with TestClient(app) as http:
        for group in cases.values():
            for q, expected in group:
                result = http.post("/chat", json={"message": q}).json()
                assert score(result, expected, sources) == "pass", q


def test_only_configured_unique_rows_bypass_sparse_threshold():
    query = "Can unused exam appointments transfer between years upon renewal?"
    raw = HEADER + ROW + "# Other\nDetails"
    row = read(raw, row_label_column="Care", headings={"Other": "B"})[0]
    assert row.row_label == "Exam"
    assert documents.Index([row]).search(query) == [row]
    assert not documents.Index([row]).search(query + " age 77")
    assert not documents.Index([row, row]).search(query)
    assert not documents.Index(read(raw, headings={"Other": "B"})).search(query)
