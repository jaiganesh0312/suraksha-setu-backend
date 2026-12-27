import json
from dataclasses import replace

import pytest

from app.rag import automatic, documents
from app.rag.chunk import PolicyChunk
from app.rag.document_rules import ordered_rows
from app.rag.pdf_tables import flatten, ruled_grids


def test_group_headers_and_wrapped_values():
    rows = flatten(
        [
            ["Benefit", "In network", None, "Outside"],
            [None, "Adult", "Child", None],
            ["Room", "Private\nroom", "Shared", "No"],
            ["Travel", "One", "Two", "No"],
        ]
    )
    assert rows[0] == (
        ["Benefit", "In network Adult", "In network Child", "Outside"],
        ["Room", "Private room", "Shared", "No"],
    )
    assert rows[1][1] == ["Travel", "One", "Two", "No"]


def test_multiline_header_with_decorative_edges():
    rows = flatten(
        [
            ["Item", "", "Main", "", "Plus"],
            [None, None, "Plan", None, None],
            ["Exam", "10", None, None, "20"],
        ]
    )
    assert rows == [(["Item", "Main Plan", "Plus"], ["Exam", "10", "20"])]


@pytest.mark.parametrize(
    "rows",
    [
        [["X", "Y"], ["A", "1"], ["B", None]],
        [["X", "X"], ["A", "1"], ["B", "2"]],
        [["X", "Y"], ["A", "1"], ["B"]],
        [["X", "Y"], ["A", "1"], ["", ""]],
    ],
)
def test_ambiguous_grids_do_not_shift_values(rows):
    assert flatten(rows) is None


def test_table_subject_disambiguation_preserves_conditions():
    a = PolicyChunk(
        "A",
        "Demo",
        "1",
        "p1-t1-r1",
        "First",
        "A",
        "x",
        row_subject="Loss of two limbs or one limb and an eye",
    )
    b = replace(
        a, section="p1-t1-r2", row_subject="Loss of one limb or sight of one eye"
    )
    prose = replace(a, section="3", row_subject="")
    assert ordered_rows("Rate for loss of one limb?", [a, b, prose]) == [b, a, prose]
    assert (
        ordered_rows(
            "What is the emergency benefit?",
            [
                replace(a, row_subject="Basic benefit"),
                replace(b, row_subject="Emergency benefit"),
                prose,
            ],
        )[-1]
        == prose
    )


def test_raster_grid_closed_edges():
    image = pytest.importorskip("PIL.Image")
    draw = pytest.importorskip("PIL.ImageDraw")
    page = image.new("L", (450, 450), 255)
    pen = draw.Draw(page)
    for y in [30, 140, 250, 360]:
        pen.line((40, y, 400, y), fill=0, width=2)
    assert not list(ruled_grids(page))
    for x in [40, 220, 400]:
        pen.line((x, 30, x, 360), fill=0, width=2)
    assert len(list(ruled_grids(page))) == 1


def test_local_stage_and_collision_rollback(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    first = inputs / "a.pdf"
    first.write_bytes(b"demo")
    pages = [
        (
            "Demo Plan\nUIN: DEMO123456789\nEmail a@example.org",
            [[(["Item", "Limit"], ["Food", "10"])]],
            {"page": 1, "ocr": True},
        )
    ]
    monkeypatch.setattr(automatic, "extract_pdf", lambda path: pages)
    dest = tmp_path / "staged"
    report = automatic.stage(inputs, dest)
    assert report[0]["product"] == "Demo Plan"
    transcript = dest / "DEMO123456789.txt"
    assert "a@example.org" not in transcript.read_text()
    assert list(documents.extract(transcript))[1].row_subject == "Food"
    with pytest.raises(FileExistsError):
        automatic.stage(first, dest)
    (inputs / "b.pdf").write_bytes(b"demo2")
    with pytest.raises(ValueError, match="Duplicate"):
        automatic.stage(inputs, tmp_path / "failed")
    assert not (tmp_path / "failed").exists()


def test_multiple_identities_require_review():
    with pytest.raises(ValueError):
        automatic.identify(["UIN: DEMO123456789", "UIN: TEST123456789"])


def test_automatic_cases_disjoint():
    from evals.pdf_independent import CASES

    seen = set()
    for suite in ["main", "holdout"]:
        cases = json.loads(CASES.with_name(f"automatic_{suite}.json").read_text())
        assert set(cases) == {"scans", "tables", "native"}
        for group in cases.values():
            for q, expected in group:
                assert q not in seen and expected and all(expected.values())
                seen.add(q)


def test_exact_benefit_does_not_remove_deadline_from_another_table():
    duration = PolicyChunk(
        "P",
        "Demo",
        "1",
        "p8-t1-r1",
        "Recovery",
        "30 days",
        "x",
        row_subject="Recovery care",
    )
    unrelated = replace(duration, section="p8-t1-r2", row_subject="Hospital stay")
    deadline = replace(
        duration,
        section="p8-t2-r1",
        row_subject="Recovery care reimbursement",
        text="File in 15 days",
    )
    hits = ordered_rows(
        "What is the filing deadline for recovery care?",
        [duration, unrelated, deadline],
    )
    assert hits == [duration, deadline]
