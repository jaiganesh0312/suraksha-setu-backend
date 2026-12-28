from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.agents import axis, converse, matrix, ranking
from app.rag import production
from app.rag.chunk import PolicyChunk, policy_scope
from evals import benefits


def clause(plan, heading, value, section="3.20"):
    return PolicyChunk(plan, plan, "1", section, heading, value, "public")


def test_align_only_same_field_version_and_scoped_plans():
    a = clause("A", "Future benefit", "INR 100 per claim.")
    b = clause("B", "Other", "INR 900 per claim.")
    peer = replace(
        a, plan_id="B", plan_name="B", section="3.2", text="INR 200 per claim."
    )
    data = SimpleNamespace(
        sections={
            ("B", "3.1"): [replace(peer, version="2")],
            ("B", "3.2"): [peer],
            ("C", "3.2"): [replace(peer, plan_id="C")],
        }
    )
    groups = {"A": [a], "B": [b]}
    axis.align(data, groups, a.heading)
    assert groups == {"A": [a], "B": [b, peer]}
    decision = axis.rows(
        groups,
        {"field": a.heading, "unit": "INR", "position": "first", "order": "max"},
        ranking.excerpt,
    )
    answer, refs = ranking.render(groups, decision, "highest", converse.label)
    assert refs == [peer, a] and "900" not in answer


@pytest.mark.parametrize(
    ("dimension", "winner"), [("periodic_increment", "A"), ("total_cap", "B")]
)
def test_repeated_units_are_not_interchangeable(monkeypatch, dimension, winner):
    groups = {
        p: [clause(p, "Future benefit", v)]
        for p, v in [
            ("A", "10% a year capped at 20%"),
            ("B", "5% a year capped at 50%"),
        ]
    }
    select = {
        "field": "Future benefit",
        "unit": "percent",
        "position": "last",
        "order": "max",
    }
    monkeypatch.setattr(
        ranking, "record", Mock(side_effect=[select, {"dimension": dimension}])
    )
    decision = ranking.extract("model", "example", "highest", groups)
    answer, _ = ranking.render(groups, decision, "highest", converse.label)
    assert f"[{winner} §3.20]" in answer.splitlines()[0]


def test_qualitative_comparison_never_uses_an_unrelated_price(monkeypatch):
    groups = {
        p: [
            clause(p, "Benefit", "No elapsed time required."),
            clause(p, "Schedule", "Name | Price\nOption | INR 500", "1"),
        ]
        for p in ("A", "B")
    }
    select = {"field": "Benefit", "unit": "terms", "position": "first", "order": "max"}
    monkeypatch.setattr(ranking, "record", Mock(return_value=select))
    answer, refs = ranking.render(
        groups,
        ranking.extract("model", "example", "best", groups),
        "best",
        converse.label,
    )
    assert "do not establish" in answer and "500" not in answer and len(refs) == 2


def test_matrix_uses_cell_not_header_and_requires_complete_scope(monkeypatch):
    groups = {
        p: [
            clause(
                p,
                "Rates",
                f"Item | INR 500,000 | INR 700,000\nX01 | INR {value} | INR 400\nX02 | INR 999 | INR 1,000",
                "12",
            )
        ]
        for p, value in (("A", 200), ("B", 300))
    }
    monkeypatch.setattr(ranking, "record", Mock(return_value={"column": "INR 500,000"}))
    answer, refs = matrix.compare(
        "model", groups, "Compare X01", "highest", converse.label
    )
    assert "highest published amount INR 300 from [B §12]" in answer
    assert "X02" not in answer and all("X02" not in c.text for c in refs)
    groups["A"] = []
    assert matrix.compare(
        "model", groups, "Compare X01", "highest", converse.label
    ) == ("", [])


def test_all_annexure_rows_against_original_cells(monkeypatch):
    with policy_scope(documents_only=True):
        data = production.corpus()
    batches = benefits.inventory(data)
    assert sum(len(keys) for _, _, keys in batches) == 132
    monkeypatch.setattr(ranking, "record", Mock(return_value={"column": "all"}))
    for batch in batches:
        section, _, keys = batch
        hits = [h for h in data.children if h.chunk.section == section]
        groups = ranking.evidence(data, hits)
        answer, refs = matrix.compare(
            "model", groups, ", ".join(keys), "highest", converse.label
        )
        result = {
            "answer": answer,
            "refs": [[c.plan_id, c.section] for c in refs],
            "status": "answered",
            "stream": True,
        }
        assert not benefits.grade_matrix(data, batch, result)
        assert benefits.grade_matrix(
            data, batch, {**result, "answer": answer.replace("| INR ", "| WRONG ", 1)}
        )


def test_masked_row_keys_are_local_to_the_retrieved_public_table(monkeypatch):
    groups = {}
    sections = {}
    for p in ("A", "B"):
        retrieved = clause(p, "Rates", "Item | A | B\nX01 | INR 100 | INR 200", "12")
        groups[p] = [retrieved]
        sections[p, "12"] = [
            retrieved,
            replace(retrieved, text="Item | A | B\nX02 | INR 400 | INR 450"),
        ]
        sections[p, "13"] = [
            replace(
                retrieved, section="13", text="Item | A | B\nX02 | INR 500 | INR 900"
            )
        ]
    call = Mock(return_value={"column": "all"})
    monkeypatch.setattr(ranking, "record", call)
    answer, refs = matrix.compare(
        "model",
        groups,
        "Compare [REDACTED]",
        "highest",
        converse.label,
        local="Compare X02",
        data=SimpleNamespace(sections=sections),
    )
    assert "INR 450" in answer and "900" not in answer and len(refs) == 2
    assert "X02" not in str(call.call_args)


def test_explicit_benefit_outranks_general_product_restriction(monkeypatch):
    groups = {
        "A": [
            clause("A", "Special grant", "100% of the base"),
            clause("A", "Terms", "Clause. This is a lump sum product.", "1.1"),
        ],
        "B": [clause("B", "Other", "An unrelated amount.")],
    }
    select = {
        "field": "Special grant",
        "unit": "percent",
        "position": "first",
        "order": "max",
    }
    monkeypatch.setattr(
        ranking, "record", Mock(side_effect=[select, {"A": "unrelated"}])
    )
    decision = ranking.extract("model", "example", "highest", groups)
    answer, refs = ranking.render(groups, decision, "highest", converse.label)
    assert (
        answer.startswith("Only one")
        and "100% of the base" in answer
        and refs[0].plan_id == "A"
    )
