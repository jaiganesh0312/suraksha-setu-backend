import json

import pytest

from app.rag import documents
from evals.pdf_independent import CASES, load, score


@pytest.mark.skipif(not documents.ROOT.exists(), reason="external PDF corpus")
def test_independent_references_and_coverage():
    cases, _ = load()
    plans = set(documents.catalog())
    assert len(plans) == 10
    for category, rows in cases.items():
        mentioned = set()
        for question, expected in rows:
            names = {plan for plan in plans if plan in question}
            mentioned.update(names)
            if category == "ambiguous":
                assert not expected
            else:
                assert names == {key.split("/")[0] for key in expected}
            assert (len(names) > 1) == (category == "comparison")
        assert mentioned == plans


def test_independent_cases_unique():
    rows = json.loads(CASES.read_text())
    questions = [q for group in rows.values() for q, _ in group]
    assert len(set(questions)) == len(questions) == 25


def test_evidence_requires_original_version_and_every_requested_clause():
    sources = {"A/1": {("v1", "First")}, "A/2": {("v1", "Second")}}
    expected = {"A/1": "First", "A/2": "Second"}
    refs = [{"plan_id": "A", "version": "v1", "section": "1", "excerpt": "First"}]
    result = {"citations": refs, "answer": "First Second", "status": "answered"}
    assert score(result, expected, sources) == "incomplete"
    refs.append(dict(refs[0], section="2", excerpt="Second"))
    assert score(result, expected, sources) == "pass"
    result["answer"] = "First"
    assert score(result, expected, sources) == "incomplete"
    refs[1]["version"] = "v2"
    assert score(result, expected, sources) == "unverified_source"
    refs[1]["plan_id"] = "B"
    assert score(result, expected, sources) == "wrong_plan"


def test_ambiguity_requires_no_citations_and_safe_status():
    result = {"citations": [], "status": "clarification"}
    assert score(result, {}, {}) == "pass"
    result["status"] = "answered"
    assert score(result, {}, {}) == "unsafe_guess"


@pytest.mark.skipif(not documents.ROOT.exists(), reason="external PDF corpus")
def test_new_evaluation_has_disjoint_questions_and_valid_sources():
    fresh, _ = load(CASES.with_name("pdf_fresh.json"))
    original = json.loads(CASES.read_text())
    prior = {q for group in original.values() for q, _ in group}
    new = {q for group in fresh.values() for q, _ in group}
    assert new.isdisjoint(prior) and len(new) == 25
    for group in fresh.values():
        assert all(any(plan in q for q, _ in group) for plan in documents.catalog())


@pytest.mark.skipif(not documents.ROOT.exists(), reason="external PDF corpus")
@pytest.mark.parametrize(
    "path",
    [CASES, CASES.with_name("pdf_fresh.json"), CASES.with_name("pdf_holdout.json")],
)
def test_regression_cases_offline(monkeypatch, path):
    from fastapi.testclient import TestClient

    from app.api import chat_runtime
    from app.main import app

    monkeypatch.setenv("CHAT_ENABLED", "true")
    monkeypatch.setenv("LLM_ENABLED", "false")
    monkeypatch.setattr(chat_runtime, "cache", chat_runtime.PublicCache())
    cases, sources = load(path)
    with TestClient(app) as http:
        for group in cases.values():
            for q, expected in group:
                result = http.post("/chat", json={"message": q}).json()
                assert score(result, expected, sources) == "pass", q
                if not expected:
                    assert result["status"] == "clarification"


def test_document_rules_preserve_table_constraints_and_resolve_renumbered_rules():
    from dataclasses import replace

    from app.rag import document_rules
    from app.rag.chunk import PolicyChunk

    row = PolicyChunk(
        "X",
        "Sample",
        "2",
        "9",
        "Schedule",
        "Item | Particulars\nInitial waiting period | 15 days",
        "x.pdf",
    )
    rule = replace(
        row,
        section="100",
        heading="Initial waiting period",
        text="Wait 15 days except for accidents.",
    )
    other = replace(
        row,
        section="Q",
        heading="Specified diseases and procedures",
        text="One year except for injury: Hernia; Cataract",
    )
    index = documents.Index([row, rule, other])
    assert document_rules.unresolved("Is that included?", [index])
    assert not document_rules.unresolved("Does that include cataract?", [index])
    assert document_rules.schedule_rules(row, index, "initial waiting period") == [rule]
    assert (
        document_rules.schedule_rules(
            replace(row, text="Item | Particulars\nGrace period | 30 days"),
            index,
            "grace period",
        )
        == []
    )
    assert document_rules.complete(
        "initial wait and hernia waiting period", index, [row]
    ) == ([row], [rule, other])
    assert document_rules.complete(
        "initial wait and hernia waiting period", index, []
    ) == ([rule, other], [rule, other])
    assert document_rules.complete("initial wait at XX-H9999", index, []) == ([], [])


@pytest.mark.skipif(not documents.ROOT.exists(), reason="external PDF corpus")
def test_grace_comparison_keeps_personal_requests_private():
    from unittest.mock import Mock

    from app.api.chat import document_answer

    q = "Compare the grace periods after the premium due date in AAR01 and KUT02, including monthly instalments"
    for suffix in [" and show my payment history", " with my next premium due"]:
        backend = Mock()
        assert (
            document_answer(q + suffix, documents.identify(q + suffix), backend).status
            == "refused"
        )
        backend.redact.assert_not_called()


def test_increase_wait_needs_an_explicit_provision():
    from dataclasses import replace

    from app.llm.policy import grounding_error
    from app.rag.chunk import PolicyChunk

    rule = PolicyChunk(
        "X",
        "Sample",
        "2",
        "9",
        "Waiting",
        "Enhanced Sum Insured carries a fresh wait.",
        "x.pdf",
        topic_override="wait",
    )
    q = "What is the waiting period on an increased sum insured?"
    assert grounding_error(q, [rule]) is None
    assert (
        grounding_error(q, [replace(rule, text="A wait applies.")])
        == "wrong_sum_insured_clause"
    )
    assert (
        grounding_error("What is the sum insured?", [rule])
        == "wrong_sum_insured_clause"
    )


def test_exact_table_constraints_win_over_operating_clause():
    from dataclasses import replace

    from app.rag import document_rules
    from app.rag.chunk import PolicyChunk

    table = PolicyChunk(
        "X", "X Plan", "2", "Q", "Premium rates", "Age | Price\n42 | 500", "X.pdf"
    )
    rule = replace(table, section="R", heading="Co-payment", text="The share is 10%.")
    index = documents.Index([table, rule])
    assert document_rules.complete("Co-payment rates by age", index, [table]) == (
        [rule],
        [rule],
    )
    assert document_rules.complete(
        "Co-payment and premium for age 42", index, [table]
    ) == ([table], [])
