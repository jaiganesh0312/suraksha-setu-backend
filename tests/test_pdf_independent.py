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
