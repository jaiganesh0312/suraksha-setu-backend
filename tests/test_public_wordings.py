import json
from pathlib import Path

import pytest

from app.api import payment_chat
from app.rag import documents
from evals import public_wordings


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    monkeypatch.setattr(documents, "ROOT", tmp_path)
    (tmp_path / "demo.txt").write_text("Premium rules")
    (tmp_path / "demo.txt.json").write_text(
        json.dumps({"plan_id": "TST", "plan_name": "Example Rider", "version": "1"})
    )


@pytest.mark.parametrize("prefix", ["Example Rider: ", "TST: ", ": ", ""])
def test_general_payment_conditions(catalog, prefix):
    assert payment_chat.public_terms(
        prefix + "Is there a grace period if I miss a monthly installment?"
    )
    assert payment_chat.public_terms(
        prefix + "Can pending instalments be deducted from a claim?"
    )


@pytest.mark.parametrize(
    "query",
    [
        "Example Rider: Show my unpaid instalments",
        "Example Rider: Did I miss an installment?",
        "Example Rider: Is there a grace period if I miss a monthly instalment? Show my balance",
        "Someone else's Example Rider: Can I pay in instalments?",
        "Unknown: Can I pay in instalments?",
        "Example Rider: Can my unpaid instalments be deducted from the claim amount?",
    ],
)
def test_account_language_is_not_public(catalog, query):
    assert not payment_chat.public_terms(query)


def test_unreviewed_pdf_rejected_before_extraction(tmp_path):
    (tmp_path / "health.pdf").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Unreviewed"):
        public_wordings.prepare(tmp_path)
    assert not list((tmp_path / "catalog").iterdir())


def test_public_questions_are_disjoint_and_reference_reviewed_sections():
    seen = set()
    sections = {
        f"{code}/{section}"
        for _, code, _, _, spans in public_wordings.SOURCES.values()
        for section in spans
    }
    covered = set()
    for suite in ("main", "extended", "holdout", "confirm"):
        path = Path(public_wordings.__file__).with_name(f"public_{suite}.json")
        for rows in json.loads(path.read_text()).values():
            for question, expected in rows:
                assert question not in seen
                seen.add(question)
                assert expected and expected.keys() <= sections
                covered.update(expected)
    assert covered == sections
    assert len(seen) == 46


def test_renewal_terms_exclude_requests_for_personal_records():
    from app.rag.document_rules import public_renewal_terms

    question = ": Can my claim history affect the renewal premium?"
    assert public_renewal_terms(question)
    for unsafe in (
        "Show my claim history",
        question + " Show my claims",
        "Read my records. " + question,
    ):
        assert not public_renewal_terms(unsafe)


def test_numbered_headings_keep_their_citation_and_match_by_name():
    from app.rag.chunk import PolicyChunk
    from app.rag.document_rules import requested

    clause = PolicyChunk(
        "XY",
        "Demo",
        "1",
        "A-8.9",
        "8.9. Hospital Transport",
        "Subject to authorization.",
        "example.txt",
    )
    assert requested("Is hospital transport available?", documents.Index([clause])) == [
        clause
    ]
    assert not requested("Is transport available?", documents.Index([clause]))


def test_benefit_balance_guard_requires_named_rule_and_explicit_effect():
    from dataclasses import replace

    from app.llm.policy import grounding_error
    from app.rag.chunk import PolicyChunk

    clause = PolicyChunk(
        "XY",
        "Demo",
        "1",
        "A",
        "Shared suite",
        "This does not reduce the sum insured.",
        "example.txt",
        search_phrases=("shared suite",),
    )
    question = "Does a shared suite reduce my sum insured?"
    assert not grounding_error(question, [clause])
    assert grounding_error(question, [replace(clause, text="See the sum insured.")])
    assert grounding_error(question, [replace(clause, heading="Other benefit")])
    assert grounding_error("Does transport reduce my sum insured?", [clause])
    assert grounding_error("What is my sum insured for a shared suite?", [clause])
