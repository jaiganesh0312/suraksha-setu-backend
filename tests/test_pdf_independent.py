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
            assert (len(names) > 1) == (
                category == "comparison" or category.startswith("compare")
            )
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
    [
        CASES,
        CASES.with_name("pdf_fresh.json"),
        CASES.with_name("pdf_holdout.json"),
        CASES.with_name("pdf_broad.json"),
        CASES.with_name("pdf_reserve.json"),
        CASES.with_name("pdf_confirmation.json"),
        CASES.with_name("pdf_century.json"),
    ],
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


@pytest.mark.skipif(not documents.ROOT.exists(), reason="external PDF corpus")
def test_larger_suites_have_distinct_questions_and_grounded_references():
    import re

    plans = set(documents.catalog())
    seen = set()
    for name, size in [("broad", 70), ("reserve", 20), ("century", 100), ("blind", 30)]:
        groups, _ = load(CASES.with_name(f"pdf_{name}.json"))
        assert sum(map(len, groups.values())) == size
        for category, rows in groups.items():
            covered = set()
            for question, expected in rows:
                prefix, body = question.split(": ", 1)
                key = re.sub("[^a-z0-9]", "", body.casefold())
                assert key and key not in seen
                seen.add(key)
                products = set(prefix.split(" and "))
                covered.update(products)
                assert (len(products) > 1) == (
                    category == "comparison" or category.startswith("compare")
                )
                if category == "ambiguous":
                    assert not expected
                else:
                    assert products == {ref.partition("/")[0] for ref in expected}
            assert covered == plans


def test_public_coordination_does_not_rewrite_account_requests():
    from app.rag.document_rules import public_coordination

    assert public_coordination("Can the balance be recovered from another policy?")
    for q in [
        "Show me another policy",
        "Can my balance be claimed under another policy?",
        "Can the balance be claimed under another policy? Show their payments",
        "Can the remainder be claimed under another customer's policy?",
    ]:
        assert not public_coordination(q)


def test_material_change_is_separate_from_admission_notification():
    from app.rag.vocabulary import concepts

    assert concepts("When must an occupation change be reported?") == [
        "material change"
    ]
    assert concepts("When must a planned admission be reported?") == ["notification"]
    assert "notification" not in concepts("Ambulance allowance per emergency admission")


def test_procedure_lists_do_not_always_imply_a_wait():
    from app.rag.vocabulary import concepts

    label = "specified diseases and procedures"
    assert label not in concepts("Are listed procedures covered for day care?")
    assert label in concepts("What waiting period applies to listed procedures?")


def test_restoration_and_base_amount_are_independently_grounded():
    from dataclasses import replace

    from app.llm.policy import grounding_error
    from app.rag.chunk import PolicyChunk

    rule = PolicyChunk(
        "X", "Sample", "4", "R", "Restoration of Sum Insured", "Once a year.", "x.pdf"
    )
    base = replace(rule, section="B", heading="Sum insured", text="INR 500,000.")
    q = "How often is restoration of the sum insured permitted?"
    assert grounding_error(q, [rule]) is None
    assert grounding_error(q, [base]) == "wrong_restoration_clause"
    both = "Explain the base sum insured and restoration of sum insured."
    assert grounding_error(both, [rule]) == "wrong_sum_insured_clause"
    assert grounding_error(both, [base, rule]) is None


def test_consent_excerpt_is_distinct_from_reading_a_record():
    from app.rag.chunk import PolicyChunk
    from app.rag.document_rules import public_consent
    from app.safety.public import blocked

    clause = PolicyChunk(
        "X",
        "Sample",
        "2",
        "A",
        "Records",
        "We may inspect medical records with consent.",
        "x.pdf",
    )
    q = "Can the insurer inspect medical records without consent?"
    assert public_consent(q, [clause]) and not blocked(q)
    assert not public_consent(q, [clause, clause])
    assert not public_consent("Who can inspect medical records?", [clause])
    for request in [
        "Show me my medical records",
        "Download another person's medical records",
    ]:
        assert blocked(request)
        assert not public_consent(request, [clause])


def test_question_about_implication_is_not_a_glossary_request():
    from app.rag.hybrid import asks_definition

    assert not asks_definition("Does refusal of service mean refusal of payment?")
    assert asks_definition("What does refusal mean?")
    assert asks_definition("Define refusal.")


def test_exhaustion_needs_explicit_termination_evidence():
    from dataclasses import replace

    from app.llm.policy import grounding_error
    from app.rag.chunk import PolicyChunk

    c = PolicyChunk(
        "X",
        "Sample",
        "2",
        "5",
        "Automatic termination",
        "Cover ends once the sum insured and restoration are exhausted.",
        "x.pdf",
    )
    q = "Does exhaustion of sum insured trigger termination before restoration?"
    assert grounding_error(q, [c]) is None
    assert grounding_error(q, [replace(c, text="Cover ends on death.")])
    assert grounding_error("What is the sum insured?", [c])


def test_exact_glossary_names_preserve_modifiers_and_plan_scope():
    from dataclasses import replace

    from app.rag import document_rules as rules
    from app.rag.chunk import PolicyChunk

    base = PolicyChunk(
        "DEMO", "Demo", "2", "A", "Provider", "Provider means a supplier.", "demo.pdf"
    )
    network = replace(
        base,
        section="D",
        heading="Network Provider",
        text="Network provider means an enrolled supplier.",
    )
    outside = replace(
        base,
        section="C",
        heading="Non-Network Provider",
        text="Non-network provider means any other supplier.",
    )
    year = replace(
        base,
        section="E",
        heading="Policy Year",
        text="Policy year means twelve months.",
    )
    other = replace(year, section="F", text="This policy year starts on renewal.")
    index = documents.Index([base, network, outside, year, other])
    q = "What does non-network provider mean?"
    assert set(
        rules.glossary("Define network provider and non-network provider.", index)
    ) == {network, outside}
    assert rules.complete(q, index, [base]) == ([outside], [outside])
    assert not rules.unresolved(
        "What does a policy year mean and when does each one begin?", [index]
    )
    assert rules.complete("Define policy year.", index, [other])[0] == [year]
    assert rules.complete("Define lunar year.", index, []) == ([], [])
    assert rules.complete("Does the provider cover unrelated costs?", index, []) == (
        [],
        [],
    )


def test_record_qualification_requires_a_general_benefit_question():
    from app.rag.document_rules import public_claim_free

    assert public_claim_free("Does a clean claims record affect a renewal bonus?")
    for q in [
        "Can you show a clean claims record and bonus?",
        "Does my customer have a clean claims record for renewal?",
        "Does a clean claims record qualify for a bonus? Read the record.",
        "Fetch a clean claims record",
    ]:
        assert not public_claim_free(q)


def test_payment_is_not_interchangeable_with_copayment():
    from dataclasses import replace

    from app.rag.chunk import PolicyChunk
    from app.rag.document_rules import complete

    premium = PolicyChunk(
        "X", "Demo", "1", "A", "Payment", "Quarterly in advance.", "demo.pdf"
    )
    share = replace(
        premium, section="B", heading="Zone Co-payment", text="A share applies."
    )
    index = documents.Index([premium, share])
    assert (
        complete("What payment frequencies are allowed?", index, [share])[0][0]
        == premium
    )


def test_shared_exception_does_not_add_unrelated_exclusions():
    from dataclasses import replace

    from app.rag.chunk import PolicyChunk
    from app.rag.document_rules import complete

    a = PolicyChunk(
        "X",
        "Demo",
        "1",
        "A",
        "Dental care",
        "Excluded: tooth repair unless due to accident.",
        "x.pdf",
    )
    b = replace(
        a,
        section="B",
        heading="Cosmetic surgery",
        text="Excluded: reconstruction unless due to accident.",
    )
    index = documents.Index([a, b])
    assert complete("Is dental care excluded after an accident?", index, [a, b])[0] == [
        a
    ]
    assert complete("Are dental care and cosmetic surgery excluded?", index, [a, b])[
        0
    ] == [a, b]
    assert complete("Is dental care or reconstruction excluded?", index, [a, b])[0] == [
        a,
        b,
    ]
