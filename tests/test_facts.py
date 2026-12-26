import json
from dataclasses import replace

import pytest

from app.llm.facts import verified_text
from app.llm.policy import validate_response
from app.rag.chunk import load_chunks

CHUNKS = {(c.plan_id, c.clause_id or c.section): c for c in load_chunks()}


def check(question, sources, answers):
    payload = {
        "status": "answered",
        "citation_ids": list(range(1, len(sources) + 1)),
        "answer": answers,
    }
    return validate_response(
        json.dumps(payload),
        None,
        question,
        sources,
        {(c.plan_id, c.version) for c in sources},
    )


@pytest.mark.parametrize(
    ("key", "valid", "invalid"),
    [
        (("BASIC", "3"), "₹3,00,000 per policy year", "₹3,00,000 per day"),
        (("SENIOR", "4.1"), "Room rent: ₹5000/day", "Room rent: ₹5000 per month"),
        (("BASIC", "4.3"), "INR 1500 per hospitalization", "INR 1500 per trip"),
        (("FAMILY", "6"), "Co-pay: 10%", "You pay 10% of all bills."),
        (("SENIOR", "6"), "Setu Senior: 30%", "Setu Family: 30%"),
    ],
)
def test_fact_units_and_attribution(key, valid, invalid):
    c = CHUNKS[key]
    assert verified_text("Compare", c, valid) == c.text
    assert verified_text("Compare", c, invalid) is None
    assert verified_text("Compare", c, valid + " Your claim is approved.") is None


def test_co_pay_per_plan_and_swapped_answers():
    sources = [CHUNKS["SENIOR", "6"], CHUNKS["FAMILY", "6"]]
    q = "Compare Family and Senior co-pay on an admissible claim of ₹10,000."
    result = check(q, sources, ["₹3,000", "10%"])
    assert [(r.plan_id, r.text.split()[-1]) for r in result.rows] == [
        ("FAMILY", "1,000.00."),
        ("SENIOR", "3,000.00."),
    ]
    assert check(q, sources, ["10%", "30%"]).rule == "fact_mismatch"
    assert check(q, sources, ["INR 1000", "INR 3000"]).rule == "fact_mismatch"


@pytest.mark.parametrize(
    "question",
    [
        "Co-pay on INR 10,000 billed?",
        "Co-pay on INR 5000 or INR 10,000 admissible?",
        "Co-pay on INR 1,0000 admissible?",
        "Co-pay on INR -10,000 admissible?",
        "Co-pay on USD 10,000 admissible?",
        "Co-pay on INR 10,000 admissible after other adjustments?",
    ],
)
def test_unclear_base_rejects_calculation(question):
    c = CHUNKS["FAMILY", "6"]
    assert verified_text(question, c, "INR 1000") is None
    assert verified_text(question, c, c.text) == c.text


def test_recompute_and_round_to_paise():
    c = CHUNKS["FAMILY", "6"]
    q = "What is the co-payment on INR 100.05 admissible?"
    assert "INR 10.01" in verified_text(q, c, c.text)
    assert verified_text(q, c, "INR 10.00") is None


def test_exception_and_wait_are_mandatory():
    dental = CHUNKS["BASIC", "7.2"]
    assert verified_text("Dental?", dental, "dental treatment") is None
    mat = CHUNKS["FAMILY", "4.5"]
    assert (
        verified_text("Maternity?", mat, "Maternity is covered up to INR 50,000.")
        is None
    )
    changed = replace(
        CHUNKS["FAMILY", "6"],
        text="A co-payment of 10% applies to every admissible claim except emergencies.",
    )
    assert verified_text("Co-pay?", changed, "10%") is None


@pytest.mark.parametrize("plan", ["BASIC", "FAMILY", "SENIOR"])
def test_standalone_quotes_use_only_the_cited_wording(plan):
    for section in ("1", "2", "5", "8", "11"):
        chunk = CHUNKS[plan, section]
        lines = chunk.text.splitlines()
        if section == "2":
            lines = [s + "." for s in chunk.text.rstrip(".").split(". ")]
        elif section in {"5", "11"}:
            lines = lines[1:]
        for sentence in lines:
            assert (
                verified_text("Explain", chunk, sentence.replace(" ", "\n")) == sentence
            )
            assert verified_text("Explain", chunk, sentence[:-1]) is None
            assert verified_text("Explain", chunk, sentence + " Approved.") is None


def test_sentence_cannot_omit_conditions_or_cross_citations():
    wait = CHUNKS["FAMILY", "5"]
    definition = CHUNKS["FAMILY", "1"]
    initial, existing = wait.text.splitlines()
    q = "What is the waiting period for pre-existing conditions?"
    for invalid in (
        initial.split(". ")[0] + ".",
        initial.split(". ")[1],
        existing.replace("36", "12"),
        existing.replace(" of continuous cover", ""),
        CHUNKS["SENIOR", "5"].text.splitlines()[1],
        definition.text.splitlines()[1],
    ):
        assert check(q, [wait], [invalid]).rule == "quote_mismatch"
    changed = replace(wait, text=wait.text + "\nThis excludes emergencies.")
    assert verified_text(q, changed, existing) is None
    terms = CHUNKS["FAMILY", "11"]
    assert (
        verified_text("Installments?", terms, terms.text.split(". ")[2] + ".") is None
    )


def test_rent_ranking_requires_correct_sections_and_comparable_values():
    q = "Which policy plan has best rent coverage?"
    basic = CHUNKS["BASIC", "4.1"]
    senior = CHUNKS["SENIOR", "4.1"]
    wrong = CHUNKS["FAMILY", "3"]
    assert (
        check(q, [basic, wrong], [basic.text, wrong.text]).rule == "wrong_room_clause"
    )
    assert check(q, [basic, senior], [senior.text, basic.text]).abstained
    for other in (replace(senior, text=basic.text), CHUNKS["FAMILY", "4.1"]):
        result = check(q, [basic, other], [basic.text, other.text])
        assert not result.abstained and "highest" not in result.text
        assert basic.text in result.text and other.text in result.text


def test_relevant_section_required_for_each_plan():
    family = CHUNKS["FAMILY", "3"]
    senior = CHUNKS["SENIOR", "4.3"]
    assert (
        check(
            "Compare ambulance limits", [family, senior], [family.text, senior.text]
        ).rule
        == "wrong_ambulance_clause"
    )
