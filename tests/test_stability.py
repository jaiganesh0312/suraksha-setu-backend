import json

import pytest

from app.llm.policy import answer_from_evidence, validate_response
from app.llm.traces import redact
from app.rag.chunk import load_chunks
from app.rag.hybrid import Evidence, overseas


@pytest.mark.parametrize(
    ("q", "rule"),
    [
        (
            "I live in Singapore but I'm having surgery in Bengaluru",
            "domestic_treatment",
        ),
        ("I flew back from Dubai for treatment here", "unknown_treatment_site"),
        ("Is surgery in Ulaanbaatar covered?", "unknown_treatment_site"),
    ],
)
def test_treatment_site(q, rule):
    assert not overseas(q)
    c = next(c for c in load_chunks() if c.clause_id == "7.5")
    answer = answer_from_evidence(None, q, {(c.plan_id, c.version): Evidence((c,), ())})
    assert answer.rule == rule and not answer.abstained


@pytest.mark.parametrize(
    "section,plans", [("4.1", ["BASIC", "SENIOR"]), ("6", ["FAMILY", "SENIOR"])]
)
def test_reversed_ids(section, plans):
    sources = [c for c in load_chunks() if c.plan_id in plans and c.section == section]
    groups = {(c.plan_id, c.version) for c in sources}
    for order in ([2, 1], [1, 2]):
        raw = json.dumps(
            {
                "status": "answered",
                "citation_ids": order,
                "answer": [sources[i - 1].text for i in order],
            }
        )
        answer = validate_response(raw, None, "Compare", sources, groups)
        assert [(r.plan_id, r.text, r.citation) for r in answer.rows] == [
            (c.plan_id, c.text, c.citation) for c in sources
        ]


def test_trace_redaction():
    raw = (
        '{"status":"answered","answer":["treatment outside India"],"citation_ids":[4]}'
    )
    assert redact(raw) == raw
    for value in (
        "Ada Test",
        "aaa@example.org",
        "8005551111",
        "CUST0001",
        "1990-01-01",
    ):
        assert value not in redact(json.dumps({"answer": [value]}))


def test_redact_paraphrase():
    raw = '{"answer":["You pay 10% of each admissible claim.","Asha +919876543210"]}'
    masked = redact(raw)
    assert (
        "You pay 10%" in masked and "Asha" not in masked and "9876543210" not in masked
    )


def test_strictness_metrics():
    from evals.strictness import measure

    counts = measure()
    assert counts["paraphrase", "false_rejection"] == 2
    assert counts["calculation", "false_rejection"] == 2
    assert counts["incorrect", "validator_rejected"] == 2
    assert counts["abstention", "model_abstained"] == 1
