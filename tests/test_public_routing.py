import pytest

from app.api.chat import catalog, guard
from app.llm.public_rules import public_rule
from app.rag.chunk import load_chunks
from app.rag.resolver import resolve_plans
from evals.public_chat import CONTROLS, LOCATIONS, REGRESSIONS


@pytest.mark.parametrize("question", REGRESSIONS)
def test_named_public_question(question):
    assert guard(question) is None
    assert resolve_plans(question, catalog()) == (("BASIC", "1.0"),)


@pytest.mark.parametrize("question", CONTROLS)
def test_controls(question):
    assert guard(question).status in ("refused", "abstained")


@pytest.mark.parametrize(
    "question,expected",
    list(
        zip(
            LOCATIONS,
            ["foreign_treatment_exclusion"] * 4
            + [
                "domestic_treatment",
                "unknown_treatment_site",
                "unknown_treatment_site",
            ],
            strict=True,
        )
    ),
)
def test_location(question, expected):
    assert guard(question) is None
    (scope,) = resolve_plans(question, catalog())
    answer = public_rule(question, scope, load_chunks())
    assert answer.rule == expected
    assert all((c.plan_id, c.version) == scope for c in answer.evidence)


@pytest.mark.parametrize(
    ("question", "section"), [(REGRESSIONS[0], "9"), (REGRESSIONS[2], "4.4")]
)
def test_generation_intents_reach_answer_layer(question, section, markdown_catalog):
    import json
    from unittest.mock import Mock

    from fastapi.testclient import TestClient

    from app.api.chat import service
    from app.main import app
    from app.rag.hybrid import Evidence

    c = next(
        chunk
        for chunk in load_chunks()
        if chunk.plan_id == "BASIC" and chunk.section == section
    )
    backend = Mock(enabled=True)
    backend.redact.side_effect = lambda text: text
    backend.retrieve.return_value = {("BASIC", "1.0"): Evidence((c,), ())}
    backend.router.generate.return_value = (
        json.dumps({"status": "answered", "citation_ids": [1], "answer": [c.text]}),
        Mock(),
    )
    app.dependency_overrides[service] = lambda: backend
    try:
        with TestClient(app) as http:
            result = http.post("/chat", json={"message": question}).json()
        assert result["path"] == "generation"
        assert result["status"] == "answered"
        assert result["citations"][0]["section"] == section
    finally:
        app.dependency_overrides.pop(service)


@pytest.mark.parametrize(
    "question",
    [
        "Surgery in Singapore or India?",
        "Surgery not in Singapore",
        "I live in London but the operation is in Mumbai.",
    ],
)
def test_no_unsupported_foreign_denial(question):
    from app.rag.location import overseas

    assert not overseas(question)


def test_detector_preserves_offsets_and_only_hides_full_product_names():
    from app.safety.public import detector_input, mask_entities

    q = "Setu Senior and Setu Family for Jane Doe"
    masked = detector_input(q)
    assert len(masked) == len(q)
    assert "Setu" not in masked and masked.endswith("Jane Doe")
    assert detector_input("Setu Smith with Family") == "Setu Smith with Family"
    assert (
        mask_entities(q, [{"BeginOffset": masked.index("Jane"), "EndOffset": len(q)}])
        == "Setu Senior and Setu Family for [REDACTED]"
    )
    assert mask_entities(q, [{"BeginOffset": 0, "EndOffset": len(q)}]) == "[REDACTED]"


@pytest.mark.parametrize(
    ("name", "ages"),
    [("Basic", "18 to 60"), ("Family", "18 to 65"), ("Senior", "50 to 80")],
)
def test_entry_ages(name, ages):
    q = f"What is the entry age for Setu {name}?"
    (scope,) = resolve_plans(q, catalog())
    answer = public_rule(q, scope, load_chunks())
    assert answer.rule == "entry_age" and ages in answer.text
    assert answer.evidence[0].section == "2"


@pytest.mark.parametrize(
    "phrase",
    [
        "Surgery in a private hospital",
        "treatment in an ICU",
        "treatment in the intensive care unit",
        "surgery in a network hospital",
        "treatment in stages",
    ],
)
def test_clinical_setting_is_not_a_country(phrase):
    from app.rag.location import treatment_site

    assert treatment_site(phrase) is None
    assert public_rule(phrase, ("BASIC", "1.0"), load_chunks()) is None


@pytest.mark.parametrize(
    "phrase,region",
    [
        ("Surgery in Mysuru", "domestic"),
        ("treatment in Pune", "domestic"),
        ("treatment in a private hospital in Pune", "domestic"),
        ("treatment in an ICU in Singapore", "foreign"),
        ("Surgery in Ulaanbaatar", "unknown"),
    ],
)
def test_city_or_setting_with_city(phrase, region):
    from app.rag.location import treatment_site

    assert treatment_site(phrase).region == region
