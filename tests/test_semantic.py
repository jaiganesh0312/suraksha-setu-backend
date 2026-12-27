import json
from unittest.mock import Mock

from app.api.chat import resume_public
from app.llm import followup
from app.llm.synthesis import table_sentence
from app.rag.chunk import PolicyChunk
from app.rag.location import treatment_site


def test_resolve_only_checked_history():
    from app.llm.router import Router

    backend = Mock()
    backend.intent_model = Mock(spec=Router)
    backend.redact.side_effect = lambda t: t.replace("Rita", "[REDACTED]")
    backend.router.generate.return_value = ('{"turn":2,"topic":1}', None)

    def prior(heading):
        return {
            "message": "Rita asks",
            "result": {
                "path": "local",
                "status": "answered",
                "citations": [
                    {
                        "plan_name": "Setu Family",
                        "plan_id": "FAMILY",
                        "version": "1.0",
                        "heading": heading,
                    }
                ],
            },
        }

    turns = [
        {"private": True, "message": "secret"},
        prior("Benefits > Room rent"),
        prior("Claims"),
    ]
    result = resume_public("What if it's an emergency?", turns, backend)
    assert result == "Setu Family: Benefits > Room rent — What if it's an emergency?"
    data = backend.router.generate.call_args.args[1]
    assert "Rita" not in data and "secret" not in data
    assert len(json.loads(data)["history"]) == 2
    assert followup.resolve("And now?", turns + [{"private": True}], backend) is None
    backend.router.generate.return_value = (
        '{"turn":1,"topic":1,"plan_id":"OTHER"}',
        None,
    )
    assert followup.resolve("And now?", turns, backend) is None
    backend.router.generate.return_value = ('{"turn":0,"topic":0}', None)
    assert resume_public("What about flights?", turns, backend) == "What about flights?"


def test_explicit_country_resolves_ambiguous_city():
    assert treatment_site("surgery in Hyderabad, India?").region == "domestic"
    assert treatment_site("surgery in Hyderabad, Pakistan?").region == "foreign"


def test_table_synthesis_is_column_bound():
    chunk = PolicyChunk(
        "DEMO",
        "Demo",
        "2",
        "D",
        "Premium",
        "Zone A\nAge | INR 300,000 | INR 500,000\n31 | 200 | 400",
        "demo.pdf",
    )
    assert "INR 400" in table_sentence("Zone A age 31 INR 500000", chunk)
    assert not table_sentence("INR 700000", chunk)


def test_claim_examples_are_not_coverage_evidence():
    from app.rag.documents import Index
    from app.rag.hybrid import combine

    example = PolicyChunk(
        "X", "Demo", "2", "A", "Illustration 9", "Room rent 98765", "x.pdf"
    )
    assert not Index([example]).search("room rent")
    assert not combine("room rent", ("X", "2"), [example], [(example, 1)]).ranked
    assert combine("An example?", ("X", "2"), [], [(example, 1)]).ranked == (example,)


def test_document_selection_rejects_invented_source(tmp_path, monkeypatch):
    from app.api.chat import ChatService, document_answer
    from app.rag import documents

    monkeypatch.setattr(documents, "ROOT", tmp_path)
    path = tmp_path / "island.md"
    path.write_text("# Ambulance\nRoad ambulance transfer is included.")
    path.with_suffix(".md.json").write_text(
        json.dumps({"plan_id": "ISLAND", "plan_name": "Island Cover", "version": "2"})
    )
    backend = ChatService()
    backend.document_selection = True
    backend.redact = lambda q: q
    backend.router = Mock()
    backend.router.generate.return_value = (
        '{"status":"answered","citation_ids":[99]}',
        None,
    )
    q = "Island Cover ambulance"
    result = document_answer(q, documents.identify(q), backend)
    assert result.status == "abstained" and not result.citations
    backend.router.generate.return_value = (
        '{"status":"answered","citation_ids":[1]}',
        None,
    )
    result = document_answer(q, documents.identify(q), backend)
    assert result.citations[0].plan_id == "ISLAND"
    assert result.citations[0].excerpt in result.answer
