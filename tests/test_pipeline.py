import json
from unittest.mock import Mock

import pytest

from app.api.chat import ChatService, document_answer
from app.rag import documents, pipeline
from app.rag.chunk import PolicyChunk
from app.rag.metadata import manifest


@pytest.mark.parametrize(
    "ids, status", [([1, 2], "answered"), ([1], "abstained"), ([1, 3], "abstained")]
)
def test_multi_source_selection(tmp_path, monkeypatch, ids, status):
    monkeypatch.setattr(documents, "ROOT", tmp_path)
    monkeypatch.setattr(documents.settings, "index_dir", tmp_path / "index")
    for code in ("BLUE", "GREEN"):
        path = tmp_path / f"{code}.txt"
        path.write_text(f"# Ambulance\nRoad ambulance transfer is included by {code}.")
        manifest(path).write_text(
            json.dumps({"plan_id": code, "plan_name": code + " Care", "version": "2"})
        )
    backend = ChatService()
    backend.local_enabled = True
    backend.pdf_vectors = False
    backend.document_selection = True
    backend.redact = Mock(return_value="Compare ambulance cover")
    backend.router = Mock()
    backend.router.generate.return_value = (
        json.dumps({"status": "answered", "citation_ids": ids}),
        None,
    )
    q = "Compare Blue Care and Green Care ambulance cover"
    result = document_answer(q, documents.identify(q), backend)
    assert result.status == status
    assert result.path == "generation"
    assert backend.router.generate.call_args.kwargs["task"] == "comparison"
    if status == "answered":
        assert {c.plan_id for c in result.citations} == {"BLUE", "GREEN"}
        assert len(result.rows) == 2
    else:
        assert not result.citations


def test_duplicate_scope_rejected():
    index = documents.Index(
        [PolicyChunk("X", "Demo", "2", "A", "Heading", "Text", "x.pdf")]
    )
    with pytest.raises(ValueError, match="Mixed document"):
        pipeline.scoped([index, index])


def test_selection_cutoff_does_not_change_direct_answers(monkeypatch):
    from contextlib import nullcontext

    from app.rag import hybrid
    from app.rag.settings import settings

    c = PolicyChunk("X", "Example", "2", "3.2", "Therapy", "Hospital costs", "x.pdf")
    scope = ("X", "2")
    monkeypatch.setattr(pipeline.policies, "connect", lambda: nullcontext(Mock()))
    monkeypatch.setattr(pipeline, "ready", lambda *_: True)
    monkeypatch.setattr(hybrid, "retrieve", lambda *a, **kw: {scope: [(c, 0.29)]})
    monkeypatch.setattr(settings, "min_cosine", 0.34)
    monkeypatch.setattr(settings, "selection_min_cosine", 0.25)
    backend = Mock(pdf_vectors=True)
    backend.redact.return_value = "recovery"
    backend.embed_query.return_value = {
        "embedding": [1.0] + [0.0] * 1023,
        "inputTextTokenCount": 1,
    }
    sources = {scope: documents.Index([c])}
    assert not pipeline.retrieve("recovery", sources, backend)[scope].ranked
    assert pipeline.retrieve("recovery", sources, backend, for_selection=True)[
        scope
    ].ranked == (c,)


def test_unchecked_selector_candidates_never_reach_local_answer(monkeypatch):
    from app.api.chat import answer_indices
    from app.llm.router import ModelError
    from app.rag.hybrid import Evidence

    c = PolicyChunk("X", "Demo", "2", "A", "Transport", "Taxi ride", "x.pdf")
    backend = ChatService()
    backend.document_selection = True
    backend.redact = lambda text: text
    backend.router = Mock()
    backend.router.generate.side_effect = ModelError("unavailable")
    retrieve = Mock(return_value={("X", "2"): Evidence((c,), ())})
    monkeypatch.setattr(pipeline, "retrieve", retrieve)
    q = "Can I get support for recovery?"
    response = answer_indices(q, q, [documents.Index([c])], backend)
    assert retrieve.call_args.kwargs["for_selection"]
    assert response.status == "abstained" and not response.citations
