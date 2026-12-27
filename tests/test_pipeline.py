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
