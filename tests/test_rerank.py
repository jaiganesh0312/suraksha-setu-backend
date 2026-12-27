from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app import aws
from app.api.chat_runtime import Trace
from app.rag.chunk import load_chunks
from app.rag.hybrid import Evidence
from app.rag.rerank import rerank


@pytest.mark.parametrize(
    "mode", ["success", "duplicate", "timeout", "wrong_scope", "disabled", "oversized"]
)
def test_bounded_semantic_rerank(mode, monkeypatch):
    backend = SimpleNamespace(trace=Trace(), rerank_region="us-west-2")
    base = load_chunks()[0]
    scope = (base.plan_id, base.version)
    clauses = tuple(replace(base, section=str(i)) for i in range(23))
    groups = {scope: Evidence(clauses, ())}
    rows = [{"index": i, "relevanceScore": 0.5} for i in reversed(range(20))]
    request = Mock(return_value={"results": rows})
    monkeypatch.setattr(aws, "call", request)
    if mode == "duplicate":
        rows[-1]["index"] = 1
    if mode == "timeout":
        request.side_effect = OSError
    if mode == "disabled":
        backend.rerank_region = None
    if mode == "oversized":
        groups.update({(str(i), "2"): Evidence((), ()) for i in range(3)})
    if mode == "wrong_scope":
        groups[scope] = Evidence((replace(base, version="99"),), ())
        with pytest.raises(ValueError):
            rerank(backend, "masked", groups, {scope: clauses}, 3)
        request.assert_not_called()
        return
    result = rerank(backend, "masked", groups, {scope: clauses}, 3)
    if mode in {"disabled", "oversized"}:
        request.assert_not_called()
        assert result is groups
        return
    assert len(request.call_args.kwargs["sources"]) == 20
    assert request.call_args.kwargs["queries"][0]["textQuery"]["text"] == "masked"
    assert result[scope].ranked == (
        clauses[19:16:-1] if mode == "success" else clauses[:3]
    )
