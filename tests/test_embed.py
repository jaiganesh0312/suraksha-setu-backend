from unittest.mock import Mock

import pytest

from app.rag import embed
from app.rag.chunk import load_chunks


def test_reuse_and_resume(tmp_path, monkeypatch):
    a, b = load_chunks()[:2]
    result = {"embedding": [1.0] + [0.0] * 1023, "inputTextTokenCount": 30}
    invoke = Mock(side_effect=[result, RuntimeError("offline"), result])
    monkeypatch.setattr(embed, "invoke", invoke)
    embed.build([a, b], tmp_path)
    with pytest.raises(ValueError, match="limit"):
        embed.build([a, b], tmp_path, limit=1)
    invoke.assert_not_called()
    with pytest.raises(RuntimeError):
        embed.build([a, a, b], tmp_path, limit=2)
    assert invoke.call_count == 2
    embed.build([a, b], tmp_path, limit=1)
    embed.build([a, b], tmp_path, limit=2)
    assert invoke.call_count == 3
    invoke.assert_called_with(b.embedding_text, tmp_path)


@pytest.mark.parametrize("vector", [[0] * 1024, [1], [float("nan")] * 1024])
def test_invalid_vector(vector):
    with pytest.raises(ValueError):
        embed.validate({"embedding": vector})
