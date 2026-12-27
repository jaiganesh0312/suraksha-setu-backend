import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from app.rag import documents
from app.rag.revisions import manifest
from app.rag.settings import settings


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "index_dir", tmp_path / "index")
    monkeypatch.setattr(documents, "ROOT", tmp_path)
    for i in range(18):
        path = tmp_path / f"demo{i}.md"
        path.write_text("## 31. Exclusions\n- treatment outside India")
        manifest(path).write_text(
            json.dumps(
                {
                    "plan_id": f"DEMO{i}",
                    "plan_name": f"Demo {i}",
                    "version": "1",
                    "variants": {"31": ["Standard"]},
                }
            )
        )
    return list(documents.catalog().values())


def test_persistent_reuse(corpus, monkeypatch):
    documents.preload()
    original = documents.index(corpus[0]).chunks
    documents.snapshot.cache_clear()
    monkeypatch.setattr(
        documents, "extract", Mock(side_effect=AssertionError("unexpected extraction"))
    )
    documents.preload()
    restored = documents.index(corpus[0]).chunks
    assert original and original == restored
    assert restored[0].variants == ("Standard",)


def test_concurrent_rebuild_and_invalidation(corpus, monkeypatch):
    path = corpus[0]
    extract = Mock(wraps=documents.extract)
    monkeypatch.setattr(documents, "extract", extract)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(documents.index, [path] * 10))
    assert extract.call_count == 1
    next(settings.index_dir.glob("*.idx")).write_bytes(b"corrupt")
    documents.snapshot.cache_clear()
    assert documents.index(path).chunks
    assert extract.call_count == 2
    path.write_text(path.read_text().replace("India", "Spain"))
    assert "Spain" in documents.index(path).chunks[0].text
    spec = manifest(path)
    spec.write_text(spec.read_text().replace('"1"', '"2"'))
    assert documents.index(path).chunks[0].version == "2"
    assert extract.call_count == 4
