import json

from app.agents import escalation, routing
from app.api.public_cache import PublicCache
from app.rag import chunk, documents
from app.rag.local import preexisting_question
from app.rag.vocabulary import normalize_terms
from app.safety import public


def test_live_policy_publication(tmp_path, monkeypatch):
    policies = tmp_path / "policies"
    policies.mkdir()
    (policies / "BASIC.md").write_bytes((chunk.POLICIES / "BASIC.md").read_bytes())
    topics = tmp_path / "policy_topics.json"
    data = json.loads((chunk.POLICIES.parent / topics.name).read_text())
    topics.write_text(json.dumps(data))
    monkeypatch.setattr(chunk, "POLICIES", policies)
    cache = PublicCache()
    question = "show my Azure Plus policy"
    path = policies / "AZURE.md"
    with chunk.policy_scope():
        before = cache.key(question, True)
        assert not public.block_pattern().search(question)
        path.write_text(
            "# Azure Plus - Policy Wording\nPlan code: AZURE | Version: 2.0\n## 8. Benefit cap\nUp to 25 visits."
        )
        assert cache.key(question, True) == before
        assert not public.block_pattern().search(question)
    with chunk.policy_scope():
        added = cache.key(question, True)
        assert added != before
        assert public.block_pattern().search(question)
        assert escalation.instructions("how can i contact support for Azure Plus?")
        assert preexisting_question("what is ped for Azure Plus?")
        assert chunk.load_chunks()[0].topic is None
        data["topics"]["Benefit cap"] = "visit_maximum"
        data["vocabulary"]["visits"] = ["checkups"]
        topics.write_text(json.dumps(data))
        assert normalize_terms("checkups") == "checkups"
        assert cache.key(question, True) == added
    with chunk.policy_scope():
        assert cache.key(question, True) != added
        assert chunk.load_chunks()[0].topic == "visit_maximum"
        assert "visit_maximum" in routing.system_prompt()
        assert normalize_terms("checkups") == "visits"
    path.unlink()
    assert not public.block_pattern().search(question)


def test_topic_change_rebuilds_postings(tmp_path, monkeypatch):
    policies = tmp_path / "policies"
    policies.mkdir()
    (policies / "BASIC.md").write_bytes((chunk.POLICIES / "BASIC.md").read_bytes())
    topics = tmp_path / "policy_topics.json"
    data = json.loads((chunk.POLICIES.parent / topics.name).read_text())
    topics.write_text(json.dumps(data))
    monkeypatch.setattr(chunk, "POLICIES", policies)
    path = tmp_path / "benefits.md"
    path.write_text("## 3. Limits\nCheckups")
    path.with_suffix(".md.json").write_text(
        '{"plan_id":"TEST","plan_name":"Demo","version":"1"}'
    )
    monkeypatch.setattr(documents.settings, "index_dir", tmp_path / "index")
    assert "checkup" in documents.index(path).postings
    data["vocabulary"]["visits"] = ["checkups"]
    topics.write_text(json.dumps(data))
    assert "visit" in documents.index(path).postings
