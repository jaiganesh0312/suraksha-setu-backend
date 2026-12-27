import os
from dataclasses import replace
from unittest.mock import Mock

import pytest

from app.db import policies
from app.rag import documents, embed, pdf_vectors
from app.rag.chunk import PolicyChunk


def sample():
    first = PolicyChunk(
        "DEMO", "Demo", "2.0", "3", "Benefits", "First clause", "DEMO_Demo.pdf"
    )
    return [first, replace(first, section="4", text="Second clause")]


def test_no_spend_on_missing_evidence_or_table(monkeypatch):
    backend = Mock(pdf_vectors=True)
    connect = Mock(side_effect=AssertionError)
    monkeypatch.setattr(policies, "connect", connect)
    a, b = sample()

    def lookup(chunks, query):
        return pdf_vectors.retrieve_documents(
            query, [documents.Index(chunks)], backend
        )[0]

    assert not lookup([], "query")
    table = replace(a, text="Age | Rate")
    assert lookup([table, b], "rate") == [table]
    with pytest.raises(ValueError, match="Mixed document"):
        lookup([a, replace(b, version="1.0")], "query")
    backend.redact.assert_not_called()


@pytest.mark.skipif(os.getenv("TEST_PGVECTOR") != "1", reason="requires pgvector")
def test_pdf_vector_ranking_and_stale_fallback(monkeypatch):
    from contextlib import nullcontext

    a, b = sample()
    vector = [1.0] + [0.0] * 1023
    other = [0.0, 1.0] + [0.0] * 1022
    backend = Mock(pdf_vectors=True)
    backend.redact.return_value = "safe"
    backend.embed_query.return_value = {"embedding": vector, "inputTextTokenCount": 1}
    with policies.connect() as conn, conn.transaction(force_rollback=True):
        conn.execute("CREATE TEMP TABLE chunks (LIKE public.chunks INCLUDING ALL)")
        monkeypatch.setattr(policies, "connect", lambda: nullcontext(conn))
        policies.load_snapshot(
            conn,
            [
                (a, embed.key(a.embedding_text), other),
                (b, embed.key(b.embedding_text), vector),
            ],
        )
        assert not pdf_vectors.ready(conn, [a])  # A removed clause is still indexed.
        assert not pdf_vectors.ready(conn, [a, replace(b, part=2)])
        index = documents.Index([a, b])
        assert index.search("first") == [a]
        # Dense match b is outside the lexical candidates.
        assert pdf_vectors.retrieve_documents("first", [index], backend) == [[b, a]]
        assert pdf_vectors.retrieve_documents("synonym", [index], backend) == [[b]]
        backend.embed_query.reset_mock()
        backend.redact.reset_mock()
        assert pdf_vectors.retrieve_documents("clause", [index], backend) == [[b, a]]
        backend.embed_query.assert_called_once_with("safe")
        stale = [replace(a, text="New clause"), b]
        assert pdf_vectors.retrieve_documents(
            "clause", [documents.Index(stale)], backend
        ) == [stale]
        backend.redact.assert_called_once_with("clause")


@pytest.mark.skipif(not documents.ROOT.exists(), reason="external PDF corpus")
def test_cache_only_pdf_scan(tmp_path, monkeypatch):
    chunks = list(pdf_vectors.clauses())
    assert {c.plan_id for c in chunks} == documents.catalog().keys()
    assert all(c.source.endswith(".pdf") and " | " not in c.text for c in chunks)
    assert len({(c.plan_id, c.version, c.section, c.part) for c in chunks}) == len(
        chunks
    )
    monkeypatch.setattr(embed, "invoke", Mock(side_effect=AssertionError))
    embed.build(chunks, tmp_path)
    with pytest.raises(ValueError, match="limit"):
        embed.build(chunks, tmp_path, limit=1)


def test_dense_definition_finds_same_heading_rule_without_product_hints():
    from app.rag.hybrid import combine

    definition = replace(
        sample()[0], heading="Travel assistance", text="Assistance means help."
    )
    rule = replace(definition, section="99", text="Limited to three journeys.")
    scope = ("DEMO", "2.0")
    for question, match, expected in [
        ("How many trips are allowed?", definition, rule),
        ("Define travel assistance", rule, definition),
    ]:
        result = combine(question, scope, [], [(match, 0.8)], corpus=[definition, rule])
        assert result.ranked[0] == expected
    for other in [replace(rule, version="3"), replace(rule, source="Other.pdf")]:
        with pytest.raises(ValueError):
            combine(
                "Trips?", scope, [], [(definition, 0.8)], corpus=[definition, other]
            )


def test_document_selection_rejects_definition_alone_for_benefit():
    from app.llm.policy import validate_response
    from app.rag.hybrid import Evidence

    definition = replace(
        sample()[0], heading="Co-payment", text="Co-payment means your share."
    )
    rule = replace(definition, section="88", text="The share is 10% for adults.")
    sources = [definition, rule]
    groups = {("DEMO", "2.0"): Evidence(tuple(sources), ())}
    raw = '{"status":"answered","citation_ids":[1]}'
    result = validate_response(
        raw, None, "How much is the co-payment?", sources, groups
    )
    assert result.abstained and result.rule == "definition_without_rule"
    result = validate_response(raw, None, "Define co-payment", sources, groups)
    assert result.evidence == (definition,)


def test_contextual_concepts_require_all_cues():
    from app.rag.vocabulary import concepts

    assert not concepts("What percentage of my premium is refundable?")
    assert not concepts("When do I file paperwork after discharge?")
    assert concepts("What fraction of the bill do I owe?") == ["co-payment"]
