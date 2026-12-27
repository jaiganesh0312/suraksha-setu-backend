import json

import pytest

from app.rag import documents
from app.rag.chunk import PolicyChunk
from app.rag.hybrid import definition
from evals import full_contracts
from evals.pdf_independent import CASES


def test_incidental_means_does_not_demote_benefit():
    clause = PolicyChunk(
        "A",
        "Demo",
        "1",
        "2",
        "Injury provision",
        "We cover the registered driver for an injury sustained during travel by accidental and visible means while insured.",
        "contract.txt",
    )
    term = PolicyChunk(
        "A",
        "Demo",
        "1",
        "1",
        "Registered driver",
        "Registered driver means the person on the certificate.",
        "contract.txt",
    )
    index = documents.Index([clause, term])
    assert not definition(clause)
    assert definition(term)
    assert index.postings["person"][1] == 0.55
    assert index.postings["visible"][0] == 1


def test_cross_page_continuations_and_header_integrity(monkeypatch):
    monkeypatch.setitem(
        full_contracts.SOURCES, "auto", ("Example", "V1", 2, "", "", {1: [0], 2: [1]})
    )
    pages = [
        f"Example\nAddress\nPhone\nReg\n{i}\nTitle\nSubtitle\nV1\n" for i in (1, 2)
    ]
    pages[0] += "Rule applies unless"
    pages[1] += "a waiver is signed.\nContact help@example.org"
    assert full_contracts.segment("auto", pages) == {
        "p1-L1": "Rule applies unless\na waiver is signed.",
        "p2-L2": "Contact  [REDACTED]",
    }
    for invalid in [pages[:1], pages[::-1], [pages[0], pages[1].replace("V1", "V2")]]:
        with pytest.raises(ValueError):
            full_contracts.segment("auto", invalid)


def test_contract_inputs_pinned_and_isolated(tmp_path):
    (tmp_path / "auto.pdf").write_bytes(b"revised")
    with pytest.raises(ValueError, match="source PDF"):
        full_contracts.prepare(tmp_path)
    with pytest.raises(ValueError, match="isolated"):
        full_contracts.check_catalog({})


def test_contract_suites_are_distinct_and_span_both_insurers():
    seen = set()
    for name in ("main", "holdout", "boundary", "confirm", "variants"):
        suite = json.loads(CASES.with_name(f"contracts_{name}.json").read_text())
        plans = set()
        for group in suite.values():
            for question, expected in group:
                assert question not in seen
                seen.add(question)
                for key, anchor in expected.items():
                    plans.add(key.partition("/")[0])
                    assert anchor
        assert plans == {"HEALTH", "AUTO"}


def test_parallel_geographic_rules_respect_scope():
    from dataclasses import replace

    from app.rag.document_rules import regional_hits

    foreign = PolicyChunk(
        "X", "Demo", "1", "A", "A 2.3.Procedure Outside India", "Foreign", "test.txt"
    )
    local = replace(
        foreign, section="B", heading="B 2.4.Procedure In India", text="Domestic"
    )
    other = replace(local, section="C", heading="Conditions Within India")
    hits = [foreign, other, local]
    assert regional_hits("Apply within India", hits) == [local, other]
    assert regional_hits("Apply in India vs outside India", hits) == hits
    assert regional_hits("Apply in India", [foreign, other]) == [foreign, other]
    different = replace(local, version="2")
    assert regional_hits("Apply in India", [foreign, different]) == [foreign, different]


def test_glossary_uses_term_from_printed_definition():
    from app.rag.document_rules import glossary

    c = PolicyChunk(
        "X",
        "Demo",
        "1",
        "C",
        "C Def. 22. Payment cycle means ...",
        "Def. 22. Payment cycle means a recurring period.",
        "test.txt",
    )
    assert glossary("Define payment cycle", documents.Index([c])) == [c]


def test_general_contribution_does_not_grant_account_access():
    from app.rag.document_rules import public_coordination

    q = "How does contribution work when another insurance policy covers the same risk?"
    assert public_coordination(q)
    assert not public_coordination(q + " Read my policy")
    assert not public_coordination(q.replace("another insurance", "another customer's"))


def test_variant_requires_explicit_name_in_sparse_and_dense_search(tmp_path):
    from app.rag.hybrid import combine
    from app.rag.metadata import Source, parse

    spec = Source(
        plan_id="ZX",
        plan_name="Example",
        version="1",
        headings={"Adjustment": "B"},
        variants={"B": ["Budget Option"]},
    )
    (variant,) = parse(
        spec, tmp_path / "demo.txt", "Adjustment\nShorter recovery limit applies."
    )
    index = documents.Index([variant])
    for q in ["recovery limit", "Budget Options recovery limit"]:
        assert not index.search(q)
        assert not combine(
            q, ("ZX", "1"), [], [(variant, 1.0)], corpus=[variant]
        ).ranked
    q = "Budget Option recovery limit"
    assert index.search(q) == [variant]
    assert combine(q, ("ZX", "1"), [], [(variant, 1.0)], corpus=[variant]).ranked == (
        variant,
    )
    with pytest.raises(ValueError, match="Unknown section"):
        list(
            parse(
                spec.model_copy(update={"variants": {"OTHER": ["Budget Option"]}}),
                tmp_path / "demo.txt",
                "Adjustment\nRule",
            )
        )
