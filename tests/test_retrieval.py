import pytest

from app.rag.resolver import resolve_plans, retrieve
from evals.questions import cases
from evals.retrieval import evidence_rank, rank


def test_rank_requires_same_result_and_top_five():
    target = ("BASIC", "4.1")
    wrong = [("FAMILY", "4.1"), ("BASIC", "4.2")]
    assert rank(wrong * 2 + [target, target], target) == 5
    assert rank(wrong * 3 + [target], target) == 0


def test_resolver_reads_question_only():
    plans = {"Setu Basic": ("BASIC", "1.0"), "Setu Family": ("FAMILY", "1.0")}
    assert resolve_plans("What about setu basic?", plans) == (("BASIC", "1.0"),)
    assert resolve_plans("Compare Basic and Family", plans) == tuple(plans.values())
    for q in ["my claim", "Is maternity covered?"]:
        with pytest.raises(ValueError):
            resolve_plans(q, plans)


def test_only_numbered_cases():
    questions = cases()
    assert len(questions) == 39
    assert all(q["section"] not in ("security", "none") for q in questions)


def test_catalog_comparison_respects_named_and_private_scope():
    catalog = {
        f"Setu {name}": (name.upper(), "1.0") for name in ("Basic", "Family", "Senior")
    }
    assert resolve_plans("Which policy plan has best rent coverage?", catalog) == tuple(
        catalog.values()
    )
    assert resolve_plans(
        "Rank the ambulance allowances", catalog, compare_all=True
    ) == tuple(catalog.values())
    assert resolve_plans(
        "Which plan covers more, Basic or Senior?", catalog, compare_all=True
    ) == (("BASIC", "1.0"), ("SENIOR", "1.0"))
    for question in (
        "Compare my policy with Senior",
        "What about mine?",
        "Compare Setu Basic with the other one",
    ):
        with pytest.raises(ValueError):
            resolve_plans(question, catalog, compare_all=True)


def test_scope_and_comparison(monkeypatch):
    catalog = {"Setu Senior": ("SENIOR", "1.0"), "Setu Family": ("FAMILY", "1.0")}
    owned = ("FAMILY", "0.9")
    scopes = resolve_plans("Compare my policy with Senior", catalog, owned=owned)
    assert scopes == (owned, ("SENIOR", "1.0"))
    assert resolve_plans("Which plan covers maternity?", catalog) == tuple(
        catalog.values()
    )
    assert resolve_plans("Is my maternity covered?", catalog, owned=owned) == (owned,)
    calls = []

    def lookup(conn, vector, plan_id, version, limit):
        calls.append((plan_id, version, limit))
        return []

    monkeypatch.setattr("app.rag.resolver.search", lookup)
    retrieve(None, [], scopes)
    assert calls == [("FAMILY", "0.9", 5), ("SENIOR", "1.0", 5)]


def test_dental_is_not_abroad_evidence():
    hits = [
        ("BASIC", "7", "dental treatment"),
        ("BASIC", "7", "treatment outside India"),
    ]
    assert evidence_rank(hits, ("BASIC", "7"), "Treatment abroad?") == 2


def test_split_exclusions():
    from app.rag.chunk import load_chunks

    baseline = load_chunks(split_exclusions=False)
    split = load_chunks()
    assert len(split) == 60
    assert len(set(split) & set(baseline)) == 42
    for c in baseline:
        if c.section != "7":
            continue
        items = [x for x in split if x.citation == c.citation]
        assert [x.clause_id for x in items] == [f"7.{i}" for i in range(1, 7)]
        assert "\n".join("- " + x.text for x in items) == c.text
        assert items[4].text == "treatment outside India"
