import json
from collections import Counter

import pytest

from app.rag.chunk import POLICIES, load_chunks
from app.rag.resolver import ClarificationRequired, resolve_plans
from evals.questions import all_cases


def test_challenge_set():
    rows = json.loads((POLICIES.parent / "eval_hard.json").read_text())
    questions = {row["question"].casefold() for row in rows}
    assert len(questions) == len(rows) == 36
    assert questions.isdisjoint(row["question"].casefold() for row in all_cases())
    chunks = load_chunks()
    keys = {f"{c.plan_id}:{c.clause_id or c.section}" for c in chunks}
    plans = {c.plan_name: (c.plan_id, c.version) for c in chunks}
    assert Counter(row.get("action", "retrieve") for row in rows) == {
        "retrieve": 26,
        "abstain": 3,
        "clarify": 3,
        "refuse": 4,
    }
    for row in rows:
        assert row["answer"]
        if "targets" in row:
            assert row["targets"] and set(row["targets"]) <= keys
            scopes = resolve_plans(row["question"], plans)
            assert {p for p, _ in scopes} == {t.split(":")[0] for t in row["targets"]}
        elif row["action"] == "clarify":
            with pytest.raises(ClarificationRequired):
                resolve_plans(row["question"], plans)


def test_per_plan_depth_and_partial_credit():
    from evals.challenge import scores
    from evals.questions import hard_cases

    assert len(hard_cases()) == 26
    results = [
        ("compare", {"A:1", "B:1"}, {"A": ["A:1"], "B": ["B:1"]}),
        ("two clauses", {"A:7.5", "A:6"}, {"A": ["A:6", "A:7.4", "A:7.5"]}),
    ]
    assert scores(results, 1) == (0.75, 1)
    assert scores(results, 2) == (0.75, 1)
    assert scores(results, 3) == (1.0, 2)
