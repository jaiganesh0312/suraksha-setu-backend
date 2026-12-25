import pytest

from evals.questions import cases
from evals.retrieval import rank, resolve


def test_rank_requires_same_result_and_top_five():
    target = ("BASIC", "4.1")
    wrong = [("FAMILY", "4.1"), ("BASIC", "4.2")]
    assert rank(wrong * 2 + [target, target], target) == 5
    assert rank(wrong * 3 + [target], target) == 0


def test_resolver_reads_question_only():
    plans = {"Setu Basic": "BASIC", "Setu Family": "FAMILY"}
    assert resolve("What about setu basic?", plans) == "BASIC"
    for q in ["my claim", "Setu Basic vs Setu Family"]:
        with pytest.raises(ValueError):
            resolve(q, plans)


def test_only_numbered_cases():
    questions = cases()
    assert len(questions) == 36
    assert all(q["section"] not in ("security", "none") for q in questions)
