"""Offline, exact ordered intent matching for the internal LangGraph planner."""

import json

from app.agents.routing import route
from app.rag.chunk import POLICIES
from evals.questions import hard_cases


def evaluate():
    rows = json.loads((POLICIES.parent / "eval_routing.json").read_text())
    failures = []
    for i, (question, expected) in enumerate(rows, 1):
        plan = route(question, authenticated=True)
        if plan.ready != tuple(expected) or plan.login:
            failures.append((i, expected, plan.ready))
    return len(rows), failures


def challenge():
    rows = hard_cases()
    misses = [
        i
        for i, row in enumerate(rows, 1)
        if route(row["question"]).ready != ("policy",)
    ]
    return len(rows), misses


if __name__ == "__main__":
    count, misses = evaluate()
    print(f"Exact routes {count - len(misses)}/{count}")
    for miss in misses:
        print(miss)
    total, failed = challenge()
    print(f"Challenge policy routes {total - len(failed)}/{total}", failed)
    raise SystemExit(bool(misses or failed))
