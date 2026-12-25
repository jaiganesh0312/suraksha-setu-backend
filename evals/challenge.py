"""Read-only, per-plan challenge evaluation before related-section expansion."""

import json
import sqlite3
from contextlib import closing
from statistics import mean

from app.db.policies import connect
from app.rag.embed import key, validate
from app.rag.resolver import resolve_plans, retrieve
from evals.questions import QUERY_CACHE, hard_cases
from evals.retrieval import checked_catalog


def scores(results, k):
    fractions = []
    for _, targets, groups in results:
        found = {label for hits in groups.values() for label in hits[:k]}
        fractions.append(len(targets & found) / len(targets))
    return mean(fractions), fractions.count(1)


def cached_queries(rows):
    path = QUERY_CACHE / "vectors.sqlite3"
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        for row in hard_cases() if rows is None else rows:
            question = row["question"]
            cached = db.execute(
                "SELECT result FROM vectors WHERE id=?", (key(question),)
            ).fetchone()
            if not cached:
                raise ValueError(
                    "Missing query vector. Check python -m evals.questions --hard"
                )
            data = json.loads(cached[0])
            validate(data)
            yield row, data["embedding"]


def evaluate(conn, rows=None, limit=5):
    plans = checked_catalog(conn)
    results = []
    for row, vector in cached_queries(rows):
        question = row["question"]
        scopes = resolve_plans(question, plans)
        hits = retrieve(conn, vector, scopes, limit=limit)
        groups = {
            scope: [f"{c.plan_id}:{c.clause_id or c.section}" for c, _ in group]
            for scope, group in hits.items()
        }
        results.append((question, set(row["targets"]), groups))
    return results


def report(results):
    for k in (1, 3, 5):
        recall, complete = scores(results, k)
        print(f"Recall@{k} {recall:.2%}, complete {complete}/{len(results)}")
    for question, targets, groups in results:
        ranks = {
            label: next(
                (
                    i
                    for hits in groups.values()
                    for i, item in enumerate(hits, 1)
                    if label == item
                ),
                ">5",
            )
            for label in sorted(targets)
        }
        if any(r != 1 for r in ranks.values()):
            print(question, ranks, "first:", [hits[:1] for hits in groups.values()])


if __name__ == "__main__":
    with connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        report(evaluate(conn))
