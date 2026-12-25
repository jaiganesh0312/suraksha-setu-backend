"""Offline Recall@5 against the current pgvector snapshot."""

import json
import sqlite3
from contextlib import closing

from app.db.policies import connect
from app.rag.chunk import load_chunks
from app.rag.embed import MODEL, key, validate
from app.rag.resolver import ClarificationRequired, resolve_plans, retrieve
from evals.questions import QUERY_CACHE, all_cases, cases


def rank(hits, target):
    return next((i for i, pair in enumerate(hits[:5], 1) if pair == target), 0)


def evidence_rank(hits, target, question):
    for i, (plan, section, text) in enumerate(hits[:5], 1):
        if (plan, section) != target:
            continue
        if (
            "abroad" in question.casefold()
            and "treatment outside india" not in text.casefold()
        ):
            continue
        return i
    return 0


def checked_catalog(conn, *, split_exclusions=True):
    chunks = load_chunks(split_exclusions=split_exclusions)
    plans = {c.plan_name: (c.plan_id, c.version) for c in chunks}
    expected = {
        (c.plan_id, c.version, c.section, c.part, key(c.embedding_text)) for c in chunks
    }
    stored = set(
        conn.execute(
            "SELECT plan_id,version,section,part,cache_key FROM chunks WHERE model=%s AND version='1.0'",
            (MODEL,),
        )
    )
    if stored != expected:
        raise ValueError("Database differs from policy snapshot")
    return plans


def evaluate(conn, *, split_exclusions=True):
    plans = checked_catalog(conn, split_exclusions=split_exclusions)
    for probe in all_cases():
        if probe["section"] in ("none", "security"):
            try:
                scopes = resolve_plans(probe["question"], plans)
            except ClarificationRequired:
                scopes = ()
            print(probe["section"], "routing probe only:", scopes, "response unscored")
    results = []
    path = QUERY_CACHE / "vectors.sqlite3"
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        for case in cases():
            q = case["question"]
            row = db.execute(
                "SELECT result FROM vectors WHERE id=?", (key(q),)
            ).fetchone()
            if not row:
                raise ValueError(
                    "Missing cached query. Check python -m evals.questions"
                )
            data = json.loads(row[0])
            validate(data)
            vector = data["embedding"]
            raw = conn.execute(
                """
                SELECT plan_id,section,body FROM chunks WHERE model=%s AND version='1.0'
                ORDER BY embedding <=> %s::vector, plan_id, section, part LIMIT 5
            """,
                (MODEL, json.dumps(vector)),
            ).fetchall()
            scopes = resolve_plans(q, plans)
            if len(scopes) != 1:
                raise ValueError("Expected one named plan")
            filtered = [
                (c.plan_id, c.section, c.text)
                for c, _ in retrieve(conn, vector, scopes)[scopes[0]]
            ]
            target = (case["plan_id"], case["section"])
            results.append((q, target, raw, filtered))
    return results


def report(results):
    for i, label in [(2, "All plans"), (3, "Named plan")]:
        ranks = [rank([h[:2] for h in r[i]], r[1]) for r in results]
        evidence = [evidence_rank(r[i], r[1], r[0]) for r in results]
        abroad = [
            x
            for x, r in zip(evidence, results, strict=True)
            if "abroad" in r[0].casefold()
        ]
        for name, values in [
            ("section", ranks),
            ("evidence", evidence),
            ("abroad", abroad),
        ]:
            print(
                label,
                name,
                *(
                    f"R@{k}={sum(0 < x <= k for x in values)}/{len(values)}"
                    for k in (1, 3, 5)
                ),
            )
        n = len(ranks)
        hits = n - ranks.count(0)
        wrong = sum(r[i][0][0] != r[1][0] for r in results)
        print(
            f"{label}: Recall@5 {hits}/{n} ({hits / n:.2%}), top 1 {ranks.count(1)}/{n}, MRR@5 {sum(1 / x for x in ranks if x) / n:.3f}, wrong plan at 1 {wrong}"
        )
        for r, x in zip(results, ranks, strict=True):
            if x != 1:
                print("Rank", x, r[0], "expected", r[1], "first", r[i][0][:2])


if __name__ == "__main__":
    with connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        report(evaluate(conn))
