"""Calibrate cosine filtering using both development sets, never as a held-out score."""

from math import sumprod

from app.db.policies import cached_rows
from app.rag.chunk import load_chunks
from app.rag.resolver import resolve_plans
from evals.challenge import cached_queries
from evals.questions import cases, hard_cases


def examples(rows):
    corpus = cached_rows(load_chunks())
    catalog = {c.plan_name: (c.plan_id, c.version) for c, _, _ in corpus}
    for row, vector in cached_queries(rows):
        scopes = resolve_plans(row["question"], catalog)
        scores = [
            (sumprod(vector, v), c)
            for c, _, v in corpus
            if (c.plan_id, c.version) in scopes
        ]
        # Labels are inspected only after retrieval.
        targets = (
            set(row["targets"])
            if "targets" in row
            else {f"{row['plan_id']}:{row['section']}"}
        )
        yield [
            (
                s,
                bool(
                    targets & {f"{c.plan_id}:{c.section}", f"{c.plan_id}:{c.clause_id}"}
                ),
            )
            for s, c in scores
        ]


def score(rows, threshold):
    found = kept = 0
    for row in rows:
        found += any(s >= threshold and relevant for s, relevant in row)
        kept += sum(s >= threshold for s, _ in row)
    return found, len(rows), kept


if __name__ == "__main__":
    train = list(examples(cases()))
    test = list(examples(hard_cases()))

    def retained(rows, t):
        return sum(s >= t and relevant for row in rows for s, relevant in row)

    cutoff = max(
        t / 100
        for t in range(101)
        if score(train, t / 100)[0] == len(train)
        and retained(test, t / 100) >= retained(test, 0.25)
    )
    for label, rows in [("numbered", train), ("challenge", test)]:
        for threshold in [0.25, cutoff]:
            hits, total, kept = score(rows, threshold)
            print(
                f"{label} cosine >= {threshold:.2f}: {hits}/{total} with at least one relevant clause, {kept} retained"
            )
