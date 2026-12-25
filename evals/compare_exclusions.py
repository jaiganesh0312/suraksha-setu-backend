"""Compare the two cached corpora without changing public.chunks."""

from app.db.policies import cached_rows, connect, load_snapshot
from app.rag.chunk import load_chunks
from evals.retrieval import evaluate, evidence_rank, report


def compare(conn):
    with conn.transaction(force_rollback=True):
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        conn.execute(
            "CREATE TEMP TABLE chunks (LIKE public.chunks INCLUDING ALL) ON COMMIT DROP"
        )
        print("Original")
        load_snapshot(conn, cached_rows(load_chunks(split_exclusions=False)))
        original = evaluate(conn, split_exclusions=False)
        report(original)
        load_snapshot(conn, cached_rows(load_chunks(split_exclusions=True)))
        print("Split exclusions")
        split = evaluate(conn, split_exclusions=True)
        report(split)
        for old, new in zip(original, split, strict=True):
            question, target = old[:2]
            if new[:2] != old[:2]:
                raise ValueError("Evaluation cases changed during comparison")
            before, after = (evidence_rank(r[3], target, question) for r in (old, new))
            if before != after or target[1] == "7":
                print(
                    question,
                    before or ">5",
                    "->",
                    after or ">5",
                    "first:",
                    new[3][0][2][:90],
                )


if __name__ == "__main__":
    with connect() as db:
        compare(db)
