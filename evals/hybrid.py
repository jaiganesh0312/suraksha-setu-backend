"""Evaluate the application retrieval entry point without embedding API calls."""

from statistics import mean

from app.db.policies import connect
from app.rag.hybrid import hybrid_search
from app.rag.split import count_tokens
from evals.challenge import cached_queries, scores
from evals.experiments import label, original_cases
from evals.questions import hard_cases
from evals.retrieval import checked_catalog


def benchmark(conn, rows):
    catalog = checked_catalog(conn)
    results = []
    expanded = []
    sizes = []
    for row, vector in cached_queries(rows):
        q = row["question"]
        evidence = hybrid_search(conn, q, vector, catalog)
        ranked = {s: [label(c) for c in e.ranked] for s, e in evidence.items()}
        context = {
            s: [label(c) for c in e.ranked + e.supporting] for s, e in evidence.items()
        }
        targets = set(row["targets"])
        results.append((q, targets, ranked))
        expanded.append((q, targets, context))
        sizes.append(
            sum(
                count_tokens(c.embedding_text)
                for e in evidence.values()
                for c in e.ranked + e.supporting
            )
        )
        if not scores(results[-1:], 3)[1] or "Singapore" in q:
            print(q, ranked, context)
    for k in (1, 3):
        recall, full = scores(results, k)
        print(f"Recall@{k}: {recall:.2%}, complete {full}/{len(rows)}")
    recall, full = scores(expanded, 5)
    print(
        f"Context coverage: {recall:.2%}, complete {full}/{len(rows)}, mean estimated tokens {mean(sizes):.1f}"
    )


if __name__ == "__main__":
    with connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        benchmark(conn, hard_cases())
        benchmark(conn, original_cases())
