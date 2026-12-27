"""Compare the configured pgvector search to exact search using only cached probes."""

from statistics import quantiles
from time import perf_counter

from app.db import policies
from app.rag.chunk import load_chunks
from app.rag.resolver import resolve_plans
from app.rag.settings import settings
from evals.challenge import cached_queries
from evals.questions import cases, hard_cases


def evaluate(conn):
    catalog = {c.plan_name: (c.plan_id, c.version) for c in load_chunks()}
    overlapping = total = 0
    timings = []
    original = settings.hnsw
    try:
        for case, vector in cached_queries(cases() + hard_cases()):
            for plan, version in resolve_plans(case["question"], catalog):
                settings.hnsw = False
                exact = policies.search(conn, vector, plan_id=plan, version=version)
                settings.hnsw = True
                start = perf_counter()
                nearest = policies.search(conn, vector, plan_id=plan, version=version)
                timings.append(1000 * (perf_counter() - start))
                assert all(
                    (c.plan_id, c.version) == (plan, version) for c, _ in nearest
                )
                overlapping += len({c for c, _ in exact} & {c for c, _ in nearest})
                total += len(exact)
    finally:
        settings.hnsw = original
    print(
        f"Top-5 overlap {overlapping}/{total} on {len(timings)} scoped searches. Indexed-mode p95 {quantiles(timings, n=100)[94]:.2f} ms."
    )


if __name__ == "__main__":
    with policies.connect() as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        evaluate(conn)
