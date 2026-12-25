"""Explicitly budgeted comparison over identical retrieved evidence."""

from app.llm.policy import answer_from_evidence
from app.rag.hybrid import hybrid_search
from evals.challenge import cached_queries
from evals.retrieval import checked_catalog


def compare_models(conn, rows, routers, *, max_calls=0):
    """Use only reviewed public evaluation rows. No automatic fallback in comparisons."""
    if not rows or not routers or len(rows) * len(routers) > max_calls:
        raise ValueError(
            "Select evaluation cases and explicitly budget each invocation"
        )
    if any(not r.settings.enabled or r.settings.fallback for r in routers.values()):
        raise ValueError("Use enabled routers without fallback")
    catalog = checked_catalog(conn)
    for row, vector in cached_queries(rows):
        question = row["question"]
        groups = hybrid_search(conn, question, vector, catalog)
        for name, router in routers.items():
            yield name, question, answer_from_evidence(router, question, groups)
