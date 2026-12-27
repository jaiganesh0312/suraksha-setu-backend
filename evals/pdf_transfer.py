"""Offline ranking diagnostic. Force PDF scopes, bypass routing and generation."""

from collections import Counter
from math import hypot, sumprod

from app.db.policies import cached_rows
from app.rag import documents, hybrid
from evals.challenge import cached_queries
from evals.questions import cases

# Benefit clauses only. Definitions alone don't establish coverage.
TARGETS = {
    "How long is pre-hospitalisation cover": "Pre-hospitalisation",
    "How long is post-hospitalisation cover": "Post-hospitalisation",
    "What is the ambulance limit": "Road Ambulance",
    "When are pre-existing diseases covered": "Pre-Existing Diseases",
    "What is the co-payment": "Co-payment",
}


def unit(vector):
    norm = hypot(*vector)
    if not norm:
        raise ValueError("Zero embedding")
    return [x / norm for x in vector]


def rankings(index, rows, query, vector):
    corpus = [c for c, _ in rows]
    scope = (corpus[0].plan_id, corpus[0].version)
    words = [c for c in index.search(query, limit=20) if " | " not in c.text]
    dense = sorted(
        ((c, sumprod(vector, v)) for c, v in rows),
        key=lambda hit: hit[1],
        reverse=True,
    )[:20]
    result = hybrid.combine(query, scope, words, dense, corpus=corpus)
    return {"lexical": words, "dense": [c for c, _ in dense], "hybrid": result.ranked}


def transfer():
    selected = [
        r for r in cases() if r["question"].partition(" in Setu ")[0] in TARGETS
    ]
    queries = [(r["question"], unit(v)) for r, v in cached_queries(selected)]
    if {q.partition(" in Setu ")[0] for q, _ in queries} != TARGETS.keys():
        raise ValueError("Incomplete transfer query set")
    evaluate(queries, TARGETS)


def operative(chunk, target):
    return chunk.heading == target and " means " not in chunk.text.casefold()


def evaluate(queries, targets):
    hits = Counter()
    misses = Counter()
    total = skipped = 0
    for path in documents.catalog().values():
        index = documents.index(path)
        prose = [c for c in index.chunks if " | " not in c.text]
        rows = [(c, unit(v)) for c, _, v in cached_rows(prose)]
        for query, vector in queries:
            groups = rankings(index, rows, query, vector)
            target = targets[query.partition(" in Setu ")[0]]
            if not any(operative(c, target) for c in prose):
                skipped += 1
                continue
            total += 1
            for method, ranked in groups.items():
                if not ranked or not operative(ranked[0], target):
                    misses[method, target] += 1
                for k in (1, 5):
                    hits[method, k] += any(operative(c, target) for c in ranked[:k])
    if not total:
        raise ValueError("No comparable PDF clauses")
    print(f"{total} eligible pairs, {skipped} missing target headings")
    for (method, target), count in sorted(misses.items()):
        print(f"{method} top-1 misses for {target} = {count}")
    for method in ("lexical", "dense", "hybrid"):
        print(method, *(f"@{k} {hits[method, k]}/{total}" for k in (1, 5)))


if __name__ == "__main__":
    transfer()
