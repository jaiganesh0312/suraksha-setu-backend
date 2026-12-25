"""Compare cached dense rankings, PostgreSQL lexical search and evidence expansion."""

import re
from collections import defaultdict
from statistics import mean

from app.db.policies import connect
from app.rag.chunk import expand_context, load_chunks
from app.rag.embed import MODEL
from app.rag.split import count_tokens
from evals.challenge import evaluate, scores
from evals.questions import cases, hard_cases

SYNONYMS = {
    r"\b(abroad|overseas|foreign|international)\b": "treatment outside India",
    r"\b(patient share|my share|out of pocket)\b": "co-payment",
    r"\b(existing illness|prior condition)\b": "pre-existing disease",
    r"\b(overnight|hospital stay)\b": "hospitalisation",
    r"\b(follow.up|after discharge)\b": "post hospitalisation",
    r"\b(ceiling|cap)\b": "limit",
}


def lexical(conn, question, scope, synonyms=False):
    text = re.sub(r"\b(setu|basic|family|senior)\b", "", question.casefold())
    if synonyms:
        text += " " + " ".join(
            value for pattern, value in SYNONYMS.items() if re.search(pattern, text)
        )
    terms = list(dict.fromkeys(re.findall(r"[a-z0-9]+", text)))
    if not terms:
        return []
    rows = conn.execute(
        """
        WITH q AS (SELECT websearch_to_tsquery('english',%s) AS query),
        docs AS (SELECT plan_id,coalesce(clause_id,section) AS label,section,part,
            to_tsvector('english',heading || ' ' || body) AS doc
            FROM chunks WHERE plan_id=%s AND version=%s AND model=%s)
        SELECT plan_id,label FROM docs,q WHERE doc @@ query
        ORDER BY ts_rank_cd(doc,query) DESC,section,part
    """,
        (" OR ".join(terms), *scope, MODEL),
    )
    return [f"{plan}:{label}" for plan, label in rows]


def fuse(*rankings):
    weights = defaultdict(float)
    for ranking in rankings:
        for rank, label in enumerate(dict.fromkeys(ranking), 1):
            weights[label] += 1 / (60 + rank)
    return sorted(weights, key=weights.get, reverse=True)


def label(c):
    return f"{c.plan_id}:{c.clause_id or c.section}"


def compare(conn, rows):
    corpus = load_chunks()
    index = {label(c): c for c in corpus}
    runs = defaultdict(list)
    for q, targets, dense in evaluate(conn, rows, limit=100):
        variants = defaultdict(dict)
        for scope, ranking in dense.items():
            words = lexical(conn, q, scope)
            enriched = lexical(conn, q, scope, True)
            variants["Dense"][scope] = ranking
            variants["FTS"][scope] = words
            variants["FTS+syn"][scope] = enriched
            variants["RRF"][scope] = fuse(ranking, words)
            variants["RRF+syn"][scope] = fuse(ranking, enriched)
            for depth in (1, 3, 5):
                expanded = expand_context([index[x] for x in ranking[:depth]], corpus)
                variants[f"Expand@{depth}"][scope] = [label(c) for c in expanded]
        for name, groups in variants.items():
            runs[name].append((q, targets, groups))
    for dense, hybrid in zip(runs["Dense"], runs["RRF+syn"], strict=True):
        for k in (1, 3, 5):
            if scores([dense], k)[0] > scores([hybrid], k)[0]:
                print("Hybrid regression", k, dense[0])
    for method in ("Dense", "RRF+syn"):
        groups = [g for _, _, g in runs[method]]
        sizes3 = [
            sum(
                count_tokens(index[x].embedding_text)
                for hits in g.values()
                for x in hits[:3]
            )
            for g in groups
        ]
        print(method, "top 3 mean estimated tokens", round(mean(sizes3), 1))
    for name, results in runs.items():
        expansion = name.startswith("Expand")
        depth = 100 if expansion else 5
        sizes = []
        tokens = []
        misses = []
        for q, targets, groups in results:
            context = [x for group in groups.values() for x in group[:depth]]
            sizes.append(len(context))
            tokens.append(sum(count_tokens(index[x].embedding_text) for x in context))
            if missing := targets.difference(context):
                misses.append(sorted(missing))
        metrics = [scores(results, k) for k in ([depth] if expansion else [1, 3, 5])]
        print(
            name,
            *(f"{recall:.2%} ({n})" for recall, n in metrics),
            f"chunks {mean(sizes):.2f} tokens {mean(tokens):.1f}",
            "missing",
            misses,
        )


if __name__ == "__main__":
    with connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        print("Challenge")
        compare(conn, hard_cases())
        print("Original")
        compare(
            conn,
            [
                {
                    "question": c["question"],
                    "targets": [
                        c["plan_id"]
                        + ":"
                        + ("7.5" if c["section"] == "7" else c["section"])
                    ],
                }
                for c in cases()
            ],
        )
