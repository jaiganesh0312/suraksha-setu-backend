"""Paired public PDF retrieval experiment. Only --live makes paid requests."""

import argparse
import json
import time
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from math import comb
from pathlib import Path
from types import SimpleNamespace

from app.rag import documents, embed, pipeline, rerank
from app.rag.revisions import revision
from app.rag.settings import settings
from app.safety import public


def cases(split):
    rows = []
    for line in (
        Path(__file__).with_name(f"paired_{split}.txt").read_text().splitlines()
    ):
        if " " not in line:
            code = line
            continue
        section, q = line.split(" ", 1)
        rows.append((code, section, q))
    return rows


def candidates(code, q, selection):
    # The plan is part of the customer's request. The target section never is.
    [(path, query)] = documents.identify(f"{code}: {q}")
    index = documents.index(path)
    sources = pipeline.scoped([index])
    masked = public.mask_local(query)
    local = pipeline.offline(masked, sources)
    safe = public.redact(masked)
    backend = SimpleNamespace(embed_query=lru_cache(maxsize=1)(embed.invoke))

    def retrieve(for_selection):
        groups = pipeline.hybrid(
            backend,
            safe,
            sources,
            lexical=pipeline.prose(local),
            limit=rerank.WINDOW,
            already_redacted=True,
            for_selection=for_selection,
        )
        scope, group = next(iter(groups.items()))
        if scope[0] != code or any(
            (c.plan_id, c.version) != scope for c in group.ranked
        ):
            raise ValueError("Wrong scope")
        return group.ranked

    strict = retrieve(False)
    chunks = retrieve(True) if selection else strict
    return safe, next(iter(sources)), chunks, pipeline.exact_only(masked, local), strict


class PacedRanker:
    """Rate-limit offline experiments independently of the request path."""

    def __init__(self, region, interval):
        self.region = region
        self.interval = interval
        self.next_call = 0

    def __call__(self, query, chunks):
        for attempt in range(3):
            time.sleep(max(0, self.next_call - time.monotonic()))
            self.next_call = time.monotonic() + self.interval
            try:
                return rerank.order(self.region, query, chunks)
            except OSError:
                if attempt == 2:
                    raise
                self.next_call = max(
                    self.next_call, time.monotonic() + 10 * (attempt + 1)
                )


def run_case(row, ranker, *, selection=False):
    code, section, q = row
    safe, scope, chunks, table, strict = candidates(code, q, selection)
    if scope[0] != code or any((c.plan_id, c.version) != scope for c in chunks):
        raise ValueError("Wrong scope")
    ranked = chunks
    state = "singleton" if chunks else "empty"
    if len(chunks) > 1:
        ranked = ranker(safe, chunks)
        state = "ranked"

    def ids(items):
        return [[c.section, c.part] for c in items]

    return {
        "plan": code,
        "version": scope[1],
        "expected": section,
        "question": q,
        "strict": ids(strict),
        "hybrid": ids(chunks),
        "raw": ids(ranked),
        "semantic": ids(rerank.prefer_rule(safe, ranked) if selection else ranked),
        "state": state,
        "table": table,
    }


def validate(rows, results):
    catalog = documents.catalog()
    if len({q.casefold() for _, _, q in rows}) != len(rows):
        raise ValueError("Repeated question")
    for (code, section, q), result in zip(rows, results, strict=True):
        if (code, section, q) != (
            result["plan"],
            result["expected"],
            result["question"],
        ):
            raise ValueError("Case mismatch")
        clauses = documents.index(catalog[code]).chunks
        known = {
            (c.section, c.part)
            for c in clauses
            if (c.plan_id, c.version) == (code, result["version"])
            and " | " not in c.text
        }
        a, b = result["hybrid"], result["semantic"]
        if section not in {s for s, _ in known} or any(
            tuple(pair) not in known for pair in a + result["strict"]
        ):
            raise ValueError("Unknown reference")
        if (
            sorted(a) != sorted(b)
            or sorted(a) != sorted(result["raw"])
            or len(a) > rerank.WINDOW
            or len(set(map(tuple, a))) != len(a)
        ):
            raise ValueError("Unpaired candidates")
        state = "ranked" if len(a) > 1 else "singleton" if a else "empty"
        if result["state"] != state:
            raise ValueError("Incomplete ranking")


def hit(row, method, k):
    return any(section == row["expected"] for section, _ in row[method][:k])


def metrics(results, k):
    paired = Counter((hit(r, "hybrid", k), hit(r, "semantic", k)) for r in results)
    wins = paired[False, True]
    losses = paired[True, False]
    both = paired[True, True]
    n = wins + losses
    # Exact two-sided sign test over discordant pairs.
    p = min(1, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    return {
        "n": len(results),
        "hybrid": both + losses,
        "semantic": both + wins,
        "wins": wins,
        "losses": losses,
        "p": round(p, 4),
    }


def report(results):
    print(
        "Original hybrid hits",
        {k: sum(hit(row, "strict", k) for row in results) for k in (1, 3, 5, 20)},
    )
    print(
        "Raw reranker hits",
        {k: sum(hit(row, "raw", k) for row in results) for k in (1, 3, 5, 20)},
    )
    print("Coverage", dict(Counter(r["state"] for r in results)))
    for label, subset in [
        ("all", results),
        ("rerankable", [r for r in results if r["state"] == "ranked"]),
        ("non-table", [r for r in results if not r["table"]]),
    ]:
        for k in (1, 3, 5, rerank.WINDOW):
            print(label, k, metrics(subset, k))
    for code in sorted({r["plan"] for r in results}):
        print(code, metrics([r for r in results if r["plan"] == code], 1))


def experiment_key(rows, region):
    catalog = documents.catalog()
    config = [
        region,
        sha256(Path(__file__).read_bytes()).hexdigest(),
        rows,
        settings.model_dump(mode="json"),
        rerank.WINDOW,
        [revision(catalog[code]) for code in sorted({c for c, _, _ in rows})],
        [
            sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path("app/rag").glob("*.py"))
        ],
        revision(Path("data/policy_topics.json")),
    ]
    return sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["cases", "holdout"])
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--region", default="us-west-2")
    parser.add_argument("--interval", type=float, default=31)
    args = parser.parse_args()
    rows = cases(args.split)
    path = Path(__file__).with_name(f"paired_{args.split}.json")
    if args.live:
        folder = Path(".diagnostics") / "paired" / experiment_key(rows, args.region)
        folder.mkdir(parents=True, exist_ok=True)
        ranker = PacedRanker(args.region, args.interval)
        results = []
        for i, row in enumerate(rows):
            target = folder / f"{i}.json"
            if target.exists():
                result = json.loads(target.read_text())
            else:
                result = run_case(row, ranker, selection=args.split == "holdout")
                validate([row], [result])
                target.write_text(json.dumps(result))
            results.append(result)
            print(i + 1, result["plan"], result["state"], flush=True)
        validate(rows, results)
        (folder / "results.json").write_text(json.dumps(results, indent=2))
        print("Receipts", folder / "results.json")
    else:
        results = json.loads(path.read_text())
        validate(rows, results)
    report(results)


if __name__ == "__main__":
    main()
