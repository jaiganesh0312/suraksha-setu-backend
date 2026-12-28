"""Compare Batch 2 with optional document index expansion on identical searches."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from app.llm.bedrock import configured_router
from app.llm.router import Unavailable
from app.rag import documents, embed, pipeline, recovery
from app.safety import public
from evals.paired import cases, experiment_key, metrics


def rows(split):
    if split == "directory":
        return cases(split)
    previous = json.loads(Path(__file__).with_name("paired_recovery.json").read_text())
    return [
        (r["plan"], r["expected"], r["question"])
        for r in previous
        if r["expected"] not in dict(r["semantic"])
    ]


def search(code, q, router):
    [(path, query)] = documents.identify(f"{code}: {q}")
    index = documents.index(path)
    sources = pipeline.scoped([index])
    scope = next(iter(sources))
    masked = public.mask_local(query)
    local = pipeline.offline(masked, sources)
    safe = public.redact(masked)
    usage = []

    def generate(*args, task):
        for delay in (8, 20, 40, 0):
            try:
                raw, stats = router.generate(*args, task=task)
                break
            except Unavailable:
                if not delay:
                    raise
                time.sleep(delay)
        if task == "directory":
            # A malformed response must not count as a successful inference.
            recovery.Headings.model_validate_json(recovery.unwrap_json(raw))
            usage.append(
                [
                    stats.model_id,
                    stats.input_tokens,
                    stats.output_tokens,
                    round(stats.latency_ms),
                ]
            )
        return raw, stats

    baseline = SimpleNamespace(generate=generate)
    backend = SimpleNamespace(router=baseline, embed_query=embed.invoke)
    before = pipeline.hybrid(
        backend,
        safe,
        sources,
        lexical=pipeline.prose(local),
        already_redacted=True,
        for_selection=True,
    )[scope]
    table = pipeline.exact_only(masked, local)
    corpus = [c for c in index.chunks if " | " not in c.text]
    baseline.settings = router.settings
    after = (
        before if table else recovery.expand(baseline, safe, scope, corpus, before, 5)
    )
    if before.ranked and not table and not recovery.asks_definition(safe) and not usage:
        raise ValueError("Directory inference missing")

    def ids(group):
        return [[c.section, c.part] for c in group.ranked]

    return {
        "plan": code,
        "version": scope[1],
        "question": q,
        "hybrid": ids(before),
        "semantic": ids(after),
        "table": table,
        "usage": usage,
    }


def validate(row, result):
    code, section, _q = row
    if (result["plan"], result["expected"], result["question"]) != row:
        raise ValueError("Case mismatch")
    valid = {
        (c.section, c.part)
        for c in documents.index(documents.catalog()[code]).chunks
        if (c.plan_id, c.version) == (code, result["version"]) and " | " not in c.text
    }
    if section not in {s for s, _ in valid}:
        raise ValueError("Missing reference")
    for key in ["hybrid", "semantic"]:
        hits = result[key]
        unique = set(map(tuple, hits))
        if len(hits) > 5 or len(unique) != len(hits) or not unique <= valid:
            raise ValueError("Invalid ranking")
    if not result["hybrid"] and (result["semantic"] or result["usage"]):
        raise ValueError("Overrode empty retrieval")
    if result["hybrid"] and result["hybrid"][:1] != result["semantic"][:1]:
        raise ValueError("Changed leader")
    if len(result["usage"]) > 1 or (result["table"] and result["usage"]):
        raise ValueError("Unexpected directory call")
    if not result["usage"] and result["hybrid"] != result["semantic"]:
        raise ValueError("Unverified ranking")


def run(data):
    router = configured_router()
    cfg = router.settings
    if (
        not cfg.enabled
        or cfg.provider != "bedrock"
        or "directory" not in cfg.routes
        or cfg.routes["directory"].provider != "bedrock"
        or cfg.fallback
    ):
        raise ValueError("Configure live Bedrock without fallback")
    root = Path(".diagnostics/directory") / experiment_key(
        data, [cfg.model_dump_json(), sha256(Path(__file__).read_bytes()).hexdigest()]
    )
    root.mkdir(parents=True, exist_ok=True)

    def one(item):
        i, row = item
        code, section, q = row
        path = root / f"{i}.json"
        if path.exists():
            result = json.loads(path.read_text())
        else:
            result = search(code, q, router)
            result["expected"] = section
            validate(row, result)
            path.write_text(json.dumps(result))
            time.sleep(1.2)
        print(i, code, flush=True)
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(one, enumerate(data)))
    target = root / "results.json"
    target.write_text(
        "[\n" + ",\n".join("  " + json.dumps(r) for r in results) + "\n]\n"
    )
    print(target)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    for split in ("misses", "directory"):
        data = rows(split)
        path = Path(__file__).with_name(f"paired_{split}.json")
        results = run(data) if args.live else json.loads(path.read_text())
        for row, result in zip(data, results, strict=True):
            validate(row, result)
        for k in (1, 3, 5):
            print(split, k, metrics(results, k))
