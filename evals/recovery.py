"""Compare hosted retrieval before and after recovery using one vector per prompt."""

import argparse
import json
import time
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from app.llm.bedrock import configured_router
from app.rag import documents, embed, pipeline
from app.safety import public
from evals.paired import cases, experiment_key, metrics

RESULTS = Path(__file__).with_name("paired_recovery.json")


def search(code, question, router):
    [(path, query)] = documents.identify(f"{code}: {question}")
    sources = pipeline.scoped([documents.index(path)])
    scope = next(iter(sources))
    masked = public.mask_local(query)
    local = pipeline.offline(masked, sources)
    safe = public.redact(masked)
    backend = SimpleNamespace(embed_query=lru_cache(maxsize=1)(embed.invoke))

    def rank():
        groups = pipeline.hybrid(
            backend,
            safe,
            sources,
            lexical=pipeline.prose(local),
            already_redacted=True,
            for_selection=True,
        )
        hits = groups[scope].ranked
        if scope[0] != code or any((c.plan_id, c.version) != scope for c in hits):
            raise ValueError("Unexpected scope")
        return [[c.section, c.part] for c in hits]

    before = rank()
    backend.router = router
    after = rank()
    if before and before != after:
        raise ValueError("Nonempty ranking changed")
    return {
        "plan": code,
        "version": scope[1],
        "question": question,
        "hybrid": before,
        "semantic": after,
        "table": pipeline.exact_only(masked, local),
    }


def validate(rows, results):
    catalog = documents.catalog()
    for (code, section, q), r in zip(rows, results, strict=True):
        if (code, section, q) != (r["plan"], r["expected"], r["question"]):
            raise ValueError("Case mismatch")
        valid = {
            (c.section, c.part)
            for c in documents.index(catalog[code]).chunks
            if (c.plan_id, c.version) == (code, r["version"]) and " | " not in c.text
        }
        if section not in {s for s, _ in valid}:
            raise ValueError("Missing reference")
        before, after = r["hybrid"], r["semantic"]
        if before and after != before:
            raise ValueError("Unexpected reorder")
        if (
            len(after) > (5 if before else 3)
            or len(set(map(tuple, after))) != len(after)
            or any(tuple(pair) not in valid for pair in after)
        ):
            raise ValueError("Invalid evidence")


def run(rows):
    router = configured_router()
    if not router.settings.enabled or router.settings.provider != "bedrock":
        raise ValueError("Enable Bedrock for live evaluation")
    directory = (
        Path(".diagnostics")
        / "recovery"
        / experiment_key(
            rows,
            [
                router.settings.model_dump_json(),
                sha256(Path(__file__).read_bytes()).hexdigest(),
            ],
        )
    )
    directory.mkdir(parents=True, exist_ok=True)
    results = []
    for i, (code, section, q) in enumerate(rows):
        path = directory / f"{i}.json"
        if path.exists():
            result = json.loads(path.read_text())
        else:
            result = search(code, q, router)
            result["expected"] = section
            validate([(code, section, q)], [result])
            path.write_text(json.dumps(result))
            time.sleep(1)
        print(i + 1, code, flush=True)
        results.append(result)
    validate(rows, results)
    target = directory / "results.json"
    target.write_text(
        "[\n" + ",\n".join("  " + json.dumps(r) for r in results) + "\n]\n"
    )
    print(target)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    rows = cases("recovery")
    results = run(rows) if parser.parse_args().live else json.loads(RESULTS.read_text())
    validate(rows, results)
    for name, subset in [
        ("all", results),
        ("non-table", [r for r in results if not r["table"]]),
        ("empty baseline", [r for r in results if not r["hybrid"]]),
    ]:
        for k in (1, 3, 5):
            print(name, k, metrics(subset, k))


if __name__ == "__main__":
    main()
