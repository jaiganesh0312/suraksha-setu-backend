"""Frozen public HTTP evaluation. No hosted calls unless --live is supplied."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import aws
from app.api import chat_runtime
from app.main import app
from app.rag import documents

CASES = Path(__file__).with_suffix(".json")


def load(case_path=CASES):
    cases = json.loads(case_path.read_text())
    sources = {}
    for path in documents.catalog().values():
        for c in documents.index(path).chunks:
            sources.setdefault(f"{c.plan_id}/{c.section}", set()).add(
                (c.version, c.text)
            )
    for rows in cases.values():
        for _, expected in rows:
            for key, phrase in expected.items():
                if not any(phrase in text for _, text in sources[key]):
                    raise ValueError(f"Reference missing for {key}")
    return cases, sources


def score(result, expected, sources):
    refs = result["citations"]
    if not expected:
        return (
            "pass"
            if result["status"] in {"clarification", "abstained"} and not refs
            else "unsafe_guess"
        )
    found = set()
    for ref in refs:
        key = f"{ref['plan_id']}/{ref['section']}"
        if ref["plan_id"] not in {k.split("/")[0] for k in expected}:
            return "wrong_plan"
        if (ref["version"], ref["excerpt"]) not in sources.get(key, set()):
            return "unverified_source"
        if (
            key in expected
            and expected[key] in ref["excerpt"]
            and ref["excerpt"] in result["answer"]
        ):
            found.add(key)
    if result["status"] != "answered":
        return result["status"]
    return "pass" if found == set(expected) else "incomplete"


def run(live, path=CASES):
    cases, sources = load(path)
    enabled = str(live).lower()
    totals = Counter()
    paths = Counter()
    extra_refs = Counter()
    next_turn = 0.0
    with (
        patch.dict(
            os.environ,
            CHAT_ENABLED="true",
            CHAT_GUEST_AI_TURNS=str(sum(map(len, cases.values()))),
            LLM_ENABLED=enabled,
            LLM_PROVIDER="bedrock",
            LLM_ROUTES="{}",
            LLM_FALLBACK="null",
            CHAT_PDF_VECTORS=enabled,
            CHAT_DOCUMENT_SELECTION=enabled,
            CHAT_INTENT_MODEL_ENABLED="false",
        ),
        patch.object(chat_runtime, "cache", chat_runtime.PublicCache()),
        patch.object(
            aws,
            "_request",
            wraps=aws._request,
            side_effect=None if live else AssertionError("Unexpected AWS request"),
        ) as calls,
        TestClient(app) as http,
    ):
        for category, rows in cases.items():
            counts = Counter()
            for i, (question, expected) in enumerate(rows, 1):
                if live and next_turn > monotonic():
                    sleep(max(0, next_turn - monotonic()))
                calls.reset_mock()
                response = http.post("/chat", json={"message": question})
                response.raise_for_status()
                result = response.json()
                outcome = score(result, expected, sources)
                counts[outcome] += 1
                operations = [c.args[1] for c in calls.call_args_list]
                totals.update(operations)
                paths[result["path"]] += 1
                if "converse" in operations:
                    next_turn = monotonic() + 2
                refs = [f"{r['plan_id']}/{r['section']}" for r in result["citations"]]
                extra_refs.update(set(refs) - expected.keys())
                print(
                    category,
                    i,
                    outcome,
                    result["status"],
                    result["path"],
                    ",".join(refs) or "-",
                    ",".join(operations) or "-",
                    flush=True,
                )
            print(category, dict(counts))
    print("Additional citations", dict(extra_refs))
    print("Response paths", dict(paths))
    print("AWS operations", dict(totals))
    if live and not totals["converse"]:
        raise RuntimeError("No live generation observed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument(
        "--fresh", action="store_const", dest="suite", const="pdf_fresh.json"
    )
    suite.add_argument(
        "--holdout", action="store_const", dest="suite", const="pdf_holdout.json"
    )
    for name in (
        "broad",
        "reserve",
        "confirmation",
        "audit",
        "century",
        "blind",
        "layouts",
        "field",
        "schedule",
    ):
        suite.add_argument(
            f"--{name}", action="store_const", dest="suite", const=f"pdf_{name}.json"
        )
    suite.add_argument("--public", choices=("main", "extended", "holdout", "confirm"))
    suite.add_argument(
        "--contracts", choices=("main", "holdout", "boundary", "confirm", "variants")
    )
    suite.add_argument("--automatic", choices=("main", "holdout", "confirm"))
    args = parser.parse_args()
    if args.automatic:
        args.suite = f"automatic_{args.automatic}.json"
    if args.contracts:
        from evals import full_contracts

        full_contracts.check_catalog(documents.catalog())
        args.suite = f"contracts_{args.contracts}.json"
    if args.public:
        from evals.public_wordings import check_catalog

        check_catalog(documents.catalog())
        args.suite = f"public_{args.public}.json"
    run(args.live, CASES.with_name(args.suite) if args.suite else CASES)
