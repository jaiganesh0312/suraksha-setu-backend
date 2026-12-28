"""Live checks against the ten fictional v1.2 wordings. No account access."""

import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

from app import aws
from app.api import chat
from app.rag import production
from evals.benefits import run

# Assertions are independent of the hosted planner and retrieval pipeline.
TERMS = [
    (
        "Compare the available premium payment frequencies across all ten plans.",
        "8.1",
        ("yearly", "half", "quarter", "monthly"),
    ),
    (
        "Compare the grace period for a missed monthly installment across all ten plans.",
        "8.2",
        ("15 days",),
    ),
    (
        "Compare what happens to coverage after a missed premium beyond the grace period across all ten plans.",
        "8.2",
        ("lapse", "claim"),
    ),
    (
        "Compare cancellation notice periods and premium refunds across all ten policies.",
        "8.6",
        ("7", "pro rata", "claim"),
    ),
    (
        "Compare free look premium refunds across all ten plans.",
        "8.3",
        ("medical", "stamp"),
    ),
    (
        "Compare notice required for premium revisions across all ten plans.",
        "8.5",
        ("month", "notice"),
    ),
    (
        "Compare the grace period for a missed yearly premium across all ten plans.",
        "8.2",
        (),
    ),
]


def failed_rows(result, data, index):
    catalog = data.catalog
    _, section, facts = TERMS[index]
    rows = result["answer"].splitlines()
    failures = []
    for key, (name, _) in catalog.items():
        expected = facts
        if index in {4, 6}:
            # The opening sentence specifies the free-look or standard grace period.
            sentence = data.sections[key, section][0].text.partition(".")[0]
            days = next(token for token in sentence.split() if token.isdecimal())
            expected = (*facts, f"{days} days")
        line = next((s for s in rows if s.startswith(f"| {name} |")), "")
        # A common term may be stated once with all ten inline citations.
        if (
            index not in {4, 6}
            and not line
            and len(rows) == 1
            and all(f"[{n} §{section}]" in rows[0] for n, _ in catalog.values())
        ):
            line = rows[0]
        text = line.lower().replace("-", " ")
        sources = [section]
        if index == 6 and any(
            c.text.splitlines()[-1] == f"Grace period | {expected[0]}"
            for c in data.sections[key, "1"]
        ):
            sources.append("1")
        if (
            not any(
                f"[{name} §{source}]" in line and [key, source] in result["refs"]
                for source in sources
            )
            or not all(f in text for f in expected)
            or (index == 5 and "three" not in text and "3" not in text)
            or not result["stream"]
            or result["status"] != "answered"
        ):
            failures.append(key)
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", nargs="+", type=int)
    args = parser.parse_args()
    call = aws.call

    def paced(*a, **kw):
        for delay in (5, 10, 20, 40):
            try:
                return call(*a, **kw)
            except OSError:
                time.sleep(delay)
        return call(*a, **kw)

    failed = []
    with (
        chat.policy_scope(documents_only=True),
        patch.object(aws, "call", paced),
        args.output.open("a") as out,
    ):
        data = production.corpus()
        for i in args.only or range(len(TERMS)):
            result = run(TERMS[i][0])
            failures = failed_rows(result, data, i)
            if failures:
                failed.append(i)
            print(i, failures, flush=True)
            print(
                json.dumps(dict(index=i, failed=failures, **result)),
                file=out,
                flush=True,
            )
    if failed:
        raise SystemExit(f"Failed cases {failed}")
