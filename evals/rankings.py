"""Paid, opt-in end-to-end checks. Run with python -m evals.rankings --live."""

import argparse

from app.agents import converse
from app.api import chat
from app.rag import production
from app.rag.chunk import policy_scope

# These expectations are used only after generation.
ROOM = {"NAR08", "PRM10", "SUP06"}
CASES = {
    "best room rent coverage": (ROOM, "single private room"),
    "best rent coverage": (ROOM, "single private room"),
    "highest ICU coverage": (ROOM, "actual charges"),
    "highest annual coverage": ({"PRM10"}, "10,000,000"),
    "highest sum insured": ({"PRM10"}, "10,000,000"),
    "highest ambulance coverage": ({"PRM10"}, "10,000"),
    "lowest ambulance coverage": ({"AAR01"}, "1,500"),
    "highest post-hospitalisation duration": ({"PRM10"}, "180 days"),
    "shortest pre-existing disease waiting period": ({"GRP09"}, "0 months"),
    "highest maternity benefit": ({"PRM10"}, "200,000"),
    "highest health check-up limit": ({"MAT04", "MDH07"}, "5,000"),
    "highest cumulative bonus percentage per year": ({"PRM10"}, "50%"),
}


def check(topic):
    parts = []
    reply, _ = converse.respond(
        chat.Question(message=f"Which plan has the {topic}?"),
        [],
        None,
        chat.ChatService(),
        parts.append,
    )
    lead = reply.answer.splitlines()[0]
    winners = {c.plan_id for c in reply.citations if converse.label(c) in lead}
    expected, value = CASES[topic]
    catalog = production.corpus().catalog
    return (
        reply.status == "answered"
        and "".join(parts) == reply.answer
        and len(catalog) == 10
        and winners == expected
        and all(f"| {name} |" in reply.answer for name, _ in catalog.values())
        and all(
            any(
                f"| {catalog[p][0]} |" in row and value in row
                for row in reply.answer.splitlines()
            )
            for p in expected
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--case", action="append", choices=list(CASES))
    args = parser.parse_args()
    failed = []
    with policy_scope(documents_only=True):
        for case in args.case or CASES:
            try:
                passed = check(case)
            except (OSError, ValueError) as exc:
                print(type(exc).__name__)
                passed = False
            print(case, "PASS" if passed else "FAIL", flush=True)
            if not passed:
                failed.append(case)
    raise SystemExit(bool(failed))
