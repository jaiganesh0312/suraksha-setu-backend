"""Live public comparisons. All expected terms come from the bundled fictional documents."""

import argparse
import json
import time
from pathlib import Path

from app.agents import converse
from app.api import chat
from app.rag import production
from app.rag.chunk import policy_scope

QUESTIONS = [
    "highest AYUSH Treatment percentage",
    "highest critical illness lump sum benefit",
    "best Day Care Treatment coverage",
    "highest Domiciliary Hospitalisation percentage",
    "best Mental Illness coverage",
    "highest Modern Treatments percentage",
    "highest Organ Donor Expenses limit",
    "longest Pre-hospitalisation coverage in days",
    "highest Restoration of Sum Insured percentage",
    "highest annual cumulative bonus percentage",
    "highest Health Check-up limit",
    "best In-patient Hospitalisation room rent eligibility",
    "highest Maternity benefit per delivery",
    "longest Post-hospitalisation coverage in days",
    "highest Road Ambulance limit",
    "highest ICU coverage",
    "highest base sum insured",
    "lowest standard co-payment",
    "lowest deductible",
    "shortest initial waiting period",
    "shortest pre-existing disease waiting period",
    "longest grace period",
    "longest free look period",
    "lowest additional Zone co-payment",
    "shortest waiting period for specified diseases and procedures",
    "highest cumulative bonus cap percentage",
    "shortest maternity waiting period",
    "longest newborn baby coverage under maternity in days",
    "highest maximum entry age",
    "longest policy term",
    "best reduction of waiting periods on portability",
    "best proportionate deduction terms",
]


def run(question):
    parts = []
    result, _ = converse.respond(
        chat.Question(message=question), [], None, chat.ChatService(), parts.append
    )
    return {
        "answer": result.answer,
        "status": result.status,
        "stream": "".join(parts) == result.answer,
        "refs": [[c.plan_id, c.section] for c in result.citations],
    }


# Independently reviewed against the v1.2 schedules and clauses. Never given
# to the planner, retriever, reranker or synthesizer.
ORDER = [
    "AAR01",
    "GBH05",
    "GRP09",
    "KUT02",
    "MAT04",
    "MDH07",
    "NAR08",
    "PRM10",
    "SUP06",
    "VAR03",
]
# Section (or schedule field), winning plan indices, required qualifier.
EXPECTED = [
    ("3.6", "07", "100%"),
    ("3.1", "1", "100%"),
    ("3.5", "", "without the 24 hour"),
    ("3.7", "02346", "15%"),
    ("3.12", "", "same basis"),
    ("3.13", "378", "50%"),
    ("3.8", "26", "300,000"),
    ("3.2", "7", "90 days"),
    ("3.11", "3789", "100%"),
    ("3.10", "7", "50%"),
    ("3.9", "45", "5,000"),
    ("Room rent limit", "678", "single private room"),
    ("3.14", "7", "200,000"),
    ("3.3", "7", "180 days"),
    ("3.4", "7", "10,000"),
    ("ICU limit", "678", "actual charges"),
    ("Sum Insured options", "7", "10,000,000"),
    ("Co-payment", "1278", "nil"),
    ("Deductible", "012345679", "nil"),
    ("Initial waiting period", "2", "0 days"),
    ("Pre-existing disease waiting period", "2", "0 months"),
    ("Grace period", "12356789", "30 days"),
    ("Free look period", "01356789", "30 days"),
    ("6.4", "234", "10%"),
    ("4.3", "12", "No specific disease waiting period applies"),
    ("3.10", "2458", "100%"),
    ("3.14", "2", "9 months"),
    ("3.14", "23467", "day 90"),
    ("Entry age", "9", "80 years"),
    ("Policy term", "0123456789", "1 year"),
    ("4.4", "", "Credit is given"),
    ("6.2", "", "proportionate"),
]


def grade(data, i, result):
    if "error" in result:
        return [result["error"]]
    errors = []
    answer = result["answer"]
    lead = answer.partition("\n")[0]
    if result["status"] != "answered" or not result["stream"]:
        errors.append("response")
    key, winners, term = EXPECTED[i]
    expected = {ORDER[int(j)] for j in winners}
    actual = {p for p, (name, _) in data.catalog.items() if f"[{name} §" in lead}
    if actual != expected:
        errors.append("winners")
    for p, (name, _) in data.catalog.items():
        lines = [r for r in answer.splitlines() if r.startswith(f"| {name} |")]
        if len(lines) != 1:
            errors.append("table:" + p)
            continue
        row = lines[0]
        section = key if key[0].isdigit() else "1"
        if p == "GBH05" and section.startswith("3."):
            section = "3.2" if key == "3.4" else "3.1" if i == 1 else None
        elif (i == 1 and p != "GBH05") or (i == 23 and p == "GBH05"):
            section = None
        elif p == "GBH05" and i in (11, 15):
            section = "1.1"
        if key == "3.14" and not data.sections.get((p, key)):
            section = "5.21"
        if not section:
            if not any(t in row for t in ("Not verified", "Restricted applicability")):
                errors.append("absent:" + p)
            continue
        if f"[{name} §{section}]" not in row or [p, section] not in result["refs"]:
            errors.append("citation:" + p)
            continue
        if section == "1":
            source = next(
                c.text.splitlines()[-1].partition(" | ")[2]
                for c in data.sections[p, "1"]
                if c.text.splitlines()[-1].startswith(key + " | ")
            )
            if key == "Sum Insured options":
                source = source.split(", ")[-1]
        else:
            source = data.sections[p, section][0].text
            source = (
                source.split(". ")[-1]
                if section == "1.1"
                else source.partition(". Conditions for ")[0].partition(". ")[0]
            )
        if source.lower().rstrip(".") not in row.lower() or (
            p in expected and term.lower() not in row.lower()
        ):
            errors.append("value:" + p)
    return errors


def inventory(data):
    assert set(ORDER) == set(data.catalog)
    assert len(EXPECTED) == len(QUESTIONS)
    sections = {k for _, k in data.sections if k.startswith("3.")}
    assert not sections.difference(k for k, _, _ in EXPECTED)
    matrix = []
    for section, title in [("12", "procedure limit"), ("13", "day care package price")]:
        keys = list(
            dict.fromkeys(
                c.text.splitlines()[-1].partition(" | ")[0]
                for p in data.catalog
                for c in data.sections[p, section]
                if " | " in c.text
            )
        )
        for start in range(0, len(keys), 10):
            matrix.append((section, title, keys[start : start + 10]))
    return matrix


def grade_matrix(data, batch, result):
    if "error" in result:
        return [result["error"]]
    section, _, keys = batch
    errors = []
    if result["status"] != "answered" or not result["stream"]:
        errors.append("response")
    for key in keys:
        block = result["answer"].partition(key + " — ")[2]
        lead = block.partition("\n")[0]
        rows = block.partition("\n\n")[2].partition("\n\n")[0]
        scores = {}
        for p, (name, _) in data.catalog.items():
            chunk = next(
                c
                for c in data.sections[p, section]
                if c.text.splitlines()[-1].startswith(key + " | ")
            )
            header, line = chunk.text.splitlines()[-2:]
            prices = [
                (int(v[4:].replace(",", "")), h)
                for h, v in zip(header.split(" | "), line.split(" | "), strict=True)
                if v.startswith("INR ")
            ]
            scores[p], column = max(prices)
            if (
                f"| {name} | INR {scores[p]:,} | {column} | [{name} §{section}] |"
                not in rows
                or [p, section] not in result["refs"]
            ):
                errors.append(f"{key}:{p}")
        if {p for p, v in scores.items() if v == max(scores.values())} != {
            p for p, (name, _) in data.catalog.items() if f"[{name} §" in lead
        }:
            errors.append(f"{key}:winners")
    return errors


def evaluate(data, i, matrix):
    if i < len(QUESTIONS):
        question = "Which plan has the " + QUESTIONS[i] + " across all plans?"
    else:
        _, title, keys = matrix[i - len(QUESTIONS)]
        question = (
            "Rank all plans by the highest published "
            + title
            + " for each of "
            + ", ".join(keys)
            + "."
        )
    try:
        result = run(question)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result = {"error": type(exc).__name__}
    errors = (
        grade(data, i, result)
        if i < len(QUESTIONS)
        else grade_matrix(data, matrix[i - len(QUESTIONS)], result)
    )
    return dict(index=i, question=question, errors=errors, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", nargs="+", type=int)
    parser.add_argument(
        "--interval",
        type=float,
        default=31,
        help="Minimum seconds between live question starts",
    )
    args = parser.parse_args()
    with policy_scope(documents_only=True):
        data = production.corpus()
        matrix = inventory(data)
        failed = []
        with args.output.open("a") as f:
            next_start = 0.0
            for i in args.only or range(len(QUESTIONS) + len(matrix)):
                time.sleep(max(0, next_start - time.monotonic()))
                started = time.monotonic()
                next_start = started + args.interval
                row = evaluate(data, i, matrix)
                row["seconds"] = round(time.monotonic() - started, 2)
                print(i, row["errors"][:3] or "PASS", flush=True)
                print(json.dumps(row), file=f, flush=True)
                if row["errors"]:
                    failed.append(i)
    raise SystemExit(bool(failed))
