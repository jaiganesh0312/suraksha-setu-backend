"""Offline check of exact evidence cells in saved public benchmark rankings."""

import argparse
import json
from collections import Counter
from pathlib import Path

from app.rag import documents, production
from app.rag.chunk import policy_scope
from app.safety import public


def evidence_values(text, question):
    """Resolve row and column coordinates from the public question alone."""
    lines = text.splitlines()
    index = next((i for i, line in enumerate(lines) if " | " in line), None)
    if index is None:
        return
    headers = lines[index].split(" | ")
    tokens = production.words(question)

    def mentions(phrase):
        phrase = production.words(phrase)
        return any(tokens[i : i + len(phrase)] == phrase for i in range(len(tokens)))

    for label in lines[:index]:
        if label.startswith("Zone ") and not mentions(label):
            return
    for line in lines[index + 1 :]:
        row = line.split(" | ")
        if len(row) != len(headers):
            continue
        key = row[0]
        if not mentions(f"{headers[0]} {key}" if key.isdecimal() else key):
            continue
        if "City" in headers and "Speciality" in headers:
            yield "; ".join(
                row[headers.index(field)] for field in ("City", "Speciality")
            )
        else:
            for header, value in zip(headers[1:], row[1:], strict=True):
                if mentions(header):
                    yield value if value.startswith("INR ") else "INR " + value


def evaluate(trace, cases, children, *, refine=False):
    ranks = {}
    for entry in trace:
        question = entry["question"]
        if question not in cases:
            continue
        if question in ranks:
            raise ValueError("Duplicate case")
        row = cases[question]
        ranks[question] = None
        hits = []
        for code, section, part, title in entry["hits"]:
            hit = children[code, section, part]
            if hit.chunk.heading != title:
                raise ValueError("Trace and source differ")
            hits.append(hit)
        if refine:
            hits, focused = production.focus_tables(
                hits, public.mask_local(public.normalize(question))
            )
        for rank, hit in enumerate(hits, 1):
            chunk = hit.chunk
            code, title = chunk.plan_id, chunk.heading
            if code != row["policy_id"] or title.partition(":")[0] != row["section"]:
                continue
            if row["answer"] in evidence_values(chunk.text, question):
                if refine and row["section"] == "Annexure D":
                    cell = focused.get((code, chunk.version, chunk.section))
                    if (
                        not cell
                        or cell.part != chunk.part
                        or cell.text.split(" | ")[-1]
                        != row["answer"].removeprefix("INR ")
                    ):
                        continue
                ranks[question] = rank
                break
    if ranks.keys() != cases.keys():
        raise ValueError("Incomplete table evaluation")
    return ranks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    with policy_scope(documents_only=True):
        chunks = {
            (c.chunk.plan_id, c.chunk.section, c.chunk.part): c
            for c in production.corpus().children
        }
    with (documents.ROOT / "ground_truth.jsonl").open() as fixture:
        cases = {
            r["question"]: r
            for r in map(json.loads, fixture)
            if r["section"].startswith("Annexure ")
        }
    for path in args.traces:
        with path.open() as f:
            ranks = evaluate(map(json.loads, f), cases, chunks, refine=args.refine)
        print(
            path,
            len(ranks),
            {
                k: sum(r is not None and r <= k for r in ranks.values())
                for k in (1, 5, 10)
            },
        )
        print("Misses", Counter(cases[q]["section"] for q, r in ranks.items() if not r))
        for q, r in ranks.items():
            if not r:
                print(q)
