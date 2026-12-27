"""Evaluate public PDF retrieval without passing labels to the index."""

import json

from app.rag.documents import ROOT, comparison, identify, search


def evaluate():
    comparisons = correct = 0
    total = hits = negative = abstained = 0
    for line in (ROOT / "ground_truth.jsonl").read_text().splitlines():
        case = json.loads(line)
        matches = identify(case["question"])
        results = search(*matches[0]) if len(matches) == 1 else []
        section = case["section"]
        if section == "multiple":
            comparisons += 1
            primary = [
                ranked[0] for path, query in matches if (ranked := search(path, query))
            ]
            summary = comparison(case["question"], primary)
            correct += all(value in summary for value in case["answer"].split(", "))
            continue
        if section == "none":
            negative += 1
            abstained += not results
            continue
        total += 1
        hits += any(
            c.plan_id == case["policy_id"]
            and (
                c.section == section
                or c.section.startswith(section + ".")
                or c.heading.startswith(section + ":")
            )
            for c in results
        )
    print(f"Comparison summaries containing reference values {correct}/{comparisons}")
    print(
        f"Section recall@5 {hits}/{total}, unsupported abstentions {abstained}/{negative}"
    )


if __name__ == "__main__":
    evaluate()
