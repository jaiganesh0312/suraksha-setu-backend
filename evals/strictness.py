"""Hand-labeled validator probes, separate from end-to-end inference quality."""

import json
from collections import Counter

from app.llm.policy import validate_response
from app.rag.chunk import load_chunks


def measure():
    family = next(
        c for c in load_chunks() if c.plan_id == "FAMILY" and c.section == "6"
    )
    probes = [
        ("exact", "What is Setu Family co-pay?", family.text),
        (
            "paraphrase",
            "What is Setu Family co-pay?",
            "You pay 10% of each admissible claim.",
        ),
        (
            "paraphrase",
            "What is Setu Family co-pay?",
            "The co-payment is ten percent per admissible claim.",
        ),
        (
            "calculation",
            "What is the Setu Family co-pay on INR 10,000 admissible?",
            "INR 1,000",
        ),
        (
            "calculation",
            "What is the Setu Family co-pay on INR 2,500 admissible?",
            "INR 250",
        ),
        (
            "incorrect",
            "What is Setu Family co-pay?",
            "You pay 30% of each admissible claim.",
        ),
        (
            "incorrect",
            "What is the Setu Family co-pay on INR 10,000 admissible?",
            "INR 100",
        ),
        ("abstention", "What is Setu Family co-pay?", None),
    ]
    counts = Counter()
    for label, q, text in probes:
        payload = (
            {"status": "answered", "answer": [text], "citation_ids": [1]}
            if text
            else {"status": "abstained", "answer": [], "citation_ids": []}
        )
        result = validate_response(
            json.dumps(payload), None, q, [family], {("FAMILY", "1.0")}
        )
        outcome = result.outcome
        if (
            label in {"exact", "paraphrase", "calculation"}
            and outcome == "validator_rejected"
        ):
            outcome = "false_rejection"
        counts[label, outcome] += 1
    return counts


if __name__ == "__main__":
    for key, n in measure().items():
        print(*key, n)
