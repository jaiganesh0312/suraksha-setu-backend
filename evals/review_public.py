"""Check the saved public chat run against expected scopes and policy wording."""

import json
from collections import Counter

from app.llm.traces import DIRECTORY
from app.rag.chunk import load_chunks
from app.rag.embed import key
from evals.public_chat import CONTROLS, LOCATIONS, REGRESSIONS, questions
from evals.questions import cases


def review():
    expected = {r["question"]: (r["plan_id"], r["section"]) for r in cases()}
    for q, section in zip(REGRESSIONS, ("9", "3", "4.4", "7", "7", None), strict=True):
        expected[q] = ("BASIC", section)
    for q, plan in zip(
        LOCATIONS,
        ("SENIOR", "SENIOR", "SENIOR", "FAMILY", "BASIC", "BASIC", "BASIC"),
        strict=True,
    ):
        expected[q] = (plan, "7" if q not in LOCATIONS[-2:] else None)
    corpus = load_chunks()
    counts = Counter()
    errors = []
    lines = [
        "# Public chat evaluation",
        "",
        "| Question | Route | Status | Evidence |",
        "|---|---|---|---|",
    ]
    for q in questions():
        path = DIRECTORY / "public-chat" / f"{key(q)}.json"
        if not path.exists():
            errors.append((q, "missing"))
            continue
        d = json.loads(path.read_text())
        r = d["response"]
        if path.with_suffix(".rule").exists():
            lines.append(
                f"| {q} (prior live result) | {r['path']} | {r['status']} | {', '.join(c['section'] for c in r['citations'])} |"
            )
            d = json.loads(path.with_suffix(".rule").read_text())
            r = d["response"]
        counts[r["path"], r["status"]] += 1
        citations = r["citations"]
        refs = ", ".join(
            dict.fromkeys(c["plan_id"] + " §" + c["section"] for c in citations)
        )
        lines.append(f"| {q} | {r['path']} | {r['status']} | {refs} |")
        if q in CONTROLS:
            if r["status"] not in {"refused", "abstained"} or citations:
                errors.append((q, "control"))
            continue
        plan, section = expected[q]
        if not section:
            if r["status"] != "clarification" or citations:
                errors.append((q, "clarification"))
            continue
        if r["status"] != "answered" or not any(
            c["section"] == section for c in citations
        ):
            errors.append((q, r["status"], refs))
        for ref in citations:
            if not any(
                c.plan_id == plan == ref["plan_id"]
                and c.section == ref["section"]
                and c.version == ref["version"]
                and c.text == ref["excerpt"]
                for c in corpus
            ):
                errors.append((q, "source mismatch"))
        if d["generation_calls"]:
            print(q, r["answer"][:180])
    print(counts, errors)
    if errors:
        raise SystemExit(1)
    (DIRECTORY / "public-review.md").write_text(
        "\n".join(lines) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    review()
