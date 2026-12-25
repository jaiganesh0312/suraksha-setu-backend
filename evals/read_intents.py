"""Compare local planning with the live read classifier. No answers or tool calls."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from app.agents import routing
from app.llm.bedrock import Bedrock
from app.llm.router import Router, Settings
from app.rag.chunk import POLICIES
from app.safety import public

DATA = POLICIES.parent / "eval_read_paraphrases.json"
FOLLOWUPS = DATA.with_name("eval_read_followups.json")
PROFILE = "apac.amazon.nova-lite-v1:0"


def questions(dataset=DATA):
    rows = json.loads(dataset.read_text())
    keys = {q.casefold().rstrip("?.! ") for q, _ in rows}
    if len(rows) != len(keys):
        raise ValueError("Duplicate evaluation question")
    for file in [*DATA.parent.glob("eval*.json"), DATA.parent / "security_cases.json"]:
        if file != dataset:
            text = file.read_text().casefold()
            if any(key in text for key in keys):
                raise ValueError(f"Overlap with {file.name}")
    return rows


def recorded(followup=False):
    record = json.loads(
        Path(__file__)
        .with_name(
            "read_followups_recorded.json" if followup else "read_intents_recorded.json"
        )
        .read_text()
    )
    if record["data_sha256"] != hashlib.sha256(inputs(followup)).hexdigest():
        raise ValueError("Questions differ from the recorded evaluation")
    return record["predictions"]


def inputs(followup):
    return DATA.read_bytes() + (FOLLOWUPS.read_bytes() if followup else b"")


def suite(followup):
    if not followup:
        return questions()
    # Re-test only the misses from the original run. Keep them out of the fresh score.
    previous = zip(questions(), recorded(), strict=True)
    misses = [row for row, pred in previous if pred["route"] != [row[1]]]
    return misses + questions(FOLLOWUPS)


def evaluate(live=False, limit=0, replay=False, followup=False):
    rows = suite(followup)
    retries = len(rows) - len(questions(FOLLOWUPS)) if followup else 0
    fingerprint = hashlib.sha256(
        inputs(followup)
        + Path(routing.__file__).read_bytes()
        + Path(public.__file__).read_bytes()
        + PROFILE.encode()
    ).hexdigest()
    folder = DATA.parents[1] / ".diagnostics" / "read-intents" / fingerprint
    if live:
        if len(rows) > limit:
            raise ValueError("Evaluation exceeds the explicit budget")
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    model = (
        Router(
            Settings(
                _env_file=None,
                enabled=True,
                provider="bedrock",
                model_id=PROFILE,
                routes={},
                fallback=None,
            ),
            {"bedrock": Bedrock()},
        )
        if live
        else None
    )
    previous = recorded(followup) if replay else None
    scores = Counter()
    counts = Counter()
    for i, (question, expected) in enumerate(rows, 1):
        path = folder / f"{i}.json"
        if previous is not None:
            result = previous[i - 1]
        elif live and path.exists():
            result = json.loads(path.read_text())
        else:
            plan = routing.route(question, authenticated=True, model=model)
            result = {"route": list(plan.ready), "source": plan.source}
            if plan.usage:
                result.update(
                    input_tokens=plan.usage.input_tokens,
                    output_tokens=plan.usage.output_tokens,
                )
            if live:
                if plan.source == "unavailable" and not plan.usage:
                    raise RuntimeError(
                        f"Provider failed on case {i}. Stopping to limit cost."
                    )
                with path.open("x") as f:
                    json.dump(result, f)
        if i <= retries:
            print("Regression", i, expected, result, flush=True)
            continue
        counts[expected] += 1
        hit = result["route"] == [expected]
        scores[expected] += int(hit)
        print(i, expected, result, flush=True)
    print(f"Exact match {sum(scores.values())}/{sum(counts.values())}")
    for key, total in counts.items():
        print(key, scores[key], total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--recorded", action="store_true")
    parser.add_argument("--max-calls", type=int, default=0)
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    evaluate(args.live, args.max_calls, args.recorded, args.followup)
