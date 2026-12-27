"""Opt-in paid, synthetic HTTP smoke test. Use an isolated seeded database."""

import argparse
import os
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import aws
from app.api import chat_runtime
from app.main import app

CASES = [
    (
        "KUT02",
        "What portion of the claim does the insured have to bear?",
        "6.1",
        "61 years",
    ),
    (
        "VAR03",
        "How many months until a previously diagnosed illness is covered?",
        "4.2",
        "24 months",
    ),
    (
        "AAR01",
        "For how many days are medicines after discharge covered?",
        "3.3",
        "60 days",
    ),
    (
        "KUT02",
        "How far back can I include tests before being admitted?",
        "3.2",
        "60 days",
    ),
    (
        "VAR03",
        "Is there a rupee ceiling for an emergency ambulance ride?",
        "3.4",
        "3,000",
    ),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", required=True, action="store_true")
    parser.parse_args()
    passed = 0
    with (
        patch.dict(
            os.environ,
            CHAT_ENABLED="true",
            LLM_ENABLED="true",
            LLM_PROVIDER="bedrock",
            LLM_ROUTES="{}",
            LLM_FALLBACK="null",
            CHAT_PDF_VECTORS="true",
            CHAT_DOCUMENT_SELECTION="true",
            CHAT_INTENT_MODEL_ENABLED="false",
        ),
        patch.object(chat_runtime, "cache", chat_runtime.PublicCache()),
        patch.object(aws, "_request", wraps=aws._request) as calls,
        TestClient(app) as http,
    ):
        for plan, question, section, phrase in CASES:
            calls.reset_mock()
            response = http.post("/chat", json={"message": f"{plan}: {question}"})
            response.raise_for_status()
            result = response.json()
            operations = [c.args[1] for c in calls.call_args_list]
            refs = result["citations"]
            ok = (
                result["status"] == "answered"
                and result["path"] == "generation"
                and {"detect_pii_entities", "invoke_model", "converse"}.issubset(
                    operations
                )
                and {r["plan_id"] for r in refs} == {plan}
                and all(
                    r["section"] == section
                    or (plan == "KUT02" and section == "6.1" and r["section"] == "2.5")
                    for r in refs
                )
                and any(
                    r["section"] == section
                    and phrase in r["excerpt"]
                    and r["excerpt"] in result["answer"]
                    for r in refs
                )
                and phrase in result["answer"]
            )
            print(
                plan,
                result["status"],
                result["path"],
                [r["section"] for r in refs],
                operations,
                ok,
                flush=True,
            )
            passed += ok
    print(f"Live grounded answers {passed}/{len(CASES)}")
    if passed != len(CASES):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
