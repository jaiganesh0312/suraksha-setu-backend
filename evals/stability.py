"""Repeat reviewed fictional cases only. Existing trace files prevent duplicate calls."""

import argparse
import json
from dataclasses import asdict

from app.db.policies import connect
from app.llm.router import Router, Settings
from app.llm.traces import DIRECTORY
from evals.diagnose import QUESTIONS, _Capture
from evals.generation import compare_models

TRIALS = {
    **QUESTIONS,
    "dubai": "Does Setu Senior cover surgery in Dubai?",
    "overseas": "Does Setu Senior cover treatment overseas?",
    "copay": "Compare Family and Senior co-pay.",
}


def run():
    directory = DIRECTORY / "stability"
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    settings = Settings(
        _env_file=None,
        provider="bedrock",
        model_id="apac.amazon.nova-lite-v1:0",
        enabled=True,
        routes={},
        fallback=None,
    )
    with connect() as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        for name, q in TRIALS.items():
            for i in range(1, 4):
                path = directory / f"{name}-{i}.json"
                if path.exists():
                    continue
                provider = _Capture()
                provider.entry = {"raw": None, "stop_reason": None}
                router = Router(settings, {"bedrock": provider})
                with path.open("x") as f:
                    try:
                        _, _, answer = next(
                            compare_models(
                                conn, [{"question": q}], {"nova": router}, max_calls=1
                            )
                        )
                        provider.entry.update(question=q, answer=asdict(answer))
                    finally:
                        json.dump(provider.entry, f, indent=2, ensure_ascii=False)
                print(name, i, answer.outcome, answer.rule, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", required=True)
    parser.parse_args()
    run()
