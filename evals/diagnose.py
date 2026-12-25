"""Opt-in capture for two fixed fictional cases. Never attach to the chat router."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from app.db.policies import connect
from app.llm.bedrock import Bedrock
from app.llm.router import Router, Settings
from evals.generation import compare_models

QUESTIONS = {
    "singapore": "Would Setu Senior reimburse surgery carried out in Singapore?",
    "rooms": "Compare Basic and Senior on daily room caps.",
}


class _Capture(Bedrock):
    def _invoke(self, body):
        self.entry = {"request": body}
        data = super()._invoke(body)
        self.entry.update(
            stop_reason=data["stopReason"], raw=data["output"]["message"]["content"]
        )
        return data


def run():
    directory = Path(".diagnostics")
    directory.mkdir(mode=0o700, exist_ok=True)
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
        for name, q in QUESTIONS.items():
            path = directory / f"FIXED-{name}.json"
            if path.exists():
                continue
            provider = _Capture()
            provider.entry = {"request": None, "raw": None, "stop_reason": None}
            router = Router(settings, {"bedrock": provider})
            _, _, answer = next(
                compare_models(conn, [{"question": q}], {"nova": router}, max_calls=1)
            )
            with path.open("x") as file:
                json.dump(
                    {**provider.entry, "answer": asdict(answer)},
                    file,
                    ensure_ascii=False,
                    indent=2,
                )
            print(name, answer.outcome, answer.rule)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", required=True)
    parser.parse_args()
    run()
