"""Bedrock Converse via AWS CLI. Keep request bodies out of process arguments."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .router import (
    Completion,
    IncompleteResponse,
    ModelError,
    Router,
    Settings,
    Unavailable,
)
from .traces import record, redact


class Bedrock:
    def generate(self, model_id: str, system: str, prompt: str) -> Completion:
        body = {
            "modelId": model_id,
            "system": [{"text": system}],
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {"maxTokens": 256, "temperature": 0.0},
        }
        try:
            data = self._invoke(body)
            if data["stopReason"] != "end_turn":
                raise IncompleteResponse(data["stopReason"])
            blocks = data["output"]["message"]["content"]
            usage = data["usage"]
            counts = (usage["inputTokens"], usage["outputTokens"])
            if (
                len(blocks) != 1
                or not isinstance(blocks[0]["text"], str)
                or any(type(n) is not int or n < 0 for n in counts)
            ):
                raise ModelError("Unexpected model response")
            return Completion(blocks[0]["text"], *counts)
        except (
            OSError,
            subprocess.TimeoutExpired,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
        ):
            raise ModelError("Bedrock invocation or response error") from None

    def _invoke(self, body):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "request.json"
            path.write_text(json.dumps(body), encoding="utf-8")
            result = subprocess.run(
                [
                    "aws",
                    "bedrock-runtime",
                    "converse",
                    "--cli-input-json",
                    path.as_uri(),
                    "--output",
                    "json",
                    "--no-cli-pager",
                    "--no-cli-auto-prompt",
                ],
                env={**os.environ, "AWS_MAX_ATTEMPTS": "1"},
                capture_output=True,
                timeout=20,
                check=False,
            )
        if result.returncode:
            if any(
                code in result.stderr
                for code in (
                    b"(ThrottlingException)",
                    b"(ServiceUnavailableException)",
                )
            ):
                raise Unavailable("Bedrock unavailable")
            raise ModelError("Bedrock request failed")
        data = json.loads(result.stdout)
        raw = [
            redact(block.get("text", ""))
            for block in data.get("output", {}).get("message", {}).get("content", [])
        ]
        self.trace(
            body,
            {
                "raw": raw,
                "stop_reason": data.get("stopReason"),
                "usage": data.get("usage"),
            },
        )
        return data

    def trace(self, body, entry):
        record(entry)


def configured_router() -> Router:
    return Router(Settings(), {"bedrock": Bedrock()})
