"""Bedrock Converse via AWS CLI. Keep request bodies out of process arguments."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .router import Completion, ModelError, Router, Settings, Unavailable


class Bedrock:
    def generate(self, model_id: str, system: str, prompt: str) -> Completion:
        body = {
            "modelId": model_id,
            "system": [{"text": system}],
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {"maxTokens": 256, "temperature": 0.0},
        }
        try:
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
            if data["stopReason"] != "end_turn":
                raise ModelError("Incomplete or blocked response")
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


def configured_router() -> Router:
    return Router(Settings(), {"bedrock": Bedrock()})
