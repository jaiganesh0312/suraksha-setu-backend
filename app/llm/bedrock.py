from app.aws import ServiceUnavailable, call

from .router import (
    Completion,
    IncompleteResponse,
    ModelError,
    Router,
    Settings,
    Unavailable,
)
from .traces import Diagnostics, record, redact


class Bedrock:
    def generate(self, model_id: str, system: str, prompt: str) -> Completion:
        body = {
            "modelId": model_id,
            "system": [{"text": system}],
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {"maxTokens": 1536, "temperature": 0.0},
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
            ValueError,
            KeyError,
            IndexError,
            TypeError,
        ):
            raise ModelError("Bedrock invocation or response error") from None

    def _invoke(self, body):
        try:
            data = call("bedrock-runtime", "converse", **body)
        except ServiceUnavailable:
            raise Unavailable("Bedrock unavailable") from None
        if type(self).trace is Bedrock.trace and not Diagnostics().enabled:
            return data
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
