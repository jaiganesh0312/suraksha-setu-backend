"""Local traces. Only public policy quotes and protocol tokens may survive redaction."""

import json
import os
import re
from threading import Lock
from uuid import uuid4

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.rag.chunk import POLICIES, load_chunks

DIRECTORY = POLICIES.parent.parent / ".diagnostics"
TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|```json|```|[\[\]{},:\s]+|\d+|.', re.DOTALL)


def redact(raw):
    # Default deny, including arbitrary prose, personal identifiers and malformed JSON.
    public = {c.text for c in load_chunks()}
    public.update({"status", "citation_ids", "answer", "answered", "abstained"})

    terms = {
        *(word.casefold() for c in load_chunks() for word in c.plan_name.split()),
        "co",
        "payment",
        "copay",
        "applies",
        "to",
        "every",
        "admissible",
        "claim",
        "you",
        "pay",
        "of",
        "a",
        "the",
        "is",
        "per",
        "cent",
        "percent",
        "plan",
        "for",
        "share",
        "patient",
        "on",
        "all",
        "claims",
        "percentage",
        "points",
        "and",
    }

    def mask(value):
        # Preserve policy vocabulary and percentages for review of paraphrases.
        return re.sub(
            r"\d{1,3}(?:\.\d+)?%|[A-Za-z]+|[\s.,:%-]+|[^\sA-Za-z]+",
            lambda part: (
                part[0]
                if part[0].casefold() in terms
                or re.fullmatch(r"\d{1,3}(?:\.\d+)?%|[\s.,:%-]+", part[0])
                else "[REDACTED]"
            ),
            value,
        )

    def safe(m):
        token = m[0]
        if token.startswith('"') and len(token) > 1:
            try:
                value = json.loads(token)
                if value in public:
                    return token
                return json.dumps(mask(value))
            except ValueError:
                pass
            return '"[REDACTED]"'
        if token in ("```json", "```") or re.fullmatch(
            r"[\[\]{},:\s]+|(?:[0-9]|1[0-5])", token
        ):
            return token
        return "[REDACTED]"

    return TOKEN.sub(safe, raw)


class Diagnostics(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="LLM_DIAGNOSTICS_", extra="ignore"
    )
    enabled: bool = False
    max_files: int = Field(default=100, ge=1, le=10000)


_lock = Lock()


def record(data):
    settings = Diagnostics()
    if not settings.enabled:
        return
    try:
        with _lock:
            DIRECTORY.mkdir(mode=0o700, exist_ok=True)
            previous = sorted(
                (
                    p
                    for p in DIRECTORY.glob("response-*.json")
                    if re.fullmatch(r"response-[a-f0-9]{32}\.json", p.name)
                ),
                key=lambda p: p.stat().st_mtime_ns,
                reverse=True,
            )
            for old in previous[settings.max_files - 1 :]:
                old.unlink(missing_ok=True)
            path = DIRECTORY / f"response-{uuid4().hex}.json"
            with os.fdopen(
                os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
                "w",
                encoding="utf8",
            ) as file:
                json.dump(data, file, ensure_ascii=False, indent=2)
    except OSError:
        # Diagnostics are optional even on read-only deployments.
        return
