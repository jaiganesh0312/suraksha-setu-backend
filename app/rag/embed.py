"""Generate policy vectors via Bedrock with a persistent, resumable cache."""

import argparse
import hashlib
import json
import math
import sqlite3
import time

from .chunk import POLICIES, load_chunks

MODEL = "amazon.titan-embed-text-v2:0"
DIMENSIONS = 1024
CACHE = POLICIES.parent.parent / ".embedding-cache"


def payload(text):
    return json.dumps({"inputText": text, "dimensions": DIMENSIONS, "normalize": True})


def key(text):
    return hashlib.sha256((MODEL + payload(text)).encode()).hexdigest()


def invoke(text, directory=None):
    from botocore.exceptions import BotoCoreError

    from app.aws import call

    result = call(
        "bedrock-runtime",
        "invoke_model",
        modelId=MODEL,
        contentType="application/json",
        body=payload(text).encode(),
    )
    try:
        with result["body"] as stream:
            return json.loads(stream.read())
    except BotoCoreError:
        raise OSError("Titan response unavailable") from None


def validate(result):
    vector = result["embedding"]
    if (
        len(vector) != DIMENSIONS
        or not all(math.isfinite(x) for x in vector)
        or not math.isclose(math.hypot(*vector), 1, abs_tol=0.001)
    ):
        raise ValueError("Invalid Titan vector")
    return result["inputTextTokenCount"]


def build(chunks, directory=CACHE, limit=0, *, interval=0):
    return build_texts(
        [c.embedding_text for c in chunks], directory, limit, interval=interval
    )


def build_texts(texts, directory, limit=0, *, interval=0):
    if not math.isfinite(interval) or interval < 0:
        raise ValueError("Expected a nonnegative finite embedding interval")
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(directory / "vectors.sqlite3")
    try:
        db.execute(
            "CREATE TABLE IF NOT EXISTS vectors (id TEXT PRIMARY KEY, result TEXT NOT NULL)"
        )
        inputs = {key(text): text for text in texts}
        missing = []
        tokens = 0
        for digest, text in inputs.items():
            row = db.execute(
                "SELECT result FROM vectors WHERE id=?", (digest,)
            ).fetchone()
            if row:
                tokens += validate(json.loads(row[0]))
            else:
                missing.append((digest, text))
        print(
            f"{len(texts)} inputs, {len(inputs)} distinct, {len(missing)} missing, {tokens} cached tokens",
            flush=True,
        )
        if not missing or not limit:
            return
        if len(missing) > limit:
            raise ValueError("Missing vectors exceed approved call limit")
        for i, (digest, text) in enumerate(missing, 1):
            # Wait outside the write transaction and never retry a paid request.
            if interval and i > 1:
                time.sleep(interval)
            with db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT 1 FROM vectors WHERE id=?", (digest,)).fetchone():
                    continue
                result = invoke(text, directory)
                tokens += validate(result)
                db.execute(
                    "INSERT INTO vectors VALUES (?,?)", (digest, json.dumps(result))
                )
            print(f"Saved {i}/{len(missing)}", flush=True)
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-calls", type=int, default=0, help="Default 0 checks cache only"
    )
    args = parser.parse_args()
    build(load_chunks(), limit=args.max_calls)
