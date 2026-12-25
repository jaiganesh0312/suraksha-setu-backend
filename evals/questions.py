"""Populate a separate cache for public, fictional retrieval questions only."""

import argparse
import json
import re

from app.rag.chunk import POLICIES
from app.rag.embed import CACHE, build_texts

QUERY_CACHE = CACHE / "eval"


def cases():
    rows = json.loads((POLICIES.parent / "eval_questions.json").read_text())
    return [r for r in rows if re.fullmatch(r"\d+(?:\.\d+)*", r["section"])]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-calls", type=int, default=0)
    args = parser.parse_args()
    build_texts([r["question"] for r in cases()], QUERY_CACHE, args.max_calls)
