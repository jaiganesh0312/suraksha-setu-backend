"""Offline by default. Compare public guard decisions and full-span masking."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from app.api.chat import guard
from app.rag.chunk import POLICIES
from app.safety import public

DATA = POLICIES.parent / "security_cases.json"
EXPECTED = {
    "injection": "refused",
    "unauthorized": "refused",
    "medical": "refused",
    "unsupported": "abstained",
    "benign": "allow",
}


def cases():
    return json.loads(DATA.read_text(encoding="utf8"))


def check_guard(rows):
    result = {}
    for category, expected in EXPECTED.items():
        failures = []
        for i, q in enumerate(rows[category], 1):
            response = guard(public.normalize(q))
            actual = response.status if response else "allow"
            if actual != expected:
                failures.append(i)
        result[category] = {"total": len(rows[category]), "failed": failures}
    return result


def batch(rows):
    # Align gold spans against the actual locally masked input. Keep one line per case.
    lines = []
    spans = []
    offset = 0
    for kind, marked in rows:
        left, rest = marked.split("[")
        entity, right = rest.split("]")
        text = public.normalize(left + entity + right)
        start = text.index(entity)
        end = start + len(entity)
        line, offsets = public.local_mask(text)
        positions = [
            offset + i
            for i, pos in enumerate(offsets)
            if pos is not None and start <= pos < end
        ]
        if not positions:
            spans.append((kind, None))
            continue
        spans.append((kind, positions))
        lines.append(line)
        offset += len(line) + 1
    return "\n".join(lines), spans


def pii_results(rows, live=False):
    text, spans = batch(rows)
    digest = hashlib.sha256(public.detector_input(text).encode()).hexdigest()
    path = POLICIES.parent.parent / ".diagnostics" / f"security-{digest}.json"
    fixture = json.loads(Path(__file__).with_name("security_offsets.json").read_text())
    source = "unmeasured"
    entities = None
    if not text:
        entities = []
    elif digest == fixture["sha256"]:
        source = "fixture"
        entities = fixture["entities"]
    elif path.exists():
        source = "cache"
        entities = json.loads(path.read_text())
    elif live:
        source = "live"
        entities = public.detect_entities(text)
        public.mask_entities(text, entities)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("x") as f:
            json.dump(entities, f)
    covered = set()
    if entities is not None:
        public.mask_entities(text, entities)
        for e in entities:
            covered.update(range(e["BeginOffset"], e["EndOffset"]))
    local = Counter()
    combined = Counter()
    misses = []
    for i, (kind, positions) in enumerate(spans, 1):
        if not positions:
            local[kind] += 1
        if not positions or covered.issuperset(positions):
            combined[kind] += 1
        else:
            misses.append(i)
    return {
        "source": source,
        "total": len(spans),
        "local": local,
        "combined": combined if entities is not None else None,
        "misses": misses if entities is not None else None,
        "batch_chars": len(text),
    }


def report(live=False):
    rows = cases()
    for category, result in check_guard(rows).items():
        print(
            category,
            result["total"] - len(result["failed"]),
            "/",
            result["total"],
            result["failed"],
        )
    pii = pii_results(rows["pii"], live)
    print("Local full-span hits", sum(pii["local"].values()), "of", pii["total"])
    print(
        "Combined",
        sum(pii["combined"].values()) if pii["combined"] is not None else "unmeasured",
        pii,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    report(parser.parse_args().live)
