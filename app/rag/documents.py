"""Offline search over public policy wordings. Never index evaluation labels."""

import math
import os
import re
import subprocess
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from .chunk import PolicyChunk

ROOT = Path(
    os.getenv(
        "POLICY_PDF_DIR", Path(__file__).resolve().parents[3] / "files/all_policies"
    )
)
NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)\.? +([A-Za-z].*)$")
STOP = set(
    """a an and are as at be by can cover covered do does for from how i in is it long many must of on or plan policy the to under up what when where which will with would benefit provide applies amount much that about policies has only compare vs versus between if""".split()  # noqa: SIM905
)


def catalog():
    paths = {}
    for path in sorted(ROOT.glob("*_*.pdf")):
        code = path.stem.split("_", 1)[0]
        if code in paths:
            raise ValueError("Multiple PDF versions for the same product")
        paths[code] = path
    return paths


def identify(question):
    paths = catalog()
    found = []
    for code, path in sorted(paths.items()):
        name = path.stem.split("_", 1)[1]
        pattern = (
            r"\b(?:"
            + re.escape(code)
            + "|"
            + r"[ _-]+".join(map(re.escape, re.split("[_-]", name)))
            + r")\b"
        )
        question, count = re.subn(pattern, " ", question, flags=re.IGNORECASE)
        if count:
            found.append(path)
    if not found and re.match(
        r"(?i)^which (?:\w+ )?polic(?:y|ies)\b(?! plans?\b)", question
    ):
        found = sorted(paths.values())
    if found:
        return [(p, question) for p in found]
    return []


def extract(path):
    raw = subprocess.run(
        ["pdftotext", "-layout", str(path.resolve()), "-"],
        capture_output=True,
        check=True,
        timeout=20,
    ).stdout.decode()
    cover, body = raw.split("\f", 1)
    name = cover.strip().splitlines()[0].strip()
    code = path.stem.split("_")[0]
    version = re.search(r"Wording version ([\d.]+),", cover)
    if (
        not version
        or f"SYN{code}V" not in cover
        or name.replace(" ", "_") != path.stem.split("_", 1)[1]
    ):
        raise ValueError("Mismatched policy metadata")
    section = heading = header = zone = ""
    notes = []
    parts = Counter()

    def chunk(text):
        parts[section] += 1
        return PolicyChunk(
            code, name, version[1], section, heading, text, path.name, parts[section]
        )

    # Layout extraction indents wrapped cell values to the value column.
    body = re.sub(r"\n {30,}(?=\S)", " ", body)
    for line in body.splitlines():
        line = line.strip()
        if not line or "Synthetic test document" in line:
            continue
        fields = re.split(r"\s{2,}", line)
        match = (
            NUMBERED.fullmatch(line)
            if len(fields) == 1 and "." in line.split()[0]
            else None
        )
        if match:
            if notes:
                yield chunk(" ".join(notes))
            section, heading = match.groups()
            notes = []
            header = zone = ""
            if " means " in heading:
                notes = [heading]
                heading = heading.split(" means ")[0]
        elif not section:
            continue
        elif re.fullmatch(r"Zone [A-Z]", line):
            zone = line
        elif (
            fields[0] in {"Item", "Head", "Procedure", "Code", "No.", "Age", "ID"}
            and len(fields) > 1
        ):
            header = " | ".join(fields)
        elif header and len(fields) > 1:
            yield chunk(
                "\n".join(
                    filter(None, [" ".join(notes), zone, header, " | ".join(fields)])
                )
            )
        else:
            notes.append(line)
    if notes:
        yield chunk(" ".join(notes))


def terms(text):
    return {
        word.removesuffix("s")
        for word in re.findall(r"[a-z]+-h\d+|\d[\d,]*\d|[a-z0-9]+", text.casefold())
        if word not in STOP
    }


class Index:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.postings = defaultdict(dict)
        for i, c in enumerate(self.chunks):
            title = terms(c.heading)
            if " | " in c.text:
                title |= terms(c.text.splitlines()[-1].split(" | ")[0])
            body = terms(c.text)
            for word in title | body:
                self.postings[word][i] = (1.8 if word in title else 1) * (
                    0.55 if " means " in c.text else 1
                )

    def search(self, question, limit=5):
        query = terms(question)
        if not query or (len(query) <= 2 and not query.issubset(self.postings)):
            return []
        scores = Counter()
        matched = Counter()
        for word in sorted(query):
            rows = self.postings.get(word, {})
            weight = math.log1p(len(self.chunks) / (1 + len(rows)))
            for i, boost in rows.items():
                scores[i] += weight * boost
                matched[i] += 1
        zone = re.search(r"\bzone ([a-z])\b", question, re.IGNORECASE)
        age = re.search(r"\bage (\d+)\b", question, re.IGNORECASE)
        required_ids = {w for w in query if re.fullmatch(r"[a-z]+-h\d+", w)}
        hits = []
        for i, _ in scores.most_common():
            c = self.chunks[i]
            if required_ids and not required_ids.issubset(terms(c.text)):
                continue
            if matched[i] < len(query) * 0.4:
                continue
            if zone and zone[0].lower() not in c.text.lower():
                continue
            if age and zone and not re.search(r"(?m)^" + age[1] + r" \|", c.text):
                continue
            hits.append(c)
            if len(hits) == limit:
                break
        return hits


@lru_cache(maxsize=16)
def snapshot(path, mtime):
    return Index(extract(path))


def search(path, query):
    return snapshot(path, path.stat().st_mtime_ns).search(query)


def comparison(question, primary):
    """Summarize comparable schedule cells only. Always retain source qualifiers."""
    if len(primary) < 2:
        return ""
    if len({c.heading for c in primary}) == 1 and any(
        c.text.startswith("Excluded:") for c in primary
    ):
        benefits = [c.plan_name for c in primary if not c.text.startswith("Excluded:")]
        return "Listed as a benefit in " + ", ".join(benefits) + "." if benefits else ""
    cells = [c.text.splitlines()[-1].partition(" | ") for c in primary]
    if len({key for key, _, _ in cells}) != 1 or not all(sep for _, sep, _ in cells):
        return ""
    values = [value for _, _, value in cells]
    positive = [
        (c, value)
        for c, value in zip(primary, values, strict=True)
        if value.casefold() != "nil"
    ]
    if not positive:
        return ""
    mode = re.search(r"\b(highest|lowest|shortest|longest)\b", question, re.IGNORECASE)
    if mode:
        parsed = [re.match(r"^(\d+) *(%|months?\b|days?\b)", v) for _, v in positive]
        if not all(parsed) or len({m[2] for m in parsed}) != 1:
            return ""
        choose = max if mode[1].lower() in {"highest", "longest"} else min
        if choose is min and len(positive) < len(primary):
            return ""
        best = choose(int(m[1]) for m in parsed)
        positive = [
            pair for pair, m in zip(positive, parsed, strict=True) if int(m[1]) == best
        ]
    elif len(positive) == len(primary):
        return ""
    return "\n".join(f"{c.plan_name}: {v} ({c.citation})" for c, v in positive)
