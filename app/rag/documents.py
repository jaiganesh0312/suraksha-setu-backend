"""Offline search over public policy wordings. Never index evaluation labels."""

import math
import re
import subprocess
from collections import Counter, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from threading import Lock

from app.rag.vocabulary import normalize_terms

from . import document_store
from .chunk import PolicyChunk, load_chunks, policy_scope, registry
from .lexical import without_labels
from .metadata import descriptor, parse
from .revisions import check, revision
from .settings import settings

ROOT = settings.pdf_dir
NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)\.? +([A-Za-z].*)$")
STOP = set(
    """a an and are as at be by can cover covered do does for from how i in is it long many must of on or plan policy the to under up what when where which will with would benefit provide applies amount much that about policies has only compare vs versus between if tell me explain please show about would could should pay get need do give details kindly""".split()  # noqa: SIM905
)


def normalized_label(label):
    return re.sub(r"[ _-]+", " ", label.casefold()).strip()


_current_catalog = ContextVar("document_catalog", default=None)


@contextmanager
def catalog_snapshot():
    paths = catalog()
    token = _current_catalog.set(paths)
    try:
        yield paths
    finally:
        _current_catalog.reset(token)


def catalog():
    if (current := _current_catalog.get()) is not None:
        return current
    paths = {}
    reserved = {c.plan_id.casefold() for c in load_chunks()}
    aliases = {
        normalized_label(label)
        for c in load_chunks()
        for label in (c.plan_name, c.plan_id)
    }
    for path in sorted(ROOT.iterdir() if ROOT.is_dir() else ()):
        if path.suffix.lower() not in {".md", ".pdf", ".txt"} or not path.is_file():
            continue
        spec = descriptor(path)
        if not spec and (path.suffix.lower() != ".pdf" or "_" not in path.stem):
            continue
        code = spec.plan_id if spec else path.stem.split("_", 1)[0]
        names = {normalized_label(n) for n in names_for(path, code)}
        if not all(names):
            raise ValueError("Empty public product code or alias")
        if code.casefold() in reserved or names & aliases:
            raise ValueError("Duplicate public product code or alias")
        reserved.add(code.casefold())
        aliases.update(names)
        paths[code] = path
    return paths


def names_for(path, code):
    spec = descriptor(path)
    if spec:
        return [spec.plan_name, code, *spec.aliases]
    return [path.stem.split("_", 1)[1].replace("_", " "), code]


def wording_version(code, name):
    """Resolve only the registered wording for this exact product identity."""
    for chunk in load_chunks():
        if chunk.plan_id == code:
            return chunk.version if chunk.plan_name == name else None
    path = catalog().get(code)
    if path:
        chunk = index(path).chunks[0]
        if (chunk.plan_id, chunk.plan_name) == (code, name):
            return chunk.version
    return None


def labels():
    return {
        label for code, path in catalog().items() for label in names_for(path, code)
    }


def identify(question):
    paths = catalog()
    labels = {
        normalized_label(name): path
        for code, path in paths.items()
        for name in names_for(path, code)
    }
    if not labels:
        return []
    # One longest-first pass avoids consuming a short alias inside another product.
    pattern = (
        r"\b(?:"
        + "|".join(
            r"[ _-]+".join(map(re.escape, name.split(" ")))
            for name in sorted(labels, key=len, reverse=True)
        )
        + r")\b"
    )
    found = []

    def remove(match):
        path = labels[normalized_label(match[0])]
        if path not in found:
            found.append(path)
        return " "

    question = re.sub(pattern, remove, question, flags=re.IGNORECASE)
    if not found and any(
        c.plan_name.casefold() in question.casefold() for c in load_chunks()
    ):
        return []
    if not found and re.match(
        r"(?i)^which (?:\w+ )?polic(?:y|ies)\b(?! plans?\b)", question
    ):
        found = sorted(paths.values())
    if found:
        return [(p, question) for p in found]
    return []


@lru_cache(maxsize=8)
def markdown_indices(current):
    sources = {}
    for clause in current.chunks:
        sources.setdefault((clause.plan_id, clause.version), []).append(clause)
    return {scope: Index(chunks) for scope, chunks in sources.items()}


def markdown(scopes):
    indices = markdown_indices(registry())
    return [indices[scope] for scope in scopes]


def scoped_indices(matches):
    """Resolve explicit cross-format comparisons without expanding a named subset."""
    query = matches[0][1]
    indices = [index(path) for path, _ in matches]
    names = {c.plan_name: (c.plan_id, c.version) for c in load_chunks()}
    selected = [
        name
        for name in sorted(names)
        if re.search(rf"\b{re.escape(name)}\b", query, re.IGNORECASE)
    ]
    if selected and not re.search(
        r"\b(?:compare|between|versus|vs|difference|and|or)\b", query, re.IGNORECASE
    ):
        raise AmbiguousDocument("Specify a single product or request a comparison")
    for name in selected:
        query = re.sub(rf"\b{re.escape(name)}\b", " ", query, flags=re.IGNORECASE)
        indices.extend(markdown([names[name]]))
    return query, indices


class AmbiguousDocument(ValueError):
    pass


def extract(path, *, spec=None):
    spec = spec or descriptor(path)
    if spec and path.suffix.lower() != ".pdf":
        yield from parse(spec, path, path.read_text(encoding="utf-8"))
        return
    opts = {"columns": ["-layout"], "flow": [], "reading_order": ["-raw"]}[
        spec.layout if spec else "columns"
    ]
    raw = subprocess.run(
        ["pdftotext", *opts, str(path.resolve()), "-"],
        capture_output=True,
        check=True,
        timeout=20,
    ).stdout.decode()
    if spec:
        if not raw.strip():
            raise ValueError("No text layer. Supply a reviewed OCR transcript.")
        yield from parse(spec, path, raw)
        return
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
            code,
            name,
            version[1],
            section,
            heading,
            text,
            path.name,
            parts[section],
            page_number=page if " | " in text else start_page,
        )

    # Layout extraction indents wrapped cell values to the value column.
    body = re.sub(r"\n {30,}(?=\S)", " ", body)
    page = start_page = 2
    pending = None
    for line in body.replace("\f", "\n\f\n").split("\n"):
        if pending:
            if (
                line.startswith(" " * 14)
                and line.strip()
                and len(re.split(r"\s{2,}", line.strip())) == 1
            ):
                pending[1] += " " + line.strip()
                continue
            yield chunk(
                "\n".join(
                    filter(None, [" ".join(notes), zone, header, " | ".join(pending)])
                )
            )
            pending = None
        if line == "\f":
            page += 1
            continue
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
            start_page = page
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
            pending = fields
        else:
            notes.append(line)
    if pending:
        yield chunk(
            "\n".join(
                filter(None, [" ".join(notes), zone, header, " | ".join(pending)])
            )
        )
    if notes:
        yield chunk(" ".join(notes))


def terms(text):
    return {
        word.removesuffix("s")
        for word in re.findall(
            r"[a-z]+-h\d+|\d[\d,]*\d|[a-z0-9]+", normalize_terms(text.casefold())
        )
        if word not in STOP
    }


class Index:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.labels = {c.plan_name for c in self.chunks}
        self.postings = defaultdict(dict)
        self.services = []
        for i, c in enumerate(self.chunks):
            if c.row_label and terms(c.row_label):
                self.services.append((c.row_label.casefold(), c))
            title = terms(c.heading)
            if " | " in c.text:
                title |= terms(c.text.splitlines()[-1].split(" | ")[0])
            body = terms(c.text)
            for word in title | body:
                self.postings[word][i] = (1.8 if word in title else 1) * (
                    0.55 if c.is_definition else 1
                )

    def search(self, question, limit=5):
        question = without_labels(question, self.labels)
        # A named service can be the only shared term in a long question.
        # Preserve numeric constraints and avoid choosing between duplicate rows.
        if self.services and not any(ch.isdigit() for ch in question):
            named = [
                c
                for label, c in self.services
                if re.search(r"\b" + re.escape(label) + r"\b", question.casefold())
                and c.applicable(question)
            ]
            if len(named) == 1:
                return named[:limit]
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
            if not c.applicable(question):
                continue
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


_locks = [Lock() for _ in range(32)]


@lru_cache(maxsize=128)
def snapshot(path, expected, topics_revision):
    result = Index(document_store.load(path, expected, extract))
    if result.chunks:
        result.labels.update(names_for(path, result.chunks[0].plan_id))
    check(path, expected)
    return result


@policy_scope()
def index(path):
    # Serialize cold builds for a source within a worker, including cache lookup.
    with _locks[hash(path) % len(_locks)]:
        return snapshot(path, revision(path), registry().topics_revision)


def preload():
    with policy_scope(documents_only=settings.documents_only):
        for path in catalog().values():
            index(path)


def search(path, query):
    return index(path).search(query)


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
