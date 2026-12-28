"""Split the generated policy Markdown without separating clauses from exceptions."""

import json
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from pathlib import Path

from .revisions import check, fingerprint, revision
from .split import SplitConfig

DEFAULT_CONFIG = SplitConfig()
POLICIES = Path(__file__).resolve().parents[2] / "data" / "policies"


@dataclass(frozen=True, eq=False)
class Registry:
    topics_revision: tuple
    sources: tuple
    data: dict

    @cached_property
    def labels(self):
        return {
            label.split(" > ")[-1].casefold(): topic
            for label, topic in self.data["topics"].items()
        }

    @cached_property
    def chunks(self):
        return tuple(_snapshot(self.sources, DEFAULT_CONFIG, True))


_active = ContextVar("policy_registry", default=None)


@lru_cache(maxsize=8)
def _registry(path, expected, sources):
    data = json.loads(path.read_text(encoding="utf-8"))
    if fingerprint(path) != expected:
        raise OSError("Topic metadata changed during loading")
    return Registry(expected, sources, data)


def signature(directory):
    sources = tuple((p, revision(p)) for p in sorted(directory.glob("*.md")))
    if not sources:
        raise ValueError(f"No policy files in {directory}")
    return sources


def registry():
    current = _active.get()
    if current is not None:
        return current
    path = POLICIES.parent / "policy_topics.json"
    return _registry(path, fingerprint(path), signature(POLICIES))


@contextmanager
def policy_scope(*, documents_only=False):
    if documents_only:
        path = POLICIES.parent / "policy_topics.json"
        current = _registry(path, fingerprint(path), ())
    else:
        current = registry()
    token = _active.set(current)
    try:
        # Materialize before the request can observe a subsequent publication.
        _ = current.chunks
        yield current
    finally:
        _active.reset(token)


def metadata():
    return registry().data


def topic_labels():
    return registry().labels


HEADER = re.compile(r"Plan code: (\w+) \| Version: (\d+(?:\.\d+)*)")
HEADING = re.compile(r"(##|###) (\d+(?:\.\d+)?)\.? +(.+)")


@dataclass(frozen=True)
class PolicyChunk:
    plan_id: str
    plan_name: str
    version: str
    section: str
    heading: str
    text: str
    source: str
    part: int = 1
    start: int = 0
    clause_id: str | None = None

    topic_override: str | None = field(default=None, compare=False)
    links: tuple[str, ...] = field(default=(), compare=False)
    row_subject: str = field(default="", compare=False)
    row_label: str = field(default="", compare=False)
    variants: tuple[str, ...] = field(default=(), compare=False)
    search_phrases: tuple[str, ...] = field(default=(), compare=False)
    page_number: int | None = None

    @property
    def topic(self):
        return (
            self.topic_override
            or metadata()["topics"].get(self.heading)
            or topic_labels().get(self.heading.casefold())
        )

    @property
    def is_definition(self):
        # A glossary entry starts with a term and its defining verb.
        # Occurrences deep in policy prose can instead be nouns.
        lead, verb, _ = self.text.casefold().partition(" means ")
        return bool(verb and 0 < len(lead.split()) <= 12)

    @property
    def geographic_exclusion(self):
        return (
            self.topic == "exclusion"
            and self.text.strip() in metadata()["geographic_exclusions"]
        )

    @property
    def related_topics(self):
        return self.links or metadata()["related"].get(self.topic, ())

    def applicable(self, question):
        if self.variants and not any(
            re.search(r"\b" + re.escape(label) + r"\b", question, re.IGNORECASE)
            for label in self.variants
        ):
            return False
        markers = set(metadata()["illustration_headings"])
        if self.topic == "illustration" or markers.intersection(
            self.heading.casefold().split()
        ):
            return bool(
                markers.intersection(re.findall(r"[a-z]+", question.casefold()))
            )
        return True

    @property
    def citation(self) -> str:
        return f"{self.plan_name} v{self.version} §{self.section}"

    @property
    def embedding_text(self) -> str:
        return f"{self.plan_id} | {self.citation} | {self.heading}\n{self.text}"


def exclusions(chunk: PolicyChunk):
    """Use list position internally, retaining the original public citation."""
    items = list(re.finditer(r"(?m)^- +", chunk.text))
    if not items or items[0].start():
        raise ValueError("Expected an exclusion list")
    for i, item in enumerate(items):
        end = items[i + 1].start() if i + 1 < len(items) else len(chunk.text)
        body = chunk.text[item.end() : end].rstrip()
        if not body:
            raise ValueError("Empty exclusion")
        yield replace(
            chunk,
            text=body,
            part=i + 1,
            start=item.end(),
            clause_id=f"{chunk.section}.{i + 1}",
        )


def chunk_policy(
    path: Path,
    *,
    config: SplitConfig | None = DEFAULT_CONFIG,
    split_exclusions: bool = True,
) -> list[PolicyChunk]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2 or not lines[0].startswith("# "):
        raise ValueError(f"{path}: missing policy title")
    name = lines[0][2:].split(" - Policy Wording")[0].strip()
    header = HEADER.fullmatch(lines[1])
    if not name or not header or header[1] != path.stem:
        raise ValueError(f"{path}: invalid or mismatched policy metadata")
    plan, version = header.groups()
    chunks = []
    seen = set()
    parent = None
    section = heading = ""
    body = []

    def flush():
        text = "\n".join(body).strip()
        if text:
            chunks.append(
                PolicyChunk(plan, name, version, section, heading, text, path.name)
            )
        body.clear()

    for line in lines[2:]:
        if not line.startswith("#"):
            if line.strip() and not section:
                raise ValueError(f"{path}: text before first section")
            body.append(line)
            continue
        flush()
        match = HEADING.fullmatch(line)
        if not match or match[2] in seen:
            raise ValueError(f"{path}: invalid or duplicate heading {line}")
        level, section, heading = match.groups()
        seen.add(section)
        if level == "##" and "." not in section:
            parent = (section, heading)
        elif level == "###" and parent and section.startswith(parent[0] + "."):
            heading = f"{parent[1]} > {heading}"
        else:
            raise ValueError(f"{path}: inconsistent section hierarchy at {line}")
    flush()
    if not chunks:
        raise ValueError(f"{path}: no policy clauses")
    if split_exclusions:
        chunks = [
            part
            for c in chunks
            for part in (exclusions(c) if c.text.startswith("- ") else [c])
        ]
    if config is None:
        return chunks
    parts = []
    counts = {}
    for chunk in chunks:
        prefix = replace(chunk, text="").embedding_text
        spans = config.spans(chunk.text, prefix)
        for start, end in spans:
            index = counts[chunk.section] = counts.get(chunk.section, 0) + 1
            parts.append(
                replace(
                    chunk,
                    text=chunk.text[start:end],
                    part=index,
                    start=chunk.start + start,
                )
            )
    return parts


def expand_context(
    hits: list[PolicyChunk], corpus: list[PolicyChunk]
) -> list[PolicyChunk]:
    """Append supporting sections after scoring the original ranked hits."""
    wanted = {
        (hit.plan_id, hit.version, topic)
        for hit in hits
        for topic in hit.related_topics
    }
    extra = [c for c in corpus if (c.plan_id, c.version, c.topic) in wanted]
    return list(dict.fromkeys(hits + extra))


def load_chunks(
    directory: Path | None = None,
    *,
    config: SplitConfig | None = DEFAULT_CONFIG,
    split_exclusions: bool = True,
) -> list[PolicyChunk]:
    if directory is None and config == DEFAULT_CONFIG and split_exclusions:
        return list(registry().chunks)
    sources = registry().sources if directory is None else signature(directory)
    return list(_snapshot(sources, config, split_exclusions))


@lru_cache(maxsize=8)
def _snapshot(signature, config, split_exclusions):
    chunks = [
        chunk
        for path, _ in signature
        for chunk in chunk_policy(
            path, config=config, split_exclusions=split_exclusions
        )
    ]
    for path, expected in signature:
        check(path, expected)
    return chunks


if __name__ == "__main__":
    chunks = load_chunks()
    for chunk in chunks:
        print(chunk.citation, chunk.heading)
    print(f"{len(chunks)} chunks")


def product_pattern(*, short=False):
    labels = {c.plan_name.casefold() for c in load_chunks()}
    if not registry().sources:
        from .documents import labels as document_labels

        labels = {name.casefold() for name in document_labels()}
        if not labels:
            return r"(?!)"
    if short:
        labels.update(
            alias.casefold()
            for alias, name in metadata()["aliases"].items()
            if name.casefold() in labels
        )
    return (
        "(?:"
        + "|".join(re.escape(label) for label in sorted(labels, key=len, reverse=True))
        + ")"
    )


def short_name(name):
    return next(
        (
            alias.casefold()
            for alias, full in metadata()["aliases"].items()
            if full.casefold() == name.casefold()
        ),
        name.casefold(),
    )
