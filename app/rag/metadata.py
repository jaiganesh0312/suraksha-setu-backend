"""Validated public source descriptors. No arbitrary file paths or executable rules."""

import re
from collections import Counter
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .chunk import PolicyChunk
from .revisions import fingerprint, manifest


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    plan_id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,47}$")
    plan_name: str = Field(min_length=2, max_length=100)
    version: str = Field(pattern=r"^[\w.-]{1,32}$")
    layout: Literal["columns", "flow", "reading_order"] = "columns"
    row_subjects: dict[str, str] = Field(default_factory=dict)
    row_label_column: str | None = Field(default=None, min_length=1)
    wrap_last_column: bool = False
    table_headers: list[list[str]] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    headings: dict[str, str] = Field(
        default_factory=dict, description="Exact heading text to public section ID"
    )
    variants: dict[str, list[str]] = Field(
        default_factory=dict, description="Section ID to applicable named variants"
    )
    search_phrases: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Section ID to local search phrases, excluded from evidence",
    )
    topics: dict[str, str] = Field(
        default_factory=dict, description="Section ID to semantic topic"
    )
    related: dict[str, list[str]] = Field(default_factory=dict)
    skip_pages: set[int] = Field(default_factory=set)
    ignore_lines: set[str] = Field(default_factory=set)

    @field_validator("search_phrases", "variants")
    @classmethod
    def valid_phrases(cls, values):
        for phrases in values.values():
            if not phrases or any(
                not re.search("[a-zA-Z]", p) or len(p) > 100 for p in phrases
            ):
                raise ValueError("Expected short, nonempty search phrases")
        return values

    @field_validator("table_headers")
    @classmethod
    def valid_columns(cls, rows):
        if any(
            len(row) < 2 or len(set(row)) != len(row) or any(not label for label in row)
            for row in rows
        ):
            raise ValueError("Each table needs at least two distinct column labels")
        return rows

    @field_validator("aliases")
    @classmethod
    def nonempty(cls, values):
        if any(len(x) < 2 or len(x) > 100 for x in values):
            raise ValueError("Invalid product alias")
        return values

    @field_validator("headings")
    @classmethod
    def unique(cls, values):
        if len(set(values.values())) != len(values) or any(
            not v for v in values.values()
        ):
            raise ValueError("Use unique nonempty section IDs")
        return values


@lru_cache(maxsize=128)
def _read(path, signature):
    source = Source.model_validate_json(path.read_bytes())
    if fingerprint(path) != signature:
        raise OSError("Manifest changed during parsing")
    return source


def descriptor(path):
    sidecar = manifest(path)
    if not sidecar.is_file():
        return None
    return _read(sidecar, fingerprint(sidecar))


def parse(source, path, raw):
    """Preserve whole numbered clauses. Unnumbered text uses explicit headings or page references."""
    counts = Counter()
    section = heading = ""
    body = []
    seen = set()
    columns = None

    def emit():
        if body:
            counts[section] += 1
            yield PolicyChunk(
                source.plan_id,
                source.plan_name,
                source.version,
                section,
                heading,
                "\n".join(body),
                path.name,
                counts[section],
                row_label=(
                    body[0].splitlines()[-1].partition(" | ")[0]
                    if columns and columns[0] == source.row_label_column
                    else ""
                ),
                row_subject=source.row_subjects.get(section, ""),
                topic_override=source.topics.get(section),
                variants=tuple(source.variants.get(section, ())),
                search_phrases=tuple(source.search_phrases.get(section, ())),
                links=tuple(source.related.get(source.topics.get(section), ())),
            )
            body.clear()

    for page, content in enumerate(raw.split("\f"), 1):
        if page in source.skip_pages:
            continue
        if not section or section.startswith("page-"):
            yield from emit()
            section, heading = f"page-{page}", f"Page {page}"
        last_column = None
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line or line in source.ignore_lines:
                continue
            fields = re.split(r"\s{2,}|\s*\|\s*", line.strip("| "))
            if fields in source.table_headers:
                yield from emit()
                last_column = None
                columns = fields
                continue
            title = line.lstrip("#").strip()
            number = source.headings.get(title)
            if number:
                seen.add(title)
            elif not source.headings and not columns:
                match = re.fullmatch(
                    r"(?:Section +)?(\d+(?:\.\d+)*)[.):]? +([^\d].*)",
                    title,
                    re.IGNORECASE,
                )
                if match:
                    number, title = match.groups()
                elif line.startswith("#"):
                    number = title
            if columns and not number:
                if (
                    source.wrap_last_column
                    and source.layout == "columns"
                    and len(fields) == 1
                    and last_column is not None
                    and last_column > 0
                    and len(raw_line) - len(raw_line.lstrip()) == last_column
                    and "|" not in line
                    and body
                ):
                    body[-1] += " " + line
                    continue
                if len(fields) != len(columns) or not all(fields):
                    raise ValueError(f"Review wrapped table cells on page {page}")
                yield from emit()
                last_column = raw_line.rfind(fields[-1]) if "|" not in line else None
                body.append(" | ".join(columns) + "\n" + " | ".join(fields))
                continue
            if number:
                yield from emit()
                columns = None
                section, heading = number, title
            else:
                body.append(line)
    yield from emit()
    if (
        source.row_subjects.keys() - counts.keys()
        or source.variants.keys() - counts.keys()
        or source.search_phrases.keys() - counts.keys()
        or source.topics.keys() - counts.keys()
        or source.related.keys() - set(source.topics.values())
        or any(
            t not in source.topics.values()
            for topics in source.related.values()
            for t in topics
        )
    ):
        raise ValueError("Unknown section or related topic in metadata")
    if not counts or source.headings.keys() - seen:
        raise ValueError(f"{path.name}: missing wording or configured headings")
