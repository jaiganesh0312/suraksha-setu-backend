"""Split the generated policy Markdown without separating clauses from exceptions."""

import re
from dataclasses import dataclass, replace
from pathlib import Path

from .split import SplitConfig

DEFAULT_CONFIG = SplitConfig()
POLICIES = Path(__file__).resolve().parents[2] / "data" / "policies"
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

    @property
    def related_sections(self) -> tuple[str, ...]:
        if self.section == "4.1":
            return ("3", "5", "6", "7")
        if self.section in {"4.2", "4.3", "4.4", "4.5"}:
            return ("5", "6", "7")
        return ()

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
            chunk, text=body, part=i + 1, start=item.end(), clause_id=f"7.{i + 1}"
        )


def chunk_policy(
    path: Path,
    *,
    config: SplitConfig | None = DEFAULT_CONFIG,
    split_exclusions: bool = False,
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
            for part in (exclusions(c) if c.section == "7" else [c])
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
        (hit.plan_id, hit.version, section)
        for hit in hits
        for section in hit.related_sections
    }
    extra = [c for c in corpus if (c.plan_id, c.version, c.section) in wanted]
    return list(dict.fromkeys(hits + extra))


def load_chunks(
    directory: Path = POLICIES,
    *,
    config: SplitConfig | None = DEFAULT_CONFIG,
    split_exclusions: bool = False,
) -> list[PolicyChunk]:
    paths = sorted(directory.glob("*.md"))
    if not paths:
        raise ValueError(f"No policy files in {directory}")
    return [
        chunk
        for path in paths
        for chunk in chunk_policy(
            path, config=config, split_exclusions=split_exclusions
        )
    ]


if __name__ == "__main__":
    chunks = load_chunks()
    for chunk in chunks:
        print(chunk.citation, chunk.heading)
    print(f"{len(chunks)} chunks")
