"""Split the generated policy Markdown without separating clauses from exceptions."""

import re
from dataclasses import dataclass
from pathlib import Path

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

    @property
    def citation(self) -> str:
        return f"{self.plan_name} v{self.version} §{self.section}"

    @property
    def embedding_text(self) -> str:
        return f"{self.plan_id} | {self.citation} | {self.heading}\n{self.text}"


def chunk_policy(path: Path) -> list[PolicyChunk]:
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
    return chunks


def load_chunks(directory: Path = POLICIES) -> list[PolicyChunk]:
    paths = sorted(directory.glob("*.md"))
    if not paths:
        raise ValueError(f"No policy files in {directory}")
    return [chunk for path in paths for chunk in chunk_policy(path)]


if __name__ == "__main__":
    chunks = load_chunks()
    for chunk in chunks:
        print(chunk.citation, chunk.heading)
    print(f"{len(chunks)} chunks")
