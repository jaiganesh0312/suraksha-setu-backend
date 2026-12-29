"""Public child index. Parent text stays in the revision-checked document store."""

import argparse
import hashlib
import time
from collections import Counter, defaultdict
from contextvars import copy_context
from dataclasses import dataclass, replace
from functools import lru_cache
from string import punctuation

from app.aws import ServiceUnavailable, check_connected
from app.db import policies
from app.resources import workers

from . import documents, embed, rerank
from .chunk import PolicyChunk


@dataclass(frozen=True)
class Child:
    chunk: PolicyChunk
    parent_heading: str
    chunk_type: str

    @property
    def embedding_text(self):
        c = self.chunk
        summary = f"{c.plan_name} §{c.section} {self.parent_heading}: {c.heading}"
        if self.chunk_type == "table":
            lines = c.text.splitlines()
            pos = next(i for i, line in enumerate(lines) if " | " in line)
            notes, header, row = lines[:pos], lines[pos], "\n".join(lines[pos + 1 :])
            return (
                f"{summary} lists {row.split('|')[0].strip()} by {header}.\n"
                + "\n".join(
                    [*notes, header, " | ".join(["---"] * len(header.split("|"))), row]
                )
            )
        return summary + "\n" + c.text

    @property
    def citation(self):
        return self.chunk.citation

    @property
    def heading(self):
        return self.parent_heading

    @property
    def text(self):
        return self.embedding_text


def words(text):
    return tuple(w.strip(punctuation) for w in text.casefold().split())


def key_index(children):
    """Public left-column phrases and their child IDs. Never index a query."""
    postings = defaultdict(set)
    for index, child in enumerate(children):
        if child.chunk_type != "table":
            continue
        rows = (line for line in child.chunk.text.splitlines() if " | " in line)
        next(rows, None)  # table header
        for row in rows:
            key = words(row.partition(" | ")[0])
            if key and any(any(ch.isalpha() for ch in word) for word in key):
                postings[key].add(index)
    return postings


def ranked_children(ranked, exact, limit=10):
    """Keep the strongest keyed row and prevent one section crowding out others."""
    ranked = list(ranked)
    best = next((c for c in ranked if c in exact), None)
    if best:
        ranked.remove(best)
        ranked.insert(0, best)
    seen = Counter()
    head = []
    for child in ranked:
        key = (child.chunk.plan_id, child.chunk.section.partition(".")[0])
        if seen[key] < 2:
            head.append(child)
            seen[key] += 1
        if len(head) == min(limit, 5):
            break
    # Restore rerank order for the remaining slots, including other table rows.
    selected = set(head)
    return (head + [c for c in ranked if c not in selected])[:limit]


def focus_tables(hits, local_message):
    """Refine numeric matrix lookups locally, after hosted ranking.

    Only swap candidates within a plan and section. A masked numeric coordinate
    is never copied into the query or the focused evidence for the generator.
    """
    tokens = words(local_message)

    def mentions(label):
        phrase = words(label)
        return any(tokens[i : i + len(phrase)] == phrase for i in range(len(tokens)))

    slots = defaultdict(list)
    matches = defaultdict(list)
    for pos, hit in enumerate(hits):
        if hit.chunk_type != "table":
            continue
        c = hit.chunk
        scope = (c.plan_id, c.version, c.section)
        slots[scope].append(pos)
        lines = c.text.splitlines()
        start = next((i for i, line in enumerate(lines) if " | " in line), None)
        if start is None:
            continue
        headers = lines[start].split(" | ")
        columns = [i for i, h in enumerate(headers[1:], 1) if mentions(h)]
        if len(columns) != 1:
            continue
        column = columns[0]
        for line in lines[start + 1 :]:
            row = line.split(" | ")
            if len(row) != len(headers) or not row[0].isdecimal():
                continue
            if mentions(headers[0] + " " + row[0]):
                context = lines[:start]
                if context and not mentions(context[-1]):
                    continue
                focused = "\n".join(
                    [
                        *context,
                        headers[0] + " | " + headers[column],
                        "[REDACTED] | " + row[column],
                    ]
                )
                matches[scope].append((pos, focused))
    ordered = list(hits)
    evidence = {}
    for scope, choices in matches.items():
        if len(choices) != 1:
            continue
        pos, text = choices[0]
        first = slots[scope][0]
        ordered[pos], ordered[first] = ordered[first], ordered[pos]
        evidence[scope] = replace(hits[pos].chunk, text=text)
    return ordered, evidence


class Corpus:
    def __init__(self, indices):
        self.children = []
        self.sections = defaultdict(list)
        self.catalog = {}
        for index in indices:
            headings = {c.section: c.heading for c in index.chunks}
            counts = Counter(c.section for c in index.chunks)
            for c in index.chunks:
                self.catalog[c.plan_id] = (c.plan_name, c.version)
                self.sections[c.plan_id, c.section].append(c)
                parent = headings.get(c.section.split(".")[0], c.heading)
                kind = (
                    "table"
                    if " | " in c.text and "\n" in c.text
                    else "definition"
                    if c.is_definition
                    else "exclusion"
                    if "exclusion" in parent.lower()
                    else "prose"
                )
                if kind == "table" and counts[c.section] > 18 and self.children:
                    prev = self.children[-1]
                    prefix, _, row = c.text.rpartition("\n")
                    if (
                        prev.chunk.plan_id == c.plan_id
                        and prev.chunk.section == c.section
                        and prev.chunk.page_number == c.page_number
                        and prev.chunk.text.startswith(prefix + "\n")
                        and len(prev.chunk.text) + len(row) < 1350
                    ):
                        self.children[-1] = replace(
                            prev,
                            chunk=replace(
                                prev.chunk, text=prev.chunk.text + "\n" + row
                            ),
                        )
                        continue
                for start in range(0, len(c.text), 900) if kind != "table" else [0]:
                    self.children.append(
                        Child(
                            replace(c, text=c.text[start : start + 1000])
                            if kind != "table"
                            else c,
                            parent,
                            kind,
                        )
                    )
        if not self.children:
            raise ValueError("Empty catalog")
        self.keys = key_index(self.children)
        self.max_words = max(map(len, self.keys), default=0)
        self.revision = hashlib.sha256(
            repr([(x.chunk.version, x.embedding_text) for x in self.children]).encode()
        ).hexdigest()

    def exact_rows(self, query, plans):
        tokens = words(query)
        # Longest full key first. Shared names cannot pin an arbitrary result.
        for size in range(min(self.max_words, len(tokens)), 0, -1):
            matches = set()
            for start in range(len(tokens) - size + 1):
                ids = self.keys.get(tokens[start : start + size], ())
                scoped = [i for i in ids if self.children[i].chunk.plan_id in plans]
                if len(scoped) == 1:
                    matches.update(scoped)
            if matches:
                return sorted(matches)
        return []

    def expand(self, hits, focused=None):
        result = {}
        for hit in hits:
            c = hit.chunk
            for section in dict.fromkeys(
                [c.section, c.section.split(".")[0], *c.links]
            ):
                group = self.sections.get((c.plan_id, section), [])
                if not group:
                    continue
                # A large annexure is a collection of row rules with repeated headers.
                if (
                    len(group) > 40
                    and hit.chunk_type == "table"
                    and section == c.section
                ):
                    group = [c]
                if focused and (cell := focused.get((c.plan_id, c.version, section))):
                    group = [cell]
                result.update(dict.fromkeys(group))
        text = " ".join(c.text + " " + c.heading for c in result).casefold()
        plans = {c.plan_id for c in result}
        for (plan, section), group in self.sections.items():
            if plan in plans and (
                "exclusion"
                in self.sections.get((plan, section.split(".")[0]), group)[
                    0
                ].heading.casefold()
                or (group[0].is_definition and group[0].heading.casefold() in text)
            ):
                result.update(dict.fromkeys(group))
        return list(result)


@lru_cache(maxsize=2)
def snapshot(indices):
    return Corpus(indices)


def corpus():
    return snapshot(tuple(documents.index(p) for p in documents.catalog().values()))


def publish(data):
    rows = policies.cached_rows(data.children)
    with policies.connect() as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute("""CREATE TABLE IF NOT EXISTS policy_children (
            id integer PRIMARY KEY, revision text, plan_id text, plan_name text, version text,
            section_number text, parent_heading text, page_number integer, chunk_type text,
            content text, embedding vector(1024),
            terms tsvector GENERATED ALWAYS AS (to_tsvector('english',content)) STORED)""")
        conn.execute("TRUNCATE policy_children")
        with conn.cursor().copy(
            "COPY policy_children(id,revision,plan_id,plan_name,version,section_number,parent_heading,page_number,chunk_type,content,embedding) FROM STDIN"
        ) as copy:
            for i, (child, _, vector) in enumerate(rows):
                c = child.chunk
                copy.write_row(
                    (
                        i,
                        data.revision,
                        c.plan_id,
                        c.plan_name,
                        c.version,
                        c.section,
                        child.parent_heading,
                        c.page_number,
                        child.chunk_type,
                        child.embedding_text,
                        str(vector),
                    )
                )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS child_dense ON policy_children USING hnsw (embedding vector_cosine_ops)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS child_terms ON policy_children USING gin (terms)"
        )
        conn.execute("ANALYZE policy_children")


FILTER = "revision=%s AND plan_id=ANY(%s) AND (%s OR chunk_type <> 'table')"


def search(data, query, ids, tables, compare, region):
    if not region or not set(ids) <= data.catalog.keys():
        raise ValueError("Invalid search configuration")
    vector = embed.invoke(query)
    embed.validate(vector)

    def scope(plans):
        check_connected()
        params = (data.revision, plans, tables)
        with policies.connect() as conn:
            conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
            conn.execute("SET LOCAL hnsw.ef_search = 200")
            dense = conn.execute(
                f"SELECT id FROM policy_children WHERE {FILTER} ORDER BY embedding <=> %s::vector LIMIT 40",
                (*params, str(vector["embedding"])),
            ).fetchall()
            lexical = conn.execute(
                f"""WITH q AS (SELECT to_tsquery('english',
                string_agg(quote_literal(word),' | ')) AS query FROM unnest(tsvector_to_array(to_tsvector('english',%s))) word)
                SELECT id FROM policy_children,q WHERE {FILTER} AND terms @@ query
                ORDER BY ts_rank_cd(terms,query) DESC,id LIMIT 40""",
                (query, *params),
            ).fetchall()
        if not dense:
            raise ValueError("Missing or stale policy index")
        scores = defaultdict(float)
        for ranking in (dense, lexical):
            for rank, (i,) in enumerate(ranking, 1):
                scores[i] += 1 / (60 + rank)
        exact_ids = data.exact_rows(query, plans) if tables else []
        for i in exact_ids:
            scores[i] += 1 / 30
        exact = {data.children[i] for i in exact_ids}
        candidates = [
            data.children[i] for i in sorted(scores, key=scores.get, reverse=True)[:40]
        ]
        return candidates, exact

    def order(candidates):
        for delay in (5, 15, 30, 0):
            try:
                check_connected()
                return rerank.order(region, query, candidates)
            except ServiceUnavailable as exc:
                if not exc.throttled or not delay:
                    raise
                time.sleep(delay)

    plans = list(ids or data.catalog)
    pool = workers("policy-search", 6)
    scopes = [[p] for p in plans] if compare else [plans]
    jobs = [pool.submit(copy_context().run, scope, group) for group in scopes]
    pools = [job.result() for job in jobs]
    # Bound a single rerank request and reserve an equal share for every plan.
    width = min(40, 100 // len(pools))
    ranked = order([c for candidates, _ in pools for c in candidates[:width]])
    if not compare:
        return ranked_children(ranked, pools[0][1])
    return [
        child
        for plan, (_, exact) in zip(plans, pools, strict=True)
        for child in ranked_children(
            [c for c in ranked if c.chunk.plan_id == plan], exact
        )
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-calls", type=int, default=0)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    data = corpus()
    print(len(data.catalog), "plans")
    for attempt in range(100):
        try:
            embed.build(data.children, limit=args.max_calls)
            break
        except ServiceUnavailable as exc:
            if not exc.throttled or attempt == 99:
                raise
            time.sleep(30)
    if args.publish:
        publish(data)
