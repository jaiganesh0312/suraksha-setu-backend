"""Bounded Bedrock cross-encoder over already validated public evidence."""

import logging
import math
import re

from app import aws

from .hybrid import Evidence, asks_definition, support

log = logging.getLogger(__name__)
WINDOW = 20
MAX_SCOPES = 3


def window(backend, scopes, limit):
    region = getattr(backend, "rerank_region", None)
    return (
        WINDOW
        if isinstance(region, str) and region and len(scopes) <= MAX_SCOPES
        else limit
    )


def order(region, question, candidates):
    response = aws.call(
        "bedrock-agent-runtime",
        "rerank",
        region=region,
        queries=[{"type": "TEXT", "textQuery": {"text": question}}],
        sources=[
            {
                "type": "INLINE",
                "inlineDocumentSource": {
                    "type": "TEXT",
                    "textDocument": {"text": f"{c.heading}\n{c.text}"[:4000]},
                },
            }
            for c in candidates
        ],
        rerankingConfiguration={
            "type": "BEDROCK_RERANKING_MODEL",
            "bedrockRerankingConfiguration": {
                "modelConfiguration": {
                    "modelArn": f"arn:aws:bedrock:{region}::foundation-model/amazon.rerank-v1:0"
                },
                "numberOfResults": len(candidates),
            },
        },
    )
    rows = response["results"]
    indices = [row["index"] for row in rows]
    if (
        any(type(i) is not int for i in indices)
        or sorted(indices) != list(range(len(candidates)))
        or any(not math.isfinite(row["relevanceScore"]) for row in rows)
    ):
        raise ValueError("Invalid reranking results")
    return tuple(candidates[i] for i in indices)


def prefer_rule(question, ranked):
    """For coverage, promote a matching operative clause without losing the definition."""
    if not ranked or not ranked[0].is_definition or asks_definition(question):
        return ranked
    first = ranked[0]

    def title(chunk):
        # Keep modifiers, numbers and negation. Only tolerate punctuation and plurals.
        return tuple(
            word.removesuffix("s")
            for word in re.findall(r"\w+", chunk.heading.casefold())
        )

    subject = title(first)
    for i, clause in enumerate(ranked[1:], 1):
        if (
            subject
            and not clause.is_definition
            and (clause.plan_id, clause.version, clause.source)
            == (first.plan_id, first.version, first.source)
            and title(clause) == subject
        ):
            return (clause, *ranked[:i], *ranked[i + 1 :])
    return ranked


def rerank(backend, question, groups, corpora, limit):
    """Use only after redaction. Never mix plans or accept model-authored text."""
    region = getattr(backend, "rerank_region", None)
    if not isinstance(region, str) or not region or len(groups) > MAX_SCOPES:
        return groups
    for scope, group in groups.items():
        if any(
            (c.plan_id, c.version) != scope or c not in corpora[scope]
            for c in group.ranked + group.supporting
        ):
            raise ValueError("Unverified reranking candidate")
    original = {scope: group.ranked[:WINDOW] for scope, group in groups.items()}
    ranked = original.copy()
    try:
        for scope, candidates in original.items():
            if len(candidates) > 1:
                with backend.trace.stage("rerank"):
                    ranked[scope] = prefer_rule(
                        question, order(region, question, candidates)
                    )
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        # Do not spend further calls or mix scoring methods across a comparison.
        log.warning("Reranker fallback (%s)", type(exc).__name__)
        backend.trace.fallback = "rerank"
        ranked = original
    result = {}
    for scope, candidates in ranked.items():
        primary = candidates[:limit]
        result[scope] = Evidence(primary, support(question, primary, corpora[scope]))
    return result
