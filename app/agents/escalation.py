"""Recognize explicit support requests without storing the customer's message."""

import re

from app.mcp_server import server
from app.rag.chunk import product_pattern

_REQUEST = re.compile(
    r"(?:please )?(?:(?:can|could|would) you (?:please )?)?"
    r"(?:raise|open|create|file) (?:a |one )?(?:support )?ticket"
    r"(?: for me)?(?: (?:for|about|regarding) (?:my |a |the )?"
    r"(?P<topic>claim|policy|payment|premium|instal{1,2}ment))?(?: please)?",
    re.IGNORECASE,
)


def help_pattern():
    return re.compile(
        r"how (?:do i|can i|to) (?:(?:raise|file|open|create) a (?:support )?ticket|contact (?:customer )?support)"
        rf"(?: (?:for|under|with) {product_pattern()})?",
        re.IGNORECASE,
    )


def instructions(text: str) -> bool:
    return bool(help_pattern().fullmatch(text.rstrip("?.! ")))


def requested_topic(text: str) -> str | None:
    match = _REQUEST.fullmatch(text.rstrip("?.! "))
    if not match:
        return None
    topic = (match["topic"] or "other").casefold()
    return "payment" if topic in {"premium", "installment", "instalment"} else topic


def submit(owner: str, text: str):
    """Only the validated topic reaches the tool. Never accept a supplied owner ID."""
    topic = requested_topic(text)
    if not owner or not topic:
        raise ValueError("A verified owner and explicit request are required")
    return server.invoke_tool(owner, "create_ticket", {"topic": topic})["ticket"]
