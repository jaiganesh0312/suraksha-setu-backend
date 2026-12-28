"""Request-local agent handlers. Never pass account records into model prompts."""

import re
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

from app.agents.routing import split_request
from app.api import payment_chat
from app.mcp_server import server
from app.rag.resolver import ClarificationRequired

# Limit simultaneous blocking operations across requests. Each tool owns a connection.
_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="chat-read")
TOOLS = {
    "claims": "get_claim_status",
    "my_policy": "get_policy",
    "summary": "get_payment_summary",
    "history": "get_payment_history",
    "ticket_status": "get_ticket_status",
}
LABELS = {
    "claims": "Claim status",
    "my_policy": "My policy",
    "summary": "Premium balance",
    "history": "Payment history",
    "ticket_status": "Support tickets",
    "policy": "Policy wording",
    "compare_plans": "Plan comparison",
    "lowest_premium": "Lowest premium",
    "owned_coverage": "My coverage",
    "unsupported": "Coverage",
    "ticket": "Support",
    "clarify": "More details",
    "advisor": "Plan advice",
}


def read(owner, name):
    if not owner:
        raise ValueError("Missing verified owner")
    return server.invoke_tool(owner, name, {})


def account_answer(owner, intent, question=""):
    result = read(owner, TOOLS[intent])
    if intent in ("summary", "history"):
        return payment_chat.answer(result, intent, question)
    if intent == "ticket_status":
        return (
            "\n".join(
                f"{t['id']} · {t['topic'] or 'Support'} · {t['status']}"
                for t in result["tickets"]
            )
            or "No support tickets were found for your account."
        )
    if intent == "my_policy":
        return (
            "\n".join(
                f"{p['plan_name']} · {p['id']} · {p['status']} · {p['start_date']} to {p['end_date']}. "
                f"Sum insured INR {p['sum_insured']:,}. Annual premium INR {p['premium']:,}."
                for p in result["policies"]
            )
            or "No policy was found for your account."
        )
    claims = result["claims"]
    if re.search(r"\bpending claims\b", question, re.IGNORECASE):
        claims = [c for c in claims if c["status"] in ("submitted", "under_review")]
        if not claims:
            return "No claims are awaiting review or a decision."
    if payment_chat.normalized(question).startswith("how many"):
        qualifier = "pending " if "pending" in question.casefold() else ""
        return (
            f"You have {len(claims)} {qualifier}claim{'s' if len(claims) != 1 else ''}."
        )
    return (
        "\n".join(
            f"{c['id']} · {c['status'].replace('_', ' ')} · admitted {c['admitted_on']}. "
            f"Billed INR {c['billed']:,}."
            + (
                f" Approved amount INR {c['approved']:,}."
                if c["approved"] is not None
                else ""
            )
            + (f" {c['note']}" if c["note"] else "")
            for c in claims
        )
        or "No claims were found for your account."
    )


def owned_question(owner, text, catalog, resolve=None):
    """Bind 'my policy' to a single active product with a known wording version."""
    policies = read(owner, "get_policy")["policies"]
    active = [p for p in policies if p["status"] == "active"]
    if len(active) != 1:
        raise ClarificationRequired(
            "I need one verified active policy to check coverage. Please select a policy or name a public plan."
        )
    p = active[0]
    scope = (p["plan_id"], p["wording_version"])
    if resolve and p["plan_name"] not in catalog:
        version = resolve(p["plan_id"], p["plan_name"])
        if version:
            catalog = {**catalog, p["plan_name"]: (p["plan_id"], version)}
    if catalog.get(p["plan_name"]) != scope:
        raise ClarificationRequired(
            "I can’t verify the wording version for your policy."
        )
    question, n = re.subn(
        r"\bmy (?:current )?(?:policy|plan|coverage)\b",
        p["plan_name"],
        text,
        flags=re.IGNORECASE,
    )
    if not n:
        # Hosted intent classification can resolve an indirect or misspelled
        # reference. Bind only the verified active plan, never a model-supplied ID.
        if any(name.casefold() in text.casefold() for name in catalog) or re.search(
            r"\b(?:old|previous|prior|expired|former|historical)\b",
            text,
            re.IGNORECASE,
        ):
            raise ClarificationRequired("Please select a verified policy.")
        question = f"{p['plan_name']}: {text}"
    return question, scope


def dispatch(plan, text, handler):
    """Run independent branches in parallel but merge in stable intent order."""
    if not plan.login and len(plan.ready) == 1:
        return [handler(plan.ready[0], text)]
    parts = split_request(text)
    jobs = []
    for intent in plan.ready:
        question = " ".join(part for label, part in parts if label == intent)
        jobs.append(_POOL.submit(copy_context().run, handler, intent, question))
    return [job.result() for job in jobs]
