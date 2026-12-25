"""Deterministic answers for standalone premium questions only."""

import re

from app.db.payments import history_for, summaries_for

HISTORY = re.compile(
    r"(?:show|list|display)(?: me)? (?:my )?(?:payment history|payments|premium payments)"
)
SUMMARY = re.compile(
    r"how many (?:of my )?(?:premium )?instalments (?:have i paid|i have paid|did i pay|are (?:still )?(?:remaining|left|paid|due|pending)|remain)"
    r"|how (?:many (?:more )?instalments (?:do i have|are there) (?:remaining|left)|much (?:do i (?:need to pay|owe)|is (?:due|outstanding|left)|have i paid|should i pay))"
    r"|what(?: is|'s) (?:the |my )?(?:amount (?:need |needed )?to be paid|amount i need to pay|outstanding (?:premium|balance)|next (?:instalment|payment)|amount due|remaining balance)"
    r"|when is my next (?:payment|instalment)(?: due)?"
    r"|how much (?:of my |of the )?premium is (?:remaining|left|due|outstanding)"
    r"|have i missed any payments"
)
PRIVATE = re.compile(
    r"\b(?:install?ments?|payment history|outstanding balance|my payments|premium due)\b",
    re.IGNORECASE,
)


def intent(text):
    q = text.casefold().rstrip("?.! ").replace("installment", "instalment")
    if HISTORY.fullmatch(q):
        return "history"
    if SUMMARY.fullmatch(q):
        return "summary"
    return None


def answer(conn, owner, kind):
    if kind == "history":
        rows = history_for(conn, owner)
        return (
            "\n".join(
                f"{r['policy_id']} · {r['paid_on'] or 'No settlement date'} · INR {r['amount']:,} · {r['status']}"
                for r in rows
            )
            or "No payment transactions were found for your account."
        )
    answers = []
    for s in summaries_for(conn, owner):
        text = (
            f"{s['policy_id']} · {s['frequency'].replace('_', '-')} premium as of {s['as_of']}. "
            f"You’ve paid {s['paid_installments']} of {s['total_installments']} installments in full. "
            f"{s['remaining_installments']} remaining. Total paid INR {s['total_paid']:,}. "
            f"Due now INR {s['due_now']:,} (including INR {s['overdue']:,} overdue). "
            f"Total outstanding INR {s['outstanding']:,}."
        )
        for item in s["installments"]:
            if item["status"] == "partial":
                text += (
                    f" Installment {item['number']} is partially paid."
                    f" You paid INR {item['paid']:,} of INR {item['amount']:,},"
                    f" leaving INR {item['balance']:,}."
                )
        if s["next_due_date"]:
            text += (
                f" Next installment INR {s['next_amount']:,} due {s['next_due_date']}."
            )
        answers.append(text)
    return "\n".join(answers) or "No policy was found for your account."


# Public product terms are separate from an account's balance or due dates.
_OPTIONS = (
    r"(?:instalments?|monthly|quarterly|half[- ]yearly|annually|annual payments?)"
)
_PUBLIC_TERMS = re.compile(
    rf"(?:can i|may i|can we) pay(?: (?:the |my )?(?:annual )?premium)?(?: in| by)? {_OPTIONS}"
    r"|(?:are instalments|is (?:an? )?instalment option) (?:available|allowed|possible)"
    r"|do i have (?:an? |the )?instalments? options?"
    rf"|(?:is there|are there|do you (?:have|offer)|does (?:it|the plan) (?:support|offer|allow|have)) (?:an? |the )?{_OPTIONS}(?: premium)?(?: payments?| options?| plans?)?"
    r"|(?:what|which) (?:are the )?(?:premium )?(?:payment|instalment) (?:options|frequencies)(?: are available)?"
    r"|(?:what happens if i miss|is there a grace period for|what is the grace period for) (?:an? )?(?:missed )?(?:monthly |quarterly |half[- ]yearly |annual )?(?:premium payment|payment|instalment)"
    r"|(?:what is|what's) the grace period"
    r"|(?:can|when can) i change (?:the |my )?(?:premium )?payment frequency"
    r"|(?:are there|is there) (?:any |an? )?(?:additional |extra )?(?:fees?|charges?) for (?:paying in instalments|instalments|monthly payments|quarterly payments|half[- ]yearly payments)"
)


def public_terms(text):
    q = text.casefold().rstrip("?.! ").replace("installment", "instalment")
    q = re.sub(r"\bsetu (?:basic|family|senior)\b(?: plan)?", "the plan", q)
    q = re.sub(
        r"^(?:i want to buy |i'm interested in |i am interested in )?the plan[.,:!?] +",
        "",
        q,
    )
    q = q.replace("pay for the plan ", "pay ")
    q = re.sub(r" (?:on|in|for|under|with) the plan$", "", q)
    return bool(_PUBLIC_TERMS.fullmatch(q))
