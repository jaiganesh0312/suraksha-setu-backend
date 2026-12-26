"""Deterministic answers for standalone premium questions only."""

import re

HISTORY = re.compile(
    r"(?:show|list|display)(?: me)? (?:my )?(?:payment history|payments|premium payments)"
)
_LAST = r"(?:my |the )?(?:last|latest|previous|most recent) (?:premium )?(?:instalment|payment)"
LAST_PAYMENT = re.compile(
    rf"(?:when|how much) did i (?:pay(?: for)?|make) {_LAST}"
    r"|when (?:did i last pay|was the last time i paid)(?: (?:an |my )?(?:instalment|premium))?"
    r"|when did i last make a payment"
    rf"|when was {_LAST}(?: paid| made)?"
    rf"|(?:what was|what is|what's) (?:the date of )?{_LAST}(?: date)?"
    rf"|show(?: me)? {_LAST}"
)
# Keep deadline questions distinct from public installment options and grace periods.
_NEXT = r"(?:(?:my|the) )?next (?:(?:premium )?(?:instalment|payment)|premium)"
NEXT_DUE = re.compile(
    rf"(?:by )?when (?:should i|must i|do i (?:need|have) to) (?:pay|make) {_NEXT}"
    rf"|when is {_NEXT}(?: due)?"
    rf"|when will {_NEXT} be due"
    rf"|(?:by )?when (?:should|must) {_NEXT} be paid"
    rf"|(?:what is|what's|when is) (?:the |my )?(?:due date|deadline) (?:for|of) {_NEXT}"
    rf"|(?:what is|what's) {_NEXT} due date"
    rf"|{_NEXT} (?:due date|deadline)"
)
SUMMARY = re.compile(
    r"how many (?:of my )?(?:premium )?instalments (?:have i paid|i have paid|did i pay|are (?:still )?(?:remaining|left|paid|due|pending)|remain)"
    r"|how (?:many (?:more )?instalments (?:do i have|are there) (?:remaining|left)|much (?:do i (?:need to pay|owe)|is (?:due|outstanding|left)|have i paid|should i pay))"
    r"|what(?: is|'s) (?:the |my )?(?:amount (?:need |needed )?to be paid|amount i need to pay|outstanding (?:premium|balance)|next (?:instalment|payment)|amount due|remaining balance)"
    r"|how much (?:of my |of the )?premium is (?:remaining|left|due|outstanding)"
    r"|have i missed any payments"
)
PRIVATE = re.compile(
    r"\b(?:install?ments?|payment history|outstanding balance|my payments|premium due)\b",
    re.IGNORECASE,
)


def normalized(text):
    return (
        text.casefold()
        .replace("’", "'")
        .rstrip("?.! ")
        .replace("installment", "instalment")
    )


def intent(text):
    q = normalized(text)
    if HISTORY.fullmatch(q) or LAST_PAYMENT.fullmatch(q):
        return "history"
    if NEXT_DUE.fullmatch(q) or SUMMARY.fullmatch(q):
        return "summary"
    return None


def deadline(summary):
    lines = []
    overdue = summary["overdue"]
    today = summary["due_now"] - overdue
    if overdue:
        lines.append(f"₹{overdue:,} is overdue.")
    if today:
        lines.append(f"₹{today:,} is due today ({summary['as_of']:%d %b %Y}).")
    if summary["next_due_date"]:
        lines.append(
            f"Your next installment of ₹{summary['next_amount']:,} is due on "
            f"{summary['next_due_date']:%d %b %Y}."
        )
    return (
        " ".join(lines) or "All installments are paid. No further payment is scheduled."
    )


def last_payment(rows):
    paid = [r for r in rows if r["status"] == "paid"]
    if not paid:
        return "No successful installment payments were found for your account."
    # Receipts record a day, so there is no reliable order within that day.
    latest = max(r["paid_on"] for r in paid)
    return "\n".join(
        f"You paid ₹{r['amount']:,} on {latest:%d %b %Y} toward installment {r['installment_no']}."
        for r in paid
        if r["paid_on"] == latest
    )


def answer(data, kind, question=""):
    if kind == "history":
        rows = data["payments"]
        if LAST_PAYMENT.fullmatch(normalized(question)):
            return last_payment(rows)
        return (
            "\n".join(
                f"{r['policy_id']} · {r['paid_on'] or 'No settlement date'} · INR {r['amount']:,} · {r['status']}"
                for r in rows
            )
            or "No payment transactions were found for your account."
        )
    if NEXT_DUE.fullmatch(normalized(question)):
        summaries = data["summaries"]
        if len(summaries) == 1:
            return deadline(summaries[0])
        return (
            "\n".join(f"{s['policy_id']} · {deadline(s)}" for s in summaries)
            or "No policy was found for your account."
        )
    answers = []
    for s in data["summaries"]:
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
