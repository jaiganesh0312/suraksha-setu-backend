"""Deterministic answers for standalone premium questions only."""

import re

from app.rag.chunk import product_pattern

_SHOW = r"(?:show|list|display|view|get|check|tell)(?: me)?"
_WHAT = r"(?:what is|what's)"
_BILL = r"(?:(?:premium )?(?:instalment|payment)|premium)"
HISTORY = re.compile(
    rf"(?:{_SHOW} |{_WHAT} |can i see )?(?:all )?(?:my )?(?:past |previous |recent )?"
    r"(?:payment history|transaction history|instalment history|payments|premium payments|transactions|(?:payment )?receipts)"
)
PAYMENT_STATUS = re.compile(
    rf"(?:{_SHOW}|{_WHAT}) (?:the status of my (?:last )?payment|my (?:last )?payment status)"
    r"|(?:did my (?:last )?payment go through|was my (?:last )?payment successful|has my payment been received)"
    r"|is my (?:last )?payment (?:pending|successful|confirmed|complete)"
)
FAILED = re.compile(rf"(?:{_SHOW} my|do i have any|any) failed payments")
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
_NEXT = rf"(?:(?:my|the) )?next {_BILL}"
NEXT_DUE = re.compile(
    rf"(?:by )?when (?:should i|must i|do i (?:need|have) to) (?:pay|make) {_NEXT}"
    rf"|when is {_NEXT}(?: due)?"
    rf"|when will {_NEXT} be due"
    rf"|(?:by )?when (?:should|must) {_NEXT} be paid"
    rf"|(?:{_WHAT}|when is) (?:the |my )?(?:due date|deadline) (?:for|of) (?:{_NEXT}|my {_BILL})"
    rf"|(?:what is|what's) {_NEXT} due date"
    rf"|{_NEXT} (?:due date|deadline)"
    rf"|(?:when is|{_WHAT}) (?:my |the )?(?:next )?due date"
    rf"|when is my {_BILL} due"
    rf"|(?:how much is|{_WHAT}) (?:{_NEXT}(?: amount)?|my {_BILL} amount|my instalment)"
    rf"|how much (?:should|do) i (?:need to )?pay (?:for )?{_NEXT}"
    rf"|when (?:do i|should i|must i) pay (?:next|my {_BILL})"
    rf"|(?:when is|{_WHAT}) {_NEXT} (?:date|due)"
)
_EARLY = (
    r"(?:(?:(?:my|the) )?(?:next )?(?:(?:premium )?instalments?|premium) )?"
    r"(?:early|in advance|ahead of schedule|before (?:my |the |its )?due date)"
)
_BENEFIT = r"(?:benefits?|advantages?|discounts?|savings?|rewards?)"
EARLY_TIMING = re.compile(
    rf"(?:(?:should|must) i pay|do i (?:need|have) to pay|is it (?:better|necessary|advisable) to pay) {_EARLY}"
    r"(?: or (?:wait|pay on (?:the |my )?due date))?"
)
EARLY_BENEFITS = re.compile(
    rf"(?:why should i pay|what happens if i pay|is it (?:worth it|beneficial) to pay|is it worth paying) {_EARLY}"
    rf"|(?:(?:is there|are there|(?:do|will) i get|will i receive) )?(?:any |an? )?{_BENEFIT} if i pay {_EARLY}"
    rf"|(?:(?:what are|what is|what's|are there|is there) )?(?:the |any |an? )?{_BENEFIT} (?:of|to|for|in) paying {_EARLY}"
    rf"|(?:will|do) i (?:save money|pay less|benefit) if i pay {_EARLY}"
)
PAY_HELP = re.compile(
    rf"(?:how|where) (?:do|can|should) i pay (?:my (?:pending |overdue )?{_BILL}s?|{_NEXT})"
    rf"|(?:can i|how can i|how do i|where can i) pay {_EARLY}"
)
SCHEDULE = re.compile(
    rf"(?:{_SHOW}|{_WHAT}|can i see) (?:all )?(?:my |the )?(?:(?:premium )?(?:payment|instalment) schedule|instalments|instalment (?:details|status|plan))"
    r"|my (?:payment|instalment) schedule"
    r"|(?:have i paid my instalment|is my instalment (?:paid|pending)|has my instalment been paid)"
)
PAID = re.compile(
    rf"{_SHOW} my paid instalments|which instalments (?:have i paid|are paid)"
)
REMAINING = re.compile(
    rf"(?:{_SHOW} my|do i have(?: any)?|are there(?: any)?|what are my) (?:pending|remaining|unpaid|upcoming|outstanding) (?:instalments|payments)"
    r"|(?:which|what) (?:of my )?instalments are (?:still )?(?:pending|remaining|left|unpaid|outstanding)"
    r"|how many (?:more )?instalments (?:do i (?:still )?have (?:to pay|left)|are yet to be paid)"
    r"|(?:have i paid (?:all (?:my )?instalments|in full|my (?:full )?premium)|am i fully paid up)"
    r"|do i have (?:any )?instalments (?:left|remaining|pending)"
)
DUE_NOW = re.compile(
    rf"(?:is (?:anything|my {_BILL})|are (?:any |my )?{_BILL}s|do i have (?:any )?{_BILL}s?) due(?: today| now)?"
    r"|(?:how much|what) (?:do i (?:owe|(?:need to |have to )?pay)|should i pay|is due) (?:today|now|right now)"
    r"|do i owe anything(?: today| now)?"
)
PREMIUM = re.compile(
    rf"(?:{_SHOW}|{_WHAT}|how much is) my (?:premium|total premium|premium amount|(?:payment|instalment|premium) frequency)"
    r"|how often do i pay(?: my premium)?"
)
_LATE = r"(?:overdue|past due)"
OVERDUE = re.compile(
    rf"(?:is|are) (?:my|any|any of my) {_BILL}s? {_LATE}"
    rf"|is anything {_LATE}"
    rf"|am i (?:late|overdue) (?:on|with) my {_BILL}s?"
    rf"|(?:do i have|is there|are there) (?:any |an )?{_LATE} {_BILL}s?"
    rf"|(?:have i missed|did i miss) (?:my|an?|any) {_BILL}s?"
    rf"|how many (?:of my )?{_BILL}s are {_LATE}"
    rf"|how much (?:is|of my premium is) {_LATE}"
    rf"|(?:what is|what's) my {_LATE} (?:amount|balance)"
    rf"|(?:show|list)(?: me)? my {_LATE} {_BILL}s?"
)
SUMMARY = re.compile(
    r"how many (?:of my )?(?:premium )?instalments (?:have i paid|i have paid|did i pay|are (?:still )?(?:remaining|left|paid|due|pending)|remain)"
    r"|how (?:many (?:more )?instalments (?:do i have|are there) (?:remaining|left)|much (?:do i (?:need to pay|owe)|is (?:due|outstanding|left)|have i paid|should i pay))"
    r"|what(?: is|'s) (?:the |my )?(?:amount (?:need |needed )?to be paid|amount i need to pay|outstanding (?:premium|balance)|next (?:instalment|payment)|amount due|remaining balance)"
    r"|how much (?:of my |of the )?premium is (?:remaining|left|due|outstanding)"
    rf"|(?:{_SHOW}|{_WHAT}|how much is) my (?:total |remaining |outstanding |unpaid |pending )?(?:(?:premium|instalment|payment) )?(?:balance|premium|amount due|amount paid|summary)"
    rf"|(?:{_WHAT}|how much is) my (?:outstanding|pending|remaining|unpaid) amount"
    r"|how many instalments (?:left|remaining|pending|paid)"
    r"|how much (?:premium have i paid|(?:premium |instalment )?is (?:left|pending))"
    r"|how much have i paid (?:for|towards?) my premium"
    r"|how much (?:have i paid in total|is left to pay|do i still owe|more do i (?:need|have) to pay)"
    r"|how many (?:total )?instalments (?:are there|do i have|are in my plan)"
)
PRIVATE = re.compile(
    r"\b(?:install?ments?|payment history|outstanding balance|my payments|premium due)\b",
    re.IGNORECASE,
)


def normalized(text):
    q = text.casefold().replace("’", "'").rstrip("?.! ")
    q = re.sub(r"^(?:please |(?:can|could|would) you (?:please )?)", "", q)
    return q.removesuffix(" please").replace("installment", "instalment")


def intent(text):
    q = normalized(text)
    if any(
        rule.fullmatch(q) for rule in (HISTORY, LAST_PAYMENT, PAYMENT_STATUS, FAILED)
    ):
        return "history"
    if summary_renderer(q) or SUMMARY.fullmatch(q.removesuffix(" so far")):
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


def overdue_status(summary):
    late = [item for item in summary["installments"] if item["overdue"]]
    if not late:
        return f"No installments are overdue. {deadline(summary)}"
    total = summary["overdue"]
    if len(late) == 1:
        item = late[0]
        return (
            f"₹{total:,} is overdue on installment {item['number']}. "
            f"It was due on {item['due_date']:%d %b %Y}."
        )
    details = "\n".join(
        f"Installment {item['number']} · ₹{item['balance']:,} due on {item['due_date']:%d %b %Y}"
        for item in late
    )
    return f"₹{total:,} is overdue across {len(late)} installments.\n{details}"


def due_now(summary):
    if not summary["due_now"]:
        return f"Nothing is due now. {deadline(summary)}"
    if not summary["overdue"]:
        return deadline(summary)
    if summary["overdue"] == summary["due_now"]:
        return f"₹{summary['due_now']:,} is due now. The full amount is overdue."
    return f"₹{summary['due_now']:,} is due now, including ₹{summary['overdue']:,} overdue."


def premium(summary):
    frequency = summary["frequency"].replace("_", "-")
    return (
        f"Your total premium is ₹{summary['premium']:,}. "
        f"Payment frequency is {frequency}. {deadline(summary)}"
    )


def early_timing(summary):
    if not summary["remaining_installments"]:
        return "All installments are paid. There’s nothing to pay early."
    if summary["due_now"]:
        return f"{due_now(summary)} The earliest unpaid installment is already due."
    return f"{deadline(summary)} Paying early is optional. You can pay on the due date."


def early_benefits(summary):
    if summary["due_now"] or not summary["remaining_installments"]:
        return early_timing(summary) + " There’s no early payment discount."
    return (
        "Paying ahead can help you avoid missing the due date. There’s no early payment discount. "
        f"The amount is ₹{summary['next_amount']:,} whether you pay now or on {summary['next_due_date']:%d %b %Y}."
    )


def payment_help(summary):
    if not summary["remaining_installments"]:
        return "All installments are paid."
    if summary["due_now"]:
        steps = "Open Installments to review what’s due."
        if summary["next_due_date"]:
            steps += " Once you’ve cleared that balance, you can confirm an early payment for the next scheduled installment."
    else:
        steps = "Open Installments, select “Pay early”, then “Confirm early payment”."
    return f"{deadline(summary)} {steps} If a payment is awaiting confirmation, don’t pay again."


def schedule(summary, *, paid=None):
    lines = []
    for item in summary["installments"]:
        if paid is not None and (item["status"] == "paid") != paid:
            continue
        status = "overdue" if item["overdue"] else item["status"]
        lines.append(
            f"Installment {item['number']} · {item['due_date']:%d %b %Y} · "
            f"₹{item['paid']:,} of ₹{item['amount']:,} paid · ₹{item['balance']:,} left ({status})"
        )
    if not lines:
        return (
            "No installments are paid in full."
            if paid
            else "All installments are paid."
        )
    count = (
        f"{summary['paid_installments']} of {summary['total_installments']} installments paid in full."
        if paid
        else f"{summary['remaining_installments']} of {summary['total_installments']} installments remaining."
    )
    return "\n".join([count, *lines])


def summary_renderer(q):
    for pattern, render in (
        (OVERDUE, overdue_status),
        (NEXT_DUE, deadline),
        (DUE_NOW, due_now),
        (PREMIUM, premium),
        (EARLY_TIMING, early_timing),
        (EARLY_BENEFITS, early_benefits),
        (PAY_HELP, payment_help),
        (SCHEDULE, schedule),
        (REMAINING, lambda s: schedule(s, paid=False)),
        (PAID, lambda s: schedule(s, paid=True)),
    ):
        if pattern.fullmatch(q):
            return render
    return None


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
    q = normalized(question)
    if kind == "history":
        rows = data["payments"]
        if LAST_PAYMENT.fullmatch(q):
            return last_payment(rows)
        if PAYMENT_STATUS.fullmatch(q):
            return (
                f"{last_payment(rows)} I can only see recorded payments here. Open Payments to check a recent checkout. "
                "If it’s awaiting confirmation, don’t pay again."
            )
        if FAILED.fullmatch(q):
            rows = [row for row in rows if row["status"] == "failed"]
            if not rows:
                return "No failed payments were found in your payment history."
        return (
            "\n".join(
                f"{r['plan_name']} · {r['paid_on'] or 'No settlement date'} · INR {r['amount']:,} · {r['status']}"
                for r in rows
            )
            or "No payment transactions were found for your account."
        )
    if render := summary_renderer(q):
        summaries = data["summaries"]
        if len(summaries) == 1:
            return render(summaries[0])
        return (
            "\n".join(f"{s['plan_name']} · {render(s)}" for s in summaries)
            or "No policy was found for your account."
        )
    answers = []
    for s in data["summaries"]:
        text = (
            f"{s['plan_name']} · {s['frequency'].replace('_', '-')} premium as of {s['as_of']}. "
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
    r"|(?:what|which) (?:are (?:the |my )?)?(?:premium )?(?:payment|instalment) (?:options|frequencies)(?: are available)?"
    r"|(?:what happens if i miss|is there a grace period if i miss|is there a grace period for|what is the grace period for) (?:an? |my )?(?:missed )?(?:monthly |quarterly |half[- ]yearly |annual )?(?:premium payment|payment|instalment)s?"
    r"|can (?:unpaid|pending|outstanding) (?:premium )?instalments be deducted from (?:a|the) claim(?: amount)?"
    r"|(?:what is|what's) the grace period"
    r"|(?:can|when can) i change (?:the |my )?(?:premium )?payment frequency"
    r"|(?:are there|is there) (?:any |an? )?(?:additional |extra )?(?:fees?|charges?) for (?:paying in instalments|instalments|monthly payments|quarterly payments|half[- ]yearly payments)"
)


def public_terms(text):
    q = normalized(text)
    # Only a complete catalog label may precede a public payment question.
    if ":" in q and PRIVATE.search(q):
        from app.rag import documents

        prefix, _, body = q.partition(":")
        matches = documents.identify(prefix)
        if len(matches) == 1 and not matches[0][1].strip():
            q = body.strip()
    if q.startswith("compare ") and "grace period" in q:
        from app.rag import documents

        # Match only catalog products and public terms. Remaining account
        # language must still go through the private payment checks.
        matches = documents.identify(q)
        if len(matches) >= 2 and re.fullmatch(
            r"compare (?:the )?grace periods?(?: after the premium due date)? "
            r"(?:in|for|under) (?:and|vs|versus)(?: *,? including monthly instalments?)?",
            " ".join(matches[0][1].split()),
        ):
            return True
    q = re.sub(rf"\b{product_pattern()}\b(?: plan)?", "the plan", q)
    q = re.sub(
        r"^(?:i want to buy |i'm interested in |i am interested in )?the plan[.,:!?] +",
        "",
        q,
    )
    q = q.replace("pay for the plan ", "pay ")
    q = re.sub(r" (?:on|in|for|under|with) the plan$", "", q)
    return bool(_PUBLIC_TERMS.fullmatch(q.removeprefix(":").strip()))
