"""Format one requested view using only rows scoped by the verified owner."""

from app.agents import execution
from app.api import payment_chat

VIEWS = [
    "remaining_count",
    "early_payment",
    "next_due",
    "overdue",
    "paid_total",
    "balance",
    "schedule",
    "receipts",
    "summary",
]


def remaining(summaries):
    total = sum(s["remaining_installments"] for s in summaries)
    noun = "installment" if total == 1 else "installments"
    if len(summaries) == 1:
        return f"{summaries[0]['plan_name']} has {total} {noun} remaining."
    lines = [f"You have {total} {noun} remaining across {len(summaries)} policies."]
    for s in summaries:
        frequency = s["frequency"].replace("_", "-")
        lines.append(
            f"{s['plan_name']} ({frequency}) — {s['remaining_installments']} of {s['total_installments']} remaining"
        )
    return "\n".join(lines)


def early(summaries):
    eligible = []
    other = []
    for s in summaries:
        name = s["plan_name"]
        if not s["remaining_installments"]:
            other.append(f"{name} is fully paid.")
        elif s["due_now"]:
            other.append(
                f"{name} has ₹{s['due_now']:,} due now. Clear that balance first."
            )
        else:
            eligible.append(name)
    lines = []
    if eligible:
        plans = " and ".join(eligible) if len(eligible) < 3 else ", ".join(eligible)
        lines.append(f"Yes. You can pay the next installment early for {plans}.")
        lines.append(
            "Open Installments, choose the policy, select “Pay early”, then “Confirm early payment”."
        )
    lines.extend(other)
    return "\n".join(lines)


def answer(owner, view):
    if view == "receipts":
        payments = execution.read(owner, "get_payment_history")["payments"]
        return (
            "\n".join(
                f"{r['plan_name']} · {r['status']} · {r['id']} · #{r['installment_no']} · ₹{r['amount']:,} · {r['paid_on'] or '—'}"
                for r in payments
            )
            or "No payment history found."
        )
    summaries = execution.read(owner, "get_payment_summary")["summaries"]
    if not summaries:
        return "No payment schedule found."
    if view == "remaining_count":
        return remaining(summaries)
    if view == "early_payment":
        return early(summaries)
    render = {
        "next_due": payment_chat.deadline,
        "overdue": payment_chat.overdue_status,
        "paid_total": lambda s: f"You’ve paid ₹{s['total_paid']:,}.",
        "balance": lambda s: (
            f"₹{s['outstanding']:,} outstanding, including ₹{s['due_now']:,} due now."
        ),
        "schedule": payment_chat.schedule,
        "summary": lambda s: (
            f"Premium ₹{s['premium']:,}, paid ₹{s['total_paid']:,}, outstanding ₹{s['outstanding']:,}. {payment_chat.due_now(s)}"
        ),
    }[view]
    return "\n".join(f"{s['plan_name']} — {render(s)}" for s in summaries)
