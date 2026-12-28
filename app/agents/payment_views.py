"""Format one requested view using only rows scoped by the verified owner."""

from collections import defaultdict

from app.agents import execution
from app.api import payment_chat

VIEWS = {
    "remaining_count": "number unpaid, pending EMIs, or whether fully paid",
    "paid_count": "number of installments paid in full",
    "total_count": "number in entire schedule",
    "overdue_count": "number missed or late",
    "progress": "both paid and remaining counts",
    "paid_total": "amount paid to date including premiums",
    "balance": "outstanding money",
    "due_now": "amount payable today including overdue",
    "next_due": "next date and amount",
    "overdue": "past due details",
    "premium": "total premium price",
    "frequency": "billing interval or how often",
    "summary": "financial overview including paid and outstanding amounts",
    "schedule": "full list of scheduled installments",
    "paid_list": "list only settled installments",
    "unpaid_list": "list only unpaid installments",
    "partial": "partly paid installments",
    "early_payment": "can or how to pay ahead of schedule",
    "early_timing": "whether paying early is required",
    "early_benefits": "discounts or advantages of early payment",
    "payment_help": "instructions for how to pay outstanding or pending installments",
    "receipts": "successful payment receipts",
    "history": "all transaction records",
    "last_payment": "last successful amount or date",
    "status": "confirmation or status of latest payment",
    "failed": "failed transactions",
    "pending_transactions": "transaction attempts awaiting settlement, never unpaid bills",
}
TRANSACTIONS = {
    "receipts",
    "history",
    "last_payment",
    "status",
    "failed",
    "pending_transactions",
}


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


def transactions(rows, view):
    if view == "last_payment":
        groups = defaultdict(list)
        for row in rows:
            groups[row["policy_id"]].append(row)
        lines = []
        for group in groups.values():
            latest = (
                payment_chat.last_payment(group)
                if any(r["status"] == "paid" for r in group)
                else "No successful payment on this policy."
            )
            lines.append(f"{group[0]['plan_name']} — {latest}")
        return "\n".join(lines) or "No payment history found."
    if view == "status":
        # Unsettled rows have no timestamp. Do not infer attempt order.
        return (
            transactions(rows, "last_payment")
            + "\nOpen Payments to confirm the latest transaction status. If confirmation is pending, don’t pay again."
        )
    status = {
        "receipts": "paid",
        "failed": "failed",
        "pending_transactions": "pending",
    }.get(view)
    lines = []
    for r in rows:
        if status and r["status"] != status:
            continue
        ref = f" · {r['id']}" if view == "receipts" else ""
        lines.append(
            f"{r['plan_name']} · {r['status']}{ref} · #{r['installment_no']} · ₹{r['amount']:,} · {r['paid_on'] or 'No settlement date'}"
        )
    return "\n".join(lines) or {
        "receipts": "No receipts found.",
        "failed": "No failed payments found.",
        "pending_transactions": "No pending transactions found.",
    }.get(view, "No payment history found.")


def partial(s):
    return (
        "\n".join(
            f"Installment {i['number']} · ₹{i['paid']:,} paid · ₹{i['balance']:,} left"
            for i in s["installments"]
            if i["status"] == "partial"
        )
        or "No partially paid installments."
    )


def answer(owner, view, names=()):
    if view not in VIEWS:
        raise ValueError("Invalid payment view")

    def scoped(rows):
        return [r for r in rows if not names or r["plan_name"] in names]

    if view in TRANSACTIONS:
        return transactions(
            scoped(execution.read(owner, "get_payment_history")["payments"]), view
        )
    summaries = scoped(execution.read(owner, "get_payment_summary")["summaries"])
    if not summaries:
        return "No payment schedule found."
    if view == "remaining_count":
        return remaining(summaries)
    if view == "early_payment":
        return early(summaries)
    render = {
        "early_timing": payment_chat.early_timing,
        "early_benefits": payment_chat.early_benefits,
        "payment_help": payment_chat.payment_help,
        "paid_count": lambda s: (
            f"{s['paid_installments']} of {s['total_installments']} paid in full."
        ),
        "total_count": lambda s: f"{s['total_installments']} installments in total.",
        "overdue_count": lambda s: (
            f"{sum(i['overdue'] for i in s['installments'])} overdue."
        ),
        "progress": lambda s: (
            f"{s['paid_installments']} paid in full, {s['remaining_installments']} remaining."
        ),
        "premium": lambda s: f"Total premium ₹{s['premium']:,}.",
        "frequency": lambda s: s["frequency"].replace("_", "-"),
        "paid_list": lambda s: payment_chat.schedule(s, paid=True),
        "unpaid_list": lambda s: payment_chat.schedule(s, paid=False),
        "partial": partial,
        "due_now": payment_chat.due_now,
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
