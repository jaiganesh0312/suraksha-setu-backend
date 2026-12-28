"""Opt-in live planner with fictional payment ledgers. No checkout or customer database access."""

import argparse
import json
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.agents import converse, execution
from app.api import chat
from app.db.payments import COUNTS, schedule, summarize
from app.llm.router import Settings
from app.safety import public

CASES = [
    ("remaining_count", "How many installments are remaining for these policies?"),
    ("remaining_count", "Any EMIs still left to pay on my policies?"),
    ("paid_count", "How many instalments have I paid in full?"),
    ("total_count", "How many installments are there in my plan in total?"),
    ("paid_total", "How much have I paid in premiums so far?"),
    ("balance", "What is my outstanding balance?"),
    ("due_now", "What do I need to pay today?"),
    ("next_due", "When is my next installment and how much is it?"),
    ("overdue", "Which of my payments are past due?"),
    ("overdue_count", "How many instalments have I missed?"),
    ("premium", "What is the total premium on my policies?"),
    ("frequency", "How frequently do I pay my premiums?"),
    ("summary", "Give me a summary of my payments."),
    ("schedule", "Show my full installment schedule."),
    ("paid_list", "List the instalments I have already paid."),
    ("unpaid_list", "Show just my unpaid installments."),
    ("partial", "Which installments have I only partly paid?"),
    ("early_payment", "Can I pay my installment early?"),
    ("early_payment", "Can I pay my installment early for the policies I purchased?"),
    ("early_timing", "Do I have to pay my next instalment before its due date?"),
    ("early_benefits", "Do I get a discount for paying my premium in advance?"),
    ("payment_help", "How do I pay my pending instalments?"),
    ("receipts", "Can I have my payment receipts?"),
    ("history", "Show my transaction history."),
    ("last_payment", "When and how much was my last successful payment?"),
    ("status", "Did my last payment go through?"),
    ("failed", "Are there any failed payments on my account?"),
    ("remaining_count", "Have I paid all my premiums in full?"),
    ("progress", "How many installments have I paid and how many are left?"),
    ("summary", "How much have I paid and what balance is left?"),
]


def ledger(catalog):
    summaries = []
    history = []
    for i, (_, (name, _)) in enumerate(catalog.items()):
        frequency = ["monthly", "quarterly", "half_yearly", "annual"][i % 4]
        premium = (1200 + i * 123) * COUNTS[frequency]
        paid_count = [1, 1, 1, 1, 3, 2, 1, 0, 1, 1][i]
        rows = []
        for number, due, amount in schedule(date(2026, 1, 1), premium, frequency):
            paid = (
                amount if number <= paid_count else 250 if i == 0 and number == 2 else 0
            )
            rows.append(
                {
                    "plan_name": name,
                    "policy_id": f"fixture-{i}",
                    "frequency": frequency,
                    "premium": premium,
                    "number": number,
                    "due_date": due,
                    "amount": amount,
                    "paid": paid,
                }
            )
            if paid:
                history.append(
                    {
                        "plan_name": name,
                        "policy_id": f"fixture-{i}",
                        "id": f"success-{i}-{number}",
                        "installment_no": number,
                        "amount": paid,
                        "paid_on": due,
                        "status": "paid",
                    }
                )
        summaries.append(summarize(rows, date(2026, 4, 1)))
        history.append(
            {
                "plan_name": name,
                "policy_id": f"fixture-{i}",
                "id": f"failure-{i}",
                "installment_no": 1,
                "amount": premium // COUNTS[frequency],
                "paid_on": None,
                "status": "failed",
            }
        )
        history.append({**history[-1], "id": f"pending-{i}", "status": "pending"})
    return summaries, history


def cases(catalog, named=False):
    yield from ((v, q, None) for v, q in CASES)
    for p, (name, _) in catalog.items():
        yield "remaining_count", f"How many installments remain on my {name} policy?", p

    yield (
        "pending_transactions",
        "Which of my transactions are pending confirmation?",
        None,
    )
    if named:
        for key, (name, _) in catalog.items():
            for view, question, scope in cases(catalog):
                if scope is not None:
                    continue
                yield view, f"For {name} only, {question}", key


def run(backend, question, catalog):
    summaries, history = ledger(catalog)
    actions = []
    reads = []

    def read(owner, name):
        if owner != "fixture" or name not in (
            "get_payment_summary",
            "get_payment_history",
        ):
            raise ValueError("unexpected account access")
        reads.append(name)
        if name == "get_payment_summary":
            return {"summaries": summaries}
        return {"payments": history}

    plan = converse.plan

    def checked(*args):
        calls, reason = plan(*args)
        actions.extend(calls)
        if any(c["name"] != "get_my_payments" for c in calls):
            raise ValueError("unexpected tool")
        return calls, reason

    out = []
    with (
        patch.object(execution, "read", side_effect=read),
        patch.object(converse, "plan", side_effect=checked),
    ):
        try:
            reply, private = converse.respond(
                chat.Question(message=question), [], "fixture", backend, out.append
            )
            if reply.path != "payment" or not private or "".join(out) != reply.answer:
                raise ValueError("wrong path")
            return {
                "view": actions[0]["input"]["view"],
                "answer": reply.answer,
                "reads": reads,
            }
        except (ValueError, TypeError, KeyError, IndexError) as error:
            return {
                "error": type(error).__name__,
                "tools": [c["name"] for c in actions],
            }


def passes(result, expected, scope, catalog):
    """Check tool, read boundary, scope and rendered facts against the fixture."""
    if result.get("view") != expected:
        return False
    summaries, history = ledger(catalog)
    answer = result["answer"]
    selected = [
        s for s in summaries if not scope or s["plan_name"] == catalog[scope][0]
    ]
    if any(s["plan_name"] in answer for s in summaries if s not in selected):
        return False
    filters = {
        "receipts": "paid",
        "failed": "failed",
        "pending_transactions": "pending",
        "history": None,
    }
    transaction = expected in filters or expected in {"last_payment", "status"}
    if result["reads"] != [
        "get_payment_history" if transaction else "get_payment_summary"
    ]:
        return False
    if expected in filters:
        status = filters[expected]
        rows = [
            r
            for r in history
            if (not scope or r["plan_name"] == catalog[scope][0])
            and (not status or r["status"] == status)
        ]
        if not rows:
            return answer.startswith("No ")
        return len(answer.splitlines()) == len(rows) and all(
            all(
                value in line
                for value in (
                    r["plan_name"],
                    r["status"],
                    f"₹{r['amount']:,}",
                    str(r["paid_on"] or "No settlement date"),
                    r["id"] if expected == "receipts" else "",
                )
            )
            for r, line in zip(rows, answer.splitlines(), strict=True)
        )
    if expected == "status" and "don’t pay again" not in answer:
        return False
    for s in selected:
        name = s["plan_name"]
        if name not in answer:
            return False
        if expected == "early_payment":
            if s["due_now"]:
                if f"{name} has ₹{s['due_now']:,} due now" not in answer:
                    return False
            elif not s["remaining_installments"]:
                if f"{name} is fully paid" not in answer:
                    return False
            elif name not in answer.splitlines()[0] or "Pay early" not in answer:
                return False
            continue
        line = answer.split(name, 1)[1]
        for other in selected:
            line = line.split(other["plan_name"], 1)[0]
        if transaction:
            rows = [
                r for r in history if r["plan_name"] == name and r["status"] == "paid"
            ]
            if rows:
                latest = max(rows, key=lambda r: r["paid_on"])
                if f"₹{latest['amount']:,} on {latest['paid_on']:%d %b %Y}" not in line:
                    return False
            elif "No successful" not in line:
                return False
            continue
        items = s["installments"]
        paid = sum(i["paid"] == i["amount"] for i in items)
        left = len(items) - paid
        due = s["due_now"]
        checks = {
            "remaining_count": [
                f"{left} of {len(items)} remaining"
                if not scope
                else f"has {left} installment"
            ],
            "paid_count": [f"{paid} of {len(items)} paid"],
            "total_count": [f"{len(items)} installments"],
            "progress": [f"{paid} paid in full, {left} remaining"],
            "overdue_count": [f"{sum(i['overdue'] for i in items)} overdue"],
            "paid_total": [f"₹{s['total_paid']:,}"],
            "balance": [f"₹{s['outstanding']:,} outstanding"],
            "premium": [f"₹{s['premium']:,}"],
            "summary": [
                f"paid ₹{s['total_paid']:,}",
                f"outstanding ₹{s['outstanding']:,}",
            ],
            "frequency": [s["frequency"].replace("_", "-")],
            "due_now": [f"₹{due:,}" if due else "Nothing is due now"],
            "overdue": [
                f"₹{s['overdue']:,}" if s["overdue"] else "No installments are overdue"
            ],
            "early_benefits": ["no early payment discount"],
            "early_timing": [
                "already due" if due else "optional" if left else "nothing to pay early"
            ],
            "payment_help": [
                "Open Installments" if left else "All installments are paid"
            ],
        }
        if expected == "next_due":
            if s["next_due_date"]:
                checks[expected] = [
                    f"{s['next_due_date']:%d %b %Y}",
                    f"₹{s['next_amount']:,}",
                ]
            else:
                checks[expected] = ["overdue" if due else "paid"]
        if expected in checks:
            if not all(x in line for x in checks[expected]):
                return False
        else:
            statuses = {
                "paid_list": {"paid"},
                "unpaid_list": {"pending", "partial"},
                "partial": {"partial"},
                "schedule": {"paid", "pending", "partial"},
            }[expected]
            wanted = [i for i in items if i["status"] in statuses]
            if line.count("Installment ") != len(wanted) or any(
                f"Installment {i['number']} ·" not in line
                or f"₹{i['balance']:,} left" not in line
                for i in wanted
            ):
                return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", nargs="+", type=int)
    parser.add_argument("--named", action="store_true")
    args = parser.parse_args()
    failures = []
    with chat.policy_scope(documents_only=True), args.output.open("a") as f:
        catalog = converse.production.corpus().catalog
        backend = SimpleNamespace(
            router=SimpleNamespace(settings=Settings()),
            synthesis_model=chat.ChatSettings().synthesis_model,
            redact=public.redact,
        )
        for i, (expected, q, p) in enumerate(cases(catalog, args.named)):
            if args.only and i not in args.only:
                continue
            for attempt in range(4):
                try:
                    result = run(backend, q, catalog)
                    break
                except OSError as exc:
                    result = {"error": type(exc).__name__}
                    time.sleep(5 * (attempt + 1))
            result["passed"] = passes(result, expected, p, catalog)
            if not result["passed"]:
                failures.append(i)
            print(i, expected, result.get("view", result.get("tools")), flush=True)
            print(json.dumps(dict(index=i, **result)), file=f, flush=True)

    if failures:
        raise SystemExit(f"Failed cases {failures}")
