from datetime import date

from app.api import payment_chat
from app.db.payments import schedule, summarize


def test_month_end_and_rounding():
    rows = list(schedule(date(2028, 1, 31), 10000, "monthly"))
    assert sum(amount for _, _, amount in rows) == 10000
    assert rows[1][1] == date(2028, 2, 29) and rows[2][1] == date(2028, 3, 31)
    assert max(r[2] for r in rows) - min(r[2] for r in rows) == 1


def test_due_today_is_not_overdue():
    day = date(2026, 12, 25)
    summary = summarize(
        [
            {
                "policy_id": "POL0001",
                "plan_name": "Setu Family",
                "number": 1,
                "frequency": "annual",
                "due_date": day,
                "amount": 6000,
                "premium": 6000,
                "paid": 2000,
            }
        ],
        day,
    )
    assert summary["due_now"] == 4000 and summary["overdue"] == 0
    assert summary["next_due_date"] is None
    assert payment_chat.deadline(summary) == "₹4,000 is due today (25 Dec 2026)."
    assert payment_chat.overdue_status(summary) == (
        "No installments are overdue. ₹4,000 is due today (25 Dec 2026)."
    )


def test_purchased_plans_and_payments_use_plan_names(monkeypatch):
    from app.agents import execution, routing

    question = "List all the plans which I have purchased"
    assert routing.signals(question) == ("my_policy",)
    policy = {
        "id": "POL" + "a" * 32,
        "plan_name": "Setu Basic",
        "status": "active",
        "start_date": "2026-12-28",
        "end_date": "2027-12-27",
        "sum_insured": 300000,
        "premium": 6000,
    }
    payment = {
        "policy_id": policy["id"],
        "plan_name": policy["plan_name"],
        "paid_on": policy["start_date"],
        "amount": 6000,
        "status": "paid",
    }
    records = {"policies": [policy], "payments": [payment]}
    monkeypatch.setattr(execution, "read", lambda owner, tool: records)
    for intent in ("my_policy", "history"):
        reply = execution.account_answer("owner", intent, question)
        assert "Setu Basic" in reply and policy["id"] not in reply
