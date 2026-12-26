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
