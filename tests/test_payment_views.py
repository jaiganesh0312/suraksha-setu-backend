from datetime import date
from unittest.mock import Mock

import pytest

from app.agents import converse, payment_views
from app.db.payments import summarize


def schedule(name, frequency, count, amount, paid=1):
    return summarize(
        [
            {
                "plan_name": name,
                "policy_id": name,
                "frequency": frequency,
                "premium": count * amount,
                "number": i + 1,
                "amount": amount,
                "paid": amount if i < paid else 0,
                "due_date": date(2026, 12, 28)
                if i == 0
                else date(2027, i * (12 // count), 28),
            }
            for i in range(count)
        ],
        date(2026, 12, 28),
    )


@pytest.mark.parametrize("view", ["remaining_count", "early_payment"])
def test_two_plans_summary_only(monkeypatch, view):
    read = Mock(
        return_value={
            "summaries": [
                schedule("Uchcha Top-Up", "monthly", 12, 282),
                schedule("Sampoorna Premier", "quarterly", 4, 7250),
            ]
        }
    )
    monkeypatch.setattr(converse.execution, "read", read)
    answer = payment_views.answer("owner", view)
    read.assert_called_once_with("owner", "get_payment_summary")
    assert "Uchcha Top-Up" in answer and "Sampoorna Premier" in answer
    assert len(answer.splitlines()) <= 3 and "#" not in answer
    if view == "remaining_count":
        assert (
            "14 installments" in answer and "11 of 12" in answer and "3 of 4" in answer
        )
    else:
        assert answer.startswith("Yes") and "Confirm early payment" in answer


def test_no_early_offer_for_due_or_paid():
    paid = schedule("Paid", "annual", 1, 100)
    due = schedule("Due", "monthly", 12, 200, 0)
    answer = payment_views.early([paid, due])
    assert (
        "fully paid" in answer
        and "₹200 due now" in answer
        and "Pay early" not in answer
    )
    assert "0 installments" in payment_views.remaining([paid])


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"view": "initiate_payment"},
        {"view": "receipts", "customer_id": "bob"},
        {"view": ["summary"]},
    ],
)
def test_view_is_read_only_and_scoped(args):
    with pytest.raises(ValueError):
        converse.validate([{"name": "get_my_payments", "input": args}], "alice", {})
