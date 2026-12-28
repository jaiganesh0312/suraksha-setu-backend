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
        {"view": "initiate_payment", "plan_ids": []},
        {"view": "receipts", "customer_id": "bob", "plan_ids": []},
        {"view": ["summary"], "plan_ids": []},
        {"view": "summary", "plan_ids": "A"},
        {"view": "summary", "plan_ids": ["unknown"]},
    ],
)
def test_view_is_read_only_and_scoped(args):
    with pytest.raises(ValueError):
        converse.validate([{"name": "get_my_payments", "input": args}], "alice", {})


def test_plan_filter_cannot_expand_access(monkeypatch):
    read = Mock(
        return_value={
            "summaries": [
                schedule("Alpha", "monthly", 12, 100),
                schedule("Beta", "annual", 1, 200),
            ]
        }
    )
    monkeypatch.setattr(converse.execution, "read", read)
    args = {"view": "balance", "plan_ids": ["A"]}
    catalog = {"A": ("Alpha", "1"), "B": ("Beta", "1")}
    tool = [{"name": "get_my_payments", "input": args}]
    converse.validate(tool, "alice", catalog)
    with pytest.raises(ValueError):
        converse.validate(tool, None, catalog)
    assert (
        payment_views.answer("alice", "balance", ["Gamma"])
        == "No payment schedule found."
    )
    result = payment_views.answer("alice", "balance", ["Alpha"])
    assert "₹1,100" in result and "Beta" not in result
    read.assert_called_with("alice", "get_payment_summary")


def test_all_payment_views_and_scopes(monkeypatch):
    from evals.payments import cases, ledger, passes

    catalog = {str(i): (f"Plan {i}", "1") for i in range(10)}
    summaries, history = ledger(catalog)
    read = Mock(return_value={"summaries": summaries, "payments": history})
    monkeypatch.setattr(converse.execution, "read", read)
    matrix = list(cases(catalog, named=True))
    assert {v for v, _, _ in matrix} == set(payment_views.VIEWS)
    for view, _, scope in matrix:
        names = [catalog[scope][0]] if scope else []
        read.reset_mock()
        answer = payment_views.answer("alice", view, names)
        assert read.call_count == 1 and read.call_args.args[0] == "alice"
        result = {"view": view, "answer": answer, "reads": [read.call_args.args[1]]}
        assert passes(result, view, scope, catalog), (view, scope, answer)


@pytest.mark.parametrize(
    "first,second,combined",
    [
        ("balance", "paid_total", "summary"),
        ("paid_count", "remaining_count", "progress"),
    ],
)
def test_complementary_reads_validate_before_combining(first, second, combined):
    def call(view):
        return {"name": "get_my_payments", "input": {"view": view, "plan_ids": ["A"]}}

    catalog = {"A": ("Alpha", "1"), "B": ("Beta", "1")}
    calls = [call(first), call(second)]
    assert converse.validated_calls(calls, "alice", catalog) == [call(combined)]
    with pytest.raises(ValueError):
        converse.validated_calls(calls, None, catalog)
    calls[1]["input"]["plan_ids"] = ["B"]
    with pytest.raises(ValueError):
        converse.validated_calls(calls, "alice", catalog)
    calls[1]["input"].update(plan_ids=["A"], customer_id="bob")
    with pytest.raises(ValueError):
        converse.validated_calls(calls, "alice", catalog)
