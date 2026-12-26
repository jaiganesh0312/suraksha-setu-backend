"""Price comparisons use the same catalog and purchase window as checkout."""

import re
from dataclasses import dataclass

from app.api import checkout

_AGE = re.compile(
    r"\b(?:i am|i'm|im|age(?:d)?(?: is)?|at) ([0-9]{1,3})\b(?![.,][0-9])"
    r"|\b([0-9]{1,3})[ -](?:years?[ -]old|yrs? old)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PriceAnswer:
    text: str
    plans: tuple[str, ...] = ()
    ask_age: bool = False


def cheapest(conn, owner, question):
    day = checkout.today()
    ages = {int(a or b) for a, b in _AGE.findall(question.replace("’", "'"))}
    if len(ages) > 1:
        return PriceAnswer(
            "What age should I use? Enter one age in completed years.", ask_age=True
        )
    age = next(iter(ages), None)
    if owner and age is None:
        (dob,) = conn.execute(
            "SELECT dob FROM customers WHERE id=%s", (owner,)
        ).fetchone()
        if dob:
            age = day.year - dob.year - ((day.month, day.day) < (dob.month, dob.day))

    plans = checkout.catalog(conn)["plans"]
    if not plans:
        raise ValueError("No prices available")
    blocked = checkout.overlapping_plans(conn, owner, day) if owner else set()
    offers = []
    for plan in plans:
        if plan["id"] in blocked:
            continue
        prices = plan["prices"]
        if age is None:
            offers.append((min(p["annual"] for p in prices.values()), plan))
        elif age in prices:
            offers.append((prices[age]["annual"], plan))
    if not offers:
        if age is not None and not any(age in p["prices"] for p in plans):
            return PriceAnswer(
                f"None of the plans accepts new members at age {age}.",
                tuple(p["id"] for p in plans),
            )
        return PriceAnswer(
            "You already have overlapping cover for every available plan. "
            "Check My policies for the end dates."
        )

    premium, best = min(offers, key=lambda offer: offer[0])
    scope = (best["id"],)
    note = " I excluded plans you already hold for this period." if blocked else ""
    if age is None:
        starting = [
            a for a, price in best["prices"].items() if price["annual"] == premium
        ]
        return PriceAnswer(
            f"{best['name']} has the lowest starting premium at ₹{premium:,} per year "
            f"for ages {min(starting)}–{max(starting)}.{note}\n\n"
            "How old will you be when cover starts? Reply with your age in years "
            "so I can check the cheapest plan available to you.",
            scope,
            ask_age=True,
        )
    return PriceAnswer(
        f"At age {age}, {best['name']} is the cheapest option for cover starting today. "
        f"It costs ₹{premium:,} for one year when paid in full.{note} "
        f"Entry ages are {best['min_age']}–{best['max_age']} (§2).",
        scope,
    )
