"""Public catalog routing. The caller supplies verified personal policy context."""

import re

from app.db.policies import search


class ClarificationRequired(ValueError):
    pass


def resolve_plans(question, catalog, *, owned=None):
    """Return (plan ID, wording version) pairs. Catalog maps full names to pairs."""
    q = question.casefold()
    comparison = bool(
        re.search(r"\b(compare|versus|vs|difference|between|comparison)\b", q)
    )
    aliases = {name.casefold().removeprefix("setu ") for name in catalog}
    mentioned = {word for word in aliases if re.search(rf"\b{re.escape(word)}\b", q)}
    comparison = comparison or (
        len(mentioned) > 1 and bool(re.search(r"\b(and|or)\b", q))
    )
    names = []
    for name, scope in catalog.items():
        full = name.casefold()
        short = full.removeprefix("setu ")
        if (
            re.search(rf"\b{re.escape(full)}\b", q)
            or (
                comparison
                and re.search(rf"\b{re.escape(short)}\b", q)
                and not re.search(rf"\bmy {re.escape(short)}\b", q)
            )
            or re.search(rf"\b{re.escape(short)} plan\b", q)
        ):
            names.append(scope)
    if comparison and len(names) == 1 and not re.search(r"\b(my|mine)\b", q):
        raise ClarificationRequired("Specify the other plan")
    if re.search(r"\b(which plans?|all plans|all three plans)\b", q):
        return tuple(dict.fromkeys(catalog.values()))
    personal = re.search(
        r"\bmy (?:old |previous |expired |current )?(?:policy|plan|coverage)\b", q
    )
    if (
        (
            personal
            and (not names or comparison or re.search(r"\b(old|previous|expired)\b", q))
        )
        or (comparison and re.search(r"\bmine\b", q))
        or (not names and re.search(r"\b(my|mine|i|me)\b", q))
    ):
        if not owned or owned[0] not in {pair[0] for pair in catalog.values()}:
            raise ClarificationRequired("Select a verified policy and wording version")
        if re.search(r"\b(old|previous|expired)\b", q):
            raise ClarificationRequired("Select the historical policy")
        names.insert(0, owned)
    if not names or (len(set(names)) > 1 and not comparison):
        raise ClarificationRequired("Specify a plan or request a comparison")
    return tuple(dict.fromkeys(names))


def retrieve(conn, vector, scopes, limit=5):
    groups = {}
    for plan, version in scopes:
        hits = search(conn, vector, plan_id=plan, version=version, limit=limit)
        if any((c.plan_id, c.version) != (plan, version) for c, _ in hits):
            raise ValueError("Evidence outside requested plan or version")
        groups[plan, version] = hits
    return groups
