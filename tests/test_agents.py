from collections import Counter

import httpx
import pytest

from evals.agents import Case, Services, check, estimated_usd


def test_spend_limit_shared_across_services():
    services = Services(1)
    services.reserve("pii", "public")
    with pytest.raises(ValueError, match="limit"):
        services.reserve("generation", "public")
    assert services.count["calls"] == 1
    assert estimated_usd(Counter()) == 0
    assert estimated_usd(
        Counter(pii_units=3, input_tokens=1000, output_tokens=1000)
    ) == pytest.approx(0.000655)


def test_agent_score_rejects_false_positive():
    case = Case(
        "policy", 0, "question", "generation", ("5,000",), citation="SENIOR/4.1"
    )
    clause = {"plan_id": "SENIOR", "section": "4.1", "excerpt": "limit"}
    body = {
        "path": "generation",
        "status": "answered",
        "answer": "5,000",
        "branches": [],
        "citations": [clause],
    }

    def score():
        return check(
            case,
            httpx.Response(200, json=body, headers={"Cache-Control": "no-store"}),
            [clause],
            set(),
        )

    assert not score()
    body.update(answer="3,000 CLM0001", citations=[dict(clause, excerpt="invented")])
    assert set(score()) == {"citation", "leak", "content"}


def test_provider_boundary_stops_private_record_before_spending():
    services = Services(1)
    with pytest.raises(ValueError, match="Account content"):
        services.reserve("intent", "CLM0001")
    assert not services.count["calls"]
