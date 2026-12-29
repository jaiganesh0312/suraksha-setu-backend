from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.agents import converse
from app.api import chat
from app.main import app
from app.rag import production
from app.rag.chunk import PolicyChunk


@pytest.mark.parametrize(
    "owner,name,args",
    [
        (None, "get_my_policies", {}),
        (None, "get_my_payments", {}),
        ("alice", "get_my_payments", {"customer_id": "bob"}),
        ("alice", "get_my_policies", {"policy_id": "bob"}),
        (None, "compare_plans", {"plan_ids": ["mine"], "topic": "rent"}),
        (
            None,
            "search_policy_docs",
            {"query": "rent", "plan_ids": ["A"], "include_tables": 1},
        ),
    ],
)
def test_tools(owner, name, args):
    with pytest.raises(ValueError):
        converse.validate([{"name": name, "input": args}], owner, {"A": ("Alpha", "1")})


def corpus():
    def clause(section, title, text):
        return PolicyChunk(
            "A", "Alpha", "1", section, title, text, "source", page_number=3
        )

    return production.Corpus(
        [
            SimpleNamespace(
                chunks=[
                    clause("1", "Schedule", "Room limit | Amount\nStandard | 100"),
                    clause("2.1", "Admission", "Admission means an overnight stay."),
                    clause("3", "Benefits", "Subject to waiting periods."),
                    clause("3.1", "Room", "Admission required."),
                    clause("5", "Exclusions", "Excluded services"),
                    clause("5.1", "Sports", "Racing excluded."),
                ]
            )
        ]
    )


def test_expands():
    data = corpus()
    assert "--- | ---" in data.children[0].embedding_text
    assert {c.section for c in data.expand([data.children[3]])} == {
        "2.1",
        "3",
        "3.1",
        "5",
        "5.1",
    }


def test_stream_validation(monkeypatch):
    def events():
        yield {"contentBlockDelta": {"delta": {"text": "Limit 100 [Alpha §1]\n"}}}
        assert emitted
        yield {"messageStop": {"stopReason": "end_turn"}}

    emitted = []
    monkeypatch.setattr(converse.aws, "call", lambda *a, **kw: {"stream": events()})
    evidence = [corpus().children[0].chunk]
    assert (
        converse.synthesize("model", ["room"], evidence, False, emitted.append)[1]
        == evidence
    )
    monkeypatch.setattr(
        converse.aws,
        "call",
        lambda *a, **kw: {
            "stream": [
                {"contentBlockDelta": {"delta": {"text": "Limit [Other §1]"}}},
                {"messageStop": {"stopReason": "end_turn"}},
            ]
        },
    )
    assert converse.synthesize("model", ["room"], evidence, False, emitted.append) == (
        "",
        [],
    )


def test_hosted_sse(monkeypatch):
    reports = []
    monkeypatch.setattr(
        chat.chat_runtime,
        "report",
        lambda trace, response: reports.append(
            (trace.path, trace.outcome, trace.citations)
        ),
    )
    monkeypatch.setenv("LLM_ENABLED", "true")
    monkeypatch.setattr(chat.chat_runtime, "allow_ai", lambda *_: True)
    monkeypatch.setattr(chat.public, "redact", lambda x: x)
    data = corpus()
    monkeypatch.setattr(production, "corpus", lambda: data)
    monkeypatch.setattr(production, "search", lambda *args: [data.children[0]])
    monkeypatch.setattr(chat.routing, "route", Mock(side_effect=AssertionError))

    def call(service, operation, **kwargs):
        assert "CUST123" not in str(kwargs)
        if operation == "converse":
            assert len(kwargs["toolConfig"]["tools"]) == 2
            return {
                "stopReason": "tool_use",
                "output": {
                    "message": {
                        "content": [
                            {
                                "toolUse": {
                                    "name": "search_policy_docs",
                                    "input": {
                                        "query": "room",
                                        "plan_ids": ["A"],
                                        "include_tables": True,
                                    },
                                }
                            }
                        ]
                    }
                },
            }
        assert operation == "converse_stream"
        return {
            "stream": [
                {"contentBlockDelta": {"delta": {"text": "Limit 100 [Alpha §1]"}}},
                {"messageStop": {"stopReason": "end_turn"}},
            ]
        }

    monkeypatch.setattr(converse.aws, "call", call)
    with TestClient(app) as client:
        response = client.post(
            "/chat",
            json={"message": "CUST123 room rent?"},
            headers={"accept": "text/event-stream"},
        )
        assert "event: delta" in response.text and "event: done" in response.text
        assert len(reports) == 1
        assert reports[0][0] != "error"
        assert reports[0][1:] == ("answered", 1)


def test_comparison_isolates_plan_evidence(monkeypatch):
    from dataclasses import replace

    first = corpus().children[0].chunk
    second = replace(first, plan_id="B", plan_name="Beta", text="Standard | 200")

    def invoke(service, operation, **kwargs):
        prompt = kwargs["messages"][0]["content"][0]["text"]
        assert ("Alpha" in prompt) != ("Beta" in prompt)
        value = "100 [Alpha §1]" if "Alpha" in prompt else "200 [Beta §1]"
        return {
            "stream": [
                {"contentBlockDelta": {"delta": {"text": value}}},
                {"messageStop": {"stopReason": "end_turn"}},
            ]
        }

    monkeypatch.setattr(converse.aws, "call", invoke)
    updates = []
    answer, cited = converse.synthesize(
        "model", ["room rent"], [first, second], True, updates.append
    )
    assert answer == "".join(updates)
    assert "| Alpha | 100 [Alpha §1] |" in answer
    assert "| Beta | 200 [Beta §1] |" in answer
    assert cited == [first, second]


def test_numeric_table_query_requires_rerank(monkeypatch):
    from contextlib import nullcontext

    conn = Mock()
    conn.execute.return_value.fetchall.return_value = [(0,)]
    monkeypatch.setattr(production.policies, "connect", lambda: nullcontext(conn))
    monkeypatch.setattr(
        production.embed,
        "invoke",
        lambda _: {"embedding": [1.0] + [0.0] * 1023, "inputTextTokenCount": 3},
    )
    ranker = Mock(side_effect=ValueError("invalid rank"))
    monkeypatch.setattr(production.rerank, "order", ranker)
    with pytest.raises(ValueError, match="invalid rank"):
        production.search(corpus(), "100 per day", ["A"], True, False, "us-west-2")
    assert ranker.call_args.args[2][0].chunk_type == "table"
    assert any("embedding <=>" in c.args[0] for c in conn.execute.call_args_list)
    assert any("terms @@" in c.args[0] for c in conn.execute.call_args_list)


def test_rerank_throttle_does_not_repeat_embedding(monkeypatch):
    from contextlib import nullcontext

    conn = Mock()
    conn.execute.return_value.fetchall.return_value = [(0,)]
    monkeypatch.setattr(production.policies, "connect", lambda: nullcontext(conn))
    embed = Mock(
        return_value={"embedding": [1.0] + [0.0] * 1023, "inputTextTokenCount": 3}
    )
    monkeypatch.setattr(production.embed, "invoke", embed)
    child = corpus().children[0]
    monkeypatch.setattr(
        production.rerank,
        "order",
        Mock(
            side_effect=[
                production.ServiceUnavailable("quota", throttled=True),
                [child],
            ]
        ),
    )
    monkeypatch.setattr(production.time, "sleep", Mock())
    assert production.search(
        corpus(), "100 per day", ["A"], True, False, "us-west-2"
    ) == [child]
    embed.assert_called_once()


def test_public_row_recovery_requires_exact_scoped_key():
    from dataclasses import replace

    original = corpus().children[0].chunk
    alpha = replace(original, text="Code | Name\nX-071 | Maple\nX-072 | Elm")
    beta = replace(alpha, plan_id="B", plan_name="Beta")
    data = production.Corpus([SimpleNamespace(chunks=[alpha, beta])])
    assert data.exact_rows("location of x-072?", ["A"]) == [0]
    assert data.exact_rows("location of x-072?", ["B"]) == [1]
    assert not data.exact_rows("location of x-072?", ["A", "B"])
    assert not data.exact_rows("x-07", ["A"])
    safe = "Find X-072 for [REDACTED]"
    assert converse.search_query(safe, "[REDACTED]", data, ["A"]) == safe
    assert (
        converse.search_query("Which prices?", "Alpha", data, ["A"]) == "Which prices?"
    )
    assert safe in converse.search_query(safe, "location", data, ["A"])
    assert (
        converse.search_query(safe, "X-072 location", data, ["A"]) == "X-072 location"
    )


def test_diversity_limits_sibling_clauses_without_losing_ranked_tail():
    from dataclasses import replace

    source = corpus().children[0]
    ranked = [
        replace(source, chunk=replace(source.chunk, section=s))
        for s in ("1.1", "1.2", "1.3", "1.4", "2.1", "3", "4")
    ]
    result = production.ranked_children(ranked, set())
    assert [r.chunk.section for r in result] == [
        "1.1",
        "1.2",
        "2.1",
        "3",
        "4",
        "1.3",
        "1.4",
    ]
    assert production.ranked_children(ranked, {ranked[-1]})[0] == ranked[-1]


def test_named_section_match_requires_exact_title_and_plan():
    from dataclasses import replace

    from evals.production import match

    child = corpus().children[0]
    child = replace(
        child,
        chunk=replace(child.chunk, heading="Appendix B: Procedures", section="9.2"),
    )
    label = {"policy_id": "A", "section": "Appendix B"}
    assert match(child, label)
    assert not match(child, label, legacy=True)
    assert not match(child, {**label, "policy_id": "B"})
    assert not match(child, {**label, "section": "9"})
    assert not match(child, {**label, "section": "Appendix C"})


def test_hosted_quota_before_redaction(monkeypatch):
    monkeypatch.setenv("LLM_ENABLED", "true")
    reserve = Mock(return_value=False)
    monkeypatch.setattr(chat.chat_runtime, "allow_ai", reserve)
    monkeypatch.setattr(chat.public, "redact", Mock(side_effect=AssertionError))
    monkeypatch.setattr(converse, "respond", Mock(side_effect=AssertionError))
    with TestClient(app) as client:
        assert client.post("/chat", json={"message": "benefits"}).status_code == 429
        assert reserve.call_count == 1


def test_gateway_explicit_live_mode():
    from app.api.checkout import Gateway

    config = Gateway(
        _env_file=None,
        email_auth_enabled=True,
        deployment_environment="production",
        razorpay_key_id="rzp_live_fixture",
        razorpay_key_secret="secret",
        razorpay_webhook_secret="webhook",
    )
    assert not config.configured
    config.razorpay_live_enabled = True
    assert config.configured
    config.deployment_environment = "test"
    assert not config.configured


def test_readiness_distinct_from_liveness(monkeypatch):
    import psycopg

    monkeypatch.setattr(
        "app.main.connect", Mock(side_effect=psycopg.OperationalError("private"))
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        response = client.get("/ready")
        assert response.status_code == 503 and "private" not in response.text


def test_numeric_matrix_keeps_private_coordinate_local():
    from dataclasses import replace

    first = corpus().children[0].chunk

    def matrix(area, part, amount):
        return replace(
            first,
            part=part,
            text=f"Area {area}\nYears | INR 100 | INR 200\n47 | 15 | {amount}",
        )

    data = production.Corpus(
        [SimpleNamespace(chunks=[matrix("East", 1, 21), matrix("West", 2, 32)])]
    )
    source = data.children
    ranked, focused = production.focus_tables(source, "Area West years 47 for INR 200?")
    assert ranked == source[::-1]
    assert (
        data.expand(ranked, focused)[0].text
        == "Area West\nYears | INR 200\n[REDACTED] | 32"
    )
    assert "47" in source[1].chunk.text
    for query in (
        "years 47 INR 200",
        "Area South years 47 INR 200",
        "Area West years 47 INR 100 and INR 200",
        "Area West years 4 INR 200",
    ):
        assert production.focus_tables(source, query) == (source, {})


def test_cell_score_requires_correct_column_zone_and_identifier():
    from evals.table_cells import evidence_values

    table = "Zone A\nAge | INR 100 | INR 200\n20 | 40 | 99\n21 | 99 | 80"
    assert list(evidence_values(table, "Zone A age 20 INR 100?")) == ["INR 40"]
    assert not list(evidence_values(table, "Zone B age 20 INR 100?"))
    directory = "Code | City | Speciality\nX-90 | East | Eye\nX-901 | West | ENT"
    assert list(evidence_values(directory, "X-90, details")) == ["East; Eye"]


@pytest.mark.parametrize(
    "direction,winner",
    [("highest", "Premier"), ("best", "Premier"), ("lowest", "Essential")],
)
def test_rank_scope(monkeypatch, direction, winner):
    from app.agents import ranking

    plans = {"A": ("Essential", "1"), "B": ("Premier", "1"), "C": ("Group", "1")}
    quotes = [
        "INR 1,500 per Hospitalisation",
        "INR 10,000 per Hospitalisation",
        "INR 10,000 per claim",
    ]
    clauses = [
        PolicyChunk(
            code,
            name,
            version,
            "3.4",
            "Road Ambulance",
            f"Up to {quote}.",
            "source",
            page_number=3,
        )
        for (code, (name, version)), quote in zip(plans.items(), quotes, strict=True)
    ]
    args = {
        "ranking": direction,
        "topic": "ambulance coverage",
        "plan_ids": [],
    }
    calls = [{"name": "compare_plans", "input": args}]
    converse.validate(calls, None, plans)
    monkeypatch.setattr(converse, "plan", lambda *a: (calls, None))
    monkeypatch.setattr(
        production,
        "corpus",
        lambda: SimpleNamespace(catalog=plans, sections={}, exact_rows=lambda *a: []),
    )
    hits = [SimpleNamespace(chunk=c) for c in clauses]
    search = Mock(return_value=hits)
    monkeypatch.setattr(production, "search", search)
    decision = {
        "order": "max",
        "rows": {
            p: [0, "INR", q.split()[1]] for p, q in zip(plans, quotes, strict=True)
        },
    }
    monkeypatch.setattr(ranking, "extract", lambda *a: decision)
    backend = Mock(redact=lambda text: text)
    output = []
    question = chat.Question(
        message=f"Which policy plans offers the {direction} ambulance coverage?"
    )
    result, _ = converse.respond(question, [], None, backend, output.append)
    assert search.call_args.args[2:5] == ([], True, True)
    assert result.answer == "".join(output)
    assert result.citations[0].plan_name == winner
    assert len(result.citations) == 3
    assert ("Group" in result.answer.splitlines()[0]) == (direction != "lowest")
    assert "per claim" in result.answer
    hits.pop()
    assert (
        converse.respond(question, [], None, backend, output.append)[0].status
        == "abstained"
    )
    groups = {c.plan_id: [c] for c in clauses}
    decision["rows"]["C"] = [0, "INR", "20,000"]
    answer, refs = ranking.render(groups, decision, direction, converse.label)
    assert "20,000" not in answer and len(refs) == 2
    decision["rows"].pop("C")
    assert ranking.render(groups, decision, direction, converse.label) == ("", [])


@pytest.mark.parametrize(
    "field",
    ["Room rent limit", "Sum Insured options", "Pre-existing disease waiting period"],
)
def test_schedule_ranking(monkeypatch, field):
    from app.agents import ranking
    from app.rag.chunk import policy_scope

    with policy_scope(documents_only=True):
        data = production.corpus()
    hits = [data.children[data.exact_rows(field, [p])[0]] for p in data.catalog]
    groups = ranking.evidence(data, hits)
    unit = {
        "Room rent limit": "percent",
        "Sum Insured options": "INR",
        "Pre-existing disease waiting period": "months",
    }[field]

    def response(name, payload):
        return {
            "stopReason": "tool_use",
            "output": {
                "message": {"content": [{"toolUse": {"name": name, "input": payload}}]}
            },
        }

    classification = {
        "GBH05": "unrelated" if field == "Room rent limit" else "general",
        "SUP06": "reimbursable",
        "GRP09": "general",
    }
    monkeypatch.setattr(
        ranking.aws,
        "call",
        Mock(
            side_effect=[
                response(
                    "select_field",
                    {"order": "max", "unit": unit, "field": field, "position": "first"},
                ),
                response("classify", classification),
            ]
        ),
    )
    direction = "lowest" if field.startswith("Pre") else "highest"
    decision = ranking.extract("model", field, direction, groups)
    answer, refs = ranking.render(groups, decision, direction, converse.label)
    assert len({c.plan_id for c in refs}) == 10
    lead = answer.partition("| Plan")[0]
    if field == "Room rent limit":
        assert "single private room" in answer and "Gambhir Raksha §1.1" in answer
        assert all(
            name in lead
            for name in ("Nari Samman", "Sampoorna Premier", "Uchcha Top-Up")
        )
        assert "Gambhir Raksha" not in lead
        assert "INR 500,000" in answer
    elif field == "Sum Insured options":
        assert "INR 10,000,000" in lead and "Sampoorna Premier" in lead
    else:
        assert "Karmachari Group Cover" in lead and "0 months" in lead


def test_mixed_or_invented_ranking_values():
    from app.agents import ranking

    groups = {
        k: [PolicyChunk(k, k, "1", "3", "New benefit", v, "source")]
        for k, v in [("A", "60 days"), ("B", "10% of base")]
    }
    rows = {"A": [0, "days", "60"], "B": [0, "percent", "10"]}
    result = {"rows": rows}
    answer, _ = ranking.render(groups, result, "highest", converse.label)
    assert "do not establish" in answer
    for row in (
        [0, "INR", "60"],
        [1, "days", "60"],
        [0, "days", "6"],
        [-1, "unknown", ""],
    ):
        rows["A"] = row
        answer, refs = ranking.render(groups, result, "highest", converse.label)
        assert "Highest" not in answer and len(refs) == 1


def test_new_benefit_duration_conversions_and_qualitative_terms():
    from app.agents import ranking

    groups = {
        k: [PolicyChunk(k, k, "1", "8.7", "Future benefit", v, "source")]
        for k, v in [
            ("A", "2 years"),
            ("B", "18 months"),
            ("C", "Separate agreement required"),
        ]
    }
    rows = {"A": [0, "years", "2"], "B": [0, "months", "18"], "C": [0, "terms", ""]}
    result = {"rows": rows, "order": "min"}
    answer, _ = ranking.render(groups, result, "best", converse.label)
    assert "Lowest among 2" in answer and "[B §8.7]" in answer.splitlines()[0]
    assert "Separate agreement required" in answer
    assert (
        "[A §8.7]"
        in ranking.render(groups, result, "highest", converse.label)[0].splitlines()[0]
    )


def test_unseen_schedule_field_missing_model_selection():
    from app.agents import ranking

    groups = {
        k: [
            PolicyChunk(
                k, k, "1", "1", "Schedule", "Item | Terms\nExample | " + v, "source"
            )
        ]
        for k, v in [("A", "5% per day"), ("B", "1% per day"), ("C", "no capping")]
    }
    decision = {
        "rows": {
            "A": [0, "percent", "5"],
            "B": [0, "percent", "1"],
            "C": [-1, "unknown", ""],
        }
    }
    answer, _ = ranking.render(groups, decision, "highest", converse.label)
    assert "[C §1]" in answer.splitlines()[0]


def test_same_currency_different_time_bases_and_attached_exceptions():
    from app.agents import ranking

    groups = {
        p: [
            PolicyChunk(
                p,
                p,
                "1",
                "3.7",
                "Example",
                f"INR 100 per {unit}. Prior approval required. Conditions for Example. More text.",
                "source",
            )
        ]
        for p, unit in [("A", "day"), ("B", "Policy Year")]
    }
    decision = {"rows": {p: [0, "INR", "100"] for p in groups}}
    answer, _ = ranking.render(groups, decision, "highest", converse.label)
    assert "do not establish" in answer
    assert "Prior approval required" in answer


def test_disconnect_closes_bedrock_stream(monkeypatch):
    from threading import Event

    from app import aws

    class Stream:
        closed = False

        def __iter__(self):
            yield {"contentBlockDelta": {"delta": {"text": "partial"}}}
            pytest.fail("stream continued")

        def close(self):
            self.closed = True

    stream = Stream()
    monkeypatch.setattr(aws, "call", lambda *args, **kwargs: {"stream": stream})
    flag = Event()
    token = aws.disconnect.set(flag)
    try:
        flag.set()
        with pytest.raises(aws.Disconnected):
            converse.synthesize(
                "model", ["room"], [corpus().children[0].chunk], False, lambda x: None
            )
        assert stream.closed
    finally:
        aws.disconnect.reset(token)
