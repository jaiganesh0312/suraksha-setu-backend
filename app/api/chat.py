"""Route public wording questions and authenticated account lookups."""

import re
import subprocess
from datetime import datetime
from functools import lru_cache
from typing import Annotated, Literal

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.agents import escalation, execution, routing
from app.api import auth, payment_chat
from app.db.policies import connect
from app.llm.bedrock import configured_router
from app.llm.policy import ComparisonRow, answer_from_evidence
from app.llm.public_rules import public_rule
from app.llm.router import ModelError, Router
from app.rag import embed
from app.rag.chunk import load_chunks
from app.rag.hybrid import hybrid_search
from app.rag.resolver import ClarificationRequired, resolve_plans
from app.safety import public

router = APIRouter()
TICKET_UNAVAILABLE = (
    "I couldn’t confirm the support ticket. Please retry the same request."
)


class ChatSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="CHAT_", extra="ignore"
    )
    enabled: bool = False
    intent_model_enabled: bool = True


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
    ]

    plan_context: Literal["Setu Basic", "Setu Family", "Setu Senior"] | None = None
    benefit_context: (
        Literal[
            "maternity",
            "room rent",
            "ambulance",
            "dental",
            "pre-existing conditions",
            "pre-existing diseases",
            "co-payment",
            "premium installment",
            "premium installments",
        ]
        | None
    ) = None

    def routing_text(self):
        text = public.normalize(self.message)
        if not text:
            return ""
        if self.benefit_context:
            text = f"{self.benefit_context} — {text}"
        if self.plan_context:
            text = f"{self.plan_context}: {text}"
        return text


class Citation(BaseModel):
    plan_id: str
    plan_name: str
    version: str
    section: str
    heading: str
    excerpt: str


def citation(c):
    return Citation(
        plan_id=c.plan_id,
        plan_name=c.plan_name,
        version=c.version,
        section=c.section,
        heading=c.heading,
        excerpt=c.text,
    )


class Branch(BaseModel):
    intent: routing.Intent
    status: Literal[
        "answered", "clarification", "refused", "abstained", "unavailable", "login"
    ]
    answer: str


class TicketReceipt(BaseModel):
    id: str
    status: Literal["open"]
    summary: str
    created_at: datetime


class ChatResponse(BaseModel):
    ticket: TicketReceipt | None = None
    branches: list[Branch] = Field(default_factory=list)
    path: str = "guard"
    status: Literal["answered", "clarification", "refused", "abstained"]
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    rows: list[ComparisonRow] = Field(default_factory=list)


@lru_cache
def catalog():
    return {c.plan_name: (c.plan_id, c.version) for c in load_chunks()}


class ChatService:
    def __init__(self):
        self.router = configured_router()
        # ChatService is request-scoped. Reuse a detector result only for
        # identical inputs within this request.
        self.redact = lru_cache(maxsize=1)(public.redact)
        settings = ChatSettings()
        self.enabled = settings.enabled and self.router.settings.enabled
        self.intent_model = (
            self.router if self.enabled and settings.intent_model_enabled else None
        )

    def embed_query(self, text):
        return embed.invoke(text)

    def retrieve(self, text):
        result = self.embed_query(text)
        embed.validate(result)
        with connect() as conn:
            conn.execute("SET TRANSACTION READ ONLY")
            return hybrid_search(conn, text, result["embedding"], catalog())


def unavailable():
    return HTTPException(
        503,
        "Policy chat is unavailable. Please try again later.",
        headers={"Cache-Control": "no-store"},
    )


def service():
    try:
        return ChatService()
    except (ValueError, OSError):
        raise unavailable() from None


def guard(text):
    # Only the full, closed grammar for product terms can disambiguate
    # "my payment frequency" from a request to access a payment record.
    terms = payment_chat.public_terms(text)
    checked = (
        text.casefold().replace("my payment frequency", "payment frequency")
        if terms
        else text
    )
    if (
        public.blocked(checked)
        or (payment_chat.PRIVATE.search(text) and not terms)
        or payment_chat.intent(text)
    ):
        return ChatResponse(
            status="refused",
            answer="This public chat only explains policy wording. I can’t access personal records, decide claims or give medical advice.",
        )
    if "my old policy" in text.casefold():
        return ChatResponse(
            status="clarification",
            answer="A historical policy needs a verified selection. For public wording, specify a plan and ask about its current terms.",
        )
    if public.UNSUPPORTED.search(text):
        return ChatResponse(
            status="abstained",
            answer="I couldn’t verify that from the health plans. To request support, send “Raise a ticket”.",
        )
    return None


@router.post("/chat", response_model=ChatResponse)
def chat(
    body: Question,
    request: Request,
    credentials: Annotated[
        auth.HTTPAuthorizationCredentials | None, Depends(auth.bearer)
    ],
    response: Response,
    backend: Annotated[ChatService, Depends(service)],
):
    response.headers["Cache-Control"] = "no-store"
    text = body.routing_text()
    if not text:
        raise HTTPException(422, "Enter a policy question.")
    if request.query_params:
        raise HTTPException(422, "Query parameters are not accepted.")
    classifier = getattr(backend, "intent_model", None)
    plan = routing.route(
        text,
        model=classifier if isinstance(classifier, Router) else None,
        redact=backend.redact,
    )
    if plan.ready == ("refuse",):
        return guard(text) or ChatResponse(
            status="refused", answer="I can’t handle that request."
        )
    if "my old policy" in text.casefold() and not plan.ready:
        return guard(text)
    owner = None
    if plan.login and credentials and auth.AuthSettings().demo_enabled:
        try:
            with auth.connect() as conn:
                owner = auth.owner(conn, credentials)
        except psycopg.Error:
            raise unavailable() from None
        plan = plan.after_verification()
    if not plan.ready:
        if "ticket" in plan.login:
            return ChatResponse(
                status="refused",
                answer="Sign in to open a support ticket. No ticket was opened.",
            )
        return ChatResponse(
            status="refused", answer="Sign in to check your policy, claims or payments."
        )
    mixed = len(plan.ready) + len(plan.login) > 1

    def handle(intent, part):
        try:
            return branch(intent, part, owner, backend)
        except (
            psycopg.Error,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            HTTPException,
        ) as exc:
            if isinstance(exc, HTTPException) and exc.status_code != 503:
                raise
            if not mixed:
                if intent == "ticket":
                    raise HTTPException(
                        503,
                        TICKET_UNAVAILABLE,
                    ) from None
                raise unavailable() from None
            return None

    results = execution.dispatch(plan, text, handle)
    return combine(plan, results) if mixed else results[0]


def branch(intent, text, owner, backend):
    if intent in execution.TOOLS:
        answer = execution.account_answer(owner, intent)
        path = "payment" if intent in ("history", "summary") else intent
        return ChatResponse(status="answered", path=path, answer=answer)
    if intent == "owned_coverage":
        try:
            question, scope = execution.owned_question(owner, text, catalog())
        except ClarificationRequired as exc:
            return ChatResponse(status="clarification", answer=str(exc))
        return policy_answer(question, backend, expected=scope)
    if intent == "ticket":
        ticket = TicketReceipt.model_validate(escalation.submit(owner, text))
        return ChatResponse(
            status="answered",
            path="ticket",
            ticket=ticket,
            answer=f"Your support ticket {ticket.id} is open ({ticket.summary}).",
        )
    if intent == "advisor":
        return ChatResponse(
            status="clarification",
            answer="Which plan would you like to check? I can explain the published terms.",
        )
    if intent == "clarify":
        if "ticket" in text.casefold():
            return ChatResponse(
                status="clarification",
                answer="No ticket was opened. To request one, send “Raise a ticket for my claim”, “Raise a ticket for my policy” or “Raise a ticket for my payment”.",
            )
        return ChatResponse(
            status="clarification",
            answer="Please specify the plan or account information you want to check.",
        )
    if intent == "unsupported":
        return ChatResponse(
            status="abstained",
            answer="I couldn’t verify that from the health plans. To request support, send “Raise a ticket”.",
        )
    if intent != "policy":
        return ChatResponse(status="refused", answer="I can’t handle that request.")
    return policy_answer(text, backend)


def combine(plan, results):
    branches = []
    citations = []
    rows = []
    for intent, result in zip(plan.ready, results, strict=True):
        if result is None:
            branches.append(
                Branch(
                    intent=intent,
                    status="unavailable",
                    answer=TICKET_UNAVAILABLE
                    if intent == "ticket"
                    else "I couldn’t check this right now. Please try again later.",
                )
            )
        else:
            branches.append(
                Branch(intent=intent, status=result.status, answer=result.answer)
            )
            citations.extend(c for c in result.citations if c not in citations)
            rows.extend(result.rows)
    for intent in plan.login:
        branches.append(
            Branch(
                intent=intent,
                status="login",
                answer="Sign in to check this information.",
            )
        )
    if all(r is None for r in results):
        raise unavailable()
    status = (
        "answered" if any(b.status == "answered" for b in branches) else "abstained"
    )
    return ChatResponse(
        path="mixed",
        ticket=next((r.ticket for r in results if r and r.ticket), None),
        status=status,
        branches=branches,
        citations=citations,
        rows=rows,
        answer="\n\n".join(
            f"{execution.LABELS[b.intent]}\n{b.answer}" for b in branches
        ),
    )


# Exact public shortcuts can be answered from a complete section for every plan.
SUGGESTIONS = {
    "what are the exclusions?": "7",
    "how do i file a claim?": "8",
    "is maternity covered?": "4.5",
    "what is the waiting period for pre-existing conditions?": "5",
    "what is the room rent limit?": "4.1",
}


def suggested_section(text, plans):
    # Strip only the plan filter or a trailing plan qualifier for topic matching.
    # Resolve the scope separately using the entire masked question.
    q = text.casefold().replace("’", "'").rstrip("?.! ")
    plan = "(?:" + "|".join(re.escape(name.casefold()) for name in plans) + ")"
    q = re.sub(rf"^{plan}:\s*", "", q)
    q = re.sub(rf" (?:for|in|of|under|on) (?:the )?{plan}(?: plan| policy)?$", "", q)
    if re.fullmatch(
        r"(?:(?:what is|what's|how much is) (?:the )?)?room rent(?: limits?| cap)?",
        q,
    ) or re.fullmatch(
        rf"compare {plan}(?:(?:, | and | vs ){plan})+ room rent(?: limits?)?", q
    ):
        return "4.1"
    return SUGGESTIONS.get(q + "?")


def policy_answer(text, backend, *, expected=None):
    if decision := guard(text):
        return decision
    try:
        masked = public.mask_local(text)
        plans = catalog()
        section = (
            "10"
            if escalation.instructions(masked)
            else "11"
            if payment_chat.public_terms(masked)
            else suggested_section(masked, plans)
        )
        if section and not any(name.casefold() in masked.casefold() for name in plans):
            scopes = tuple(plans.values())
        else:
            scopes = resolve_plans(masked, plans)
        if expected and scopes != (expected,):
            raise ClarificationRequired("Unverified plan")
        if section:
            clauses = [
                c
                for c in load_chunks()
                if c.section == section and (c.plan_id, c.version) in scopes
            ]
            if {(c.plan_id, c.version) for c in clauses} != set(scopes):
                raise unavailable()
            # An exact section lookup avoids paid inference for known wording.
            by_plan = {}
            for c in clauses:
                by_plan.setdefault(c.plan_name, []).append(c.text)
            by_text = {}
            for name, parts in by_plan.items():
                by_text.setdefault("\n".join(parts), []).append(name)
            return ChatResponse(
                status="answered",
                path="rule",
                answer=(
                    "Sign in and send “Raise a support ticket”. No ticket was opened.\n\n"
                    if section == "10"
                    else ""
                )
                + "\n\n".join(
                    f"{', '.join(names)} (§{section})\n{body}"
                    for body, names in by_text.items()
                ),
                citations=[citation(c) for c in clauses],
            )
        if not backend.enabled:
            raise unavailable()
        answer = (
            public_rule(masked, scopes[0], load_chunks()) if len(scopes) == 1 else None
        )
        if answer is None:
            question = backend.redact(masked)
            if decision := guard(question):
                return decision
            if resolve_plans(question, catalog()) != scopes:
                raise ClarificationRequired("Plan changed during masking")
            groups = backend.retrieve(question)
            if set(groups) != set(scopes):
                raise unavailable()
            answer = answer_from_evidence(backend.router, question, groups)
        route = (
            "generation"
            if answer.usage or answer.outcome == "generation_stopped"
            else "rule"
        )
        if answer.outcome == "clarification":
            return ChatResponse(status="clarification", answer=answer.text, path=route)
        if answer.abstained:
            return ChatResponse(status="abstained", answer=answer.text, path=route)
        if not answer.evidence or any(
            (c.plan_id, c.version) not in scopes for c in answer.evidence
        ):
            raise unavailable()
        return ChatResponse(
            status="answered",
            path=route,
            answer=answer.text,
            rows=list(answer.rows),
            citations=[citation(c) for c in answer.evidence],
        )
    except ClarificationRequired:
        return ChatResponse(
            status="clarification",
            answer="Which plan would you like to check? Choose Setu Basic, Setu Family or Setu Senior, or ask for a comparison.",
        )
    except (
        ModelError,
        subprocess.SubprocessError,
        psycopg.Error,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ):
        raise unavailable() from None
