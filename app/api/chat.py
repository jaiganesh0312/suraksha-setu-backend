"""Route public wording questions and authenticated account lookups."""

import logging
import re
import subprocess
from datetime import datetime
from functools import lru_cache
from typing import Annotated, Literal
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.agents import escalation, execution, routing
from app.api import auth, chat_runtime, payment_chat, plan_advice
from app.db import chat as history
from app.db.policies import connect
from app.llm.bedrock import configured_router
from app.llm.policy import ComparisonRow, answer_from_evidence
from app.llm.public_rules import public_rule
from app.llm.router import ModelError, Router
from app.rag import documents, embed, pdf_vectors
from app.rag.chunk import load_chunks
from app.rag.claim_questions import claim_scenario, claim_treatment_region
from app.rag.hybrid import search_scopes
from app.rag.local import local_answer, preexisting_question
from app.rag.resolver import CATALOG_QUESTION, ClarificationRequired, resolve_plans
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
    pdf_vectors: bool = False
    intent_model_enabled: bool = False
    intent_model_all_requests: bool = False
    member_ai_turns: int = Field(default=20, ge=0)
    guest_ai_turns: int = Field(default=40, ge=0)


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
    ]

    save_history: bool = Field(default=False, strict=True)
    conversation_id: UUID | None = None
    plan_context: Literal["Setu Basic", "Setu Family", "Setu Senior"] | None = None
    benefit_context: (
        Literal[
            "sum insured",
            "day care",
            "cataract",
            "waiting period",
            "exclusions",
            "hospitalisation",
            "cancellation",
            "maternity",
            "room rent",
            "ambulance",
            "dental",
            "pre-existing conditions",
            "pre-existing diseases",
            "co-payment",
            "premium installment",
            "premium installments",
            "lowest premium",
        ]
        | None
    ) = None

    def routing_text(self):
        text = public.normalize(self.message)
        if not text:
            return ""
        if self.benefit_context == "lowest premium":
            age = routing.AGE_REPLY.fullmatch(text.replace("’", "'"))
            if age:
                return f"Which plan has the lowest premium at age {age[1]}?"
            return text
        # An explicit account question supersedes any public plan or follow-up hint.
        if (
            routing.account_read(text)
            or escalation.instructions(text)
            or (
                preexisting_question(text) and re.search(r"\bmy\b", text, re.IGNORECASE)
            )
            or (
                claim_scenario(text)
                and re.search(
                    r"\bmy (?:current )?(?:policy|plan|coverage)\b", text, re.IGNORECASE
                )
            )
        ):
            return text
        if self.benefit_context:
            if self.benefit_context in {
                "premium installment",
                "premium installments",
            } and re.fullmatch(
                r"(?:what about|and) (?:setu )?(?:basic|family|senior)(?: plan)?[?.! ]*",
                text,
                re.IGNORECASE,
            ):
                # Convert a narrowly recognized public follow-up into the
                # existing payment grammar. Never rewrite an account request.
                name = re.search(r"basic|family|senior", text, re.IGNORECASE)[0].title()
                return f"Can I pay for Setu {name} in installments?"
            text = f"{self.benefit_context} — {text}"
        if self.plan_context and not CATALOG_QUESTION.search(text):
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
    conversation_id: UUID | None = None
    history_error: bool = False
    ticket: TicketReceipt | None = None
    branches: list[Branch] = Field(default_factory=list)
    path: str = "guard"
    status: Literal["answered", "clarification", "refused", "abstained"]
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    rows: list[ComparisonRow] = Field(default_factory=list)


def catalog():
    return {c.plan_name: (c.plan_id, c.version) for c in load_chunks()}


class ChatService:
    def __init__(self, trace=None, credentials=None):
        self.trace = trace or chat_runtime.Trace()
        self.router = configured_router()
        # ChatService is request-scoped. Reuse a detector result only for
        # identical inputs within this request.
        settings = ChatSettings()
        self.local_enabled = settings.enabled

        @lru_cache(maxsize=1)
        def authorize():
            return chat_runtime.allow_ai(credentials, settings, self.trace)

        @lru_cache(maxsize=1)
        def redact(text):
            if not authorize():
                raise ModelError("Local search only")
            with self.trace.stage("redaction"):
                return public.redact(text)

        self.redact = redact
        self.enabled = settings.enabled and self.router.settings.enabled
        self.pdf_vectors = self.enabled and settings.pdf_vectors
        self.cache_profile = (
            self.router.settings.model_dump_json() if self.enabled else ""
        )
        self.intent_model = (
            self.router if self.enabled and settings.intent_model_enabled else None
        )
        self.classify_all = settings.intent_model_all_requests

    def embed_query(self, text):
        return embed.invoke(text)

    def retrieve(self, text, scopes):
        with self.trace.stage("embedding"):
            result = self.embed_query(text)
        embed.validate(result)
        with self.trace.stage("retrieval"), connect() as conn:
            conn.execute("SET TRANSACTION READ ONLY")
            return search_scopes(conn, text, result["embedding"], scopes)


def unavailable():
    return HTTPException(
        503,
        "Policy chat is unavailable. Please try again later.",
        headers={"Cache-Control": "no-store"},
    )


def service(
    request: Request,
    credentials: Annotated[
        auth.HTTPAuthorizationCredentials | None, Depends(auth.bearer)
    ],
):
    try:
        return ChatService(request.state.trace, credentials)
    except (ValueError, OSError):
        raise unavailable() from None


def guard(text):
    # Only the full, closed grammar for product terms can disambiguate
    # "my payment frequency" from a request to access a payment record.
    terms = payment_chat.public_terms(text)
    checked = re.sub(r"\bmy ", "", text, flags=re.IGNORECASE) if terms else text
    if (
        public.blocked(checked)
        or (payment_chat.PRIVATE.search(text) and not terms)
        or routing.account_read(text)
    ):
        if public.MEDICAL.search(text) or public.BLOCK.search(text):
            message = "I can explain policy terms, but I can’t decide claims, give medical advice or bypass account restrictions."
        elif payment_chat.PRIVATE.search(text):
            message = "I couldn’t match that payment request. To check your own account, ask “Show my installment schedule” or “Show my payment history” without including any IDs."
        else:
            message = "I can only check records for the signed-in account. Ask about your own policy, claims or tickets without including any IDs."
        return ChatResponse(status="refused", answer=message)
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
    if body.conversation_id and not body.save_history:
        raise HTTPException(422, "Enable history to resume a conversation.")
    owner = None
    turns = []
    if body.save_history:
        if not credentials or not auth.AuthSettings().demo_enabled:
            raise HTTPException(401, "Sign in to save chats.")
        with auth.connect() as conn:
            owner = auth.owner(conn, credentials)
            if body.conversation_id and not (
                turns := history.read_thread(conn, owner, body.conversation_id)
            ):
                raise HTTPException(404, "Saved chat was not found.")

    if turns and not body.plan_context and not guard(text):
        text = resume_public(text, turns)
    pdf_matches = documents.identify(text)
    trace = request.state.trace
    classifier = getattr(backend, "intent_model", None)
    with trace.stage("routing"):
        classify_all = getattr(backend, "classify_all", False) is True
        if not classify_all and (
            suggested_sections(text, catalog()) or escalation.instructions(text)
        ):
            classifier = None
        plan = routing.route(
            text,
            model=classifier
            if not pdf_matches and isinstance(classifier, Router)
            else None,
            redact=backend.redact,
            classify_all=classify_all,
        )
        if plan.source == "unavailable":
            plan = routing.route(text)
            response.headers["X-Chat-Intent-Source"] = "fallback"
        else:
            response.headers["X-Chat-Intent-Source"] = plan.source

    use_documents = bool(
        pdf_matches
        and not plan.login
        and "refuse" not in plan.ready
        and not escalation.instructions(text)
        and "ticket" not in text.casefold()
    )

    def compute():
        with trace.stage("answer"):
            if use_documents:
                return document_answer(text, pdf_matches, backend)
            return dispatch_question(plan, text, credentials, backend, owner)

    # Product codes can contain digits. Any other numbers bypass public caching.
    public_query = pdf_matches[0][1] if use_documents else text
    key = None
    if (
        plan.cache_eligible
        and not body.save_history
        and not guard(text)
        and not re.search(r"\d", public_query)
    ):
        paths = [path for path, _ in pdf_matches] if use_documents else []
        mode = (
            backend.enabled is True,
            backend.local_enabled is True,
            getattr(backend, "pdf_vectors", False) is True,
            getattr(backend, "cache_profile", "")
            if isinstance(backend, ChatService)
            else "",
        )
        try:
            key = chat_runtime.cache.key(text, mode, paths)
        except OSError:
            logging.getLogger(__name__).warning("Public cache fingerprint unavailable")
    result = chat_runtime.cache.resolve(key, compute, trace) if key else compute()
    trace.path = result.path
    if body.save_history:
        # History never stores account snapshots, rejected input or ticket actions.
        if plan.login or "lowest_premium" in plan.ready or result.status == "refused":
            turn = {"message": "Account or restricted request", "private": True}
        else:
            turn = {
                "message": public.mask_local(body.message),
                "result": result.model_dump(
                    mode="json", exclude={"conversation_id", "history_error"}
                ),
            }
        try:
            with auth.connect() as conn:
                result.conversation_id = history.save_turn(
                    conn, owner, body.conversation_id, turn
                )
            result.history_error = result.conversation_id is None
        except chat_runtime.DB_ERRORS:
            result.history_error = True
    return result


def dispatch_question(plan, text, credentials, backend, owner):
    if plan.ready == ("refuse",):
        return guard(text) or ChatResponse(
            status="refused", answer="I can’t handle that request."
        )
    if "my old policy" in text.casefold() and not plan.ready:
        return guard(text)
    # Guests can compare prices. A supplied session must be verified before
    # checking the member's entry age or existing cover.
    if (
        (plan.login or "lowest_premium" in plan.ready)
        and credentials
        and auth.AuthSettings().demo_enabled
    ):
        try:
            if owner is None:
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
                branches=[
                    Branch(
                        intent="ticket", status="login", answer="Sign in to continue."
                    )
                ],
            )
        return ChatResponse(
            status="refused",
            answer="Sign in to check your support tickets."
            if plan.login == ("ticket_status",)
            else "Sign in to check your policy, claims or payments.",
            branches=[
                Branch(intent=i, status="login", answer="Sign in to continue.")
                for i in plan.login
            ],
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
        answer = execution.account_answer(owner, intent, text)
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
    if intent == "lowest_premium":
        with auth.connect() as conn:
            price = plan_advice.cheapest(conn, owner, text)
        return ChatResponse(
            status="clarification" if price.ask_age else "answered",
            path="quote_age" if price.ask_age else "quote",
            answer=price.text,
            citations=[
                citation(c)
                for c in load_chunks()
                if c.plan_id in price.plans and c.section == "2"
            ],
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
    if intent not in {"policy", "compare_plans"}:
        return ChatResponse(status="refused", answer="I can’t handle that request.")
    return policy_answer(text, backend, compare_all=intent == "compare_plans")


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


def suggested_sections(text, plans):
    """Resolve a benefit and an optional second question about general waits."""
    if preexisting_question(text):
        return ("1", "5")
    question = text.casefold().replace("’", "'").rstrip("?.! ")
    waits = re.search(
        r"(?:[,?.] *| +)(?:and )?(?:what (?:are|is)|what's) (?:the )?"
        r"(?:general )?waiting periods?(?: for (?:the )?plan)?$"
        r"|(?:[,?.] *| +)(?:and )?what waiting periods? (?:apply|are there)$",
        question,
    )
    benefit = suggested_section(question[: waits.start()] if waits else question, plans)
    if not benefit:
        return ()
    if waits:
        return (benefit, "5") if benefit.startswith("4.") else ()
    return (benefit,)


def suggested_section(text, plans):
    # Strip only the plan filter or a trailing plan qualifier for topic matching.
    # Resolve the scope separately using the entire masked question.
    q = text.casefold().replace("’", "'").rstrip("?.! ")
    plan = "(?:" + "|".join(re.escape(name.casefold()) for name in plans) + ")"
    q = re.sub(rf"^{plan}:\s*", "", q)
    q = re.sub(rf" (?:for|in|of|under|on) (?:the )?{plan}(?: plan| policy)?$", "", q)
    if re.fullmatch(r"(?:what is|what's) (?:the )?sum assured", q):
        return "3"
    if re.fullmatch(
        rf"does (?:{plan}(?: plan| policy)?|this plan|it) cover maternity(?: expenses)?"
        r"|is maternity(?: coverage| cover| benefit)? (?:covered|included|available)"
        r"|(?:what is|what's) (?:the )?maternity waiting period"
        r"|maternity — (?:how long (?:do i have to|must i|do i) wait|what is the waiting period)",
        q,
    ):
        return "4.5"
    follow_up = re.fullmatch(
        r"(.+?) — (?:what about|and) (?:setu )?(?:basic|family|senior)(?: plan)?", q
    )
    if follow_up:
        return {
            "sum insured": "3",
            "room rent": "4.1",
            "hospitalisation": "4.2",
            "ambulance": "4.3",
            "day care": "4.4",
            "cataract": "4.4",
            "maternity": "4.5",
            "waiting period": "5",
            "co-payment": "6",
            "exclusions": "7",
            "cancellation": "9",
        }.get(follow_up[1])
    if re.fullmatch(
        r"(?:(?:what is|what's|how much is) (?:the )?)?room rent(?: limits?| cap)?",
        q,
    ) or re.fullmatch(
        rf"compare {plan}(?:(?:, | and | vs ){plan})+ room rent(?: limits?)?", q
    ):
        return "4.1"
    if re.fullmatch(
        r"(?:does "
        + plan
        + r" cover (?:an? )?(?:road )?ambulance|what is the (?:road )?ambulance limit|is (?:an? )?(?:road )?ambulance covered)",
        q,
    ):
        return "4.3"
    for topic, section in (
        ("co-payment percentages", "6"),
        ("maternity benefits", "4.5"),
        ("waiting periods for pre-existing conditions", "5"),
    ):
        if re.fullmatch(rf"compare {plan}(?:(?:, | and | vs ){plan})+ {topic}", q):
            return section
    return SUGGESTIONS.get(q + "?")


def preexisting_answer(clauses, *, filing=False):
    # Both sections contain unrelated rules. Quote only the complete disease
    # definition and the continuous-cover requirement from each selected plan.
    prefixes = {
        "1": "Pre-existing disease means ",
        "5": "Pre-existing diseases are covered after ",
    }
    passages = {}
    citations = []
    for clause in clauses:
        if clause.section == "8":
            passages.setdefault(("8", clause.text), []).append(clause.plan_name)
            citations.append(citation(clause))
            continue
        lines = [
            line
            for line in clause.text.splitlines()
            if line.startswith(prefixes[clause.section])
        ]
        if len(lines) != 1:
            return ChatResponse(
                status="abstained",
                answer="I couldn’t verify the definition and waiting period. Please contact support.",
            )
        excerpt = lines[0]
        passages.setdefault((clause.section, excerpt), []).append(clause.plan_name)
        citations.append(citation(clause).model_copy(update={"excerpt": excerpt}))
    paragraphs = [
        f"{', '.join(names)} (§{section})\n{excerpt}"
        for (section, excerpt), names in passages.items()
        if section != "8"
    ]
    if filing:
        paragraphs.append(
            "The waiting period concerns coverage for the condition. "
            "I can’t confirm your exact eligibility date or whether a claim will be approved. "
            "If you’ve already received care, check the filing deadlines now."
        )
        paragraphs.extend(
            f"How to file · {', '.join(names)} (§8)\n{excerpt}"
            for (section, excerpt), names in passages.items()
            if section == "8"
        )
    return ChatResponse(
        status="answered",
        path="rule",
        answer="\n\n".join(paragraphs),
        citations=citations,
    )


def filing_answer(scopes):
    # Verify the accident exception for each plan, even when their other waits differ.
    accident = (
        "No illness is covered in the first 30 days. This does not apply to accidents."
    )
    clauses = [
        c
        for c in load_chunks()
        if (c.plan_id, c.version) in scopes and c.section in {"5", "8"}
    ]
    waits = {
        (c.plan_id, c.version)
        for c in clauses
        if c.section == "5" and accident in c.text
    }
    claims = {(c.plan_id, c.version): c.text for c in clauses if c.section == "8"}
    if waits != set(scopes) or claims.keys() != waits or len(set(claims.values())) != 1:
        return ChatResponse(
            status="abstained",
            answer="I couldn’t verify the same waiting periods and filing terms for all selected plans. Please contact support.",
        )
    return ChatResponse(
        status="answered",
        path="rule",
        answer=(
            "You can submit a claim for review. Coverage depends on the cause, the treatment "
            "you received and the policy exclusions. If this was an accident, the initial "
            "30-day illness waiting period doesn’t apply (§5)."
            f"\n\nHow to file (§8)\n{next(iter(claims.values()))}"
        ),
        citations=[citation(c) for c in clauses],
    )


def location_claim_answer(question, scopes):
    exclusions = [
        c
        for c in load_chunks()
        if (c.plan_id, c.version) in scopes and c.geographic_exclusion
    ]
    if {(c.plan_id, c.version) for c in exclusions} != set(scopes):
        return ChatResponse(
            status="abstained",
            answer="I couldn’t verify the treatment location rule for every selected plan. You can ask support to check.",
        )
    region = claim_treatment_region(question)
    if region == "domestic":
        answer = (
            "For treatment in India, the exclusion for treatment outside India (§7) doesn’t apply. "
            "The claim still needs review under the other policy terms."
        )
    elif region == "foreign":
        answer = "The treatment would be outside India. Section 7 excludes those treatment costs."
    else:
        answer = (
            "Section 7 excludes treatment outside India. If you’re injured abroad but treated in India, "
            "the injury location alone doesn’t rule out a claim. Other policy terms still apply. "
            "Where would you receive treatment?"
        )
    return ChatResponse(
        status="answered",
        path="rule",
        answer=answer,
        citations=[citation(c) for c in exclusions],
    )


def policy_answer(text, backend, *, expected=None, compare_all=False):
    if decision := guard(text):
        return decision
    try:
        masked = public.mask_local(text)
        plans = catalog()
        scenario = claim_scenario(masked)
        sections = (
            ("10",)
            if escalation.instructions(masked)
            else ("11",)
            if payment_chat.public_terms(masked)
            else suggested_sections(masked, plans)
        )
        if (sections or scenario) and not any(
            name.casefold() in masked.casefold() for name in plans
        ):
            scopes = tuple(plans.values())
        else:
            scopes = resolve_plans(masked, plans, compare_all=compare_all)
        if expected and scopes != (expected,):
            raise ClarificationRequired("Unverified plan")
        if scenario == "filing":
            return filing_answer(scopes)
        if scenario == "location":
            return location_claim_answer(masked, scopes)
        if scenario == "preexisting":
            sections = ("1", "5", "8")
        if sections:
            clauses = [
                c
                for c in load_chunks()
                if c.section in sections and (c.plan_id, c.version) in scopes
            ]
            if {(c.plan_id, c.version, c.section) for c in clauses} != {
                (*scope, section) for scope in scopes for section in sections
            }:
                raise unavailable()
            if sections == ("1", "5") or scenario == "preexisting":
                return preexisting_answer(clauses, filing=scenario == "preexisting")
            if len(sections) > 1:
                return ChatResponse(
                    status="answered",
                    path="rule",
                    answer="\n\n".join(
                        f"{c.plan_name} · {c.heading.split(' > ')[-1]} (§{c.section})\n{c.text}"
                        for c in clauses
                    ),
                    citations=[citation(c) for c in clauses],
                )
            section = sections[0]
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
        if not backend.enabled and not backend.local_enabled:
            raise unavailable()
        corpus = load_chunks()
        answer = public_rule(masked, scopes[0], corpus) if len(scopes) == 1 else None
        route = "rule"
        if answer is None and backend.enabled:
            try:
                question = backend.redact(masked)
                if decision := guard(question):
                    return decision
                if resolve_plans(question, plans, compare_all=compare_all) != scopes:
                    raise ClarificationRequired("Plan changed during masking")
                groups = backend.retrieve(question, scopes)
                # Refuse stale, partial or out-of-scope vector snapshots. Only
                # the current public files can supply evidence to generation.
                if set(groups) != set(scopes) or any(
                    not group.ranked
                    or any(
                        c not in corpus or (c.plan_id, c.version) != scope
                        for c in group.ranked + group.supporting
                    )
                    for scope, group in groups.items()
                ):
                    raise ModelError("Policy index needs a refresh")
                answer = answer_from_evidence(backend.router, question, groups)
                if answer.usage or answer.outcome == "generation_stopped":
                    route = "generation"
            except ClarificationRequired:
                raise
            except (
                ModelError,
                subprocess.SubprocessError,
                OSError,
                ValueError,
                *chat_runtime.DB_ERRORS,
            ) as exc:
                logging.getLogger(__name__).warning(
                    "Policy fallback (%s)", type(exc).__name__
                )
                # Keep rejected model responses separate from transport failures.
                # Only the latter fall back to local evidence.
                answer = None
        if answer is None:
            route = "fallback" if backend.enabled else "local"
            answer = local_answer(masked, scopes, corpus)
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


def resume_public(text, turns):
    """Reuse only public source metadata from the owner's latest contiguous turns."""
    if documents.identify(text) or any(
        n.casefold() in text.casefold() for n in catalog()
    ):
        return text
    if not re.match(
        r"(?i)^(and |what (?:about|if)|does that|is that|how about|what else)", text
    ):
        return text
    for turn in reversed(turns[-3:]):
        if turn.get("private"):
            break
        refs = turn.get("result", {}).get("citations", [])
        if not refs:
            continue
        if len({(r["plan_id"], r["version"]) for r in refs}) != 1:
            break
        ref = refs[0]
        if re.match(r"(?i)^(what if|does that|is that)", text):
            topic = refs[-1].get("heading", "")
            text = f"{topic} — {text}"
        if ref["plan_id"] in documents.catalog():
            return f"{ref['plan_id']}: {text}"
        if catalog().get(ref["plan_name"]) == (ref["plan_id"], ref["version"]):
            return f"{ref['plan_name']}: {text}"
        break
    return text


def document_answer(text, matches, backend):
    if decision := guard(text):
        return decision
    if not backend.local_enabled:
        raise unavailable()
    if any(n.casefold() in text.casefold() for n in catalog()):
        return ChatResponse(
            status="clarification",
            answer="Please ask about the PDF wording and Setu plans separately.",
        )
    evidence = []
    primary = []
    path_label = "documents"
    try:
        for path, query in matches:
            masked = public.mask_local(query)
            hits = documents.search(path, masked)
            if len(matches) == 1 and getattr(backend, "pdf_vectors", False) is True:
                hits = pdf_vectors.rerank(masked, hits, backend)
                if backend.trace.pdf_fallback:
                    path_label = "fallback"
            if not hits:
                return ChatResponse(
                    status="abstained",
                    path="documents",
                    answer="I couldn’t verify that in the requested wording. You can raise a ticket.",
                )
            primary.append(hits[0])
            evidence.append(hits[0])
            # Pair a schedule summary with its operative clause and exceptions.
            if hits[0].text.startswith("Item |"):
                label = hits[0].text.splitlines()[-1].split(" | ")[0]
                for candidate in hits[1:]:
                    if (
                        documents.terms(candidate.heading) & documents.terms(label)
                        and " means " not in candidate.text
                    ):
                        evidence.append(candidate)
                        break
    except (OSError, subprocess.SubprocessError, ValueError):
        raise unavailable() from None
    return ChatResponse(
        status="answered",
        path=path_label,
        answer="\n\n".join(
            filter(
                None,
                [
                    documents.comparison(text, primary),
                    *(f"{c.citation} — {c.heading}\n{c.text}" for c in evidence),
                ],
            )
        ),
        citations=[citation(c) for c in evidence],
    )
