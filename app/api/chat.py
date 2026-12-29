"""Route public wording questions and authenticated account lookups."""

import json
import logging
import re
import subprocess
from contextlib import nullcontext
from datetime import datetime
from functools import lru_cache
from threading import Event
from time import monotonic
from typing import Annotated, Literal
from uuid import UUID

import anyio
import psycopg
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app import aws
from app.agents import escalation, execution, routing
from app.api import auth, chat_runtime, payment_chat, plan_advice
from app.db import chat as history
from app.db.plan_scope import restrict_plans
from app.llm import followup, synthesis
from app.llm.bedrock import configured_router
from app.llm.policy import ComparisonRow, answer_from_evidence
from app.llm.public_rules import public_rule
from app.llm.router import ModelError, Router
from app.rag import document_rules, documents, embed, local, pipeline
from app.rag.chunk import load_chunks, metadata, policy_scope, product_pattern
from app.rag.claim_questions import claim_scenario, claim_treatment_region
from app.rag.local import benefit_sections, preexisting_question
from app.rag.resolver import CATALOG_QUESTION, ClarificationRequired, resolve_plans
from app.rag.settings import settings as retrieval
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
    rerank_region: str | None = Field(default=None, pattern=r"^[a-z]{2}-[a-z]+-\d$")
    synthesis_model: str = "apac.amazon.nova-pro-v1:0"
    pdf_vectors: bool = False
    document_selection: bool = False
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
    plan_context: str | None = None
    benefit_context: str | None = None

    @field_validator("plan_context")
    @classmethod
    def known_plan(cls, value):
        if retrieval.documents_only:
            with policy_scope(documents_only=True):
                if value is not None and value not in documents.labels():
                    raise ValueError("Unknown public plan")
                return value
        if (
            value is not None
            and value not in catalog()
            and value not in documents.labels()
        ):
            raise ValueError("Unknown public plan")
        return value

    @field_validator("benefit_context")
    @classmethod
    def known_benefit(cls, value):
        if value is not None and value not in metadata()["benefit_context"]:
            raise ValueError("Unknown benefit")
        return value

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
                rf"(?:what about|and) {product_pattern(short=True)}(?: plan)?[?.! ]*",
                text,
                re.IGNORECASE,
            ):
                # Convert a narrowly recognized public follow-up into the
                # existing payment grammar. Never rewrite an account request.
                label = re.search(product_pattern(short=True), text, re.IGNORECASE)[0]
                name = next(
                    n
                    for n in [*catalog(), *metadata()["aliases"]]
                    if n.casefold() == label.casefold()
                )
                name = metadata()["aliases"].get(name, name)
                return f"Can I pay for {name} in installments?"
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
        self.redacted = False
        self.synthesis_model = settings.synthesis_model
        self.local_enabled = settings.enabled

        @lru_cache(maxsize=1)
        def authorize():
            return chat_runtime.allow_ai(credentials, settings, self.trace)

        @lru_cache(maxsize=1)
        def redact(text):
            if not authorize():
                raise ModelError("Local search only")
            with self.trace.stage("redaction"):
                masked = public.redact(text)
                self.redacted |= masked != text or "[REDACTED]" in masked
                return masked

        self.authorize = authorize
        self.redact = redact
        self.enabled = settings.enabled and self.router.settings.enabled
        self.rerank_region = settings.rerank_region if self.enabled else None
        if retrieval.documents_only and self.enabled and not self.rerank_region:
            self.rerank_region = "us-west-2"
        self.pdf_vectors = self.enabled and settings.pdf_vectors
        self.document_selection = self.enabled and settings.document_selection
        self.topic = None
        self.cache_profile = (
            (self.router.settings.model_dump_json(), self.rerank_region)
            if self.enabled
            else ""
        )
        self.intent_model = (
            self.router if self.enabled and settings.intent_model_enabled else None
        )
        self.classify_all = settings.intent_model_all_requests

    def embed_query(self, text):
        with self.trace.stage("embedding"):
            return embed.invoke(text)

    def retrieve(self, text, scopes):
        if self.topic:
            labels = [
                label.split(" > ")[-1]
                for label, topic in metadata()["topics"].items()
                if topic == self.topic
            ]
            text = " ".join([text, *dict.fromkeys(labels)])
        with self.trace.stage("retrieval"):
            return pipeline.hybrid(
                self,
                text,
                pipeline.scoped(documents.markdown(scopes)),
                limit=3,
                already_redacted=True,
            )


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
        if public.MEDICAL.search(text) or public.block_pattern().search(text):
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
async def chat(
    body: Question,
    request: Request,
    credentials: Annotated[
        auth.HTTPAuthorizationCredentials | None, Depends(auth.bearer)
    ],
    response: Response,
    backend: Annotated[ChatService, Depends(service)],
):
    response.headers["Cache-Control"] = "no-store"
    # Keep synchronous boto3, psycopg and PDF extraction out of the event loop
    # and out of the default FastAPI worker budget used by other endpoints.
    if not hasattr(request.app.state, "chat_limiter"):
        request.app.state.chat_limiter = chat_runtime.chat_limiter()
    start = monotonic()

    def run(emit=None):
        request.state.trace.duration("queue", start)
        with policy_scope(documents_only=retrieval.documents_only):
            if retrieval.documents_only:
                with documents.catalog_snapshot() as paths, restrict_plans(paths):
                    return handle_chat(
                        body, request, credentials, response, backend, emit
                    )
            return handle_chat(body, request, credentials, response, backend, emit)

    limiter = request.app.state.chat_limiter
    if "text/event-stream" in request.headers.get("accept", ""):

        async def events():
            send, receive = anyio.create_memory_object_stream(16)
            disconnected = Event()

            async def produce():
                async with send:

                    def push(delta):
                        anyio.from_thread.run(send.send, ("delta", delta))

                    aws.disconnect.set(disconnected)
                    try:
                        result = await anyio.to_thread.run_sync(
                            run, push, limiter=limiter
                        )
                        await send.send(("done", result.model_dump(mode="json")))
                    except HTTPException as exc:
                        await send.send(
                            ("error", {"status": exc.status_code, "detail": exc.detail})
                        )

                    except (
                        aws.Disconnected,
                        anyio.BrokenResourceError,
                        anyio.ClosedResourceError,
                    ):
                        return
                    except Exception as exc:  # noqa: BLE001 - SSE headers already sent
                        trace = request.state.trace
                        trace.outcome = "error"
                        logging.getLogger(__name__).error(
                            "chat stream request=%s failure=%s",
                            trace.id,
                            type(exc).__name__,
                        )
                        await send.send(
                            (
                                "error",
                                {
                                    "status": 500,
                                    "detail": "Chat unavailable. Please try again.",
                                },
                            )
                        )

            async with anyio.create_task_group() as group, receive:
                group.start_soon(produce)
                try:
                    async for event, payload in receive:
                        yield f"event: {event}\ndata: {json.dumps(payload)}\n\n"

                finally:
                    disconnected.set()

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )
    return await anyio.to_thread.run_sync(run, limiter=limiter)


def handle_chat(body, request, credentials, response, backend, emit=None):
    hosted = (
        retrieval.documents_only
        and isinstance(backend, ChatService)
        and backend.enabled
    )
    text = public.normalize(body.message) if hosted else body.routing_text()
    if not text:
        raise HTTPException(422, "Enter a policy question.")
    if request.query_params:
        raise HTTPException(422, "Query parameters are not accepted.")
    if body.conversation_id and not body.save_history:
        raise HTTPException(422, "Enable history to resume a conversation.")
    owner = None
    turns = []
    if body.save_history:
        if not credentials or not auth.AuthSettings().accounts_enabled:
            raise HTTPException(401, "Sign in to save chats.")
        with auth.connect() as conn:
            owner = auth.owner(conn, credentials)
            if body.conversation_id and not (
                turns := history.read_thread(conn, owner, body.conversation_id)
            ):
                raise HTTPException(404, "Saved chat was not found.")

    if hosted:
        from app.agents import converse

        if credentials and not owner:
            if not auth.AuthSettings().accounts_enabled:
                raise HTTPException(401, "Sign in again.")
            with auth.connect() as conn:
                owner = auth.owner(conn, credentials)
        private = False

        def compute():
            nonlocal private
            if not backend.authorize():
                if backend.trace.ai == "meter_unavailable":
                    raise unavailable()
                raise HTTPException(
                    429, "AI turn limit reached. Please try again later."
                )
            result, private = converse.respond(
                body, turns, owner, backend, emit or (lambda _: None)
            )
            return result

        key = None
        if (
            not credentials
            and not owner
            and not turns
            and not body.save_history
            and not body.benefit_context
            and not public.blocked(text)
            and not public.PII.search(text)
            and not public.PERSONAL.search(text)
            and not {"my", "mine", "our", "me", "i", "we"}.intersection(
                re.findall(r"\w+", text.casefold())
            )
        ):
            try:
                key = chat_runtime.cache.key(
                    text,
                    (
                        "hosted-v1",
                        backend.cache_profile,
                        backend.synthesis_model,
                        body.plan_context,
                    ),
                    documents.catalog().values(),
                )
            except OSError:
                logging.getLogger(__name__).warning(
                    "Hosted cache fingerprint unavailable"
                )
        try:
            if key:
                result = chat_runtime.cache.resolve(
                    key,
                    compute,
                    backend.trace,
                    may_store=lambda r: (
                        not private
                        and not backend.redacted
                        and r.path in {"policy", "compare_plans"}
                    ),
                )
                if backend.trace.cache == "hit" and emit:
                    emit(result.answer)
            else:
                result = compute()
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            OSError,
            ModelError,
            BotoCoreError,
            ClientError,
            *chat_runtime.DB_ERRORS,
        ) as exc:
            logging.getLogger(__name__).warning(
                "Hosted chat failed: %s", type(exc).__name__
            )
            raise unavailable() from None
        return finish(body, owner, result, request.state.trace, private)

    if retrieval.documents_only:
        if re.search(r"\bsetu[ _-]+(?:basic|family|senior)\b", text, re.IGNORECASE):
            return guard(text) or ChatResponse(
                status="clarification", answer="Please choose a current plan."
            )
        # Do not resolve a follow-up across a retired product.
        for pos in range(len(turns) - 1, -1, -1):
            refs = turns[pos].get("result", {}).get("citations", [])
            if any(ref["plan_id"] not in documents.catalog() for ref in refs):
                turns = turns[pos + 1 :]
                break
    if turns and not body.plan_context and not guard(text):
        with request.state.trace.stage("rewrite"):
            text = resume_public(text, turns, backend)
    pdf_matches = documents.identify(text)
    if pdf_matches and document_rules.public_claim_free(pdf_matches[0][1]):
        text = re.sub(
            r"\ba clean claims? record\b",
            "a claim-free period",
            text,
            flags=re.IGNORECASE,
        )
        pdf_matches = documents.identify(text)
    if pdf_matches and document_rules.public_renewal_terms(pdf_matches[0][1]):
        text = re.sub(
            r"\b(?:my|our) (?:individual )?claims? (?:history|experience)\b",
            "individual claims experience",
            text,
            flags=re.IGNORECASE,
        )
        pdf_matches = documents.identify(text)
    if pdf_matches and document_rules.public_coordination(pdf_matches[0][1]):
        text = re.sub(
            r"\banother (?:insurance )?policy\b",
            "a second policy",
            text,
            flags=re.IGNORECASE,
        )
        pdf_matches = documents.identify(text)
    if not pdf_matches and (
        benefit_sections(text)
        or (retrieval.documents_only and suggested_sections(text, {}))
    ):
        pdf_matches = [(path, text) for path in documents.catalog().values()]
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

    if isinstance(backend, ChatService):
        backend.topic = plan.topic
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
        and not credentials
        and not body.save_history
        and not guard(text)
        and not re.search(r"\d", public_query)
    ):
        paths = [path for path, _ in pdf_matches] if use_documents else []
        mode = (
            backend.enabled is True,
            backend.local_enabled is True,
            getattr(backend, "pdf_vectors", False) is True,
            getattr(backend, "document_selection", False) is True,
            getattr(backend, "cache_profile", "")
            if isinstance(backend, ChatService)
            else "",
        )
        try:
            key = chat_runtime.cache.key(text, mode, paths)
        except OSError:
            logging.getLogger(__name__).warning("Public cache fingerprint unavailable")
    result = chat_runtime.cache.resolve(key, compute, trace) if key else compute()
    return finish(
        body, owner, result, trace, plan.login or "lowest_premium" in plan.ready
    )


def finish(body, owner, result, trace, private):
    trace.path = result.path
    trace.citations = len(result.citations)
    trace.outcome = result.status
    if body.save_history:
        # History never stores account snapshots, rejected input or ticket actions.
        if private or result.status == "refused":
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
        and auth.AuthSettings().accounts_enabled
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
            logging.getLogger(__name__).warning(
                "Chat branch failure (%s)", type(exc).__name__
            )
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
            question, scope = execution.owned_question(
                owner, text, catalog(), documents.wording_version
            )
            matches = documents.identify(question)
            if matches:
                if len(matches) != 1:
                    raise ClarificationRequired("Please ask about one verified policy.")
                return document_answer(question, matches, backend, expected=scope)
            if scope not in catalog().values():
                raise ClarificationRequired(
                    "I can’t verify the wording version for your policy."
                )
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
                if c.plan_id in price.plans and c.topic == "eligibility"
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
    if retrieval.documents_only:
        matches = documents.identify(text)
        if not matches and (benefit_sections(text) or suggested_sections(text, {})):
            matches = [(path, text) for path in documents.catalog().values()]
        if matches:
            return document_answer(text, matches, backend)
        return guard(text) or ChatResponse(
            status="clarification", answer="Which current plan would you like to check?"
        )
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
def suggestions():
    return {
        question: next((c.section for c in load_chunks() if c.topic == topic), None)
        for question, topic in metadata()["suggestions"].items()
    }


def suggested_sections(text, plans):
    """Resolve a benefit and an optional second question about general waits."""
    if preexisting_question(text):
        return ("definitions", "wait")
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
        return (benefit, "wait") if benefit in metadata()["related"] else ()
    return (benefit,)


def suggested_section(text, plans):
    # Strip only the plan filter or a trailing plan qualifier for topic matching.
    # Resolve the scope separately using the entire masked question.
    q = text.casefold().replace("’", "'").rstrip("?.! ")
    plan = (
        "(?:" + "|".join(re.escape(name.casefold()) for name in plans) + ")"
        if plans
        else r"(?!)"
    )
    q = re.sub(rf"^{plan}:\s*", "", q)
    q = re.sub(rf" (?:for|in|of|under|on) (?:the )?{plan}(?: plan| policy)?$", "", q)
    if re.fullmatch(r"(?:what is|what's) (?:the )?sum assured", q):
        return "sum_insured"
    if re.fullmatch(
        rf"does (?:{plan}(?: plan| policy)?|this plan|it) cover maternity(?: expenses)?"
        r"|is maternity(?: coverage| cover| benefit)? (?:covered|included|available)"
        r"|(?:what is|what's) (?:the )?maternity waiting period"
        r"|maternity — (?:how long (?:do i have to|must i|do i) wait|what is the waiting period)",
        q,
    ):
        return "maternity"
    follow_up = re.fullmatch(
        rf"(.+?) — (?:what about|and) {product_pattern(short=True)}(?: plan)?", q
    )
    if follow_up:
        return {
            "sum insured": "sum_insured",
            "room rent": "room",
            "hospitalisation": "hospitalisation",
            "ambulance": "ambulance",
            "day care": "day_care",
            "cataract": "day_care",
            "maternity": "maternity",
            "waiting period": "wait",
            "co-payment": "copay",
            "exclusions": "exclusion",
            "cancellation": "cancellation",
        }.get(follow_up[1])
    if re.fullmatch(
        r"(?:(?:what is|what's|how much is) (?:the )?)?room rent(?: limits?| cap)?",
        q,
    ) or re.fullmatch(
        rf"compare {plan}(?:(?:, | and | vs ){plan})+ room rent(?: limits?)?", q
    ):
        return "room"
    if re.fullmatch(
        r"(?:does "
        + plan
        + r" cover (?:an? )?(?:road )?ambulance|what is the (?:road )?ambulance limit|is (?:an? )?(?:road )?ambulance covered)",
        q,
    ):
        return "ambulance"
    for topic, section in (
        ("co-payment percentages", "copay"),
        ("maternity benefits", "maternity"),
        ("waiting periods for pre-existing conditions", "wait"),
    ):
        if re.fullmatch(rf"compare {plan}(?:(?:, | and | vs ){plan})+ {topic}", q):
            return section
    return metadata()["suggestions"].get(q + "?")


def preexisting_answer(clauses, *, filing=False):
    # Both sections contain unrelated rules. Quote only the complete disease
    # definition and the continuous-cover requirement from each selected plan.
    prefixes = metadata()["preexisting_prefixes"]
    filing_sections = {c.section for c in clauses if c.topic == "claims"}
    passages = {}
    citations = []
    for clause in clauses:
        if clause.topic == "claims":
            passages.setdefault((clause.section, clause.text), []).append(
                clause.plan_name
            )
            citations.append(citation(clause))
            continue
        lines = [
            line
            for line in clause.text.splitlines()
            if line.startswith(prefixes[clause.topic])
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
        if section not in filing_sections
    ]
    if filing:
        paragraphs.append(
            "The waiting period concerns coverage for the condition. "
            "I can’t confirm your exact eligibility date or whether a claim will be approved. "
            "If you’ve already received care, check the filing deadlines now."
        )
        paragraphs.extend(
            f"How to file · {', '.join(names)} (§{section})\n{excerpt}"
            for (section, excerpt), names in passages.items()
            if section in filing_sections
        )
    return ChatResponse(
        status="answered",
        path="rule",
        answer="\n\n".join(paragraphs),
        citations=citations,
    )


def filing_answer(scopes):
    # Verify the accident exception for each plan, even when their other waits differ.
    clauses = [
        c
        for c in load_chunks()
        if (c.plan_id, c.version) in scopes and c.topic in {"wait", "claims"}
    ]
    waits = {}
    claims = {}
    for c in clauses:
        scope = (c.plan_id, c.version)
        if c.topic == "claims":
            claims[scope] = (c.section, c.text)
        elif match := re.search(
            r"No illness is covered in the first (\d+) days\. This does not apply to accidents\.",
            c.text,
        ):
            waits[scope] = (c.section, match[1])
    if (
        waits.keys() != set(scopes)
        or len(set(waits.values())) != 1
        or claims.keys() != waits.keys()
        or len(set(claims.values())) != 1
    ):
        return ChatResponse(
            status="abstained",
            answer="I couldn’t verify the same waiting periods and filing terms for all selected plans. Please contact support.",
        )
    wait_section, days = next(iter(waits.values()))
    claim_section, terms = next(iter(claims.values()))
    return ChatResponse(
        status="answered",
        path="rule",
        answer=(
            "You can submit a claim for review. Coverage depends on the cause, the treatment "
            "you received and the policy exclusions. If this was an accident, the initial "
            f"{days}-day illness waiting period doesn’t apply (§{wait_section})."
            f"\n\nHow to file (§{claim_section})\n{terms}"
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
    labels = ", ".join(dict.fromkeys(c.section for c in exclusions))
    region = claim_treatment_region(question)
    if region == "domestic":
        answer = (
            f"For treatment in India, the exclusion for treatment outside India (§{labels}) doesn’t apply. "
            "The claim still needs review under the other policy terms."
        )
    elif region == "foreign":
        answer = f"The treatment would be outside India. Section {labels} excludes those treatment costs."
    else:
        answer = (
            f"Section {labels} excludes treatment outside India. If you’re injured abroad but treated in India, "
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
            ("grievances",)
            if escalation.instructions(masked)
            else ("premium",)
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
            sections = ("definitions", "wait", "claims")
        if sections:
            clauses = [
                c
                for c in load_chunks()
                if c.topic in sections and (c.plan_id, c.version) in scopes
            ]
            if {(c.plan_id, c.version, c.topic) for c in clauses} != {
                (*scope, section) for scope in scopes for section in sections
            }:
                raise unavailable()
            if sections == ("definitions", "wait") or scenario == "preexisting":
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
                by_plan.setdefault((c.plan_name, c.section), []).append(c.text)
            by_text = {}
            for (name, number), parts in by_plan.items():
                by_text.setdefault((number, "\n".join(parts)), []).append(name)
            return ChatResponse(
                status="answered",
                path="rule",
                answer=(
                    "Sign in and send “Raise a support ticket”. No ticket was opened.\n\n"
                    if section == "grievances"
                    else ""
                )
                + "\n\n".join(
                    f"{', '.join(names)} (§{section})\n{body}"
                    for (section, body), names in by_text.items()
                ),
                citations=[citation(c) for c in clauses],
            )
        if not backend.enabled and not backend.local_enabled:
            raise unavailable()
        return answer_indices(
            text,
            masked,
            documents.markdown(scopes),
            backend,
            plans=plans,
            compare_all=compare_all,
        )
    except ClarificationRequired:
        return ChatResponse(
            status="clarification",
            answer=f"Which plan would you like to check? Choose {', '.join(catalog())}, or ask for a comparison.",
        )
    except (
        ModelError,
        subprocess.SubprocessError,
        psycopg.Error,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as exc:
        logging.getLogger(__name__).error(
            "Policy response unavailable (%s)", type(exc).__name__
        )
        raise unavailable() from None


def resume_public(text, turns, backend=None):
    """Reuse only public source metadata from the owner's latest contiguous turns."""
    if documents.identify(text) or any(
        n.casefold() in text.casefold() for n in catalog()
    ):
        return text
    if guard(text) or routing.account_read(text) or "ticket" in text.casefold():
        return text
    intents = routing.signals(text)
    if any(i not in {"policy", "clarify"} for i in intents):
        return text
    if backend is not None and isinstance(
        getattr(backend, "intent_model", None), Router
    ):
        resolved = followup.resolve(text, turns, backend)
        if resolved:
            ref, topic = resolved
            return bind_reference(text, ref, topic) if ref else text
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
        topic = (
            refs[-1].get("heading", "")
            if re.match(r"(?i)^(what if|does that|is that)", text)
            else ""
        )
        return bind_reference(text, refs[0], topic)
    return text


def bind_reference(text, ref, topic):
    """Allow only a current public label and heading, never model-provided actions."""
    scope = (ref["plan_id"], ref["version"])
    path = documents.catalog().get(scope[0])
    if path:
        chunks = documents.index(path).chunks
        label = scope[0]
    else:
        chunks = load_chunks()
        label = ref["plan_name"]
    if not any(
        (c.plan_id, c.version) == scope
        and c.plan_name == ref["plan_name"]
        and (not topic or topic == c.heading)
        for c in chunks
    ):
        return text
    if topic and (
        public.blocked(topic)
        or routing.account_read(topic)
        or "ticket" in topic.casefold()
    ):
        return text
    return f"{label}: " + (f"{topic} — " if topic else "") + text


def response_from_evidence(answer, route, sources, required=()):
    if answer.outcome == "clarification" or answer.abstained:
        return ChatResponse(
            status="clarification"
            if answer.outcome == "clarification"
            else "abstained",
            answer=answer.text,
            path=route,
        )
    if {(c.plan_id, c.version) for c in answer.evidence} != set(sources):
        raise unavailable()
    extra = [c for c in required if c not in answer.evidence]
    evidence = [*answer.evidence, *extra]
    if any(c not in sources[c.plan_id, c.version].chunks for c in evidence):
        raise unavailable()
    return ChatResponse(
        status="answered",
        path=route,
        answer=answer.text
        + "".join(f"\n{c.citation} — {c.heading}: {c.text}" for c in extra),
        rows=list(answer.rows),
        citations=[citation(c) for c in evidence],
    )


def answer_indices(text, masked, indices, backend, *, plans=None, compare_all=False):
    """One retrieval and selection boundary for all resolved public scopes."""
    sources = pipeline.scoped(indices)
    scopes = tuple(sources)
    sections = plans is not None
    if sections and len(scopes) == 1:
        rule = public_rule(masked, scopes[0], indices[0].chunks)
        if rule:
            return response_from_evidence(rule, "rule", sources)
    if not sections and document_rules.unresolved(masked, indices):
        return ChatResponse(
            status="clarification",
            path="documents",
            answer="Which benefit, limit or policy condition do you mean?",
        )
    route = "local" if sections else "documents"
    required = ()
    groups = None
    select = (
        backend.enabled
        if sections
        else getattr(backend, "document_selection", False) is True
    )
    try:
        if not sections:
            with backend.trace.stage("retrieval"):
                groups = pipeline.retrieve(
                    masked, sources, backend, for_selection=select
                )
            groups, required = pipeline.complete(masked, sources, groups)
            if backend.trace.pdf_fallback is True:
                route = "fallback"
                select = False
            if pipeline.exact_only(masked, groups) or any(
                not g.ranked or document_rules.public_consent(masked, g.ranked)
                for g in groups.values()
            ):
                # Candidates admitted for the selector must never become direct answers.
                if select:
                    groups = None
                select = False
        if select:
            question = backend.redact(masked)
            if decision := guard(question):
                return decision
            if sections:
                if resolve_plans(question, plans, compare_all=compare_all) != scopes:
                    raise ClarificationRequired("Plan changed during masking")
                groups = backend.retrieve(question, scopes)
            pipeline.validate(groups, sources)
            with (
                backend.trace.stage("selection")
                if isinstance(backend, ChatService)
                else nullcontext()
            ):
                answer = answer_from_evidence(backend.router, question, groups)
            route = (
                "generation"
                if not sections
                or answer.usage
                or answer.outcome == "generation_stopped"
                else "rule"
            )
            return response_from_evidence(answer, route, sources, required)
    except ClarificationRequired:
        raise
    except (
        ModelError,
        subprocess.SubprocessError,
        OSError,
        ValueError,
        *chat_runtime.DB_ERRORS,
    ) as exc:
        logging.getLogger(__name__).warning("Policy fallback (%s)", type(exc).__name__)
        if isinstance(backend, ChatService):
            backend.trace.fallback = type(exc).__name__
        route = "fallback"
        groups = None
    if groups is None:
        groups = pipeline.offline(masked, sources, sections=sections)
        if not sections:
            groups, required = pipeline.complete(masked, sources, groups)
    if any(not g.ranked for g in groups.values()):
        return ChatResponse(
            status="abstained",
            path=route,
            answer="I couldn’t verify that in the requested wording. You can raise a ticket.",
        )
    pipeline.validate(groups, sources)
    if sections:
        evidence = tuple(
            dict.fromkeys(c for g in groups.values() for c in g.ranked + g.supporting)
        )
        return response_from_evidence(local.render(masked, evidence), route, sources)
    primary = [g.ranked[0] for g in groups.values()]
    evidence = []
    for scope, group in groups.items():
        chosen = [
            group.ranked[0],
            *(c for c in required if (c.plan_id, c.version) == scope),
        ]
        linked = {topic for hit in chosen for topic in hit.links}
        evidence.extend(chosen)
        evidence.extend(
            c
            for c in sources[scope].chunks
            if c.topic in linked and c.applicable(masked)
        )
    evidence = list(dict.fromkeys(evidence))
    intro = (
        documents.comparison(text, primary)
        if len(primary) > 1
        else synthesis.summary(text, evidence)
    )
    return ChatResponse(
        status="answered",
        path=route,
        answer="\n\n".join(
            filter(
                None,
                [intro, *(f"{c.citation} — {c.heading}\n{c.text}" for c in evidence)],
            )
        ),
        citations=[citation(c) for c in evidence],
    )


def document_answer(text, matches, backend, *, expected=None):
    if decision := guard(text):
        return decision
    if not backend.local_enabled:
        raise unavailable()
    try:
        with (
            backend.trace.stage("index")
            if isinstance(backend, ChatService)
            else nullcontext()
        ):
            query, indices = documents.scoped_indices(matches)
        if expected and (
            len(indices) != 1 or tuple(pipeline.scoped(indices)) != (expected,)
        ):
            return ChatResponse(
                status="clarification", answer="Please ask about one verified policy."
            )
        if (topic := benefit_sections(query)) and (
            result := shared_terms(indices, topic)
        ):
            return result
        return answer_indices(text, public.mask_local(query), indices, backend)
    except documents.AmbiguousDocument:
        return ChatResponse(
            status="clarification",
            answer="Please name one product or ask for a comparison.",
        )
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        logging.getLogger(__name__).warning(
            "Document retrieval unavailable (%s)", type(exc).__name__
        )
        raise unavailable() from None


def shared_terms(indices, topic):
    """Group identical published terms, keeping a citation for each product."""
    groups = {}
    refs = []
    cataract = topic == "Specified Diseases and Procedures"
    for index in indices:
        clauses = [c for c in index.chunks if c.heading == topic]
        if len(clauses) != 1:
            return None
        clause = clauses[0]
        body = clause.text
        if cataract:
            match = re.match(
                r"The following are not payable until (\d+) months of continuous coverage, "
                r"unless caused by an Accident: Cataract;",
                body,
            )
            if match:
                body = f"{match[1]} months of continuous coverage, unless caused by an accident."
            elif body != "No specific disease waiting period applies.":
                return None
        groups.setdefault(body, []).append(clause.plan_name)
        refs.append(citation(clause))
    if not refs:
        return None
    lines = [
        "Cataract surgery waiting periods"
        if cataract
        else "Refunds during the free-look period"
    ]
    lines.extend(f"{', '.join(names)}\n{body}" for body, names in groups.items())
    if cataract:
        lines.append("Other coverage conditions and waiting periods may still apply.")
    return ChatResponse(
        status="answered", path="rule", answer="\n\n".join(lines), citations=refs
    )
