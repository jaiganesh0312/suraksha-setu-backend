"""Stateless MCP transport. Only FastAPI supplies the authenticated owner."""

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import APIRouter, Depends, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from mcp import types
from mcp.server import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.api import auth
from app.db.customers import claims_for, open_ticket, policies_for, ticket_statuses_for
from app.db.payments import history_for, summaries_for

server = Server("SurakshaSetu")
mcp_router = APIRouter(dependencies=[Depends(auth.accounts_only)])


class PolicyInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ClaimInput(PolicyInput):
    claim_id: str | None = Field(
        default=None, pattern=r"^CLM(?:[0-9]{4,12}|-[a-fA-F0-9]{32})$"
    )


class SummaryInput(PolicyInput):
    policy_id: str | None = Field(
        default=None, pattern=r"^POL(?:[0-9]{4,12}|[a-fA-F0-9]{32})$"
    )


class HistoryInput(SummaryInput):
    pass


class TicketStatusInput(PolicyInput):
    pass


class TicketInput(PolicyInput):
    topic: Literal["policy", "claim", "payment", "other"]


TOPICS = {
    "policy": "Help with policy wording",
    "claim": "Help with a claim",
    "payment": "Help with a premium payment",
    "other": "General support request",
}
TOOLS = {
    "get_policy": (PolicyInput, "List the signed-in customer's policies."),
    "get_claim_status": (
        ClaimInput,
        "Read live claims, optionally filtered by claim ID.",
    ),
    "get_payment_summary": (
        SummaryInput,
        "Read own premium installment counts, overdue, due now, next and outstanding amounts in INR.",
    ),
    "get_payment_history": (
        HistoryInput,
        "List own premium transactions by date in INR.",
    ),
    "get_ticket_status": (
        TicketStatusInput,
        "Read the signed-in customer's support ticket numbers, topics and statuses.",
    ),
    "create_ticket": (
        TicketInput,
        "Open or reuse a support ticket when the customer asks for help.",
    ),
}


@server.list_tools()
async def list_tools():
    return [
        types.Tool(
            name=name,
            description=description,
            inputSchema=model.model_json_schema(),
            annotations=types.ToolAnnotations(
                readOnlyHint=name != "create_ticket", openWorldHint=False
            ),
        )
        for name, (model, description) in TOOLS.items()
    ]


def invoke_tool(owner, name, arguments):
    """Shared validated dispatch for trusted backend callers and MCP requests."""
    args = TOOLS[name][0].model_validate(arguments)
    return execute(owner, args)


def execute(owner, args):
    with auth.connect() as conn:
        if isinstance(args, HistoryInput):
            return {"payments": history_for(conn, owner, args.policy_id)}
        if isinstance(args, SummaryInput):
            return {"summaries": summaries_for(conn, owner, args.policy_id)}
        if isinstance(args, TicketStatusInput):
            return {"tickets": ticket_statuses_for(conn, owner)}
        if isinstance(args, TicketInput):
            return {"ticket": open_ticket(conn, owner, TOPICS[args.topic])}
        if isinstance(args, ClaimInput):
            return {"claims": claims_for(conn, owner, args.claim_id)}
        return {"policies": policies_for(conn, owner)}


def error(message):
    return types.CallToolResult(
        isError=True, content=[types.TextContent(type="text", text=message)]
    )


# Validate locally so errors cannot echo rejected arguments in MCP responses.
@server.call_tool(validate_input=False)
async def call_tool(name, arguments):
    if name not in TOOLS:
        return error("Unknown tool.")
    try:
        owner = server.request_context.request.state.customer
        return jsonable_encoder(
            await run_in_threadpool(invoke_tool, owner, name, arguments)
        )
    except ValidationError:
        return error("Invalid tool arguments.")
    except Exception:  # noqa: BLE001 - sanitize all SDK error responses
        # The SDK otherwise sends exception strings to the client.
        return error("Customer service unavailable.")


def transport_security(settings):
    hosts = list(settings.mcp_allowed_hosts)
    origins = list(settings.mcp_allowed_origins)
    if settings.deployment_environment in ("development", "test"):
        local = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
        hosts.extend(local)
        origins.extend("http://" + host for host in local)
    return TransportSecuritySettings(allowed_hosts=hosts, allowed_origins=origins)


@asynccontextmanager
async def lifespan(app):
    manager = StreamableHTTPSessionManager(
        server,
        stateless=True,
        json_response=True,
        max_request_body_size=16384,
        security_settings=transport_security(auth.AuthSettings()),
    )
    async with manager.run():
        app.state.mcp = manager
        yield


class MCPResponse(Response):
    """Let the SDK handle the ASGI exchange after FastAPI authentication."""

    async def __call__(self, scope, receive, send):
        await scope["app"].state.mcp.handle_request(scope, receive, send)


@mcp_router.post("/mcp", include_in_schema=False)
async def mcp(request: Request, customer: auth.Owner):
    request.state.customer = customer
    return MCPResponse()
