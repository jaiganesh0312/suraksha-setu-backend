import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from app import resources
from app.api.auth import router as customer_router
from app.api.body_limit import ClaimBodyLimit
from app.api.chat import ChatSettings, router
from app.api.chat_history import router as history_router
from app.api.chat_runtime import DB_ERRORS, cache, chat_limiter, trace_chat
from app.api.checkout import recover
from app.api.checkout import router as checkout_router
from app.api.claims import router as claims_router
from app.api.email_auth import router as email_router
from app.api.member_documents import router as document_router
from app.db.chat import purge_expired
from app.db.policies import close_pool, connect
from app.llm.router import Settings as ModelSettings
from app.mcp_server.server import lifespan as mcp_lifespan
from app.mcp_server.server import mcp_router
from app.rag import documents
from app.rag.settings import settings as retrieval


async def sweep():
    while True:
        await asyncio.sleep(60)
        try:
            await run_in_threadpool(recover)
        except Exception:  # noqa: BLE001 - keep the worker running without logging customer data
            logging.getLogger(__name__).error(
                "Payment reconciliation failed. Check the database and gateway configuration."
            )
        try:
            await run_in_threadpool(purge_expired)
        except Exception:  # noqa: BLE001 - isolate cleanup from payment recovery
            logging.getLogger(__name__).error("Chat retention cleanup failed.")


@asynccontextmanager
async def lifespan(app):
    if retrieval.documents_only and ChatSettings().enabled and ModelSettings().enabled:
        logging.getLogger("uvicorn.error").info(
            "Hosted document chat uses native tools, HNSW and public guest caching. "
            "CHAT_INTENT_MODEL_* and POLICY_HNSW apply only to legacy retrieval."
        )
    await run_in_threadpool(documents.preload)
    app.state.chat_limiter = chat_limiter()
    async with mcp_lifespan(app):
        worker = asyncio.create_task(sweep())
        try:
            yield
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            await run_in_threadpool(resources.close)
            await run_in_threadpool(cache.close)
            await run_in_threadpool(close_pool)


app = FastAPI(
    lifespan=lifespan,
    title="SurakshaSetu API",
    description="Health Insurance AI Copilot",
    version="0.1.0",
)


@app.get("/assets/suraksha-setu.png", include_in_schema=False)
def checkout_logo():
    return FileResponse(
        Path(__file__).with_name("assets") / "suraksha-setu.png",
        media_type="image/png",
        headers={
            "Cache-Control": "public, max-age=3600",
            "Access-Control-Allow-Origin": "*",
        },
    )


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    try:
        with connect() as conn:
            conn.execute("SELECT 1").fetchone()
    except DB_ERRORS:
        return JSONResponse(
            {"status": "unavailable"},
            status_code=503,
            headers={"Cache-Control": "no-store"},
        )
    return JSONResponse({"status": "ready"}, headers={"Cache-Control": "no-store"})


app.include_router(router)


@app.exception_handler(psycopg.Error)
async def database_unavailable(request, exc):
    return JSONResponse(
        status_code=503,
        content={"detail": "Customer service unavailable."},
        headers={"Cache-Control": "no-store"},
    )


@app.exception_handler(RequestValidationError)
async def invalid_input(request, exc):
    # FastAPI's default validation body can echo personal input.
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid request. Check the required fields and length."},
        headers={"Cache-Control": "no-store"},
    )


@app.middleware("http")
async def private_responses(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith(("/auth/", "/me/", "/mcp", "/chat")):
        response.headers["Cache-Control"] = "no-store"
    return response


app.add_middleware(ClaimBodyLimit)
app.include_router(customer_router)
app.include_router(claims_router)
app.include_router(document_router)
app.include_router(history_router)
app.middleware("http")(trace_chat)
app.include_router(email_router)
app.include_router(checkout_router)

app.include_router(mcp_router)
