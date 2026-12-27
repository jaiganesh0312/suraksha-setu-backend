"""Public response cache, paid turn reservations and content-free request metrics."""

import logging
from contextlib import contextmanager
from time import monotonic
from uuid import uuid4

import psycopg
from fastapi import HTTPException
from psycopg_pool import PoolTimeout, TooManyRequests

from app.api import auth
from app.api.public_cache import PublicCache, configured_cache
from app.db import chat

log = logging.getLogger("uvicorn.error")
DB_ERRORS = (psycopg.Error, PoolTimeout, TooManyRequests)


cache: PublicCache = configured_cache()


class Trace:
    def __init__(self):
        self.id = uuid4().hex
        self.stages = {}
        self.cache = "bypass"
        self.ai = "skipped"
        self.pdf_fallback = False
        self.path = "error"

    @contextmanager
    def stage(self, name):
        start = monotonic()
        try:
            yield
        finally:
            self.stages[name] = round((monotonic() - start) * 1000, 1)


async def trace_chat(request, call_next):
    if request.url.path != "/chat":
        return await call_next(request)
    request.state.trace = trace = Trace()
    with trace.stage("total"):
        response = await call_next(request)
    response.headers["X-Request-ID"] = trace.id
    response.headers["Server-Timing"] = ", ".join(
        f"{k};dur={v}" for k, v in trace.stages.items()
    )
    log.info(
        "chat request=%s status=%d path=%s cache=%s ai=%s ms=%s",
        trace.id,
        response.status_code,
        trace.path,
        trace.cache,
        trace.ai,
        trace.stages,
    )
    return response


def allow_ai(credentials, settings, trace):
    """An unavailable counter falls back to local search, never unbounded AI."""
    try:
        with auth.connect() as conn:
            owner = None
            if credentials and auth.AuthSettings().demo_enabled:
                try:
                    owner = auth.owner(conn, credentials)
                except HTTPException as exc:
                    if exc.status_code != 401:
                        raise
            subject = f"member:{owner}" if owner else "guests"
            limit = settings.member_ai_turns if owner else settings.guest_ai_turns
            allowed = chat.reserve(conn, subject, limit)
    except DB_ERRORS:
        trace.ai = "meter_unavailable"
        return False
    trace.ai = "reserved" if allowed else "limited"
    return allowed
