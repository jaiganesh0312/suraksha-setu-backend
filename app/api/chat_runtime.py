"""Public response cache, paid turn reservations and content-free request metrics."""

import logging
from collections import OrderedDict
from contextlib import contextmanager
from hashlib import sha256
from threading import Lock
from time import monotonic
from uuid import uuid4

import psycopg
from fastapi import HTTPException
from psycopg_pool import PoolTimeout, TooManyRequests

from app.api import auth
from app.db import chat
from app.rag.chunk import POLICIES

log = logging.getLogger("uvicorn.error")
DB_ERRORS = (psycopg.Error, PoolTimeout, TooManyRequests)


class PublicCache:
    """Process-local, bounded and invalidated when the public corpus changes."""

    def __init__(self):
        self.entries = OrderedDict()
        self.lock = Lock()

    def key(self, text, enabled):
        files = tuple(
            (p.name, p.stat().st_mtime_ns) for p in sorted(POLICIES.glob("*.md"))
        )
        return (sha256(text.encode()).digest(), enabled, files)

    def read(self, key):
        with self.lock:
            entry = self.entries.get(key)
            if entry and entry[0] > monotonic():
                self.entries.move_to_end(key)
                return entry[1].model_copy(deep=True)
            self.entries.pop(key, None)

    def write(self, key, result):
        if (
            result.status != "answered"
            or not result.citations
            or result.path not in {"rule", "local", "generation"}
        ):
            return
        with self.lock:
            self.entries[key] = (monotonic() + 300, result.model_copy(deep=True))
            self.entries.move_to_end(key)
            if len(self.entries) > 256:
                self.entries.popitem(last=False)


cache = PublicCache()


class Trace:
    def __init__(self):
        self.id = uuid4().hex
        self.stages = {}
        self.cache = "bypass"
        self.ai = "skipped"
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
