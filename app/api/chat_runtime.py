"""Public response cache, paid turn reservations and content-free request metrics."""

import logging
import os
from collections import deque
from contextlib import contextmanager
from math import ceil
from threading import Lock
from time import monotonic
from uuid import uuid4

import anyio
import psycopg
from fastapi import HTTPException
from psycopg_pool import PoolTimeout, TooManyRequests

from app.api import auth
from app.api.public_cache import PublicCache, configured_cache
from app.db import chat

log = logging.getLogger("uvicorn.error")
DB_ERRORS = (psycopg.Error, PoolTimeout, TooManyRequests)


cache: PublicCache = configured_cache()


def chat_limiter():
    size = int(os.getenv("CHAT_CONCURRENCY", "16"))
    if not 1 <= size <= 128:
        raise ValueError("CHAT_CONCURRENCY must be between 1 and 128")
    return anyio.CapacityLimiter(size)


class LatencyWindow:
    """Per-worker rolling request latency, without identifiers or message content."""

    def __init__(self, size=256):
        self.samples = deque(maxlen=size)
        self.lock = Lock()

    def observe(self, duration):
        with self.lock:
            self.samples.append(duration)
            samples = sorted(self.samples)
        return samples[ceil(0.95 * len(samples)) - 1]


latency = LatencyWindow()


class Trace:
    def __init__(self):
        self.id = uuid4().hex
        self.stages = {}
        self.cache = "bypass"
        self.ai = "skipped"
        self.pdf_fallback = False
        self.path = "error"
        self.citations = 0
        self.outcome = "error"
        self.fallback = "none"
        self.lock = Lock()

    @contextmanager
    def stage(self, name):
        start = monotonic()
        try:
            yield
        finally:
            self.duration(name, start)

    def duration(self, name, start):
        with self.lock:
            self.stages[name] = round(
                self.stages.get(name, 0) + (monotonic() - start) * 1000, 1
            )


async def trace_chat(request, call_next):
    if request.url.path != "/chat":
        return await call_next(request)
    request.state.trace = trace = Trace()
    start = monotonic()
    try:
        response = await call_next(request)
    except Exception as exc:
        log.error(
            "chat request=%s failure=%s ms=%s",
            trace.id,
            type(exc).__name__,
            trace.stages,
        )
        raise
    response.headers["X-Request-ID"] = trace.id
    if response.headers.get("content-type", "").startswith("text/event-stream"):
        iterator = response.body_iterator

        async def measured():
            try:
                async for chunk in iterator:
                    yield chunk
            finally:
                trace.duration("total", start)
                report(trace, response)

        response.body_iterator = measured()
        response.headers["Server-Timing"] = (
            f"headers;dur={(monotonic() - start) * 1000:.1f}"
        )
        return response
    trace.duration("total", start)
    response.headers["Server-Timing"] = ", ".join(
        f"{k};dur={v}" for k, v in trace.stages.items()
    )
    report(trace, response)
    return response


def report(trace, response):
    log.info(
        "chat request=%s status=%d path=%s cache=%s ai=%s outcome=%s citations=%d fallback=%s p95_ms=%s ms=%s",
        trace.id,
        response.status_code,
        trace.path,
        trace.cache,
        trace.ai,
        trace.outcome,
        trace.citations,
        trace.fallback,
        latency.observe(trace.stages["total"]),
        trace.stages,
    )


def allow_ai(credentials, settings, trace):
    """An unavailable counter falls back to local search, never unbounded AI."""
    try:
        with auth.connect() as conn:
            owner = None
            if credentials and auth.AuthSettings().accounts_enabled:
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
