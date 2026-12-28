"""Limit chat reads to the current storefront without changing portal records."""

from contextlib import contextmanager
from contextvars import ContextVar

_plan_ids = ContextVar("chat_plan_ids", default=None)


def plan_ids():
    return _plan_ids.get()


@contextmanager
def restrict_plans(codes):
    token = _plan_ids.set(list(codes))
    try:
        yield
    finally:
        _plan_ids.reset(token)
