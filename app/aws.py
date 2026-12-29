"""Lazy clients shared by request threads. Never include AWS payloads in errors."""

import logging
import os
import re
from contextvars import ContextVar
from threading import BoundedSemaphore, Event, Lock

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

log = logging.getLogger(__name__)
_clients = {}
_lock = Lock()
_CAPACITY = int(os.getenv("AWS_INFERENCE_CONCURRENCY", "8"))
if not 1 <= _CAPACITY <= 64:
    raise ValueError("AWS_INFERENCE_CONCURRENCY must be between 1 and 64")
_slots = BoundedSemaphore(_CAPACITY)


class ServiceUnavailable(OSError):
    def __init__(self, *args, throttled=False):
        super().__init__(*args)
        self.throttled = throttled


def client(service, region=None):
    key = (service, region)
    with _lock:
        if key not in _clients:
            _clients[key] = boto3.session.Session().client(
                service,
                region_name=region,
                config=Config(
                    connect_timeout=3,
                    read_timeout=10,
                    max_pool_connections=max(32, _CAPACITY),
                    retries={"total_max_attempts": 1},
                ),
            )
        return _clients[key]


disconnect: ContextVar[Event | None] = ContextVar("disconnect", default=None)


class Disconnected(Exception):
    """The stream consumer has gone away."""


def check_connected():
    flag = disconnect.get()
    if flag is not None and flag.is_set():
        raise Disconnected()


def call(service, operation, **params):
    check_connected()
    # Avoid an unbounded queue when AWS is slow. Preserve the normal fallback path.
    if not _slots.acquire(timeout=0.25):
        log.warning("AWS %s.%s capacity exhausted", service, operation)
        raise ServiceUnavailable(service)
    try:
        return _request(service, operation, **params)
    finally:
        _slots.release()


def _request(service, operation, **params):
    try:
        region = params.pop("region", None)
        sdk = client(service, region) if region else client(service)
        return getattr(sdk, operation)(**params)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code")
        if not isinstance(code, str) or not re.fullmatch(
            r"[A-Za-z][A-Za-z0-9.]{0,79}", code
        ):
            code = "Unknown"
        log.warning("AWS %s.%s failed code=%s", service, operation, code)
        if code == "ThrottlingException":
            raise ServiceUnavailable(service, throttled=True) from None
        if code == "ServiceUnavailableException":
            raise ServiceUnavailable(service) from None
        raise OSError(service) from None
    except BotoCoreError as exc:
        log.warning("AWS %s.%s failed sdk=%s", service, operation, type(exc).__name__)
        raise OSError(service) from None
