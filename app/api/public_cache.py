"""Share only checked public policy responses. Redis is an optional accelerator."""

import json
import logging
from collections import OrderedDict
from hashlib import sha256
from threading import Lock
from time import monotonic, sleep

from fastapi import HTTPException
from pydantic import SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict
from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import RedisError
from redis.retry import Retry

from app import aws
from app.rag.chunk import registry
from app.rag.revisions import revision
from app.rag.settings import settings as retrieval

log = logging.getLogger(__name__)
TTL = 300
# Cover the full 180-second chat deadline, including mandatory rerank retries.
LEASE_SECONDS = 195
WAIT_SECONDS = 170
PREFIX = "suraksha:public:v7:"


class CacheSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="CHAT_", extra="ignore"
    )
    redis_url: SecretStr | None = None
    cache_namespace: str = "default"


def eligible(result):
    return (
        result.status == "answered"
        and result.path
        in {"rule", "local", "generation", "documents", "policy", "compare_plans"}
        and bool(result.citations)
        and not result.branches
        and result.ticket is None
        and result.conversation_id is None
        and not result.history_error
    )


class PublicCache:
    def __init__(self, url=None, namespace="default"):
        self.namespace = namespace
        self.retry_after = 0.0
        self.entries = OrderedDict()
        self.lock = Lock()
        self.redis = (
            Redis.from_url(
                url,
                socket_connect_timeout=0.25,
                socket_timeout=0.25,
                max_connections=32,
                retry=Retry(NoBackoff(), 0),
            )
            if url
            else None
        )

    def key(self, text, mode, paths=()):
        current = registry()
        files = [revision(path) for path in sorted(paths)]
        payload = json.dumps(
            [
                self.namespace,
                text,
                mode,
                files,
                current.topics_revision,
                [rev for _, rev in current.sources],
                retrieval.min_cosine,
                retrieval.selection_min_cosine,
                retrieval.hnsw,
            ],
            sort_keys=True,
        )
        return PREFIX + sha256(payload.encode()).hexdigest()

    def available(self):
        return self.redis is not None and monotonic() >= self.retry_after

    def pause(self):
        # A Redis outage should cost at most one timeout per request.
        self.retry_after = monotonic() + 5
        log.warning(
            "Shared public cache unavailable. Using local cache for five seconds."
        )

    def read(self, key):
        if self.available():
            try:
                data = self.redis.get(key)
                if data is None:
                    return None
                from app.api.chat import ChatResponse

                result = ChatResponse.model_validate_json(data, extra="forbid")
                return result if eligible(result) else None
            except ValidationError:
                log.warning("Invalid public cache entry")
                return None
            except RedisError:
                self.pause()
        with self.lock:
            entry = self.entries.get(key)
            if entry and entry[0] > monotonic():
                self.entries.move_to_end(key)
                return entry[1].model_copy(deep=True)
            self.entries.pop(key, None)
            return None

    def write(self, key, result):
        if not eligible(result):
            return
        if self.available():
            try:
                self.redis.set(key, result.model_dump_json(), ex=TTL)
                return
            except RedisError:
                self.pause()
        with self.lock:
            self.entries[key] = (monotonic() + TTL, result.model_copy(deep=True))
            self.entries.move_to_end(key)
            if len(self.entries) > 256:
                self.entries.popitem(last=False)

    def resolve(self, key, compute, trace, *, may_store=None):
        """Coalesce concurrent misses with a bounded, owner-checked lease."""
        result = self.read(key)
        if result is not None:
            trace.cache = "hit"
            return result
        trace.cache = "miss"
        lease = None
        if self.available():
            try:
                lock = self.redis.lock(key + ":lock", timeout=LEASE_SECONDS)
                deadline = monotonic() + WAIT_SECONDS
                delay = 0.1
                while self.available():
                    aws.check_connected()
                    if lock.acquire(blocking=False):
                        lease = lock
                        break
                    # Read before retrying so followers need not acquire in turn.
                    result = self.read(key)
                    if result is not None:
                        trace.cache = "hit"
                        return result
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise HTTPException(
                            503,
                            "This answer is still being prepared. Please retry.",
                            headers={"Retry-After": "5"},
                        )
                    sleep(min(delay, remaining))
                    delay = min(1.0, delay * 2)
            except RedisError:
                self.pause()
        try:
            if self.available():
                result = self.read(key)
                if result is not None:
                    trace.cache = "hit"
                    return result
            aws.check_connected()
            result = compute()
            if (not self.available() or lease is not None) and (
                may_store is None or may_store(result)
            ):
                self.write(key, result)
            return result
        finally:
            if lease is not None:
                try:
                    lease.release()
                except RedisError:
                    log.warning("Shared public cache lease release failed")

    def close(self):
        if self.redis is not None:
            self.redis.close()


def configured_cache():
    settings = CacheSettings()
    return PublicCache(
        settings.redis_url.get_secret_value() if settings.redis_url else None,
        settings.cache_namespace,
    )
