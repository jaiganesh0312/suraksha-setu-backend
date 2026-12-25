"""Provider-independent model routing and per-request usage accounting."""

from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Target(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    provider: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    input_usd_per_million: float | None = Field(None, ge=0)
    output_usd_per_million: float | None = Field(None, ge=0)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LLM_", env_file=".env", extra="ignore"
    )
    provider: str = "bedrock"
    model_id: str = "amazon.nova-lite-v1:0"
    enabled: bool = False
    routes: dict[str, Target] = Field(default_factory=dict)
    fallback: Target | None = None

    @model_validator(mode="after")
    def validate_default(self):
        Target(provider=self.provider, model_id=self.model_id)
        return self


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int


class Provider(Protocol):
    def generate(self, model_id: str, system: str, prompt: str) -> Completion: ...


class ModelError(RuntimeError):
    """Failure without request data. Do not retry an ambiguous failure."""


class IncompleteResponse(ModelError):
    def __init__(self, reason):
        super().__init__("Incomplete or blocked response")
        self.reason = reason


class Unavailable(ModelError):
    """Provider explicitly rejected the request due to availability."""


@dataclass(frozen=True)
class Usage:
    provider: str
    model_id: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated_usd: float | None
    fallback: bool


class Router:
    def __init__(self, settings: Settings, providers: dict[str, Provider]):
        self.settings = settings
        self.providers = providers

    def generate(
        self, system: str, prompt: str, *, task: str = "policy"
    ) -> tuple[str, Usage]:
        cfg = self.settings
        if not cfg.enabled:
            raise ModelError("Generation disabled")
        primary = cfg.routes.get(task) or Target(
            provider=cfg.provider, model_id=cfg.model_id
        )
        targets = [primary]
        if cfg.fallback and (cfg.fallback.provider, cfg.fallback.model_id) != (
            primary.provider,
            primary.model_id,
        ):
            targets.append(cfg.fallback)
        started = perf_counter()
        for index, target in enumerate(targets):
            provider = self.providers.get(target.provider)
            if provider is None:
                raise ModelError("Unconfigured generation provider")
            try:
                result = provider.generate(target.model_id, system, prompt)
            except Unavailable:
                if index + 1 == len(targets):
                    raise
                continue
            cost = None
            if (
                target.input_usd_per_million is not None
                and target.output_usd_per_million is not None
            ):
                cost = (
                    result.input_tokens * target.input_usd_per_million
                    + result.output_tokens * target.output_usd_per_million
                ) / 1_000_000
            return result.text, Usage(
                target.provider,
                target.model_id,
                (perf_counter() - started) * 1000,
                result.input_tokens,
                result.output_tokens,
                cost,
                bool(index),
            )
        raise ModelError("No available model")
