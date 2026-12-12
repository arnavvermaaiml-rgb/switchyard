"""The model catalog: which models exist, who serves them, and what they cost.

Loaded from config/models.toml and validated, so a typo fails at startup.
"""

from __future__ import annotations

import datetime as dt
import tomllib
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from switchyard.config import Settings
from switchyard.providers.base import Provider
from switchyard.providers.openai_compat import OpenAICompatProvider

DEFAULT_CATALOG = Path("config/models.toml")


class ProviderConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    base_url: str | None = None
    base_url_env: str | None = None
    key_env: str | None = None
    max_concurrency: int = Field(default=1, gt=0)
    requests_per_minute: int = Field(gt=0)
    requests_per_day: int | None = Field(default=None, gt=0)
    supports_seed: bool = True
    # Time zone whose midnight resets the provider's daily quota.
    quota_timezone: str = "UTC"
    # Fewer retries where a retry mostly burns a small daily quota.
    max_attempts: int | None = Field(default=None, gt=0)

    @field_validator("quota_timezone")
    @classmethod
    def _known_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown time zone {value!r}") from exc
        return value

    @model_validator(mode="after")
    def _one_url_source(self) -> ProviderConfig:
        if (self.base_url is None) == (self.base_url_env is None):
            raise ValueError("set exactly one of base_url or base_url_env")
        return self


class ModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    provider: str
    free: bool
    input_usd_per_mtok: float | None = Field(default=None, ge=0)
    output_usd_per_mtok: float | None = Field(default=None, ge=0)
    price_source: str | None = None
    prices_checked: dt.date | None = None
    extra: dict[str, str] = Field(default_factory=dict)

    @property
    def model_id(self) -> str:
        """The id the provider expects: everything after the first colon."""
        return self.name.split(":", 1)[1]

    @property
    def has_prices(self) -> bool:
        return self.input_usd_per_mtok is not None and self.output_usd_per_mtok is not None

    def list_cost(self, input_tokens: int, output_tokens: int) -> float | None:
        """What this call would cost at list price, or None if prices are unknown."""
        if self.input_usd_per_mtok is None or self.output_usd_per_mtok is None:
            return None
        return (
            input_tokens * self.input_usd_per_mtok + output_tokens * self.output_usd_per_mtok
        ) / 1_000_000

    @model_validator(mode="after")
    def _check(self) -> ModelConfig:
        prefix, sep, rest = self.name.partition(":")
        if not sep or not rest or prefix != self.provider:
            raise ValueError(f"model name {self.name!r} must look like '{self.provider}:<id>'")
        if self.has_prices and (self.price_source is None or self.prices_checked is None):
            raise ValueError(f"{self.name}: prices need price_source and prices_checked")
        if (self.input_usd_per_mtok is None) != (self.output_usd_per_mtok is None):
            raise ValueError(f"{self.name}: give both input and output prices, or neither")
        return self


class Catalog(BaseModel):
    model_config = ConfigDict(frozen=True)

    providers: dict[str, ProviderConfig]
    models: dict[str, ModelConfig]

    @model_validator(mode="after")
    def _providers_exist(self) -> Catalog:
        for model in self.models.values():
            if model.provider not in self.providers:
                raise ValueError(f"{model.name}: unknown provider {model.provider!r}")
        return self

    def model(self, name: str) -> ModelConfig:
        try:
            return self.models[name]
        except KeyError:
            known = ", ".join(sorted(self.models))
            raise KeyError(f"unknown model {name!r}; known: {known}") from None


def load_catalog(path: Path = DEFAULT_CATALOG) -> Catalog:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    models = {name: {"name": name, **fields} for name, fields in raw.get("models", {}).items()}
    return Catalog.model_validate({"providers": raw.get("providers", {}), "models": models})


def _env_value(settings: Settings, env_name: str) -> str | None:
    """Map an env var name from the catalog to the matching Settings field."""
    field = env_name.lower()
    value = getattr(settings, field, None)
    if value is None:
        return None
    if hasattr(value, "get_secret_value"):
        secret: str = value.get_secret_value()
        return secret
    return str(value)


def build_providers(
    catalog: Catalog, settings: Settings, client: httpx.AsyncClient, names: list[str]
) -> dict[str, Provider]:
    """Create one HTTP provider per provider name needed by the given models."""
    needed = {catalog.model(name).provider for name in names}
    providers: dict[str, Provider] = {}
    for pname in sorted(needed):
        cfg = catalog.providers[pname]
        if cfg.base_url_env is not None:
            base = _env_value(settings, cfg.base_url_env)
            if base is None:
                raise ValueError(f"{pname}: {cfg.base_url_env} is not set")
            base = base.rstrip("/") + "/v1"
        else:
            assert cfg.base_url is not None
            base = cfg.base_url
        key = _env_value(settings, cfg.key_env) if cfg.key_env else None
        if cfg.key_env and not key:
            raise ValueError(f"{pname}: {cfg.key_env} is empty; add it to .env")
        # Costs are computed by the runner from the catalog (unknown stays None),
        # so the adapter itself reports cost 0.
        providers[pname] = OpenAICompatProvider(
            pname, base, client, api_key=key, send_seed=cfg.supports_seed
        )
    return providers
