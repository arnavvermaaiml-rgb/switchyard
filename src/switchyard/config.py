"""Runtime settings, read from a .env file and the process environment.

Safe defaults: paid calls are off and the spend cap is zero. Real environment
variables override values from the .env file.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off", ""}


class Settings(BaseModel):
    """Everything SwitchYard reads from the environment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    allow_paid_calls: bool = False
    spend_cap_usd: float = Field(default=0.0, ge=0.0)
    groq_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    ollama_base_url: str = "http://localhost:11434"
    # Gateway. No key means only clients on this machine may connect.
    gateway_api_key: SecretStr | None = None
    gateway_require_final: bool = False
    gateway_max_tokens: int = Field(default=4096, gt=0)

    @field_validator("allow_paid_calls", "gateway_require_final", mode="before")
    @classmethod
    def _parse_bool(cls, value: object) -> object:
        # pydantic accepts many spellings; we only accept a small, obvious set.
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in _TRUE:
                return True
            if lowered in _FALSE:
                return False
            raise ValueError(f"expected true/false, got {value!r}")
        return value

    @field_validator(
        "groq_api_key", "openrouter_api_key", "gemini_api_key", "gateway_api_key", mode="before"
    )
    @classmethod
    def _empty_is_none(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value


# Environment variable name -> Settings field.
ENV_VARS: dict[str, str] = {
    "ALLOW_PAID_CALLS": "allow_paid_calls",
    "SPEND_CAP_USD": "spend_cap_usd",
    "GROQ_API_KEY": "groq_api_key",
    "OPENROUTER_API_KEY": "openrouter_api_key",
    "GEMINI_API_KEY": "gemini_api_key",
    "OLLAMA_BASE_URL": "ollama_base_url",
    "GATEWAY_API_KEY": "gateway_api_key",
    "GATEWAY_REQUIRE_FINAL": "gateway_require_final",
    "GATEWAY_MAX_TOKENS": "gateway_max_tokens",
}


def parse_env_file(text: str) -> dict[str, str]:
    """Parse KEY=VALUE lines. Blank lines and # comments are skipped; quotes are trimmed."""
    values: dict[str, str] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        if not sep or not key.strip():
            raise ValueError(f".env line {number} is not KEY=VALUE: {raw!r}")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def load_settings(
    env: Mapping[str, str] | None = None, env_file: Path | None = Path(".env")
) -> Settings:
    """Build Settings from an optional .env file, then let the environment override it."""
    merged: dict[str, str] = {}
    if env_file is not None and env_file.is_file():
        merged.update(parse_env_file(env_file.read_text(encoding="utf-8")))
    merged.update(os.environ if env is None else env)
    fields = {field: merged[name] for name, field in ENV_VARS.items() if name in merged}
    return Settings.model_validate(fields)
