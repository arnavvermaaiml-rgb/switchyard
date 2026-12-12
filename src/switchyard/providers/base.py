"""The contract every model provider follows, plus the errors a call can raise."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant"]
FinishReason = Literal["stop", "length"]


class ChatMessage(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Role
    content: str


class CompletionRequest(BaseModel):
    """One chat completion call. Mirrors the parts of the OpenAI request we use."""

    model_config = ConfigDict(frozen=True)

    model: str = Field(min_length=1)
    messages: tuple[ChatMessage, ...] = Field(min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=256, gt=0)
    seed: int | None = None
    # Provider-specific fields merged into the HTTP body, e.g. {"reasoning_effort": "low"}.
    extra: tuple[tuple[str, str], ...] = ()

    @property
    def prompt(self) -> str:
        """The last user message. Used as a lookup key by the mock provider."""
        for message in reversed(self.messages):
            if message.role == "user":
                return message.content
        return ""


class Completion(BaseModel):
    """What a provider returns. Cost and latency travel with every answer."""

    model_config = ConfigDict(frozen=True)

    model: str
    text: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)
    latency_ms: float = Field(ge=0.0)
    finish_reason: FinishReason = "stop"
    usage_estimated: bool = False  # True when the provider sent no token counts


class StreamChunk(BaseModel):
    """One piece of a streamed answer. The last chunk carries the whole Completion."""

    model_config = ConfigDict(frozen=True)

    text: str = ""
    final: Completion | None = None


class Provider(Protocol):
    """Anything that can answer a CompletionRequest."""

    name: str

    async def complete(self, request: CompletionRequest) -> Completion: ...


@runtime_checkable
class StreamingProvider(Protocol):
    """A provider that can also send its answer piece by piece.

    stream() yields chunks with text, then exactly one chunk whose `final` is set.
    It raises the same named errors as complete().
    """

    name: str

    async def complete(self, request: CompletionRequest) -> Completion: ...

    def stream(self, request: CompletionRequest) -> AsyncIterator[StreamChunk]: ...


class ProviderError(Exception):
    """Base class for every provider failure."""


class ProviderTimeout(ProviderError):
    """The provider did not answer in time. Safe to retry."""


class RateLimited(ProviderError):
    """The provider returned 429. Retry after the given number of seconds."""

    def __init__(self, retry_after_s: float, detail: str = "") -> None:
        message = f"rate limited, retry after {retry_after_s}s"
        super().__init__(f"{message}: {detail}" if detail else message)
        self.retry_after_s = retry_after_s


class ProviderUnavailable(ProviderError):
    """The provider is down (5xx or connection refused). Try a fallback."""


class MalformedResponse(ProviderError):
    """The provider answered, but the body could not be parsed."""


class BadRequest(ProviderError):
    """400/404/422: the request itself is wrong. Retrying will not help."""


class AuthError(ProviderError):
    """401/403: the key is missing, wrong, or not allowed. Never retry."""


class PaymentRequired(ProviderError):
    """402: the provider wants money. Stop calling this model at once."""


class StreamInterrupted(ProviderUnavailable):
    """A stream stopped before the provider said it was finished."""
