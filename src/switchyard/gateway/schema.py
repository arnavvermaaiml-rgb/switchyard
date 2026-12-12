"""The parts of OpenAI's chat-completions format the gateway speaks.

Requests: only what SwitchYard can pass on faithfully is accepted. A field that
would change the answer and that we cannot honour (tools, images, n > 1, stop
sequences, response_format, sampling knobs) is refused by name, rather than
dropped, so a client never gets a quietly different answer than it asked for.
Fields that do not change the answer (user, metadata, ...) are ignored.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from switchyard.providers.base import ChatMessage, Completion


class UnsupportedRequest(ValueError):
    """The request asks for something the gateway cannot do. Becomes a 400."""

    def __init__(self, message: str, param: str | None = None) -> None:
        super().__init__(message)
        self.param = param


class TextPart(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str
    text: str | None = None


class InMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: Literal["system", "developer", "user", "assistant", "tool", "function"]
    content: str | list[TextPart] | None = None


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="allow")

    include_usage: bool = False


# Fields that change the answer and that we do not support, with the values that
# are harmless (a client library may send the default explicitly).
_REFUSED: dict[str, tuple[object, ...]] = {
    "tools": (None, []),
    "tool_choice": (None, "none"),
    "functions": (None, []),
    "function_call": (None, "none"),
    "response_format": (None, {"type": "text"}),
    "stop": (None, [], ""),
    "logprobs": (None, False),
    "top_logprobs": (None,),
    "logit_bias": (None, {}),
    "top_p": (None, 1, 1.0),
    "presence_penalty": (None, 0, 0.0),
    "frequency_penalty": (None, 0, 0.0),
    "audio": (None,),
    "modalities": (None, ["text"]),
    "prediction": (None,),
}


class ChatRequest(BaseModel):
    """A POST /v1/chat/completions body."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    messages: list[InMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    max_completion_tokens: int | None = Field(default=None, gt=0)
    seed: int | None = None
    n: int | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None

    def check_supported(self) -> None:
        extra = self.model_extra or {}
        for name, harmless in _REFUSED.items():
            if name in extra and extra[name] not in harmless:
                raise UnsupportedRequest(f"'{name}' is not supported by SwitchYard", name)
        if self.n not in (None, 1):
            raise UnsupportedRequest("only n=1 is supported", "n")

    def chat_messages(self) -> tuple[ChatMessage, ...]:
        """Plain-text messages. Images, audio, and tool messages are refused."""
        out: list[ChatMessage] = []
        for i, message in enumerate(self.messages):
            param = f"messages[{i}]"
            if message.role in ("tool", "function"):
                raise UnsupportedRequest("tool messages are not supported", param)
            if isinstance(message.content, list):
                texts = []
                for part in message.content:
                    if part.type != "text" or part.text is None:
                        raise UnsupportedRequest(
                            f"only text content is supported, got '{part.type}'", param
                        )
                    texts.append(part.text)
                content = "".join(texts)
            else:
                content = message.content or ""
            role = "system" if message.role == "developer" else message.role
            out.append(ChatMessage(role=role, content=content))
        return tuple(out)

    def output_limit(self, default: int, cap: int) -> int:
        """The max_tokens to use. Needed up front: spend is reserved for the worst case."""
        asked = self.max_completion_tokens or self.max_tokens
        if asked is None:
            return min(default, cap)
        if asked > cap:
            raise UnsupportedRequest(
                f"max_tokens {asked} is above this gateway's limit of {cap}", "max_tokens"
            )
        return asked


def new_id() -> str:
    return "chatcmpl-" + uuid.uuid4().hex


def usage(completion: Completion) -> dict[str, int]:
    return {
        "prompt_tokens": completion.input_tokens,
        "completion_tokens": completion.output_tokens,
        "total_tokens": completion.input_tokens + completion.output_tokens,
    }


def completion_body(request_id: str, model: str, completion: Completion) -> dict[str, Any]:
    return {
        "id": request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": completion.text},
                "finish_reason": completion.finish_reason,
                "logprobs": None,
            }
        ],
        "usage": usage(completion),
    }


def chunk_body(
    request_id: str,
    model: str,
    *,
    text: str | None = None,
    role: bool = False,
    finish: str | None = None,
    usage_of: Completion | None = None,
    no_choices: bool = False,
) -> dict[str, Any]:
    """One `chat.completion.chunk`. A usage-only chunk has an empty choices list."""
    body: dict[str, Any] = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [],
    }
    if not no_choices:
        delta: dict[str, str] = {}
        if role:
            delta["role"] = "assistant"
        if text is not None:
            delta["content"] = text
        body["choices"] = [{"index": 0, "delta": delta, "finish_reason": finish}]
    if usage_of is not None:
        body["usage"] = usage(usage_of)
    return body


def error_body(
    message: str, kind: str, code: str | None = None, param: str | None = None
) -> dict[str, Any]:
    """OpenAI's error shape: {"error": {"message", "type", "param", "code"}}."""
    return {"error": {"message": message, "type": kind, "param": param, "code": code}}
