# ADR 0014: Speak OpenAI's format, and name tasks in the `model` field

Status: accepted (phase 3)

## Context

The gateway is only useful if existing code can point at it without changes. Almost every LLM client library can talk to an OpenAI-style endpoint by changing the base URL. But the routing policy is per task ("banking intents", "refund maths"), not per model, so the client needs some way to say which task a request belongs to.

## Decision

**Tasks go in `model`.** A client sends `model="task:banking77"`, and the gateway looks the task up in the routing policy. A plain catalog name such as `groq:openai/gpt-oss-20b` also works and goes straight to that model, with no fallback. Anything else gets a 404 with code `model_not_found`, the same as OpenAI. I chose the `model` field over a custom header because every client library lets you set the model, while not every one makes adding headers easy.

**Refuse what we cannot honour.** The request schema accepts text messages (as a string or as `{"type": "text"}` parts), `temperature`, `max_tokens` / `max_completion_tokens`, `seed` and `stream`. The `developer` role is treated as `system`. Fields that would change the answer and that we do not pass on are refused with a 400 that names the field: `tools`, `response_format`, `stop`, `n > 1`, `top_p`, penalties, `logprobs`, images and tool messages. Silently dropping them would give the client a different answer from the one it asked for. Explicit default values (`n=1`, `top_p=1`, `response_format={"type": "text"}`) are accepted. Fields that do not change the answer, like `user`, are ignored.

**Defaults that match the evidence.** If the client sends no `temperature`, the gateway uses 0, because the harness measured quality at 0 and the routing evidence only speaks for answers made that way. OpenAI's own default is 1, so this is a deliberate difference. `max_tokens` defaults to 1024 and may not go above `GATEWAY_MAX_TOKENS` (4096 by default). There must always be a limit, because the spend guard reserves the worst case before calling.

**Proof of compatibility.** The contract tests use the official `openai` Python SDK as the client, running the app in-process. The SDK has to parse our replies, our stream chunks (including the usage-only last chunk) and our errors (`NotFoundError`, `BadRequestError`, `AuthenticationError`, `ConflictError`, `RateLimitError`, `InternalServerError`).

## Consequences

A client that relies on tools or JSON mode cannot use SwitchYard yet, and it finds out at once from the 400. The routing evidence holds only if the client sends the same prompt the harness measured. The gateway passes messages through unchanged; it does not add the task's system prompt for the client. Response headers (`x-switchyard-model`, `x-switchyard-task`, `x-switchyard-policy-status`, `x-switchyard-fallbacks`) say which model answered and whether the decision behind it is only provisional.
