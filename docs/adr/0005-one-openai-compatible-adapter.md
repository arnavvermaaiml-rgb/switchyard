# ADR 0005: One OpenAI-compatible adapter for all four providers

Status: accepted (phase 1)

## Context

SwitchYard supports Groq, OpenRouter, Gemini and Ollama. Each has its own native API, but all four also accept the OpenAI chat-completions request at `<base_url>/chat/completions`.

## Decision

I wrote one adapter, `OpenAICompatProvider`, and each provider is just a base URL plus a key in `config/models.toml`. The adapter turns every failure into a named error. 429 becomes `RateLimited`, carrying `Retry-After` and the provider's message. 5xx and dropped connections become `ProviderUnavailable`. 400/404/422 become `BadRequest`, 401/403 `AuthError`, 402 `PaymentRequired`, timeouts `ProviderTimeout`, and an unreadable body `MalformedResponse`.

## Consequences

There is one code path to test instead of four, and the fault tests cover all providers at once. The cost is that I lose provider-specific features, and compatibility layers have gaps. The first gap I hit: Gemini answers HTTP 400 to a `seed` field. That is handled with a per-provider `supports_seed = false` flag in the catalog, not with special-case code. If a provider needs more than flags, it gets its own adapter behind the same `Provider` protocol.
