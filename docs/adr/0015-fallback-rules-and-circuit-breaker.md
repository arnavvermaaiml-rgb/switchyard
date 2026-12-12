# ADR 0015: Fallback rules, a circuit breaker, and a bounded wait for rate limits

Status: accepted (phase 3)

## Context

When the chosen model fails, the gateway should try the next one in the policy. But not every failure means "try another model", and a model that is down should not cost every request several seconds of retries.

## Decision

**One guarded call path.** The harness and the gateway both call models through `GuardedCaller` (`calls.py`): reserve the worst-case spend, take a rate-limit slot and a unit of daily quota, retry with backoff, settle the real cost. Before phase 3 these steps lived inside the runner; moving them means the gateway cannot drift from the rules the harness follows. If a call is cancelled (a client hanging up, for example), its reservation is released.

**What each failure does, per model in the policy's order:**

| What happened | Next step |
|---|---|
| answer | stop and return it |
| guard refused (paid calls off, spend cap, daily quota, no free rate-limit slot within 5 s, model skipped by the breaker, provider not set up) | nothing was sent; try the next model |
| timeout, 429, 5xx, unreadable body, broken stream, after retries | counts against the model; try the next model |
| 401 / 403 / 402 | the model is benched for an hour; try the next model |
| 400 / 404 / 422 from the provider | return 400 to the client; no other model is tried |

If every model fails, the client gets a 503 (`all_models_failed`) listing what was tried. If every model was refused by a guard without being called, the client gets a 429 (`budget_or_quota`) instead, because the cause is our budget or quota, not the providers.

A 400 from the provider stops the loop because it usually means the request is wrong (too long, bad parameter), and another model would cost a call to say the same thing. This is a trade-off: a context-length error from a small model could in principle succeed on a bigger one.

**Circuit breaker.** After 3 failures in a row a model is skipped for 60 seconds. Once that passes, the next request tries it again: a success resets the count, and a failure skips it for another 60 seconds at once. Skipped models and the reason are shown at `/healthz`. The breaker lives in memory, per gateway process.

**Bounded wait for a rate-limit slot.** The batch runner waits as long as it takes for a slot. The gateway waits at most 5 seconds and then treats the model as refused, so the next model answers. I found this during verification: with Groq's limit of 20 requests a minute, request 21 sat in the limiter for up to a minute.

## Consequences

Measured on 2026-12-13 with real calls (see `docs/runs/2026-12-13-phase3-gateway/`), a dead local model cost the first three requests 3.5 to 4.7 seconds each: four attempts with backoff, then the fallback answered. After that the breaker skipped it, and requests took about 0.3 to 0.5 seconds. Fewer retries in the gateway than in the harness would cut that first cost. I have not done that yet.

A policy whose decision kept the reference has no fallbacks, because no cheaper model was shown to be good enough. If that model is down, the client gets a 503. I think that is right: falling back to a model that failed the quality test would quietly break the guarantee the policy exists to give.
