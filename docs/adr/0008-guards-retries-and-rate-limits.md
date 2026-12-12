# ADR 0008: Spend and quota guards, retries and rate limits

Status: accepted (phase 1)

## Context

I must never spend money unless I turn paid calls on, and never go past a hard cap. Free tiers also have daily request limits that I should stop short of, not crash into. Real providers fail in ordinary ways (429s, 5xx, timeouts), and one bad call should not end a run.

## Decision

- **Spend guard.** A paid model is refused while `ALLOW_PAID_CALLS=false`. Otherwise it reserves the worst-case cost before the call: UTF-8 bytes bound the input tokens, and `max_tokens` bounds the output. The reservation is a single SQLite statement, `UPDATE ... WHERE spent + reserved + amount <= cap`, then the real cost is settled afterwards. Because the check and the reservation are one atomic statement, separate threads or processes cannot both pass the cap. A test races 8 threads with separate connections against it.
- **Quota guard.** A per-provider, per-day request counter in SQLite, updated the same atomic way. "Day" is the provider's own quota day, set by `quota_timezone` in the catalog (UTC by default; `America/Los_Angeles` for Gemini, whose docs say quotas reset at midnight Pacific time). Every attempt counts, retries included, because providers count them too.
- **Retries.** Exponential backoff with full jitter. `Retry-After` is honored, and a very long `Retry-After` (over 120 s) is treated as a spent quota, so the call gives up. Auth, bad-request and payment errors are never retried. Each provider can lower the attempt count; OpenRouter uses 2.
- **Rate limits.** Client-side, per provider: a cap on calls in flight plus a rolling 60-second window, set below each provider's published limits.
- **Failures.** A call that still fails is stored as a wrong answer with its error type, so error rates show up in results. A guard refusal, an auth error or a 402 halts only that model; the others continue.

## Consequences

The worst-case reservation blocks a little earlier than strictly necessary, which is the safe direction. In v0.1.0 every provider's day was a UTC day. For Gemini that meant our count reset at 00:00 UTC while Gemini's reset at 08:00 UTC (07:00 in summer), so for those hours the guard could allow requests Gemini was still counting against the previous day. v0.1.1 fixed this with a named time zone, which also handles daylight saving. A provider whose reset time is not documented stays on UTC, and its limit is set low enough to absorb the difference. Groq's and Gemini's free-plan limits are not published on the pages I read, so their values are conservative guesses, and the catalog marks them as guesses.
