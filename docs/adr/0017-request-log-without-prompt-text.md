# ADR 0017: The request log keeps no prompt text

Status: accepted (phase 3)

## Context

Every gateway request should leave a record: what was asked for, which model answered, what failed on the way, tokens, cost and latency. Phase 5's drift checks and dashboard will read this log. But prompts sent to a support bot are customer messages, and the project rule is no real personal data anywhere.

## Decision

The `requests` table has one row per request, written exactly once whether the request succeeded, failed, was refused or broke mid-stream. A row holds:
- the request id
- the task and the requested and served models
- the HTTP status and an outcome (`ok`, `interrupted`, `client_error`, `all_failed`, `refused`)
- the policy status
- whether it streamed
- every model tried with its result, error and attempt count (as JSON)
- tokens, list and billed cost, and total and upstream latency

The prompt is stored only as a SHA-256 hash of the messages (each role and content length-prefixed, so `("ab", "c")` and `("a", "bc")` hash differently). That is enough to count repeated prompts, which phase 4's cache work needs, without keeping any words. There is no setting to turn full logging on. The answers themselves are not logged either.

`switchyard requests` prints the most recent rows.

## Consequences

When something goes wrong, the log shows which models were tried and why they failed, but not what the user wrote. Debugging a bad answer needs the client to share the request. A hash of a short, common message can be guessed by hashing likely messages, so the hash is not anonymisation in a strong sense. It only keeps text out of the file. A test sends a message with a fake card number and name and checks that neither appears anywhere in the log.
