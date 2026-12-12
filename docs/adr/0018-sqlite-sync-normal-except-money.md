# ADR 0018: SQLite syncs normally, except for spend

Status: accepted (phase 3)

## Context

The first latency measurement of the gateway looked wrong. Its own work took about 1.4 ms per request, yet a client saw 84 ms at p50 and 382 ms at p95 against a mock model that takes about 29 ms. I tracked it down by timing the same request in-process (32 ms) and over uvicorn (62 ms, p95 495 ms), then timing one SQLite commit on this machine's disk. That disk is a spinning drive. With SQLite's default `synchronous=FULL`, every commit waits for the disk: 47 ms at p50, 332 ms at p95, 475 ms at worst over 100 commits. The request-log insert happens on the request path. And because SQLite calls run on the event loop, a slow sync also pauses every other request in flight.

## Decision

The store opens with `PRAGMA synchronous=NORMAL`. In WAL mode (which the store already used), SQLite's documentation says this cannot corrupt the database, and an app crash loses nothing. Only a power cut or an OS crash can lose the last few commits. On the same disk a commit then took 0.05 ms at p50.

**Money is the exception.** Losing a few request-log rows or quota counts to a power cut is acceptable: the worst case is a provider's own 429 the next day. Losing spend records is not, because the spend cap could then be passed after a restart. So `SpendGuard.reserve()` and `settle()` run inside `store.durable()`, which switches to `synchronous=FULL` for those statements only. Free models never reach those statements (they reserve nothing), so free-tier traffic never waits on the disk.

## Consequences

After the change, the same measurement gave a client round trip of 34.6 ms at p50 and 44.7 ms at p95, of which the gateway's own work was 1.4 ms. A paid request still pays two full disk syncs and briefly blocks the event loop while they happen. Paid calls are off by default, and moving SQLite writes off the event loop is a phase 6 item if the load test shows it matters. The harness also benefits: result rows no longer each wait for the disk, and a power cut during a run loses at most a few rows, which a resumed run recomputes.
