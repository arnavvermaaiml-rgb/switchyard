# Phase 3 gateway checks, 2026-12-13

These runs check the gateway with the real server (uvicorn on a local port) rather than only in tests. They ran between 21:25 and 21:35 UTC on 2026-12-12, which was 2026-12-13 in India. The machine has a 12-core x86_64 CPU and a spinning hard disk, and SQLite runs on that disk. Billed cost for everything here: $0.00. Groq's daily count went from 140 to 165 of the 500 I allow myself.

## 1. Real BANKING77 messages through `task:banking77`

The policy was written by `switchyard decide` from the phase 2 pilot run. It is provisional, and it routes to `groq:openai/gpt-oss-120b` with no fallbacks. The client was the official OpenAI Python SDK, sending the exact prompt the harness uses. Every fourth request was streamed. The 20 examples are the first 20 of the same hash-ordered dev sample the pilot used, so each answer can be compared with the pilot's.

| | Result |
|---|---|
| Requests | 20 (5 streamed), 0 errors |
| Correct | 18 of 20 |
| Same label as the pilot run gave for the same example | 20 of 20 |
| Served by | `groq:openai/gpt-oss-120b` for all 20 |
| Client round trip | p50 225 ms, p95 590 ms |
| Token counts estimated | 0 of 20 (Groq sends usage in the stream as `x_groq.usage`, and the gateway read it) |

Twenty answers are far too few to say anything about accuracy. The point is that the gateway gave the same answers as the harness, through the SDK, in both modes. Output: [banking77_through_gateway.txt](banking77_through_gateway.txt). Log rows: [request_log.json](request_log.json).

## 2. An outage, and the circuit breaker

[fault_demo_policy.json](fault_demo_policy.json) is **hand-written for this demo, not a measured decision**. It routes `task:fault-demo` to the local `ollama:llama3.2:3b` first, with `groq:openai/gpt-oss-20b` as the fallback. The gateway was started with `OLLAMA_BASE_URL=http://127.0.0.1:9`, a port where nothing listens, so every Ollama call was refused.

| Request | What the log shows | Client time |
|---|---|---|
| 1 | ollama failed after 4 attempts (`ProviderUnavailable: ConnectError`), then gpt-oss-20b answered | 4,713 ms |
| 2 | same | 3,461 ms |
| 3 | same; this was the third failure in a row, so the breaker opened | 3,874 ms |
| 4 | ollama skipped without a call ("skipped for 59s more"), gpt-oss-20b answered | 331 ms |
| 5 (streamed) | same | 485 ms |

`/healthz` afterwards listed `ollama:llama3.2:3b` as skipped, with the reason. The first three requests were slow because a dead model is retried with backoff before the fallback starts (ADR 0015). Output: [fault_demo.txt](fault_demo.txt).

## 3. What the gateway itself adds

The gateway's own time per request is its total time minus the time spent waiting on the provider, both from the request log. I measured it against the offline mock (`--mock`), so the number is free to reproduce and not mixed up with network noise. There were 300 requests one at a time, after 20 warm-up requests.

| Mode | Gateway's own time p50 / p95 | Mock model time p50 | Client round trip p50 / p95 |
|---|---|---|---|
| JSON | 1.35 / 2.34 ms | 29.0 ms | 34.6 / 44.7 ms |
| Stream | 3.23 / 4.36 ms | 29.0 ms | 35.2 / 45.5 ms |

The first version of this measurement found a real problem. Before the fix in ADR 0018, the client round trip was 84 ms at p50 and 382 ms at p95, because each request-log commit waited for the spinning disk (47 ms at p50, 332 ms at p95). The numbers above are after the fix. The gateway's own time does not include the request-log insert, which takes about 0.05 ms after the fix. Raw output: [overhead_mock_json.json](overhead_mock_json.json), [overhead_mock_stream.json](overhead_mock_stream.json).

This is one client sending one request at a time. A load test with many clients at once is phase 6.

## How to reproduce

```bash
# 1. policy from the pilot run (no API calls), then the real gateway
uv run switchyard decide --run-id banking77-dev-20261212T140924Z-88da07 \
  --dataset data/banking77 --reference groq:openai/gpt-oss-120b
uv run switchyard serve --port 8766
uv run python scripts/gateway_check.py --url http://127.0.0.1:8766 --dataset data/banking77 \
  --model task:banking77 --n 20 --stream-every 4 \
  --run-id banking77-dev-20261212T140924Z-88da07 --reference groq:openai/gpt-oss-120b

# 2. the outage demo
OLLAMA_BASE_URL=http://127.0.0.1:9 uv run switchyard serve --port 8767 \
  --policy docs/runs/2026-12-13-phase3-gateway/fault_demo_policy.json
uv run python scripts/gateway_check.py --url http://127.0.0.1:8767 --dataset data/banking77 \
  --model task:fault-demo --n 5 --stream-every 5

# 3. overhead, offline and free
uv run switchyard serve --mock --port 8765 \
  --policy docs/runs/2026-12-12-phase2-pilot/routing_policy.provisional.json
uv run python scripts/gateway_overhead.py --db runs/mock-gateway.sqlite --model task:banking77 --n 300
uv run python scripts/gateway_overhead.py --db runs/mock-gateway.sqlite --model task:banking77 --n 300 --stream
```

Steps 1 and 2 need the pilot run in your local database and a Groq key. A rerun on another day talks to live free-tier models, so answers and latencies can differ. Step 3 needs nothing but this repository. Its numbers depend on the machine and especially the disk.
