#!/usr/bin/env python3
"""Measure how much time the gateway itself adds to each request.

Start a gateway first (the mock makes this free and repeatable):
    uv run switchyard serve --mock --port 8765 --policy <policy.json>
Then:
    uv run python scripts/gateway_overhead.py --url http://127.0.0.1:8765 \\
        --db runs/mock-gateway.sqlite --model task:banking77 --n 300

For each request the gateway logs its total time (latency_ms) and the time spent
waiting on the provider (upstream_ms). The difference is the gateway's own work:
parsing, routing, guards, SQLite writes, building the reply. The client-side
round trip is reported too. Requests are sent one at a time, so the numbers are
not affected by queueing.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
import time

import httpx


def pct(values: list[float], p: float) -> float:
    ordered = sorted(values)
    k = (len(ordered) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--db", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--stream", action="store_true")
    args = ap.parse_args()

    ids: list[str] = []
    client_ms: list[float] = []
    with httpx.Client(base_url=args.url, timeout=30) as client:
        for i in range(args.warmup + args.n):
            body = {
                "model": args.model,
                "messages": [{"role": "user", "content": f"overhead probe {i}"}],
                "stream": args.stream,
            }
            start = time.perf_counter()
            with client.stream("POST", "/v1/chat/completions", json=body) as resp:
                resp.read()
            elapsed = (time.perf_counter() - start) * 1000
            if resp.status_code != 200:
                print(f"request {i} failed: {resp.status_code} {resp.text[:200]}")
                return 1
            if i >= args.warmup:
                ids.append(resp.headers["x-request-id"])
                client_ms.append(elapsed)

    time.sleep(0.2)  # the stream's log row is written after its last byte
    conn = sqlite3.connect(args.db)
    marks = ",".join("?" for _ in ids)
    rows = conn.execute(
        f"SELECT latency_ms, upstream_ms FROM requests WHERE request_id IN ({marks})", ids
    ).fetchall()
    own = [total - upstream for total, upstream in rows if upstream is not None]
    upstream_ms = [u for _, u in rows if u is not None]
    result = {
        "requests": len(ids),
        "stream": args.stream,
        "gateway_own_ms": {
            "p50": round(pct(own, 0.5), 2),
            "p95": round(pct(own, 0.95), 2),
            "mean": round(statistics.fmean(own), 2),
        },
        "upstream_ms": {"p50": round(pct(upstream_ms, 0.5), 2)},
        "client_round_trip_ms": {
            "p50": round(pct(client_ms, 0.5), 2),
            "p95": round(pct(client_ms, 0.95), 2),
        },
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
