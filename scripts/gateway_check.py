#!/usr/bin/env python3
"""Send dev examples through a running gateway with the OpenAI SDK and score the answers.

This checks the gateway end to end with real models: the official SDK as the
client, the exact prompt the harness used, and the harness's own scorer. It only
ever reads the dev split.

    uv run python scripts/gateway_check.py --url http://127.0.0.1:8766 \\
        --dataset data/banking77 --model task:banking77 --n 20 --stream-every 4

The first n examples are the same hash-ordered sample the harness takes with
--limit, so with --run-id the answers can be compared with that run's answers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import time
from collections import Counter
from pathlib import Path

import openai
from openai.types.chat import ChatCompletionMessageParam

from switchyard.data.load import load_dataset
from switchyard.data.splits import SplitData
from switchyard.runner import build_messages, percentile, select_examples
from switchyard.scoring import score


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8766")
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--stream-every", type=int, default=0, help="stream every k-th request")
    ap.add_argument("--run-id", help="compare with this harness run's answers")
    ap.add_argument("--db", type=Path, default=Path("runs/switchyard.sqlite"))
    ap.add_argument("--reference", help="model whose run answers to compare with")
    args = ap.parse_args()

    dataset = load_dataset(args.dataset)
    manifest = dataset.manifest
    examples = select_examples(SplitData(dataset).dev().examples, args.n, manifest.name)
    client = openai.AsyncOpenAI(base_url=f"{args.url}/v1", api_key="local", max_retries=0)

    rows = []
    for i, example in enumerate(examples):
        messages: list[ChatCompletionMessageParam] = [
            {"role": m.role, "content": m.content}  # type: ignore[misc]
            for m in build_messages(manifest, example)
        ]
        stream = args.stream_every > 0 and i % args.stream_every == args.stream_every - 1
        start = time.perf_counter()
        try:
            if stream:
                parts, served, finish = [], "", None
                async for chunk in await client.chat.completions.create(
                    model=args.model,
                    messages=messages,
                    temperature=0,
                    seed=0,
                    max_tokens=manifest.max_tokens,
                    stream=True,
                ):
                    served = chunk.model
                    if chunk.choices:
                        parts.append(chunk.choices[0].delta.content or "")
                        finish = chunk.choices[0].finish_reason or finish
                text = "".join(parts)
            else:
                raw = await client.chat.completions.with_raw_response.create(
                    model=args.model,
                    messages=messages,
                    temperature=0,
                    seed=0,
                    max_tokens=manifest.max_tokens,
                )
                resp = raw.parse()
                served = resp.model
                text = resp.choices[0].message.content or ""
                finish = resp.choices[0].finish_reason
            error = None
        except openai.APIError as exc:
            text, served, finish, error = "", "", None, f"{type(exc).__name__}: {exc}"
        ms = (time.perf_counter() - start) * 1000
        result = score(manifest, text, example.gold, finish or "error")
        rows.append(
            {
                "id": example.id,
                "stream": stream,
                "served": served,
                "ms": ms,
                "correct": result.correct,
                "parsed": result.parsed,
                "error": error,
            }
        )
        mark = "ok " if result.correct else "no "
        print(
            f"{i + 1:>3} {mark} {'stream' if stream else 'json  '} {served:<28} "
            f"{ms:>7.0f} ms  {error or ''}"
        )

    summary: dict[str, object] = {
        "requests": len(rows),
        "errors": sum(1 for r in rows if r["error"]),
        "correct": sum(1 for r in rows if r["correct"]),
        "streamed": sum(1 for r in rows if r["stream"]),
        "served_by": dict(Counter(r["served"] for r in rows)),
        "client_ms_p50": percentile([r["ms"] for r in rows], 50),
        "client_ms_p95": percentile([r["ms"] for r in rows], 95),
    }
    if args.run_id and args.reference:
        conn = sqlite3.connect(args.db)
        stored = dict(
            conn.execute(
                "SELECT example_id, parsed FROM results WHERE run_id = ? AND model = ? "
                "AND repeat = 0",
                (args.run_id, args.reference),
            ).fetchall()
        )
        both = [r for r in rows if r["id"] in stored and not r["error"]]
        summary["same_label_as_run"] = (
            f"{sum(r['parsed'] == stored[r['id']] for r in both)} of {len(both)}"
        )
    print(json.dumps(summary, indent=2, default=lambda v: round(v, 1)))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
