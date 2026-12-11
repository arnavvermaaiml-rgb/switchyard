"""Exact response cache: the same model and the same request give the saved answer.

The key covers everything that can change the answer, including the seed, so
repeat runs with different seeds are real calls and variance stays measurable.
"""

from __future__ import annotations

import hashlib
import json

from switchyard.providers.base import Completion, CompletionRequest
from switchyard.store import Store, utc_now


def cache_key(model_name: str, request: CompletionRequest) -> str:
    payload = {
        "model": model_name,
        "messages": [m.model_dump() for m in request.messages],
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
        "seed": request.seed,
        "extra": sorted(request.extra),
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class ResponseCache:
    def __init__(self, store: Store) -> None:
        self._conn = store.conn

    def get(self, model_name: str, request: CompletionRequest) -> Completion | None:
        row = self._conn.execute(
            "SELECT * FROM cache WHERE key = ?", (cache_key(model_name, request),)
        ).fetchone()
        if row is None:
            return None
        return Completion(
            model=request.model,
            text=row["text"],
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            cost_usd=0.0,
            latency_ms=row["latency_ms"],
            finish_reason=row["finish_reason"],
            usage_estimated=bool(row["usage_estimated"]),
        )

    def put(self, model_name: str, request: CompletionRequest, completion: Completion) -> None:
        # Only clean answers are worth reusing; a truncated one should be retried later.
        if completion.finish_reason != "stop":
            return
        self._conn.execute(
            "INSERT OR REPLACE INTO cache VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                cache_key(model_name, request),
                model_name,
                completion.text,
                completion.input_tokens,
                completion.output_tokens,
                completion.finish_reason,
                completion.latency_ms,
                int(completion.usage_estimated),
                utc_now(),
            ),
        )
