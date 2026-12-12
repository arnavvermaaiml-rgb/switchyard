"""Run a dataset split through several models and store every scored answer."""

from __future__ import annotations

import asyncio
import dataclasses
import datetime as dt
import hashlib
import json
import math
import random
import sqlite3
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from switchyard.cache import ResponseCache
from switchyard.catalog import Catalog, ModelConfig
from switchyard.config import Settings
from switchyard.data.load import Dataset, load_dataset
from switchyard.data.schema import Example, Manifest, Split
from switchyard.data.splits import SplitData
from switchyard.guards import GuardError, QuotaGuard, SpendGuard, worst_case_cost
from switchyard.providers.base import (
    AuthError,
    ChatMessage,
    Completion,
    CompletionRequest,
    PaymentRequired,
    Provider,
    ProviderError,
)
from switchyard.providers.mock import unit_draw
from switchyard.ratelimit import RateLimiter
from switchyard.retry import RetryPolicy, call_with_retry
from switchyard.scoring import score
from switchyard.store import ResultRow, Store

DEFAULT_RETRY = RetryPolicy()


class RunConfigMismatch(ValueError):
    """A resumed run was given different settings than it started with."""


class ModelHalted(GuardError):
    """This model was stopped earlier in the run; do not call it again."""


@dataclass(frozen=True)
class RunConfig:
    dataset_dir: Path
    models: tuple[str, ...]
    split: Split = "dev"
    limit: int | None = None
    repeats: int = 1
    seed: int = 0
    temperature: float = 0.0
    use_cache: bool = True
    allow_test_repeat: bool = False

    def __post_init__(self) -> None:
        if not self.models:
            raise ValueError("give at least one model")
        if self.repeats < 1 or (self.limit is not None and self.limit < 1):
            raise ValueError("repeats and limit must be at least 1")

    def fingerprint(self, manifest: Manifest) -> dict[str, object]:
        """Everything that decides which calls a run makes. Used to detect changes."""
        return {
            "dataset": manifest.name,
            "prompt": [manifest.system_prompt, manifest.prompt_template, manifest.max_tokens],
            "models": sorted(self.models),
            "split": self.split,
            "limit": self.limit,
            "repeats": self.repeats,
            "seed": self.seed,
            "temperature": self.temperature,
        }

    def config_hash(self, manifest: Manifest) -> str:
        blob = json.dumps(self.fingerprint(manifest), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


@dataclass(frozen=True)
class ModelSummary:
    model: str
    rows: int
    correct: int
    errors: int
    accuracy: float
    list_usd: float | None
    billed_usd: float
    cost_per_correct_usd: float | None
    p50_ms: float | None
    p95_ms: float | None


@dataclass
class RunResult:
    run_id: str
    status: str
    summaries: list[ModelSummary]
    halted: dict[str, str] = field(default_factory=dict)
    skipped: int = 0


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Nearest-rank percentile: the smallest value with at least pct% of values at or below it."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def select_examples(examples: Sequence[Example], limit: int | None, salt: str) -> list[Example]:
    """A stable pseudo-random sample: order by a hash of the id, take the first `limit`."""
    ordered = sorted(examples, key=lambda e: unit_draw("sample", salt, e.id))
    return ordered if limit is None else ordered[:limit]


def build_messages(manifest: Manifest, example: Example) -> tuple[ChatMessage, ...]:
    user = ChatMessage(role="user", content=manifest.render(example.input))
    if manifest.system_prompt:
        return (ChatMessage(role="system", content=manifest.system_prompt), user)
    return (user,)


class Runner:
    def __init__(
        self,
        catalog: Catalog,
        providers: Mapping[str, Provider],
        store: Store,
        settings: Settings,
        *,
        retry: RetryPolicy = DEFAULT_RETRY,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
        today: Callable[[], str] | None = None,
        limiters: Mapping[str, RateLimiter] | None = None,
        on_row: Callable[[ResultRow], None] | None = None,
    ) -> None:
        self.catalog = catalog
        self.providers = providers
        self.store = store
        self.spend = SpendGuard(store, settings)
        self.quota = QuotaGuard(store, catalog, today)
        self.cache = ResponseCache(store)
        self.retry = retry
        self.sleep = sleep
        self.rng = rng or random.Random(0)
        self.limiters = dict(limiters or {})
        self.on_row = on_row

    def _policy(self, provider: str) -> RetryPolicy:
        """The runner's retry policy, with the provider's own attempt limit if it sets one."""
        limit = self.catalog.providers[provider].max_attempts
        return self.retry if limit is None else dataclasses.replace(self.retry, max_attempts=limit)

    def _limiter(self, provider: str) -> RateLimiter:
        if provider not in self.limiters:
            cfg = self.catalog.providers[provider]
            self.limiters[provider] = RateLimiter(cfg.max_concurrency, cfg.requests_per_minute)
        return self.limiters[provider]

    async def run(self, config: RunConfig, run_id: str | None = None) -> RunResult:
        dataset = load_dataset(config.dataset_dir)
        manifest = dataset.manifest
        for name in config.models:
            model = self.catalog.model(name)
            if model.provider not in self.providers:
                raise ValueError(f"no provider object for {model.provider!r}")

        # The data hash is recorded with the run, so a resumed run refuses changed data
        # and a routing policy can say exactly which data it rests on.
        fingerprint = {**config.fingerprint(manifest), "dataset_sha256": dataset.sha256}
        if run_id is None:
            stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
            run_id = f"{manifest.name}-{config.split}-{stamp}-{config.config_hash(manifest)[:6]}"
        else:
            stored = self.store.run_config(run_id)
            if stored is not None and stored != json.loads(json.dumps(fingerprint)):
                raise RunConfigMismatch(f"run {run_id} was started with different settings")

        examples = self._examples(dataset, config)
        self.store.start_run(run_id, manifest.name, config.split, fingerprint)
        done = self.store.done_keys(run_id)
        halted: dict[str, str] = {}

        jobs = [
            self._one(run_id, manifest, config, ex, name, rep, halted)
            for rep in range(config.repeats)
            for ex in examples
            for name in config.models
            if (ex.id, name, rep) not in done
        ]
        outcomes = await asyncio.gather(*jobs)
        skipped = sum(1 for saved in outcomes if not saved)

        status = "complete" if not halted and skipped == 0 else "incomplete"
        self.store.finish_run(run_id, status)
        return RunResult(run_id, status, self.summarize(run_id), halted, skipped)

    def _examples(self, dataset: Dataset, config: RunConfig) -> list[Example]:
        splits = SplitData(dataset)
        if config.split == "test":
            chosen = splits.test(
                purpose="final_report",
                store=self.store,
                config_hash=config.config_hash(dataset.manifest),
                allow_repeat=config.allow_test_repeat,
            ).examples
        else:
            chosen = splits.dev().examples
        return select_examples(chosen, config.limit, dataset.manifest.name)

    async def _one(
        self,
        run_id: str,
        manifest: Manifest,
        config: RunConfig,
        example: Example,
        name: str,
        repeat: int,
        halted: dict[str, str],
    ) -> bool:
        """Make (or reuse) one call and save its row. Returns False if skipped."""
        if name in halted:
            return False
        model = self.catalog.model(name)
        request = CompletionRequest(
            model=model.model_id,
            messages=build_messages(manifest, example),
            temperature=config.temperature,
            max_tokens=manifest.max_tokens,
            seed=config.seed + repeat,
            extra=tuple(sorted(model.extra.items())),
        )

        retried: list[str] = []  # error types that led to another attempt

        def save(
            completion: Completion | None,
            attempts: int,
            error: str | None,
            cached: bool,
            billed: float,
        ) -> None:
            if completion is None:
                result = score(manifest, "", example.gold, "error")
            else:
                result = score(manifest, completion.text, example.gold, completion.finish_reason)
            row = ResultRow(
                run_id=run_id,
                example_id=example.id,
                model=name,
                repeat=repeat,
                output=None if completion is None else completion.text,
                parsed=result.parsed,
                score=result.value,
                correct=result.correct,
                error=error or (None if result.note is None else f"score: {result.note}"),
                attempts=attempts,
                input_tokens=0 if completion is None else completion.input_tokens,
                output_tokens=0 if completion is None else completion.output_tokens,
                usage_estimated=False if completion is None else completion.usage_estimated,
                list_usd=None
                if completion is None
                else model.list_cost(completion.input_tokens, completion.output_tokens),
                billed_usd=billed,
                latency_ms=None if completion is None else completion.latency_ms,
                finish_reason=None if completion is None else completion.finish_reason,
                cached=cached,
                retry_errors=",".join(retried) or None,
            )
            self.store.save_result(row)
            if self.on_row:
                self.on_row(row)

        if config.use_cache and (hit := self.cache.get(name, request)) is not None:
            save(hit, 0, None, cached=True, billed=0.0)
            return True

        try:
            reserved = self.spend.reserve(
                model, worst_case_cost(model, request.messages, request.max_tokens)
            )
        except GuardError as exc:
            halted.setdefault(name, str(exc))
            return False

        attempts = 0
        provider = self.providers[model.provider]
        limiter = self._limiter(model.provider)

        async def attempt() -> Completion:
            nonlocal attempts
            async with limiter.slot():
                if name in halted:
                    raise ModelHalted(halted[name])
                self.quota.take(model.provider)
                attempts += 1
                return await provider.complete(request)

        try:
            completion, _ = await call_with_retry(
                attempt,
                self._policy(model.provider),
                sleep=self.sleep,
                rng=self.rng,
                on_retry=lambda exc: retried.append(type(exc).__name__),
            )
        except GuardError as exc:
            self.spend.settle(reserved, 0.0)
            halted.setdefault(name, str(exc))
            return False
        except (AuthError, PaymentRequired) as exc:
            self.spend.settle(reserved, 0.0)
            halted.setdefault(name, f"{type(exc).__name__}: {exc}")
            save(None, attempts, f"{type(exc).__name__}: {exc}", cached=False, billed=0.0)
            return True
        except ProviderError as exc:
            self.spend.settle(reserved, 0.0)
            save(None, attempts, f"{type(exc).__name__}: {exc}", cached=False, billed=0.0)
            return True

        billed = self._billed(model, completion)
        self.spend.settle(reserved, billed)
        if config.use_cache:
            self.cache.put(name, request, completion)
        save(completion, attempts, None, cached=False, billed=billed)
        return True

    @staticmethod
    def _billed(model: ModelConfig, completion: Completion) -> float:
        if model.free:
            return 0.0
        return model.list_cost(completion.input_tokens, completion.output_tokens) or 0.0

    def summarize(self, run_id: str) -> list[ModelSummary]:
        return summarize_rows(self.store.results(run_id))


def summarize_rows(results: Sequence[sqlite3.Row]) -> list[ModelSummary]:
    """Per-model accuracy, cost and latency from stored result rows."""
    by_model: dict[str, list[sqlite3.Row]] = {}
    for row in results:
        by_model.setdefault(row["model"], []).append(row)
    out: list[ModelSummary] = []
    for name, rows in sorted(by_model.items()):
        correct = sum(1 for r in rows if r["correct"])
        errors = sum(1 for r in rows if r["output"] is None)
        costs = [r["list_usd"] for r in rows if r["output"] is not None]
        list_usd = None if any(c is None for c in costs) else sum(float(c) for c in costs)
        latencies = [
            float(r["latency_ms"]) for r in rows if r["latency_ms"] is not None and not r["cached"]
        ]
        out.append(
            ModelSummary(
                model=name,
                rows=len(rows),
                correct=correct,
                errors=errors,
                accuracy=correct / len(rows),
                list_usd=list_usd,
                billed_usd=sum(float(r["billed_usd"]) for r in rows),
                cost_per_correct_usd=None
                if list_usd is None or correct == 0
                else list_usd / correct,
                p50_ms=percentile(latencies, 50),
                p95_ms=percentile(latencies, 95),
            )
        )
    return out


def summary_table(result: RunResult) -> str:
    """A plain-text table for the terminal."""

    def money(v: float | None) -> str:
        return "unknown" if v is None else f"${v:.6f}"

    def ms(v: float | None) -> str:
        return "-" if v is None else f"{v:.0f}"

    head = (
        f"{'model':42} {'rows':>5} {'correct':>7} {'errors':>6} {'acc':>6} "
        f"{'list cost':>11} {'billed':>9} {'$/correct':>11} {'p50 ms':>7} {'p95 ms':>7}"
    )
    lines = [f"run {result.run_id}  status: {result.status}", head, "-" * len(head)]
    for s in result.summaries:
        lines.append(
            f"{s.model:42} {s.rows:>5} {s.correct:>7} {s.errors:>6} {s.accuracy:>6.1%} "
            f"{money(s.list_usd):>11} {money(s.billed_usd):>9} {money(s.cost_per_correct_usd):>11} "
            f"{ms(s.p50_ms):>7} {ms(s.p95_ms):>7}"
        )
    for name, reason in result.halted.items():
        lines.append(f"halted {name}: {reason}")
    if result.skipped:
        lines.append(
            f"{result.skipped} call(s) not made; re-run with --run-id {result.run_id} to resume"
        )
    return "\n".join(lines)


def summaries_json(result: RunResult) -> str:
    return json.dumps(
        {
            "run_id": result.run_id,
            "status": result.status,
            "halted": result.halted,
            "skipped": result.skipped,
            "models": [asdict(s) for s in result.summaries],
        },
        indent=2,
    )
