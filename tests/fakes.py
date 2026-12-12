"""An offline world for guarded-call and gateway tests: three fake providers, one model each.

Each provider has its own MockProvider, so one can be taken down while the others
keep answering. `alpha` is paid (1 USD per million tokens in and out, so costs
are easy to count); `beta` and `gamma` are free.
"""

from __future__ import annotations

from collections.abc import Mapping

from switchyard.calls import GuardedCaller
from switchyard.catalog import Catalog
from switchyard.config import Settings
from switchyard.providers.base import ChatMessage, CompletionRequest
from switchyard.providers.mock import Fault, MockModelSpec, MockProvider
from switchyard.retry import RetryPolicy
from switchyard.store import Store

NAMES = ("alpha", "beta", "gamma")
PRICE = {
    "input_usd_per_mtok": 1.0,
    "output_usd_per_mtok": 1.0,
    "price_source": "test",
    "prices_checked": "2026-01-01",
}


def fake_catalog(*, per_day: int | None = None, concurrency: int = 8) -> Catalog:
    providers = {
        name: {
            "base_url": f"http://{name}.invalid/v1",
            "max_concurrency": concurrency,
            "requests_per_minute": 100_000,
            "requests_per_day": per_day,
        }
        for name in NAMES
    }
    models = {
        f"{name}:m": {
            "name": f"{name}:m",
            "provider": name,
            "free": name != "alpha",
            **PRICE,
        }
        for name in NAMES
    }
    return Catalog.model_validate({"providers": providers, "models": models})


def fake_providers(
    faults: Mapping[str, Mapping[int, Fault]] | None = None,
    *,
    answer: str = "the answer is here",
    sleep: bool = False,
) -> dict[str, MockProvider]:
    """One MockProvider per fake provider. Every model answers `answer` to the prompt "q"."""
    faults = faults or {}
    return {
        name: MockProvider(
            [MockModelSpec(name="m", accuracy=1.0, base_latency_ms=5.0, jitter_ms=0.0)],
            answer_key={"q": answer},
            faults=faults.get(name),
            sleep=sleep,
        )
        for name in NAMES
    }


async def no_sleep(_: float) -> None:
    return None


def request(prompt: str = "q", max_tokens: int = 16) -> CompletionRequest:
    return CompletionRequest(
        model="m", messages=(ChatMessage(role="user", content=prompt),), max_tokens=max_tokens
    )


def caller(
    store: Store,
    providers: Mapping[str, MockProvider] | None = None,
    *,
    settings: Settings | None = None,
    catalog: Catalog | None = None,
    attempts: int = 2,
) -> GuardedCaller:
    return GuardedCaller(
        catalog or fake_catalog(),
        providers if providers is not None else fake_providers(),
        store,
        settings or Settings(),
        retry=RetryPolicy(max_attempts=attempts),
        sleep=no_sleep,
        today=lambda: "2026-12-13",
    )
