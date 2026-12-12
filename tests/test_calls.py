"""The shared guarded call path: guards, retries, cost settlement, and streaming."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from switchyard.calls import CallOutcome, ModelHalted, OpenStream
from switchyard.config import Settings
from switchyard.guards import BudgetExceeded, PaidCallsDisabled, QuotaExhausted
from switchyard.providers.base import ProviderUnavailable, StreamInterrupted
from switchyard.store import Store
from tests.fakes import caller, fake_catalog, fake_providers, request

PAID = Settings(allow_paid_calls=True, spend_cap_usd=1.0)


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "s.db")


async def test_free_call_succeeds_and_bills_nothing(store: Store) -> None:
    c = caller(store, catalog=fake_catalog(per_day=10))
    outcome = await c.call("beta:m", request())
    assert outcome.completion is not None and outcome.completion.text == "the answer is here"
    assert (outcome.error, outcome.attempts, outcome.billed_usd) == (None, 1, 0.0)
    assert c.quota.used("beta") == 1


async def test_paid_call_settles_to_the_real_list_cost(store: Store) -> None:
    c = caller(store, settings=PAID)
    outcome = await c.call("alpha:m", request())
    # 1 input word + 4 output words at $1 per million tokens each.
    assert outcome.billed_usd == pytest.approx(5e-6)
    spent, reserved = c.spend.totals()
    assert spent == pytest.approx(5e-6) and reserved == 0.0


async def test_paid_call_refused_when_paid_calls_are_off(store: Store) -> None:
    providers = fake_providers()
    with pytest.raises(PaidCallsDisabled):
        await caller(store, providers).call("alpha:m", request())
    assert providers["alpha"].calls == 0


async def test_retryable_error_is_retried_then_succeeds(store: Store) -> None:
    providers = fake_providers({"beta": {1: "timeout"}})
    outcome = await caller(store, providers).call("beta:m", request())
    assert outcome.completion is not None
    assert (outcome.attempts, outcome.retried) == (2, ("ProviderTimeout",))


async def test_provider_failure_comes_back_as_an_outcome_and_releases_money(store: Store) -> None:
    providers = fake_providers()
    providers["alpha"].outage = True
    c = caller(store, providers, settings=PAID)
    outcome = await c.call("alpha:m", request())
    assert isinstance(outcome.error, ProviderUnavailable)
    assert (outcome.completion, outcome.attempts, outcome.billed_usd) == (None, 2, 0.0)
    assert c.spend.totals() == (0.0, 0.0)


async def test_stop_check_halts_before_sending(store: Store) -> None:
    providers = fake_providers()
    with pytest.raises(ModelHalted, match="benched"):
        await caller(store, providers).call("beta:m", request(), stop=lambda: "benched")
    assert providers["beta"].calls == 0


async def test_quota_refusal_raises_and_releases_money(store: Store) -> None:
    c = caller(store, settings=PAID, catalog=fake_catalog(per_day=1))
    await c.call("alpha:m", request())
    with pytest.raises(QuotaExhausted):
        await c.call("alpha:m", request())
    assert c.spend.totals()[1] == 0.0


async def test_cancelled_call_releases_its_reservation(store: Store) -> None:
    providers = fake_providers(sleep=True)
    c = caller(store, providers, settings=PAID)
    task = asyncio.create_task(c.call("alpha:m", request()))
    await asyncio.sleep(0)  # let it reserve and start waiting on the provider
    assert c.spend.totals()[1] > 0
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert c.spend.totals() == (0.0, 0.0)


async def test_budget_race_never_passes_the_cap(store: Store) -> None:
    # Each call reserves 16 bytes + 1 byte + 16 max tokens = 33 tokens -> $33e-6 worst case.
    # A cap of $100e-6 leaves room for exactly 3 reservations at once.
    settings = Settings(allow_paid_calls=True, spend_cap_usd=100e-6)
    c = caller(store, fake_providers(sleep=True), settings=settings)
    results = await asyncio.gather(
        *(c.call("alpha:m", request()) for _ in range(20)), return_exceptions=True
    )
    ok = [r for r in results if isinstance(r, CallOutcome)]
    refused = [r for r in results if isinstance(r, BudgetExceeded)]
    assert len(ok) == 3 and len(refused) == 17
    spent, reserved = c.spend.totals()
    assert reserved == 0.0 and spent <= 100e-6


async def test_stream_yields_words_then_the_final_completion(store: Store) -> None:
    opened = await caller(store).open_stream("beta:m", request())
    assert isinstance(opened, OpenStream)
    chunks = [chunk async for chunk in opened]
    assert "".join(c.text for c in chunks) == "the answer is here"
    assert chunks[-1].final is not None and opened.completion == chunks[-1].final
    assert opened.attempts == 1


async def test_stream_retries_failures_before_the_first_chunk(store: Store) -> None:
    providers = fake_providers({"beta": {1: "rate_limit"}})
    opened = await caller(store, providers).open_stream("beta:m", request())
    assert isinstance(opened, OpenStream) and opened.retried == ("RateLimited",)


async def test_stream_that_never_opens_returns_the_error(store: Store) -> None:
    providers = fake_providers()
    providers["beta"].outage = True
    opened = await caller(store, providers).open_stream("beta:m", request())
    assert isinstance(opened, CallOutcome) and isinstance(opened.error, ProviderUnavailable)


async def test_stream_broken_part_way_raises_and_charges_the_worst_case(store: Store) -> None:
    providers = fake_providers({"alpha": {1: "truncated"}})
    c = caller(store, providers, settings=PAID)
    opened = await c.open_stream("alpha:m", request())
    assert isinstance(opened, OpenStream)
    got: list[str] = []
    with pytest.raises(StreamInterrupted):
        async for chunk in opened:
            got.append(chunk.text)
    assert "".join(got) == "the answer"
    assert opened.completion is None and opened.billed_usd == pytest.approx(33e-6)
    spent, reserved = c.spend.totals()
    assert spent == pytest.approx(33e-6) and reserved == 0.0


async def test_stream_can_only_be_read_once(store: Store) -> None:
    opened = await caller(store).open_stream("beta:m", request())
    assert isinstance(opened, OpenStream)
    _ = [c async for c in opened]
    with pytest.raises(RuntimeError, match="once"):
        _ = [c async for c in opened]


async def test_closing_an_unread_stream_releases_the_slot(store: Store) -> None:
    c = caller(store, settings=PAID, catalog=fake_catalog(concurrency=1))
    opened = await c.open_stream("alpha:m", request())
    assert isinstance(opened, OpenStream)
    await opened.close()
    await opened.close()  # a second close does nothing
    assert c.spend.totals()[1] == 0.0
    # The only slot is free again, so another stream can start.
    again = await asyncio.wait_for(c.open_stream("alpha:m", request()), timeout=1)
    assert isinstance(again, OpenStream)


async def test_stream_refused_by_a_guard_raises(store: Store) -> None:
    with pytest.raises(PaidCallsDisabled):
        await caller(store).open_stream("alpha:m", request())


async def test_stream_stop_check_raises_model_halted(store: Store) -> None:
    with pytest.raises(ModelHalted):
        await caller(store).open_stream("beta:m", request(), stop=lambda: "benched")


async def test_non_streaming_provider_is_refused(store: Store) -> None:
    class Plain:
        name = "beta"

        async def complete(self, request: object) -> object:
            raise AssertionError

    c = caller(store)
    c.providers = {**c.providers, "beta": Plain()}  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="cannot stream"):
        await c.open_stream("beta:m", request())
