"""Routing, the circuit breaker, and the fallback loop, without HTTP."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Literal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from switchyard.config import Settings
from switchyard.gateway.fallback import (
    AllModelsFailed,
    CircuitBreaker,
    ClientRequestError,
    Fallback,
    Tried,
)
from switchyard.gateway.routing import PolicyStore, RouteError, model_order
from switchyard.policy import PolicyError, RoutingPolicy, TaskPolicy, save_policy
from switchyard.providers.base import AuthError, BadRequest, CompletionRequest
from switchyard.providers.mock import MockProvider
from switchyard.store import Store
from tests.fakes import caller, fake_catalog, fake_providers, request


def entry(
    task: str = "intent",
    chosen: str = "beta:m",
    fallbacks: tuple[str, ...] = ("gamma:m", "alpha:m"),
    status: Literal["final", "provisional"] = "provisional",
) -> TaskPolicy:
    return TaskPolicy(
        task=task,
        status=status,
        status_reasons=(),
        chosen_model=chosen,
        reference_model=fallbacks[-1] if fallbacks else chosen,
        fallbacks=fallbacks,
        reason="test",
        delta=0.05,
        confidence=0.95,
        run_id="r",
        split="dev",
        dataset_sha256="0" * 64,
        prices_checked={},
        decided_at="2026-12-13T00:00:00+00:00",
        evidence=(),
    )


def write(path: Path, *entries: TaskPolicy) -> None:
    save_policy(RoutingPolicy(tasks={e.task: e for e in entries}), path)


def bump(path: Path) -> None:
    """Move the file's mtime forward so the store notices a change made in the same tick."""
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))


# --- routing ------------------------------------------------------------------


def test_task_routes_to_chosen_then_fallbacks(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    write(path, entry())
    route = PolicyStore(path, fake_catalog()).route("task:intent", require_final=False)
    assert route.models == ("beta:m", "gamma:m", "alpha:m")
    assert (route.task, route.policy_status) == ("intent", "provisional")


def test_model_order_drops_repeats() -> None:
    assert model_order(entry(chosen="beta:m", fallbacks=("beta:m", "alpha:m"))) == (
        "beta:m",
        "alpha:m",
    )


def test_catalog_model_passes_straight_through(tmp_path: Path) -> None:
    route = PolicyStore(tmp_path / "none.json", fake_catalog()).route("gamma:m", require_final=True)
    assert (route.models, route.task, route.policy_status) == (("gamma:m",), None, None)


def test_unknown_names_are_model_not_found(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    write(path, entry())
    store = PolicyStore(path, fake_catalog())
    with pytest.raises(RouteError, match="known: task:intent") as task_err:
        store.route("task:nope", require_final=False)
    with pytest.raises(RouteError, match="unknown model") as model_err:
        store.route("gpt-4o", require_final=False)
    assert task_err.value.code == model_err.value.code == "model_not_found"
    assert task_err.value.status == 404


def test_require_final_refuses_provisional(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    write(path, entry(), entry(task="final-one", status="final"))
    store = PolicyStore(path, fake_catalog())
    with pytest.raises(RouteError, match="provisional") as err:
        store.route("task:intent", require_final=True)
    assert (err.value.code, err.value.status) == ("policy_not_final", 409)
    assert store.route("task:final-one", require_final=True).policy_status == "final"


def test_policy_naming_unknown_models_fails_at_startup(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    write(path, entry(fallbacks=("zeta:m",)))
    with pytest.raises(PolicyError, match="not in the catalog"):
        PolicyStore(path, fake_catalog())


def test_changed_file_is_reloaded(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    write(path, entry())
    store = PolicyStore(path, fake_catalog())
    write(path, entry(chosen="gamma:m", fallbacks=("alpha:m",)))
    bump(path)
    assert store.route("task:intent", require_final=False).models == ("gamma:m", "alpha:m")


def test_broken_file_keeps_the_last_good_policy(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    write(path, entry())
    store = PolicyStore(path, fake_catalog())
    path.write_text("{ half written")
    bump(path)
    assert store.route("task:intent", require_final=False).models[0] == "beta:m"
    assert store.last_error is not None and "not valid JSON" in store.last_error
    write(path, entry(chosen="gamma:m", fallbacks=()))
    bump(path)
    assert store.route("task:intent", require_final=False).models == ("gamma:m",)
    assert store.last_error is None


def test_deleted_file_means_no_tasks(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    write(path, entry())
    store = PolicyStore(path, fake_catalog())
    path.unlink()
    assert store.model_names() == ["alpha:m", "beta:m", "gamma:m"]


def test_model_names_lists_tasks_first(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    write(path, entry())
    assert PolicyStore(path, fake_catalog()).model_names()[0] == "task:intent"


# --- circuit breaker ----------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_breaker_opens_after_threshold_and_retries_after_cooldown() -> None:
    clock = Clock()
    breaker = CircuitBreaker(threshold=3, cooldown_s=60, clock=clock)
    breaker.failure("m", "x")
    breaker.failure("m", "x")
    assert breaker.blocked("m") is None
    breaker.failure("m", "boom")
    reason = breaker.blocked("m")
    assert reason is not None and "3 failures in a row, last: boom" in reason
    assert breaker.state() == {"m": reason}
    clock.now += 60
    assert breaker.blocked("m") is None  # one trial allowed
    breaker.failure("m", "again")  # the trial fails: blocked again at once
    assert breaker.blocked("m") is not None
    clock.now += 60
    breaker.success("m")
    breaker.failure("m", "x")
    assert breaker.blocked("m") is None  # count started again from zero


def test_bench_blocks_for_its_own_duration() -> None:
    clock = Clock()
    breaker = CircuitBreaker(clock=clock)
    breaker.bench("m", "AuthError: bad key", seconds=3600)
    assert "bad key" in (breaker.blocked("m") or "")
    clock.now += 3599
    assert breaker.blocked("m") is not None
    clock.now += 1
    assert breaker.blocked("m") is None


# --- fallback loop ------------------------------------------------------------


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "s.db")


def build(model: str) -> CompletionRequest:
    return request().model_copy(update={"model": model.split(":", 1)[1]})


async def test_first_healthy_model_answers(store: Store) -> None:
    providers = fake_providers()
    providers["beta"].outage = True
    fb = Fallback(caller(store, providers), CircuitBreaker())
    served, outcome = await fb.complete(("beta:m", "gamma:m"), build)
    assert served == "gamma:m" and outcome.completion is not None
    assert [(t.model, t.result, t.attempts) for t in fb.tried] == [
        ("beta:m", "failed", 2),
        ("gamma:m", "ok", 1),
    ]


async def test_guard_refusal_is_skipped_without_a_call(store: Store) -> None:
    providers = fake_providers()
    fb = Fallback(caller(store, providers), CircuitBreaker())  # paid calls off
    served, _ = await fb.complete(("alpha:m", "beta:m"), build)
    assert served == "beta:m" and providers["alpha"].calls == 0
    assert fb.tried[0].result == "skipped" and "PaidCallsDisabled" in (fb.tried[0].error or "")


async def test_all_refused_is_flagged(store: Store) -> None:
    fb = Fallback(caller(store), CircuitBreaker())
    with pytest.raises(AllModelsFailed) as err:
        await fb.complete(("alpha:m",), build)
    assert err.value.only_refusals


async def test_all_failed_lists_every_model(store: Store) -> None:
    providers = fake_providers()
    for p in providers.values():
        p.outage = True
    fb = Fallback(
        caller(store, providers, settings=Settings(allow_paid_calls=True, spend_cap_usd=1.0)),
        CircuitBreaker(),
    )
    with pytest.raises(AllModelsFailed, match=r"alpha:m.*beta:m") as err:
        await fb.complete(("alpha:m", "beta:m"), build)
    assert not err.value.only_refusals


async def test_bad_request_stops_the_loop(store: Store) -> None:
    class Rejects(MockProvider):
        async def complete(self, request: CompletionRequest) -> object:  # type: ignore[override]
            self.calls += 1
            raise BadRequest("HTTP 400: context too long")

    providers = fake_providers()
    providers["beta"] = Rejects([])
    fb = Fallback(caller(store, providers), CircuitBreaker())
    with pytest.raises(ClientRequestError, match="context too long") as err:
        await fb.complete(("beta:m", "gamma:m"), build)
    assert providers["gamma"].calls == 0
    assert err.value.tried[-1].result == "client_error"


async def test_auth_error_benches_the_model(store: Store) -> None:
    class BadKey(MockProvider):
        async def complete(self, request: CompletionRequest) -> object:  # type: ignore[override]
            self.calls += 1
            raise AuthError("HTTP 401")

    providers = fake_providers()
    providers["beta"] = BadKey([])
    breaker = CircuitBreaker()
    fb = Fallback(caller(store, providers), breaker)
    await fb.complete(("beta:m", "gamma:m"), build)
    assert "AuthError" in (breaker.blocked("beta:m") or "")
    # The next request skips beta without calling it.
    fb2 = Fallback(caller(store, providers), breaker)
    await fb2.complete(("beta:m", "gamma:m"), build)
    assert providers["beta"].calls == 1 and fb2.tried[0].result == "skipped"


async def test_breaker_stops_calls_to_a_failing_model(store: Store) -> None:
    providers = fake_providers()
    providers["beta"].outage = True
    breaker = CircuitBreaker(threshold=3)
    for _ in range(5):
        fb = Fallback(caller(store, providers, attempts=1), breaker)
        await fb.complete(("beta:m", "gamma:m"), build)
    assert providers["beta"].calls == 3  # requests 4 and 5 skipped it


async def test_stream_falls_back_before_the_first_chunk(store: Store) -> None:
    providers = fake_providers()
    providers["beta"].outage = True
    fb = Fallback(caller(store, providers), CircuitBreaker())
    served, opened = await fb.open_stream(("beta:m", "gamma:m"), build)
    assert served == "gamma:m"
    assert "".join([c.text async for c in opened]) == "the answer is here"
    fb.stream_finished(served, None)
    assert [t.result for t in fb.tried] == ["failed", "ok"]


async def test_stream_failures_after_start_are_recorded(store: Store) -> None:
    breaker = CircuitBreaker(threshold=1)
    fb = Fallback(caller(store), breaker)
    served, _ = await fb.open_stream(("beta:m",), build)
    fb.stream_finished(served, RuntimeError("dropped"))
    assert fb.tried[-1].result == "failed" and breaker.blocked("beta:m") is not None


async def test_stream_guard_refusal_and_all_failed(store: Store) -> None:
    providers = fake_providers()
    providers["beta"].outage = True
    fb = Fallback(caller(store, providers), CircuitBreaker())
    with pytest.raises(AllModelsFailed):
        await fb.open_stream(("alpha:m", "beta:m"), build)
    assert [t.result for t in fb.tried] == ["skipped", "failed"]


@given(
    order=st.lists(
        st.sampled_from(["alpha:m", "beta:m", "gamma:m"]), min_size=1, max_size=3, unique=True
    ),
    down=st.sets(st.sampled_from(["alpha:m", "beta:m", "gamma:m"])),
)
async def test_property_serves_first_healthy_model_and_never_leaves_the_list(
    order: list[str], down: set[str]
) -> None:
    store = Store(":memory:")
    providers = fake_providers()
    for name in down:
        providers[name.split(":")[0]].outage = True
    settings = Settings(allow_paid_calls=True, spend_cap_usd=1.0)
    fb = Fallback(caller(store, providers, settings=settings, attempts=1), CircuitBreaker())
    healthy = [m for m in order if m not in down]
    try:
        served, _ = await fb.complete(tuple(order), build)
    except AllModelsFailed:
        assert not healthy
    else:
        assert served == healthy[0]
    tried = [t.model for t in fb.tried]
    assert len(tried) == len(set(tried))  # never twice
    assert tried == order[: len(tried)]  # always in policy order, never outside it


# --- exact records and messages (added after mutation testing) ------------------


def test_route_keeps_what_was_asked_for(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    write(path, entry())
    store = PolicyStore(path, fake_catalog())
    assert store.route("task:intent", require_final=False).requested == "task:intent"
    assert store.route("beta:m", require_final=False).requested == "beta:m"
    with pytest.raises(RouteError) as err:
        store.route("gpt-4o", require_final=False)
    assert err.value.status == 404


def test_messages_name_the_setting_and_the_known_tasks(tmp_path: Path) -> None:
    store = PolicyStore(tmp_path / "missing.json", fake_catalog())
    assert store.policy.tasks == {} and store.last_error is None
    assert store.model_names() == ["alpha:m", "beta:m", "gamma:m"]
    with pytest.raises(RouteError) as err:
        store.route("task:x", require_final=False)
    assert str(err.value) == "no routing policy for task 'x'; known: none"
    path = tmp_path / "p.json"
    write(path, entry(), entry(task="other"))
    with pytest.raises(RouteError) as err:
        PolicyStore(path, fake_catalog()).route("task:x", require_final=False)
    assert str(err.value).endswith("known: task:intent, task:other")
    with pytest.raises(RouteError) as err:
        PolicyStore(path, fake_catalog()).route("task:intent", require_final=True)
    assert str(err.value) == (
        "task 'intent' only has a provisional decision and GATEWAY_REQUIRE_FINAL is true"
    )


def test_a_broken_file_is_read_once_and_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import switchyard.gateway.routing as routing

    path = tmp_path / "p.json"
    write(path, entry())
    with caplog.at_level("INFO", logger="switchyard.gateway"):
        store = PolicyStore(path, fake_catalog())
    assert caplog.messages == ["routing policy loaded: 1 task(s)"]
    reads = {"n": 0}
    real = routing.load_policy  # type: ignore[attr-defined]

    def counting(p: Path) -> RoutingPolicy:
        reads["n"] += 1
        return real(p)

    monkeypatch.setattr(routing, "load_policy", counting)
    path.write_text("{ broken")
    bump(path)
    caplog.clear()
    for _ in range(3):
        store.route("task:intent", require_final=False)
    assert reads["n"] == 1
    assert len(caplog.messages) == 1
    assert caplog.messages[0].startswith("routing policy not reloaded, keeping the previous one: ")
    assert caplog.messages[0].endswith(
        "not valid JSON (Expecting property name enclosed in double quotes)"
    )


def test_breaker_reports_the_seconds_left() -> None:
    clock = Clock()
    breaker = CircuitBreaker(threshold=1, cooldown_s=60, clock=clock)
    breaker.failure("m", "x")
    clock.now += 20
    assert breaker.blocked("m") == "m is skipped for 40s more: 1 failures in a row, last: x"


async def test_success_resets_the_failure_count(store: Store) -> None:
    # Calls 1, 2, 4, 5 fail and call 3 succeeds: never 3 failures in a row.
    providers = fake_providers({"beta": {1: "outage", 2: "outage", 4: "outage", 5: "outage"}})
    breaker = CircuitBreaker(threshold=3)
    for _ in range(5):
        with contextlib.suppress(AllModelsFailed):
            await Fallback(caller(store, providers, attempts=1), breaker).complete(
                ("beta:m",), build
            )
    assert providers["beta"].calls == 5
    assert breaker.blocked("beta:m") is None


async def test_tried_records_are_exact(store: Store) -> None:
    providers = fake_providers()
    providers["beta"].outage = True
    fb = Fallback(caller(store, providers), CircuitBreaker())
    await fb.complete(("alpha:m", "beta:m", "gamma:m"), build)
    assert fb.tried == [
        Tried(
            "alpha:m",
            "skipped",
            "PaidCallsDisabled: alpha:m is paid and ALLOW_PAID_CALLS is false",
        ),
        Tried("beta:m", "failed", "ProviderUnavailable: m is down", 2),
        Tried("gamma:m", "ok", None, 1),
    ]


async def test_client_error_record_is_exact(store: Store) -> None:
    class Rejects(MockProvider):
        async def complete(self, request: CompletionRequest) -> object:  # type: ignore[override]
            raise BadRequest("HTTP 400: too long")

    providers = fake_providers()
    providers["beta"] = Rejects([])
    fb = Fallback(caller(store, providers), CircuitBreaker())
    with pytest.raises(ClientRequestError):
        await fb.complete(("beta:m",), build)
    assert fb.tried == [Tried("beta:m", "client_error", "BadRequest: HTTP 400: too long", 1)]


async def test_all_failed_message_and_records(store: Store) -> None:
    providers = fake_providers()
    providers["beta"].outage = True
    providers["gamma"].outage = True
    fb = Fallback(caller(store, providers, attempts=1), CircuitBreaker())
    with pytest.raises(AllModelsFailed) as err:
        await fb.complete(("beta:m", "gamma:m"), build)
    assert str(err.value) == (
        "every model failed (beta:m: ProviderUnavailable: m is down; "
        "gamma:m: ProviderUnavailable: m is down)"
    )
    assert err.value.tried is fb.tried and len(err.value.tried) == 2


async def test_streams_respect_the_breaker_and_record_exactly(store: Store) -> None:
    providers = fake_providers()
    providers["beta"].outage = True
    breaker = CircuitBreaker(threshold=1)
    fb = Fallback(caller(store, providers, attempts=1), breaker)
    with pytest.raises(AllModelsFailed):
        await fb.open_stream(("beta:m",), build)
    assert fb.tried == [Tried("beta:m", "failed", "ProviderUnavailable: m is down", 1)]
    assert "1 failures in a row, last: ProviderUnavailable: m is down" in (
        breaker.blocked("beta:m") or ""
    )
    calls = providers["beta"].calls
    fb2 = Fallback(caller(store, providers, attempts=1), breaker)
    served, opened = await fb2.open_stream(("beta:m", "gamma:m"), build)
    await opened.close()
    assert providers["beta"].calls == calls  # skipped by the breaker, not called
    assert fb2.tried[0].result == "skipped" and "skipped for" in (fb2.tried[0].error or "")
    assert fb2.tried[1] == Tried("gamma:m", "ok", None, 1) and served == "gamma:m"


async def test_paid_stream_refusal_is_recorded(store: Store) -> None:
    fb = Fallback(caller(store), CircuitBreaker())
    _, opened = await fb.open_stream(("alpha:m", "beta:m"), build)
    await opened.close()
    assert fb.tried[0] == Tried(
        "alpha:m", "skipped", "PaidCallsDisabled: alpha:m is paid and ALLOW_PAID_CALLS is false"
    )


async def test_stream_end_updates_breaker_and_record(store: Store) -> None:
    breaker = CircuitBreaker(threshold=2)
    breaker.failure("beta:m", "earlier")
    fb = Fallback(caller(store), breaker)
    served, opened = await fb.open_stream(("beta:m",), build)
    await opened.close()
    fb.stream_finished(served, None)  # success resets the earlier failure
    breaker.failure("beta:m", "later")
    assert breaker.blocked("beta:m") is None
    fb.stream_finished(served, RuntimeError("dropped"))
    assert fb.tried[-1] == Tried("beta:m", "failed", "RuntimeError: dropped", 1)
    assert breaker.blocked("beta:m") is not None
    assert "last: RuntimeError: dropped" in (breaker.blocked("beta:m") or "")


def test_tried_as_json() -> None:
    assert Tried("m", "failed", "X: y", 2).as_json() == {
        "model": "m",
        "result": "failed",
        "error": "X: y",
        "attempts": 2,
    }
