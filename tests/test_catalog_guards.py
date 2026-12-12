from __future__ import annotations

import threading
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from switchyard.catalog import Catalog, ModelConfig, build_providers, load_catalog
from switchyard.config import Settings, load_settings
from switchyard.guards import (
    BudgetExceeded,
    PaidCallsDisabled,
    QuotaExhausted,
    QuotaGuard,
    SpendGuard,
    worst_case_cost,
)
from switchyard.providers.base import ChatMessage
from switchyard.store import Store

ROOT = Path(__file__).resolve().parents[1]

PAID = ModelConfig(
    name="groq:big",
    provider="groq",
    free=False,
    input_usd_per_mtok=1.0,
    output_usd_per_mtok=2.0,
    price_source="test",
    prices_checked="2026-01-01",
)
FREE = PAID.model_copy(update={"name": "groq:small", "free": True})


def catalog(**provider_overrides: object) -> Catalog:
    groq = {
        "base_url": "https://x.invalid/v1",
        "key_env": "GROQ_API_KEY",
        "requests_per_minute": 10,
        "requests_per_day": 3,
        **provider_overrides,
    }
    return Catalog.model_validate(
        {"providers": {"groq": groq}, "models": {PAID.name: PAID, FREE.name: FREE}}
    )


# ---- catalog ----


def test_repository_catalog_loads_and_every_price_has_a_source() -> None:
    cat = load_catalog(ROOT / "config" / "models.toml")
    assert cat.models
    for model in cat.models.values():
        assert model.free, "phase 1 catalog should only hold free-tier models"
        if model.has_prices:
            assert model.price_source and model.prices_checked


def test_model_id_and_list_cost() -> None:
    m = load_catalog(ROOT / "config" / "models.toml").model("ollama:llama3.2:3b")
    assert m.model_id == "llama3.2:3b"
    assert PAID.list_cost(1_000_000, 500_000) == pytest.approx(2.0)
    no_price = FREE.model_copy(update={"input_usd_per_mtok": None, "output_usd_per_mtok": None})
    assert no_price.list_cost(10, 10) is None


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "groq-big", "provider": "groq", "free": True},
        {"name": "other:x", "provider": "groq", "free": True},
        {"name": "groq:x", "provider": "groq", "free": True, "input_usd_per_mtok": 1.0},
        {
            "name": "groq:x",
            "provider": "groq",
            "free": True,
            "input_usd_per_mtok": 1.0,
            "output_usd_per_mtok": 1.0,
        },
    ],
)
def test_bad_models_are_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ModelConfig.model_validate(bad)


def test_unknown_provider_and_model() -> None:
    with pytest.raises(ValidationError, match="unknown provider"):
        Catalog.model_validate({"providers": {}, "models": {FREE.name: FREE}})
    with pytest.raises(KeyError, match="known: groq:big"):
        catalog().model("nope:x")


def test_provider_needs_exactly_one_url_source() -> None:
    with pytest.raises(ValidationError):
        catalog(base_url_env="OLLAMA_BASE_URL")


async def test_build_providers_reads_keys_and_urls() -> None:
    cat = load_catalog(ROOT / "config" / "models.toml")
    settings = load_settings(
        env={"GROQ_API_KEY": "k", "OLLAMA_BASE_URL": "http://localhost:11434/"}, env_file=None
    )
    async with httpx.AsyncClient() as client:
        built = build_providers(
            cat, settings, client, ["ollama:llama3.2:3b", "groq:openai/gpt-oss-20b"]
        )
        assert sorted(built) == ["groq", "ollama"]
        with pytest.raises(ValueError, match="GEMINI_API_KEY is empty"):
            build_providers(cat, settings, client, ["gemini:gemini-3.5-flash-lite"])
        no_url = Settings(ollama_base_url="")
        cat2 = cat.model_copy(
            update={
                "providers": {
                    **cat.providers,
                    "ollama": cat.providers["ollama"].model_copy(
                        update={"base_url_env": "MISSING_URL"}
                    ),
                }
            }
        )
        with pytest.raises(ValueError, match="MISSING_URL is not set"):
            build_providers(cat2, no_url, client, ["ollama:llama3.2:3b"])


# ---- spend guard ----


def test_free_models_reserve_nothing() -> None:
    guard = SpendGuard(Store(":memory:"), Settings())
    assert guard.reserve(FREE, 1.0) == 0.0
    guard.settle(0.0, 0.0)
    assert guard.totals() == (0.0, 0.0)


def test_paid_model_refused_when_paid_calls_off() -> None:
    guard = SpendGuard(Store(":memory:"), Settings(spend_cap_usd=100))
    with pytest.raises(PaidCallsDisabled):
        guard.reserve(PAID, 0.01)


def test_unknown_price_cannot_be_bounded() -> None:
    guard = SpendGuard(Store(":memory:"), Settings(allow_paid_calls=True, spend_cap_usd=1))
    with pytest.raises(BudgetExceeded, match="no known price"):
        guard.reserve(PAID, None)


def test_reserve_then_settle_tracks_real_spend() -> None:
    guard = SpendGuard(Store(":memory:"), Settings(allow_paid_calls=True, spend_cap_usd=1.0))
    reserved = guard.reserve(PAID, 0.6)
    assert guard.totals() == (0.0, 0.6)
    with pytest.raises(BudgetExceeded):
        guard.reserve(PAID, 0.5)  # 0.6 reserved + 0.5 > 1.0
    guard.settle(reserved, 0.1)
    assert guard.totals() == pytest.approx((0.1, 0.0))
    guard.reserve(PAID, 0.5)  # fits now


def test_zero_cap_blocks_every_paid_call() -> None:
    guard = SpendGuard(Store(":memory:"), Settings(allow_paid_calls=True, spend_cap_usd=0))
    with pytest.raises(BudgetExceeded):
        guard.reserve(PAID, 1e-9)


def test_budget_cap_holds_under_a_thread_race(tmp_path: Path) -> None:
    """Many threads, each with its own connection, race to reserve. The cap must hold."""
    db = tmp_path / "race.sqlite"
    Store(db).close()
    settings = Settings(allow_paid_calls=True, spend_cap_usd=1.0)
    granted: list[float] = []
    lock = threading.Lock()

    def worker() -> None:
        store = Store(db)
        guard = SpendGuard(store, settings)
        for _ in range(25):
            try:
                amount = guard.reserve(PAID, 0.03)
            except BudgetExceeded:
                continue
            with lock:
                granted.append(amount)
            guard.settle(amount, amount)
        store.close()

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    spent, reserved = SpendGuard(Store(db), settings).totals()
    assert sum(granted) <= 1.0 + 1e-9
    assert spent == pytest.approx(sum(granted))
    assert reserved == pytest.approx(0.0)
    assert len(granted) == 33  # floor(1.0 / 0.03): every cent that fits was used


def test_worst_case_cost_bounds_input_by_bytes() -> None:
    msgs = [ChatMessage(role="user", content="नमस्ते")]  # 18 bytes in UTF-8
    cost = worst_case_cost(PAID, msgs, max_tokens=10)
    assert cost == pytest.approx(((18 + 16) * 1.0 + 10 * 2.0) / 1_000_000)


# ---- quota guard ----


def test_quota_stops_at_the_daily_limit_and_resets_next_day() -> None:
    day = {"value": "2026-12-11"}
    guard = QuotaGuard(Store(":memory:"), catalog(), today=lambda: day["value"])
    for _ in range(3):
        guard.take("groq")
    with pytest.raises(QuotaExhausted):
        guard.take("groq")
    assert guard.used("groq") == 3
    day["value"] = "2026-12-12"
    guard.take("groq")
    assert guard.used("groq") == 1


def test_quota_without_daily_limit_is_unlimited() -> None:
    guard = QuotaGuard(Store(":memory:"), catalog(requests_per_day=None))
    for _ in range(50):
        guard.take("groq")
    assert guard.used("groq") == 0


def test_quota_holds_under_a_thread_race(tmp_path: Path) -> None:
    db = tmp_path / "quota.sqlite"
    Store(db).close()
    cat = catalog(requests_per_day=40)
    taken: list[int] = []
    lock = threading.Lock()

    def worker() -> None:
        store = Store(db)
        guard = QuotaGuard(store, cat, today=lambda: "d")
        for _ in range(20):
            try:
                guard.take("groq")
            except QuotaExhausted:
                continue
            with lock:
                taken.append(1)
        store.close()

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(taken) == 40


# ---- quota day follows the provider's reset time zone ----

import datetime as dt  # noqa: E402

from switchyard.guards import provider_day  # noqa: E402


def at(stamp: str) -> dt.datetime:
    return dt.datetime.fromisoformat(stamp)


@pytest.mark.parametrize(
    ("stamp", "expected"),
    [
        ("2026-12-12T03:00:00+00:00", "2026-12-11"),  # 19:00 PST the day before
        ("2026-12-12T07:59:00+00:00", "2026-12-11"),  # 23:59 PST
        ("2026-12-12T08:00:00+00:00", "2026-12-12"),  # midnight PST (UTC-8 in winter)
        ("2026-07-15T06:59:00+00:00", "2026-07-14"),  # 23:59 PDT
        ("2026-07-15T07:00:00+00:00", "2026-07-15"),  # midnight PDT (UTC-7 in summer)
    ],
)
def test_pacific_quota_day_handles_daylight_saving(stamp: str, expected: str) -> None:
    assert provider_day("America/Los_Angeles", at(stamp)) == expected
    assert provider_day("UTC", at(stamp)) == stamp[:10]


def test_gemini_quota_does_not_reset_at_utc_midnight() -> None:
    clock = {"now": at("2026-12-11T23:30:00+00:00")}
    cat = catalog(requests_per_day=2, quota_timezone="America/Los_Angeles")
    guard = QuotaGuard(Store(":memory:"), cat, clock=lambda: clock["now"])
    guard.take("groq")
    guard.take("groq")
    clock["now"] = at("2026-12-12T01:00:00+00:00")  # a new UTC day, same Pacific day
    with pytest.raises(QuotaExhausted):
        guard.take("groq")
    assert guard.day("groq") == "2026-12-11"
    clock["now"] = at("2026-12-12T08:00:00+00:00")  # the provider's own midnight
    guard.take("groq")
    assert guard.used("groq") == 1


def test_unknown_quota_timezone_is_rejected() -> None:
    with pytest.raises(ValidationError, match="unknown time zone"):
        catalog(quota_timezone="Mars/Olympus_Mons")


def test_repository_catalog_uses_pacific_time_for_gemini() -> None:
    cat = load_catalog(ROOT / "config" / "models.toml")
    assert cat.providers["gemini"].quota_timezone == "America/Los_Angeles"
    assert cat.providers["groq"].quota_timezone == "UTC"


def test_store_syncs_normally_but_money_durably(tmp_path: Path) -> None:
    store = Store(tmp_path / "s.db")

    def sync() -> int:
        return int(store.conn.execute("PRAGMA synchronous").fetchone()[0])

    assert sync() == 1  # NORMAL
    with store.durable():
        assert sync() == 2  # FULL
    assert sync() == 1


def test_spend_writes_run_in_durable_mode(tmp_path: Path) -> None:
    store = Store(tmp_path / "s.db")
    seen: list[int] = []
    original = store.durable

    def spy():  # type: ignore[no-untyped-def]
        seen.append(1)
        return original()

    store.durable = spy  # type: ignore[method-assign]
    guard = SpendGuard(store, Settings(allow_paid_calls=True, spend_cap_usd=1.0))
    reserved = guard.reserve(PAID, 0.01)
    guard.settle(reserved, 0.005)
    assert len(seen) == 2
    assert guard.totals() == (0.005, 0.0)
