"""Spend and quota guards. Both keep their counts in SQLite, so they hold across
runs and across processes, not just inside one Python program."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Iterable

from switchyard.catalog import Catalog, ModelConfig
from switchyard.config import Settings
from switchyard.providers.base import ChatMessage
from switchyard.store import Store


class GuardError(Exception):
    """A guard refused a call before anything was sent."""


class PaidCallsDisabled(GuardError):
    pass


class BudgetExceeded(GuardError):
    pass


class QuotaExhausted(GuardError):
    pass


def worst_case_cost(
    model: ModelConfig, messages: Iterable[ChatMessage], max_tokens: int
) -> float | None:
    """An upper bound on one call's cost, or None if the price is unknown.

    A token is at least one byte of UTF-8 for the tokenizers these models use, so
    the byte length bounds the input tokens. The output is capped by max_tokens.
    """
    msgs = list(messages)
    # +16 per message covers role and formatting tokens.
    input_bound = sum(len(m.content.encode("utf-8")) + 16 for m in msgs)
    return model.list_cost(input_bound, max_tokens)


class SpendGuard:
    def __init__(self, store: Store, settings: Settings) -> None:
        self._conn = store.conn
        self._settings = settings

    def reserve(self, model: ModelConfig, worst_case_usd: float | None) -> float:
        """Reserve money for one call. Free models reserve nothing."""
        if model.free:
            return 0.0
        if not self._settings.allow_paid_calls:
            raise PaidCallsDisabled(f"{model.name} is paid and ALLOW_PAID_CALLS is false")
        if worst_case_usd is None:
            raise BudgetExceeded(f"{model.name} has no known price, so its cost has no bound")
        # One statement: check and reserve together, so concurrent callers cannot
        # both pass the check and then both spend.
        cursor = self._conn.execute(
            "UPDATE budget SET reserved_usd = reserved_usd + ? "
            "WHERE id = 1 AND spent_usd + reserved_usd + ? <= ?",
            (worst_case_usd, worst_case_usd, self._settings.spend_cap_usd),
        )
        if cursor.rowcount != 1:
            raise BudgetExceeded(
                f"{model.name}: reserving ${worst_case_usd:.6f} would pass the "
                f"${self._settings.spend_cap_usd:.2f} cap"
            )
        return worst_case_usd

    def settle(self, reserved_usd: float, actual_usd: float) -> None:
        """Swap a reservation for the real cost. Use actual_usd=0 to release it."""
        if reserved_usd == 0 and actual_usd == 0:
            return
        self._conn.execute(
            "UPDATE budget SET reserved_usd = MAX(0, reserved_usd - ?), "
            "spent_usd = spent_usd + ? WHERE id = 1",
            (reserved_usd, actual_usd),
        )

    def totals(self) -> tuple[float, float]:
        row = self._conn.execute("SELECT spent_usd, reserved_usd FROM budget").fetchone()
        return float(row["spent_usd"]), float(row["reserved_usd"])


def utc_day() -> str:
    return dt.datetime.now(dt.UTC).date().isoformat()


class QuotaGuard:
    """Counts requests per provider per UTC day and refuses at the daily limit."""

    def __init__(self, store: Store, catalog: Catalog, today: Callable[[], str] = utc_day) -> None:
        self._conn = store.conn
        self._catalog = catalog
        self._today = today

    def take(self, provider: str) -> None:
        limit = self._catalog.providers[provider].requests_per_day
        if limit is None:
            return
        cursor = self._conn.execute(
            "INSERT INTO quota (provider, day, requests) VALUES (?, ?, 1) "
            "ON CONFLICT (provider, day) DO UPDATE SET requests = requests + 1 "
            "WHERE requests < ?",
            (provider, self._today(), limit),
        )
        if cursor.rowcount != 1:
            raise QuotaExhausted(f"{provider}: daily limit of {limit} requests reached")

    def used(self, provider: str) -> int:
        row = self._conn.execute(
            "SELECT requests FROM quota WHERE provider = ? AND day = ?",
            (provider, self._today()),
        ).fetchone()
        return 0 if row is None else int(row["requests"])
