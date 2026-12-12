"""SQLite storage for runs, results, spend, quotas, test-set access, the cache and the
gateway's request log."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id      TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL,
    dataset     TEXT NOT NULL,
    split       TEXT NOT NULL,
    config_json TEXT NOT NULL,
    status      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS results (
    run_id        TEXT NOT NULL,
    example_id    TEXT NOT NULL,
    model         TEXT NOT NULL,
    repeat        INTEGER NOT NULL,
    output        TEXT,
    parsed        TEXT,
    score         REAL NOT NULL,
    correct       INTEGER NOT NULL,
    error         TEXT,
    attempts      INTEGER NOT NULL,
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    usage_estimated INTEGER NOT NULL,
    list_usd      REAL,
    billed_usd    REAL NOT NULL,
    latency_ms    REAL,
    finish_reason TEXT,
    cached        INTEGER NOT NULL,
    retry_errors  TEXT,
    created_at    TEXT NOT NULL,
    PRIMARY KEY (run_id, example_id, model, repeat)
);
CREATE TABLE IF NOT EXISTS budget (
    id           INTEGER PRIMARY KEY CHECK (id = 1),
    spent_usd    REAL NOT NULL,
    reserved_usd REAL NOT NULL
);
INSERT OR IGNORE INTO budget (id, spent_usd, reserved_usd) VALUES (1, 0, 0);
CREATE TABLE IF NOT EXISTS quota (
    provider TEXT NOT NULL,
    day      TEXT NOT NULL,
    requests INTEGER NOT NULL,
    PRIMARY KEY (provider, day)
);
CREATE TABLE IF NOT EXISTS test_access (
    dataset     TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    purpose     TEXT NOT NULL,
    accessed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cache (
    key           TEXT PRIMARY KEY,
    model         TEXT NOT NULL,
    text          TEXT NOT NULL,
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    finish_reason TEXT NOT NULL,
    latency_ms    REAL NOT NULL,
    usage_estimated INTEGER NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS requests (
    request_id      TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,
    task            TEXT,
    requested_model TEXT NOT NULL,
    served_model    TEXT,
    status_code     INTEGER NOT NULL,
    outcome         TEXT NOT NULL,
    policy_status   TEXT,
    stream          INTEGER NOT NULL,
    tried_json      TEXT NOT NULL,
    input_tokens    INTEGER,
    output_tokens   INTEGER,
    usage_estimated INTEGER,
    list_usd        REAL,
    billed_usd      REAL NOT NULL,
    latency_ms      REAL NOT NULL,
    upstream_ms     REAL,
    prompt_sha256   TEXT NOT NULL,
    error           TEXT
);
CREATE INDEX IF NOT EXISTS requests_by_time ON requests (created_at);
"""


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


@dataclass(frozen=True)
class ResultRow:
    run_id: str
    example_id: str
    model: str
    repeat: int
    output: str | None
    parsed: str | None
    score: float
    correct: bool
    error: str | None
    attempts: int
    input_tokens: int
    output_tokens: int
    usage_estimated: bool
    list_usd: float | None
    billed_usd: float
    latency_ms: float | None
    finish_reason: str | None
    cached: bool
    retry_errors: str | None = None  # e.g. "RateLimited,ProviderTimeout"


@dataclass(frozen=True)
class RequestRow:
    """One gateway request. The prompt is kept only as a hash, never as text."""

    request_id: str
    task: str | None
    requested_model: str
    served_model: str | None
    status_code: int
    outcome: str  # "ok", "interrupted", "client_error", "all_failed", "refused"
    policy_status: str | None
    stream: bool
    tried_json: str
    input_tokens: int | None
    output_tokens: int | None
    usage_estimated: bool | None
    list_usd: float | None
    billed_usd: float
    latency_ms: float
    upstream_ms: float | None
    prompt_sha256: str
    error: str | None = None


# Columns added after a table was first created: (table, column, SQL type).
MIGRATIONS: tuple[tuple[str, str, str], ...] = (("results", "retry_errors", "TEXT"),)


class Store:
    """A thin wrapper over one SQLite connection. Every write commits at once."""

    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None: autocommit, so each statement is its own transaction.
        self.conn = sqlite3.connect(str(path), timeout=30, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        # In WAL mode, NORMAL cannot corrupt the database and loses nothing if the
        # app crashes; only a power cut or OS crash can drop the last few commits.
        # FULL would sync the disk on every commit: 47 ms at p50 on a spinning disk,
        # on the gateway's request path. Money is the exception: see durable().
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA busy_timeout=30000")
        self.conn.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Add columns that older databases lack, so existing runs and quotas survive."""
        for table, column, sql_type in MIGRATIONS:
            existing = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            if column not in existing:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}")

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def durable(self) -> Iterator[None]:
        """Commits inside this block are synced to disk before returning.

        Used for spend reservations: a power cut must not forget money already
        committed to, or the spend cap could be passed after a restart.
        """
        self.conn.execute("PRAGMA synchronous=FULL")
        try:
            yield
        finally:
            self.conn.execute("PRAGMA synchronous=NORMAL")

    # Runs and results

    def start_run(self, run_id: str, dataset: str, split: str, config: dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO runs VALUES (?, ?, ?, ?, ?, 'running')",
            (run_id, utc_now(), dataset, split, json.dumps(config, sort_keys=True)),
        )

    def finish_run(self, run_id: str, status: str) -> None:
        self.conn.execute("UPDATE runs SET status = ? WHERE run_id = ?", (status, run_id))

    def run_config(self, run_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT config_json FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        return None if row is None else dict(json.loads(row["config_json"]))

    def run_info(self, run_id: str) -> sqlite3.Row | None:
        row: sqlite3.Row | None = self.conn.execute(
            "SELECT * FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        return row

    def save_result(self, row: ResultRow) -> None:
        data = asdict(row)
        cols = ", ".join(data)
        marks = ", ".join("?" for _ in data)
        self.conn.execute(
            f"INSERT OR REPLACE INTO results ({cols}, created_at) VALUES ({marks}, ?)",
            (*data.values(), utc_now()),
        )

    def done_keys(self, run_id: str) -> set[tuple[str, str, int]]:
        rows = self.conn.execute(
            "SELECT example_id, model, repeat FROM results WHERE run_id = ?", (run_id,)
        )
        return {(r["example_id"], r["model"], r["repeat"]) for r in rows}

    def results(self, run_id: str) -> list[sqlite3.Row]:
        return list(
            self.conn.execute(
                "SELECT * FROM results WHERE run_id = ? ORDER BY model, example_id, repeat",
                (run_id,),
            )
        )

    # Test-set access log

    def log_test_access(self, dataset: str, config_hash: str, purpose: str) -> None:
        self.conn.execute(
            "INSERT INTO test_access VALUES (?, ?, ?, ?)",
            (dataset, config_hash, purpose, utc_now()),
        )

    def test_access_count(self, dataset: str, config_hash: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM test_access WHERE dataset = ? AND config_hash = ?",
            (dataset, config_hash),
        ).fetchone()
        return int(row["n"])

    # Gateway request log

    def log_request(self, row: RequestRow) -> None:
        data = asdict(row)
        cols = ", ".join(data)
        marks = ", ".join("?" for _ in data)
        self.conn.execute(
            f"INSERT INTO requests ({cols}, created_at) VALUES ({marks}, ?)",
            (*data.values(), utc_now()),
        )

    def recent_requests(self, limit: int = 20) -> list[sqlite3.Row]:
        return list(
            self.conn.execute(
                "SELECT * FROM requests ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)
            )
        )
