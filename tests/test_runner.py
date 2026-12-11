"""End-to-end runner tests with the offline mock provider."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx

from switchyard.catalog import Catalog
from switchyard.cli import main
from switchyard.config import Settings
from switchyard.data.load import load_dataset
from switchyard.data.splits import TestSetAccessError
from switchyard.providers.base import (
    AuthError,
    Completion,
    CompletionRequest,
    PaymentRequired,
)
from switchyard.providers.mock import MockModelSpec, MockProvider
from switchyard.retry import RetryPolicy
from switchyard.runner import (
    RunConfig,
    RunConfigMismatch,
    Runner,
    build_messages,
    percentile,
    select_examples,
    summaries_json,
    summary_table,
)
from switchyard.store import Store

LABELS = ["refund", "cancel", "track"]
MANIFEST = f"""
name = "tiny"
task = "classification"
description = "test"
source = "hand-written"
license = "CC0-1.0"
labels = {json.dumps(LABELS)}
system_prompt = "Classify."
prompt_template = "Labels:\\n{{labels}}\\nMessage: {{input}}"
max_tokens = 16
test_fraction = 0.3
"""


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    folder = tmp_path / "tiny"
    folder.mkdir()
    (folder / "manifest.toml").write_text(MANIFEST)
    rows = [{"id": f"e{i:02d}", "input": f"message {i}", "gold": LABELS[i % 3]} for i in range(30)]
    (folder / "examples.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return folder


def catalog(paid: bool = False, per_day: int | None = None) -> Catalog:
    price = {
        "input_usd_per_mtok": 1.0,
        "output_usd_per_mtok": 2.0,
        "price_source": "test",
        "prices_checked": "2026-01-01",
    }
    return Catalog.model_validate(
        {
            "providers": {
                "mock": {
                    "base_url": "http://mock.invalid",
                    "max_concurrency": 4,
                    "requests_per_minute": 10_000,
                    "requests_per_day": per_day,
                }
            },
            "models": {
                "mock:strong": {
                    "name": "mock:strong",
                    "provider": "mock",
                    "free": not paid,
                    **price,
                },
                "mock:weak": {"name": "mock:weak", "provider": "mock", "free": True},
            },
        }
    )


def answer_key(folder: Path) -> dict[str, str]:
    ds = load_dataset(folder)
    return {build_messages(ds.manifest, e)[-1].content: str(e.gold) for e in ds.examples}


def mock(folder: Path, **kw: object) -> MockProvider:
    return MockProvider(
        [MockModelSpec(name="strong", accuracy=1.0), MockModelSpec(name="weak", accuracy=0.0)],
        answer_key=answer_key(folder),
        **kw,  # type: ignore[arg-type]
    )


async def no_sleep(_: float) -> None:
    return None


def runner(folder: Path, store: Store, provider: object = None, **kw: object) -> Runner:
    return Runner(
        kw.pop("catalog", catalog()),  # type: ignore[arg-type]
        {"mock": provider or mock(folder)},  # type: ignore[dict-item]
        store,
        kw.pop("settings", Settings()),  # type: ignore[arg-type]
        sleep=no_sleep,
        retry=RetryPolicy(max_attempts=2),
        **kw,  # type: ignore[arg-type]
    )


async def test_dev_run_scores_and_summarizes(dataset: Path) -> None:
    store = Store(":memory:")
    result = await runner(dataset, store).run(
        RunConfig(dataset, ("mock:strong", "mock:weak")), run_id="r1"
    )
    assert result.status == "complete" and result.skipped == 0
    strong, weak = result.summaries
    assert strong.model == "mock:strong" and strong.accuracy == 1.0
    assert weak.accuracy == 0.0 and weak.list_usd is None and weak.cost_per_correct_usd is None
    assert strong.rows == weak.rows == len(store.results("r1")) // 2
    assert strong.list_usd is not None and strong.list_usd > 0 and strong.billed_usd == 0
    assert strong.cost_per_correct_usd == pytest.approx(strong.list_usd / strong.correct)
    assert strong.p50_ms is not None and strong.p95_ms is not None
    assert "mock:strong" in summary_table(result)
    assert json.loads(summaries_json(result))["models"][0]["model"] == "mock:strong"


async def test_dev_run_never_contains_test_examples(dataset: Path) -> None:
    store = Store(":memory:")
    await runner(dataset, store).run(RunConfig(dataset, ("mock:strong",)), run_id="dev")
    dev_ids = {r["example_id"] for r in store.results("dev")}
    test = await runner(dataset, store).run(
        RunConfig(dataset, ("mock:strong",), split="test"), run_id="test"
    )
    test_ids = {r["example_id"] for r in store.results(test.run_id)}
    assert dev_ids and test_ids and not dev_ids & test_ids
    with pytest.raises(TestSetAccessError):
        await runner(dataset, store).run(RunConfig(dataset, ("mock:strong",), split="test"))


async def test_limit_takes_a_stable_sample(dataset: Path) -> None:
    store = Store(":memory:")
    cfg = RunConfig(dataset, ("mock:weak",), limit=5)
    a = await runner(dataset, store).run(cfg, run_id="a")
    b = await runner(dataset, store).run(cfg, run_id="b")

    def ids(rid: str) -> list[str]:
        return [r["example_id"] for r in store.results(rid)]

    assert len(ids(a.run_id)) == 5 and ids(a.run_id) == ids(b.run_id)


async def test_errors_become_rows_and_count_as_wrong(dataset: Path) -> None:
    store = Store(":memory:")
    # Calls 1 and 2 fail: the first example uses both retries and is stored as an error.
    provider = mock(dataset, faults={1: "timeout", 2: "timeout"})
    result = await runner(dataset, store, provider).run(
        RunConfig(dataset, ("mock:strong",), limit=4), run_id="r"
    )
    (summary,) = result.summaries
    assert summary.errors == 1 and summary.correct == 3 and summary.rows == 4
    bad = [r for r in store.results("r") if r["output"] is None]
    assert bad[0]["error"].startswith("ProviderTimeout") and bad[0]["attempts"] == 2


async def test_truncated_answer_is_wrong_not_dropped(dataset: Path) -> None:
    store = Store(":memory:")
    provider = mock(dataset, faults={1: "truncated"})
    result = await runner(dataset, store, provider).run(
        RunConfig(dataset, ("mock:strong",), limit=3), run_id="r"
    )
    assert result.summaries[0].correct == 2
    notes = {r["error"] for r in store.results("r")}
    assert "score: truncated" in notes


async def test_resume_skips_finished_rows(dataset: Path) -> None:
    store = Store(":memory:")
    provider = mock(dataset)
    cfg = RunConfig(dataset, ("mock:strong",), limit=6, use_cache=False)
    await runner(dataset, store, provider).run(cfg, run_id="r")
    assert provider.calls == 6
    await runner(dataset, store, provider).run(cfg, run_id="r")
    assert provider.calls == 6  # nothing re-sent
    with pytest.raises(RunConfigMismatch):
        await runner(dataset, store, provider).run(
            RunConfig(dataset, ("mock:strong",), limit=7), run_id="r"
        )


async def test_cache_reuses_answers_across_runs(dataset: Path) -> None:
    store = Store(":memory:")
    provider = mock(dataset)
    cfg = RunConfig(dataset, ("mock:strong",), limit=5)
    await runner(dataset, store, provider).run(cfg, run_id="first")
    second = await runner(dataset, store, provider).run(cfg, run_id="second")
    assert provider.calls == 5
    rows = store.results("second")
    assert all(r["cached"] and r["attempts"] == 0 and r["billed_usd"] == 0 for r in rows)
    assert second.summaries[0].p50_ms is None  # cached rows have no live latency


async def test_repeats_use_new_seeds_and_are_real_calls(dataset: Path) -> None:
    store = Store(":memory:")
    provider = mock(dataset)
    await runner(dataset, store, provider).run(
        RunConfig(dataset, ("mock:strong",), limit=4, repeats=3), run_id="r"
    )
    assert provider.calls == 12
    assert {r["repeat"] for r in store.results("r")} == {0, 1, 2}


async def test_paid_model_is_halted_when_paid_calls_are_off(dataset: Path) -> None:
    store = Store(":memory:")
    provider = mock(dataset)
    result = await runner(dataset, store, provider, catalog=catalog(paid=True)).run(
        RunConfig(dataset, ("mock:strong", "mock:weak"), limit=3), run_id="r"
    )
    assert "ALLOW_PAID_CALLS" in result.halted["mock:strong"]
    assert result.status == "incomplete" and result.skipped == 3
    assert [s.model for s in result.summaries] == ["mock:weak"]
    assert provider.calls == 3  # only the free model was called


async def test_paid_calls_bill_and_respect_the_cap(dataset: Path) -> None:
    store = Store(":memory:")
    settings = Settings(allow_paid_calls=True, spend_cap_usd=0.0003)
    result = await runner(dataset, store, catalog=catalog(paid=True), settings=settings).run(
        RunConfig(dataset, ("mock:strong",), limit=20, use_cache=False), run_id="r"
    )
    assert "cap" in result.halted["mock:strong"]
    summary = result.summaries[0]
    assert 0 < summary.billed_usd <= 0.0003
    spent, reserved = runner(dataset, store).spend.totals()
    assert spent == pytest.approx(summary.billed_usd) and reserved == pytest.approx(0)


async def test_daily_quota_halts_the_provider(dataset: Path) -> None:
    store = Store(":memory:")
    result = await runner(dataset, store, catalog=catalog(per_day=4), today=lambda: "d").run(
        RunConfig(dataset, ("mock:strong",), limit=10, use_cache=False), run_id="r"
    )
    assert "daily limit" in result.halted["mock:strong"]
    assert result.summaries[0].rows == 4


class Refusing:
    name = "mock"

    def __init__(self, error: Exception) -> None:
        self.error = error
        self.calls = 0

    async def complete(self, request: CompletionRequest) -> Completion:
        self.calls += 1
        raise self.error


@pytest.mark.parametrize("error", [AuthError("bad key"), PaymentRequired("pay up")])
async def test_auth_and_payment_errors_stop_the_model(dataset: Path, error: Exception) -> None:
    store = Store(":memory:")
    provider = Refusing(error)
    result = await runner(dataset, store, provider).run(
        RunConfig(dataset, ("mock:strong",), limit=10), run_id="r"
    )
    assert type(error).__name__ in result.halted["mock:strong"]
    assert provider.calls < 10  # stopped early, no retries
    assert result.summaries[0].errors >= 1


async def test_unknown_provider_is_rejected(dataset: Path) -> None:
    r = Runner(catalog(), {}, Store(":memory:"), Settings())
    with pytest.raises(ValueError, match="no provider object"):
        await r.run(RunConfig(dataset, ("mock:strong",)))


def test_run_config_validation() -> None:
    with pytest.raises(ValueError):
        RunConfig(Path("x"), ())
    with pytest.raises(ValueError):
        RunConfig(Path("x"), ("m",), repeats=0)


def test_percentile_nearest_rank() -> None:
    assert percentile([], 50) is None
    assert percentile([5.0], 95) == 5.0
    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 50) == 50.0 and percentile(values, 95) == 95.0
    assert percentile([3.0, 1.0, 2.0], 0) == 1.0


def test_select_examples_without_limit_keeps_all(dataset: Path) -> None:
    ds = load_dataset(dataset)
    assert len(select_examples(ds.examples, None, "tiny")) == 30


# ---- CLI (offline paths only) ----


def test_cli_models_leakage_quota(
    dataset: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = Path(__file__).resolve().parents[1]
    db = str(tmp_path / "db.sqlite")
    assert main(["--catalog", str(root / "config/models.toml"), "models"]) == 0
    assert "source:" in capsys.readouterr().out
    assert main(["--db", db, "leakage", "--dataset", str(dataset)]) == 0
    assert "test examples with a dev duplicate" in capsys.readouterr().out
    assert main(["--db", db, "--catalog", str(root / "config/models.toml"), "quota"]) == 0
    assert "groq" in capsys.readouterr().out


def test_cli_refuses_test_split_without_final_report(
    dataset: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["run", "--dataset", str(dataset), "--models", "x:y", "--split", "test"]) == 2
    assert "locked" in capsys.readouterr().err


@respx.mock
def test_cli_run_end_to_end_over_fake_http(
    dataset: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The real CLI, adapter, guards and store against a fake OpenAI-compatible server."""
    monkeypatch.chdir(tmp_path)  # keep the developer's real .env out of the test
    for var in ("GROQ_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    catalog_file = tmp_path / "models.toml"
    catalog_file.write_text(
        '[providers.fake]\nbase_url = "http://fake.invalid/v1"\nrequests_per_minute = 1000\n\n'
        '[models."fake:m"]\nprovider = "fake"\nfree = true\n'
    )
    body = {
        "choices": [{"message": {"content": "refund"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 1},
    }
    route = respx.post("http://fake.invalid/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=body)
    )
    args = [
        "--catalog",
        str(catalog_file),
        "--db",
        str(tmp_path / "r.sqlite"),
        "run",
        "--dataset",
        str(dataset),
        "--models",
        "fake:m",
        "--limit",
        "12",
        "--json",
    ]
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)["models"][0]
    assert route.call_count == 12
    assert summary["rows"] == 12 and summary["list_usd"] is None
    assert 0 < summary["correct"] < 12  # only the "refund" examples are right


async def test_retried_errors_are_recorded_on_the_row(dataset: Path) -> None:
    store = Store(":memory:")
    provider = mock(dataset, faults={1: "rate_limit"})
    await runner(dataset, store, provider).run(
        RunConfig(dataset, ("mock:strong",), limit=1), run_id="r"
    )
    (row,) = store.results("r")
    assert row["retry_errors"] == "RateLimited" and row["attempts"] == 2 and row["correct"]


def test_old_database_gains_new_columns_without_losing_rows(tmp_path: Path) -> None:
    import sqlite3

    db = tmp_path / "old.sqlite"
    old = sqlite3.connect(db)
    old.execute("CREATE TABLE results (run_id TEXT, example_id TEXT)")
    old.execute("INSERT INTO results VALUES ('r', 'e1')")
    old.commit()
    old.close()
    store = Store(db)
    cols = {r["name"] for r in store.conn.execute("PRAGMA table_info(results)")}
    assert "retry_errors" in cols
    assert store.conn.execute("SELECT COUNT(*) FROM results").fetchone()[0] == 1
    Store(db).close()  # running the migration twice is harmless


async def test_provider_can_lower_the_retry_limit(dataset: Path) -> None:
    cat = catalog()
    cat = cat.model_copy(
        update={"providers": {"mock": cat.providers["mock"].model_copy(update={"max_attempts": 1})}}
    )
    store = Store(":memory:")
    provider = mock(dataset, faults={1: "rate_limit"})
    await runner(dataset, store, provider, catalog=cat).run(
        RunConfig(dataset, ("mock:strong",), limit=1), run_id="r"
    )
    (row,) = store.results("r")
    assert row["attempts"] == 1 and row["error"].startswith("RateLimited")
