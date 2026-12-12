"""Routing policy: final vs provisional, round trips, atomic writes, golden file."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from switchyard.decide import Decision, DecisionConfig, decide
from switchyard.policy import (
    PolicyError,
    RoutingPolicy,
    TaskPolicy,
    load_policy,
    render_policy,
    save_policy,
    task_policy,
    with_task,
)
from tests.builders import flat, outcomes

GOLDEN = Path(__file__).parent / "golden"
NOW = dt.datetime(2026, 12, 12, 9, 0, tzinfo=dt.UTC)


def decision() -> Decision:
    good = flat([True] * 60)
    return decide(
        {
            "ref": outcomes("ref", good, cost=0.002),
            "cheap": outcomes("cheap", good, cost=0.0005),
            "bad": outcomes("bad", flat([False] * 60), cost=0.0001),
        },
        "ref",
        DecisionConfig(iterations=500),
    )


def entry(**over: object) -> TaskPolicy:
    kw: dict[str, object] = {
        "task": "intent",
        "run_id": "run-1",
        "split": "test",
        "run_status": "complete",
        "dataset_sha256": "abc",
        "run_dataset_sha256": "abc",
        "prices_checked": {"ref": "2026-12-11", "cheap": "2026-12-11", "bad": None},
        "now": NOW,
    }
    kw.update(over)
    return task_policy(decision(), **kw)  # type: ignore[arg-type]


def test_complete_test_run_on_unchanged_data_is_final() -> None:
    p = entry()
    assert p.status == "final" and p.status_reasons == ()
    assert p.chosen_model == "cheap" and p.fallbacks == ("ref",)
    assert {e.candidate: e.verdict for e in p.evidence} == {"bad": "fail", "cheap": "pass"}
    assert p.decided_at == "2026-12-12T09:00:00+00:00"


@pytest.mark.parametrize(
    ("over", "reason"),
    [
        ({"split": "dev"}, "decided on the dev split; only a test-split run is final"),
        ({"run_status": "incomplete"}, "the run is incomplete"),
        ({"run_dataset_sha256": None}, "the run did not record which data it used"),
        ({"run_dataset_sha256": "zzz"}, "the dataset has changed since the run"),
    ],
)
def test_anything_less_is_provisional(over: dict[str, object], reason: str) -> None:
    p = entry(**over)
    assert p.status == "provisional" and p.status_reasons == (reason,)


def test_round_trip_and_upsert(tmp_path: Path) -> None:
    path = tmp_path / "policy" / "routing.json"
    assert load_policy(path) == RoutingPolicy()  # missing file: empty policy
    first = with_task(RoutingPolicy(), entry(task="intent"))
    both = with_task(first, entry(task="extract", split="dev"))
    save_policy(both, path)
    loaded = load_policy(path)
    assert loaded == both and list(loaded.tasks) == ["extract", "intent"]
    replaced = with_task(loaded, entry(task="intent", run_id="run-2"))
    assert replaced.tasks["intent"].run_id == "run-2" and len(replaced.tasks) == 2
    assert [p.name for p in path.parent.iterdir()] == ["routing.json"]  # no temp files left


def test_failed_write_leaves_the_old_file_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "routing.json"
    save_policy(with_task(RoutingPolicy(), entry()), path)
    before = path.read_text()

    def boom(*_: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("switchyard.policy.os.replace", boom)
    with pytest.raises(OSError, match="disk full"):
        save_policy(RoutingPolicy(), path)
    assert path.read_text() == before
    assert [p.name for p in tmp_path.iterdir()] == ["routing.json"]


def test_bad_files_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "routing.json"
    path.write_text("{not json")
    with pytest.raises(PolicyError, match="not valid JSON"):
        load_policy(path)
    path.write_text(json.dumps({"schema_version": 99, "tasks": {}}))
    with pytest.raises(PolicyError, match="schema version 99"):
        load_policy(path)


def test_policy_matches_golden_file() -> None:
    """After an intended change: regenerate with UPDATE_GOLDEN=1 and review the diff."""
    rendered = render_policy(with_task(RoutingPolicy(), entry()))
    rendered = rendered.replace(RoutingPolicy().generated_by, "switchyard VERSION")
    golden = GOLDEN / "policy.json"
    if _update():
        golden.parent.mkdir(exist_ok=True)
        golden.write_text(rendered)
    assert rendered == golden.read_text()


def _update() -> bool:
    import os

    return os.environ.get("UPDATE_GOLDEN") == "1"


def test_load_policy_wraps_bad_shapes_in_policy_error(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    path.write_text("[1, 2]")
    with pytest.raises(PolicyError, match="expected a JSON object"):
        load_policy(path)
    path.write_text('{"schema_version": 1, "tasks": {"t": {"task": "t"}}}')
    with pytest.raises(PolicyError, match="invalid field"):
        load_policy(path)
