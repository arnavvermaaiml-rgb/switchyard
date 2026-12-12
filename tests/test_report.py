"""Reports: model statistics, Pareto front, error cases and golden files."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from switchyard.data.load import load_dataset
from switchyard.decide import DecisionConfig
from switchyard.report import (
    ReportError,
    RunReport,
    build_report,
    pareto_front,
    render_markdown,
    render_svg,
    report_json,
)
from switchyard.store import ResultRow, Store
from tests.builders import N, fill, result

GOLDEN = Path(__file__).parent / "golden"
CONFIG = DecisionConfig(iterations=1000)


def report(dataset: Path, sha: str | None = "", leaked: set[str] | None = None) -> RunReport:
    ds = load_dataset(dataset)
    store = Store(":memory:")
    fill(store, ds.sha256 if sha == "" else sha)
    return build_report(store, "run-x", ds, "ref", CONFIG, leaked)


def test_model_statistics(toy_dataset: Path) -> None:
    dataset = toy_dataset
    r = report(dataset)
    by = {m.model: m for m in r.models}
    cheap = by["cheap"]
    assert cheap.examples == N and cheap.repeat_accuracy == pytest.approx((119 / N, 117 / N))
    assert cheap.flip_rate == pytest.approx(2 / N)
    assert cheap.accuracy == pytest.approx((119 + 117) / (2 * N))
    assert cheap.ci_low <= cheap.accuracy <= cheap.ci_high
    assert by["ref"].flip_rate == 0.0 and by["ref"].repeat_sd == 0.0
    assert by["pricey"].mean_list_usd is None
    assert cheap.summary.p50_ms is not None and cheap.summary.errors == 0


def test_decision_slices_and_pareto(toy_dataset: Path) -> None:
    dataset = toy_dataset
    r = report(dataset)
    assert r.decision.chosen == "cheap"
    verdicts = {c.candidate: c.verdict for c in r.decision.comparisons}
    assert verdicts["bad"] == "fail" and verdicts["cheap"] == "pass"
    assert r.slice_sizes == {"negation": 14, "typo": 80}
    assert all(c.verdict == "not_enough_evidence" for c in r.slices["negation"])
    assert r.pareto == ("bad", "cheap")  # pricey has no cost; ref is beaten by cheap
    assert r.leaked is None and r.leak_free is None


def test_leak_free_decision_leaves_out_leaked_examples(toy_dataset: Path) -> None:
    dataset = toy_dataset
    r = report(dataset, leaked={"e00", "e01", "not-in-run"})
    assert r.leaked == 2 and r.leak_free is not None
    assert all(c.n == N - 2 for c in r.leak_free.comparisons if c.n)
    assert "## Without leaked examples" in render_markdown(r)


@pytest.mark.parametrize(
    ("sha", "note"),
    [("", "matches the run"), (None, "not recorded by the run"), ("zz", "DIFFERS")],
)
def test_dataset_hash_note(toy_dataset: Path, sha: str | None, note: str) -> None:
    dataset = toy_dataset
    assert note in render_markdown(report(dataset, sha=sha))


def test_report_errors(toy_dataset: Path) -> None:
    dataset = toy_dataset
    ds = load_dataset(dataset)
    store = Store(":memory:")
    with pytest.raises(ReportError, match="no run"):
        build_report(store, "nope", ds, "ref", CONFIG)
    store.start_run("empty", "toy", "dev", {})
    with pytest.raises(ReportError, match="no results"):
        build_report(store, "empty", ds, "ref", CONFIG)
    store.start_run("other", "elsewhere", "dev", {})
    with pytest.raises(ReportError, match="used dataset 'elsewhere'"):
        build_report(store, "other", ds, "ref", CONFIG)
    fill(store, ds.sha256)
    with pytest.raises(ReportError, match="reference 'ghost' is not in run"):
        build_report(store, "run-x", ds, "ghost", CONFIG)


def test_pareto_front_rules() -> None:
    assert pareto_front({}) == ()
    assert pareto_front({"a": (1.0, 0.9), "b": (2.0, 0.8), "c": (None, 1.0)}) == ("a",)
    assert pareto_front({"a": (1.0, 0.8), "b": (2.0, 0.9)}) == ("a", "b")
    # an exact tie dominates neither
    assert pareto_front({"a": (1.0, 0.8), "b": (1.0, 0.8)}) == ("a", "b")


def test_single_repeat_and_no_slices_are_said_plainly(toy_dataset: Path) -> None:
    dataset = toy_dataset
    ds = load_dataset(dataset)
    store = Store(":memory:")
    store.start_run("one", "toy", "dev", {"dataset_sha256": ds.sha256})
    for i in range(80, N):  # untagged examples only
        for m in ("ref", "cheap"):
            row = result(m, i, 0, True, 0.001)
            store.save_result(ResultRow(**{**row.__dict__, "run_id": "one"}))
    text = render_markdown(build_report(store, "one", ds, "ref", CONFIG))
    assert "One repeat only, so run-to-run variation was not measured." in text
    assert "No examples in this run are tagged with slices." in text


def test_svg_without_known_costs(toy_dataset: Path) -> None:
    dataset = toy_dataset
    ds = load_dataset(dataset)
    store = Store(":memory:")
    store.start_run("nc", "toy", "dev", {})
    for i in range(N):
        store.save_result(ResultRow(**{**result("ref", i, 0, True, None).__dict__, "run_id": "nc"}))
    svg = render_svg(build_report(store, "nc", ds, "ref", CONFIG))
    assert "No model has a known cost." in svg and svg.endswith("</svg>\n")


def test_svg_with_a_single_cost_decade(toy_dataset: Path) -> None:
    dataset = toy_dataset
    ds = load_dataset(dataset)
    store = Store(":memory:")
    store.start_run("same", "toy", "dev", {})
    for i in range(N):
        for m in ("ref", "c"):
            r = result(m, i, 0, True, 0.001)
            store.save_result(ResultRow(**{**r.__dict__, "run_id": "same"}))
    svg = render_svg(build_report(store, "same", ds, "ref", CONFIG))
    assert svg.count("<circle") == 4  # two points, two legend markers


@pytest.mark.parametrize(
    ("name", "render"),
    [("report.md", render_markdown), ("report.json", report_json), ("pareto.svg", render_svg)],
)
def test_golden_files(toy_dataset: Path, name: str, render: object) -> None:
    dataset = toy_dataset
    """After an intended change: regenerate with UPDATE_GOLDEN=1 and review the diff."""
    r = report(dataset)
    text = render(r)  # type: ignore[operator]
    text = text.replace(r.dataset_sha256, "DATASET_SHA").replace(r.dataset_sha256[:16], "SHA16")
    golden = GOLDEN / name
    if os.environ.get("UPDATE_GOLDEN") == "1":
        golden.write_text(text)
    assert text == golden.read_text()
