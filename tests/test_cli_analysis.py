"""The report, decide, sample-size and kappa commands, end to end through main()."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from switchyard.cli import main
from switchyard.data.load import load_dataset
from switchyard.policy import load_policy
from switchyard.store import Store
from tests.builders import fill, result


@pytest.fixture
def db(tmp_path: Path, toy_dataset: Path) -> Path:
    dataset = toy_dataset
    path = tmp_path / "runs.sqlite"
    store = Store(path)
    fill(store, load_dataset(dataset).sha256)
    store.close()
    return path


def analysis(db: Path, dataset: Path, command: str, *extra: str) -> list[str]:
    return [
        "--db", str(db), command, "--run-id", "run-x", "--dataset", str(dataset),
        "--reference", "ref", "--iterations", "500", *extra,
    ]  # fmt: skip


def test_report_writes_three_files(
    db: Path,
    toy_dataset: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset = toy_dataset
    out = tmp_path / "reports"
    assert main(analysis(db, dataset, "report", "--out", str(out))) == 0
    printed = capsys.readouterr().out
    assert "route toy to cheap" in printed and "bad" in printed and "fail" in printed
    assert sorted(p.name for p in out.iterdir()) == ["run-x.json", "run-x.md", "run-x.svg"]
    assert json.loads((out / "run-x.json").read_text())["decision"]["chosen"] == "cheap"
    # a test-split run gets a leakage section (the toy data has no duplicates)
    assert "0 example(s) in this run have a near-duplicate" in (out / "run-x.md").read_text()


def test_decide_writes_a_final_policy(
    db: Path,
    toy_dataset: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset = toy_dataset
    policy = tmp_path / "policy.json"
    args = analysis(db, dataset, "decide", "--policy", str(policy), "--task", "toy-intent")
    assert main(args) == 0
    entry = load_policy(policy).tasks["toy-intent"]
    assert entry.status == "final" and entry.chosen_model == "cheap"
    assert entry.prices_checked == {"bad": None, "cheap": None, "pricey": None, "ref": None}
    assert "toy-intent: route to cheap (final)" in capsys.readouterr().out


def test_decide_uses_catalog_price_dates(tmp_path: Path, toy_dataset: Path) -> None:
    dataset = toy_dataset
    path = tmp_path / "runs.sqlite"
    store = Store(path)
    store.start_run("run-y", "toy", "dev", {})
    for i in range(40):
        for m in ("groq:openai/gpt-oss-120b", "groq:openai/gpt-oss-20b"):
            row = result(m, i, 0, True, 0.001)
            store.save_result(type(row)(**{**row.__dict__, "run_id": "run-y"}))
    store.close()
    policy = tmp_path / "p.json"
    args = [
        "--db", str(path), "decide", "--run-id", "run-y", "--dataset", str(dataset),
        "--reference", "groq:openai/gpt-oss-120b", "--iterations", "200", "--policy", str(policy),
    ]  # fmt: skip
    assert main(args) == 0
    entry = load_policy(policy).tasks["toy"]
    assert entry.status == "provisional"
    assert set(entry.status_reasons) == {
        "decided on the dev split; only a test-split run is final",
        "the run is running",
        "the run did not record which data it used",
    }
    assert all(v is not None for v in entry.prices_checked.values())


def test_sample_size_from_a_pilot(
    db: Path,
    toy_dataset: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset = toy_dataset
    assert main(analysis(db, dataset, "sample-size")) == 0
    out = capsys.readouterr().out
    assert "margin 5.0 points, one-sided 95%, power 80%; pilot run run-x" in out
    assert "bad: pilot n 120" in out and "would not pass at any size" in out
    assert "cheap: pilot n 120" in out and "if the observed difference is the truth" in out


@pytest.mark.parametrize("command", ["report", "decide", "sample-size"])
def test_bad_reference_is_a_clean_error(
    db: Path,
    toy_dataset: Path,
    command: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset = toy_dataset
    args = analysis(db, dataset, command)
    args[args.index("ref")] = "ghost"
    assert main(args) == 2
    assert "reference 'ghost' is not in run" in capsys.readouterr().err


def test_unknown_run_is_a_clean_error(
    db: Path,
    toy_dataset: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset = toy_dataset
    args = analysis(db, dataset, "decide")
    args[args.index("run-x")] = "nope"
    assert main(args) == 2
    assert "no run with id 'nope'" in capsys.readouterr().err


def test_sample_size_with_too_few_shared_examples(
    tmp_path: Path,
    toy_dataset: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset = toy_dataset
    path = tmp_path / "s.sqlite"
    store = Store(path)
    store.start_run("run-x", "toy", "dev", {})
    store.save_result(result("ref", 0, 0, True, 0.001))
    store.save_result(result("c", 0, 0, True, 0.001))
    store.close()
    assert main(analysis(path, dataset, "sample-size")) == 0
    assert "c: too few shared examples" in capsys.readouterr().out


def test_kappa_command(
    tmp_path: Path,
    toy_dataset: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset = toy_dataset
    p1, p2 = tmp_path / "p1.csv", tmp_path / "p2.csv"
    p1.write_text("id,label,labeled_on\ne00,a,2026-12-01\ne01,a,2026-12-01\ne02,b,2026-12-01\n")
    p2.write_text("id,label,labeled_on\ne00,a,2026-12-05\ne01,b,2026-12-05\ne02,b,2026-12-05\n")
    sheet = tmp_path / "review.csv"
    args = ["kappa", str(p1), str(p2), "--disagreements", str(sheet), "--dataset", str(dataset)]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "Cohen's kappa: 0.400" in out and "wrote 1 row(s)" in out
    assert next(iter(csv.DictReader(sheet.open())))["input"] == "msg 1"
    assert main(["kappa", str(p1), str(p2)]) == 0
