"""Label agreement: kappa against a published example, CSV handling, review sheet."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from switchyard.data.load import DatasetError, load_dataset
from switchyard.decide import DecisionConfig
from switchyard.labels import (
    LabelFileError,
    agreement_text,
    cohen_kappa,
    compare_passes,
    read_pass,
    write_disagreements,
)
from switchyard.report import build_report
from switchyard.store import Store
from tests.builders import result


def test_kappa_matches_the_textbook_example() -> None:
    # 50 items: yes/yes 20, yes/no 5, no/yes 10, no/no 15 -> po 0.70, pe 0.50, kappa 0.40
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    k = cohen_kappa(a, b)
    assert (k.n, k.observed, k.chance) == (50, 0.7, 0.5)
    assert k.kappa == pytest.approx(0.4) and k.band == "fair"


@pytest.mark.parametrize(
    ("value", "band"),
    [(-0.1, "poor"), (0.0, "slight"), (0.2, "slight"), (0.21, "fair"), (0.5, "moderate"),
     (0.7, "substantial"), (0.81, "almost perfect"), (1.0, "almost perfect")],
)  # fmt: skip
def test_bands(value: float, band: str) -> None:
    from switchyard.labels import Kappa

    assert Kappa(10, 0.0, 0.0, value).band == band


def test_kappa_edge_cases() -> None:
    same = cohen_kappa(["a"] * 5, ["a"] * 5)
    assert same.kappa is None and same.band == "undefined"
    assert cohen_kappa(["a", "b"], ["a", "b"]).kappa == 1.0
    assert cohen_kappa(["a", "b"], ["b", "a"]).kappa == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        cohen_kappa(["a"], [])
    with pytest.raises(ValueError):
        cohen_kappa([], [])


@given(st.lists(st.tuples(st.sampled_from("abc"), st.sampled_from("abc")), min_size=1))
def test_kappa_is_symmetric_and_bounded(pairs: list[tuple[str, str]]) -> None:
    a, b = [x for x, _ in pairs], [y for _, y in pairs]
    k1, k2 = cohen_kappa(a, b), cohen_kappa(b, a)
    assert k1.kappa == k2.kappa or (k1.kappa is not None and k1.kappa == pytest.approx(k2.kappa))
    if k1.kappa is not None:
        assert -1.0 - 1e-9 <= k1.kappa <= 1.0 + 1e-9


def write(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_two_passes_end_to_end(tmp_path: Path) -> None:
    p1 = write(
        tmp_path / "p1.csv",
        [
            {"id": "q1", "label": "late", "labeled_on": "2026-12-01"},
            {"id": "q2", "label": "missing", "labeled_on": "2026-12-01"},
            {"id": "q3", "label": "refund", "labeled_on": "2026-12-02"},
            {"id": "q4", "label": "late", "labeled_on": "2026-12-02"},
        ],
    )
    p2 = write(
        tmp_path / "p2.csv",
        [
            {"id": "q1", "label": "late", "labeled_on": "2026-12-06"},
            {"id": "q2", "label": "wrong", "labeled_on": "2026-12-06"},
            {"id": "q3", "label": "refund", "labeled_on": "2026-12-06"},
            {"id": "q5", "label": "late", "labeled_on": "2026-12-06"},
        ],
    )
    agreement = compare_passes(read_pass(p1), read_pass(p2))
    assert agreement.kappa.n == 3 and agreement.disagreements == (("q2", "missing", "wrong"),)
    assert agreement.only_first == ("q4",) and agreement.only_second == ("q5",)
    assert agreement.gap_days == 4
    assert agreement.confusion == {("missing", "wrong"): 1}
    text = agreement_text(agreement)
    assert "days between passes: 4" in text and "1 x  pass 1 'missing'" in text
    assert "1 id(s) only in pass 1 and 1 only in pass 2" in text

    sheet = tmp_path / "review" / "disagreements.csv"
    write_disagreements(sheet, agreement, {"q2": "my roll never came"})
    rows = list(csv.DictReader(sheet.open()))
    assert rows == [
        {
            "id": "q2",
            "input": "my roll never came",
            "pass1": "missing",
            "pass2": "wrong",
            "final": "",
        }
    ]


def test_gap_warnings(tmp_path: Path) -> None:
    close1 = write(tmp_path / "a.csv", [{"id": "x", "label": "a", "labeled_on": "2026-12-01"}])
    close2 = write(tmp_path / "b.csv", [{"id": "x", "label": "a", "labeled_on": "2026-12-02"}])
    assert "1 day(s) apart" in agreement_text(compare_passes(read_pass(close1), read_pass(close2)))
    plain1 = write(tmp_path / "c.csv", [{"id": "x", "label": "a"}])
    plain2 = write(tmp_path / "d.csv", [{"id": "x", "label": "a"}])
    agreement = compare_passes(read_pass(plain1), read_pass(plain2))
    assert agreement.gap_days is None and "gap between passes is unknown" in agreement_text(
        agreement
    )
    assert "undefined" in agreement_text(agreement)


def test_custom_column(tmp_path: Path) -> None:
    path = write(tmp_path / "x.csv", [{"id": "a", "issue": "late"}])
    assert read_pass(path, column="issue").labels == {"a": "late"}


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([{"name": "a", "label": "x"}], "no 'id' column"),
        ([{"id": "", "label": "x"}], "line 2: empty id"),
        ([{"id": "a", "label": " "}], "line 2: no label for 'a'"),
        ([{"id": "a", "label": "x"}, {"id": "a", "label": "y"}], "line 3: 'a' is labelled twice"),
        ([{"id": "a", "label": "x", "labeled_on": "12/01/2026"}], "is not YYYY-MM-DD"),
    ],
)
def test_bad_label_files(tmp_path: Path, rows: list[dict[str, str]], message: str) -> None:
    with pytest.raises(LabelFileError, match=message):
        read_pass(write(tmp_path / "bad.csv", rows))


def test_empty_label_file_and_no_overlap(tmp_path: Path) -> None:
    empty = tmp_path / "empty.csv"
    empty.write_text("id,label\n")
    with pytest.raises(LabelFileError, match="no labelled rows"):
        read_pass(empty)
    a = write(tmp_path / "a.csv", [{"id": "x", "label": "a"}])
    b = write(tmp_path / "b.csv", [{"id": "y", "label": "a"}])
    with pytest.raises(ValueError, match="share no ids"):
        compare_passes(read_pass(a), read_pass(b))


# ---- dataset fields that support the labelling workflow ----


def make_dataset(
    folder: Path, manifest_extra: str = "", rows: list[dict[str, object]] | None = None
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.toml").write_text(
        'name = "qb"\ntask = "classification"\ndescription = "d"\nsource = "s"\n'
        'license = "CC0-1.0"\nlabels = ["a", "b"]\nprompt_template = "{input}"\n' + manifest_extra
    )
    rows = rows or [{"id": "x", "input": "hi", "gold": "a", "written_by": "author"}]
    (folder / "examples.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return folder


def test_system_prompt_file_is_loaded_and_hashed(tmp_path: Path) -> None:
    folder = make_dataset(tmp_path / "qb", 'system_prompt_file = "POLICY.md"\n')
    (folder / "POLICY.md").write_text("Refund rules v1\n")
    first = load_dataset(folder)
    assert first.manifest.system_prompt == "Refund rules v1"
    (folder / "POLICY.md").write_text("Refund rules v2\n")
    assert load_dataset(folder).sha256 != first.sha256  # editing the policy changes the hash


def test_system_prompt_file_errors(tmp_path: Path) -> None:
    missing = make_dataset(tmp_path / "m", 'system_prompt_file = "NOPE.md"\n')
    with pytest.raises(DatasetError, match=r"NOPE\.md not found"):
        load_dataset(missing)
    both = make_dataset(tmp_path / "b", 'system_prompt = "x"\nsystem_prompt_file = "P.md"\n')
    with pytest.raises(DatasetError, match="not both"):
        load_dataset(both)


def test_written_by_is_validated(tmp_path: Path) -> None:
    bad: dict[str, object] = {"id": "x", "input": "hi", "gold": "a", "written_by": "robot"}
    folder = make_dataset(tmp_path / "w", rows=[bad])
    with pytest.raises(DatasetError, match="written_by"):
        load_dataset(folder)


def test_origin_becomes_a_report_slice(tmp_path: Path) -> None:
    rows: list[dict[str, object]] = [
        {"id": f"e{i:02d}", "input": f"m{i}", "gold": "a",
         "written_by": "author" if i < 40 else "llm_draft"}
        for i in range(60)
    ]  # fmt: skip
    ds = load_dataset(make_dataset(tmp_path / "o", rows=rows))
    store = Store(":memory:")
    store.start_run("run-x", "qb", "dev", {"dataset_sha256": ds.sha256})
    for i in range(60):
        for m in ("ref", "c"):
            store.save_result(result(m, i, 0, True, 0.001))
    r = build_report(store, "run-x", ds, "ref", DecisionConfig(iterations=200))
    assert r.slice_sizes == {"written_by:author": 40, "written_by:llm_draft": 20}


def test_quickbite_scaffold_is_valid() -> None:
    """The manifests parse, and the refund manifest finds its policy file."""
    import tomllib

    from switchyard.data.schema import Manifest

    root = Path(__file__).resolve().parents[1] / "data" / "quickbite"
    names = set()
    for task in ("intent", "extract", "refund"):
        manifest = Manifest.model_validate(
            tomllib.loads((root / task / "manifest.toml").read_text())
        )
        names.add(manifest.name)
        if manifest.system_prompt_file:
            assert (root / task / manifest.system_prompt_file).is_file()
    assert names == {"quickbite-intent", "quickbite-extract", "quickbite-refund"}
    assert (root / "labels" / "TEMPLATE.csv").read_text().startswith("id,text,label,slices")
