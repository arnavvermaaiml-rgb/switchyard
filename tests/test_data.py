from __future__ import annotations

import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from switchyard.data.leakage import find_leaks, jaccard, normalize, shingles
from switchyard.data.load import DatasetError, load_dataset
from switchyard.data.schema import Example, Manifest
from switchyard.data.splits import (
    DevSet,
    SplitData,
    TestSet,
    TestSetAccessError,
    assign_split,
)
from switchyard.store import Store

ROOT = Path(__file__).resolve().parents[1]

MANIFEST = """
name = "tiny"
task = "classification"
description = "test data"
source = "hand-written"
license = "CC0-1.0"
labels = ["refund", "cancel"]
prompt_template = "Labels:\\n{labels}\\n\\nMessage: {input}"
test_fraction = 0.5
"""


def make(tmp_path: Path, rows: list[object], manifest: str = MANIFEST) -> Path:
    (tmp_path / "manifest.toml").write_text(manifest)
    lines = [r if isinstance(r, str) else json.dumps(r) for r in rows]
    (tmp_path / "examples.jsonl").write_text("\n".join(lines) + "\n")
    return tmp_path


def ex(i: int, gold: str = "refund", **kw: object) -> dict[str, object]:
    return {"id": f"e{i}", "input": f"message number {i}", "gold": gold, **kw}


# ---- loading ----


def test_valid_dataset_loads(tmp_path: Path) -> None:
    ds = load_dataset(make(tmp_path, [ex(1), ex(2, "cancel", slices=["typo"]), ""]))
    assert [e.id for e in ds.examples] == ["e1", "e2"]
    assert ds.examples[1].slices == ("typo",)


def test_all_problems_reported_with_line_numbers(tmp_path: Path) -> None:
    rows: list[object] = [ex(1), "{broken", ex(1), ex(3, "unknown_label"), {"id": "x"}]
    with pytest.raises(DatasetError) as caught:
        load_dataset(make(tmp_path, rows))
    msg = str(caught.value)
    assert "4 problem(s)" in msg
    assert "line 2: not valid JSON" in msg
    assert "line 3: duplicate id 'e1' (first on line 1)" in msg
    assert "line 4: gold 'unknown_label'" in msg
    assert "line 5: input" in msg


def test_many_errors_are_truncated(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match=r"and 5 more"):
        load_dataset(make(tmp_path, ["{bad"] * 25))


@pytest.mark.parametrize(
    ("task", "gold", "message"),
    [
        ("extraction", "plain string", "extraction gold must be a JSON object"),
        ("generation", {"a": 1}, "generation gold must be a string"),
    ],
)
def test_gold_type_must_match_task(tmp_path: Path, task: str, gold: object, message: str) -> None:
    manifest = (
        MANIFEST.replace('task = "classification"', f'task = "{task}"')
        .replace('labels = ["refund", "cancel"]\n', "")
        .replace("Labels:\\n{labels}\\n\\n", "")
    )
    with pytest.raises(DatasetError, match=message):
        load_dataset(make(tmp_path, [{"id": "a", "input": "x", "gold": gold}], manifest))


def test_missing_and_empty_files(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match=r"manifest\.toml not found"):
        load_dataset(tmp_path)
    (tmp_path / "manifest.toml").write_text(MANIFEST)
    with pytest.raises(DatasetError, match=r"examples\.jsonl not found"):
        load_dataset(tmp_path)
    (tmp_path / "examples.jsonl").write_text("\n")
    with pytest.raises(DatasetError, match="no examples"):
        load_dataset(tmp_path)
    (tmp_path / "manifest.toml").write_text("name = ")
    with pytest.raises(DatasetError, match=r"manifest\.toml"):
        load_dataset(tmp_path)
    (tmp_path / "manifest.toml").write_text(MANIFEST.replace("{input}", "{text}"))
    with pytest.raises(DatasetError, match=r"must contain \{input\}"):
        load_dataset(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"labels": None},
        {"labels": ("a", "a")},
        {"task": "extraction", "labels": None},  # template still uses {labels}
        {"name": "Has Spaces"},
    ],
)
def test_bad_manifests(changes: dict[str, object]) -> None:
    base = {
        "name": "t",
        "task": "classification",
        "description": "d",
        "source": "s",
        "license": "l",
        "labels": ("a", "b"),
        "prompt_template": "{labels} {input}",
    }
    with pytest.raises(ValidationError):
        Manifest.model_validate({**base, **changes})


def test_render_is_safe_with_braces_in_input() -> None:
    m = Manifest(
        name="t",
        task="classification",
        description="d",
        source="s",
        license="l",
        labels=("a", "b"),
        prompt_template="Pick one of:\n{labels}\nText: {input}",
    )
    assert (
        m.render("weird {labels} {0} text") == "Pick one of:\na\nb\nText: weird {labels} {0} text"
    )


def test_repository_banking77_dataset_is_valid() -> None:
    ds = load_dataset(ROOT / "data" / "banking77")
    assert ds.manifest.license == "CC-BY-4.0"
    assert len(ds.manifest.labels or ()) == 77
    assert len(ds.examples) == 10003 + 3080


# ---- splits ----


def test_official_split_wins_over_hash() -> None:
    e = Example(id="x", input="y", gold="refund", split="test")
    assert assign_split("tiny", e, test_fraction=0.0001) == "test"


@given(
    ids=st.lists(st.text(min_size=1, max_size=20), unique=True, max_size=60),
    extra=st.lists(st.text(min_size=1, max_size=20), unique=True, max_size=30),
)
def test_hash_split_is_stable_when_data_grows(ids: list[str], extra: list[str]) -> None:
    before = {i: assign_split("d", Example(id=i, input="t", gold="g"), 0.3) for i in ids}
    after = {i: assign_split("d", Example(id=i, input="t", gold="g"), 0.3) for i in ids + extra}
    assert all(after[i] == before[i] for i in ids)


def test_split_fraction_is_close_to_target() -> None:
    examples = [Example(id=f"id{i}", input="t", gold="g") for i in range(4000)]
    share = sum(assign_split("d", e, 0.25) == "test" for e in examples) / len(examples)
    assert abs(share - 0.25) < 0.03


def splits(tmp_path: Path) -> SplitData:
    return SplitData(
        load_dataset(make(tmp_path, [ex(i, "refund" if i % 2 else "cancel") for i in range(40)]))
    )


def test_dev_and_test_never_overlap_and_cover_everything(tmp_path: Path) -> None:
    sd = splits(tmp_path)
    store = Store(":memory:")
    dev = sd.dev()
    test = sd.test(purpose="final_report", store=store, config_hash="h")
    assert isinstance(dev, DevSet) and isinstance(test, TestSet)
    dev_ids, test_ids = {e.id for e in dev.examples}, {e.id for e in test.examples}
    assert not dev_ids & test_ids
    assert len(dev_ids | test_ids) == 40
    assert sd.sizes() == {"dev": len(dev_ids), "test": len(test_ids)}
    balance = sd.label_balance()
    assert sum(balance["dev"].values()) + sum(balance["test"].values()) == 40


def test_test_set_needs_final_report_purpose(tmp_path: Path) -> None:
    with pytest.raises(TestSetAccessError, match="only for final reports"):
        splits(tmp_path).test(purpose="tuning", store=Store(":memory:"), config_hash="h")  # type: ignore[arg-type]


def test_second_look_at_test_set_is_refused_and_logged(tmp_path: Path) -> None:
    sd, store = splits(tmp_path), Store(":memory:")
    sd.test(purpose="final_report", store=store, config_hash="cfg-1")
    with pytest.raises(TestSetAccessError, match="already used 1 time"):
        sd.test(purpose="final_report", store=store, config_hash="cfg-1")
    sd.test(purpose="final_report", store=store, config_hash="cfg-1", allow_repeat=True)
    sd.test(purpose="final_report", store=store, config_hash="cfg-2")
    assert store.test_access_count("tiny", "cfg-1") == 2


# ---- leakage ----


def test_normalize_folds_case_punctuation_and_width() -> None:
    assert normalize("  Refund my ORDER, please!! ") == "refund my order please"
    full_width = "".join(chr(ord(c) + 0xFEE0) for c in "REFUND")  # e.g. U+FF32
    assert normalize(full_width) == "refund"


def E(i: str, text: str) -> Example:
    return Example(id=i, input=text, gold="g")


def test_finds_exact_and_near_duplicates_only_across_splits() -> None:
    dev = [
        E("d1", "Refund my order, please!"),
        E("d2", "where is my new card"),
        E("d3", "completely unrelated text here"),
    ]
    test = [
        E("t1", "refund my order please"),
        E("t2", "where is my new card?!"),
        E("t3", "Where is my new card now"),
        E("t4", "how do I top up by cheque"),
    ]
    leaks = {(lk.dev_id, lk.test_id): lk for lk in find_leaks(dev, test, threshold=0.7)}
    assert leaks[("d1", "t1")].kind == "exact"
    assert leaks[("d2", "t2")].kind == "exact"
    assert leaks[("d2", "t3")].kind == "near" and leaks[("d2", "t3")].similarity >= 0.7
    assert not any(k[1] == "t4" or k[0] == "d3" for k in leaks)


def test_short_texts_and_bad_threshold() -> None:
    assert find_leaks([E("a", "hi!")], [E("b", "HI")])[0].kind == "exact"
    with pytest.raises(ValueError):
        find_leaks([], [], threshold=0)
    assert jaccard(frozenset(), frozenset()) == 1.0
    assert shingles("abc") == frozenset({"abc"})


WORDS = st.sampled_from(
    [
        "card",
        "refund",
        "my",
        "top",
        "up",
        "where",
        "is",
        "the",
        "pin",
        "cash",
        "atm",
        "fee",
        "lost",
        "new",
        "why",
    ]
)
TEXT = st.lists(WORDS, min_size=1, max_size=8).map(" ".join)


@given(
    dev=st.lists(TEXT, max_size=12),
    test=st.lists(TEXT, max_size=12),
    threshold=st.sampled_from([0.5, 0.7, 0.8, 0.9, 1.0]),
)
@settings(max_examples=150)
def test_prefix_filter_matches_brute_force(
    dev: list[str], test: list[str], threshold: float
) -> None:
    d = [E(f"d{i}", t) for i, t in enumerate(dev)]
    t_ = [E(f"t{i}", t) for i, t in enumerate(test)]
    fast = {(lk.dev_id, lk.test_id) for lk in find_leaks(d, t_, threshold)}
    brute = {
        (a.id, b.id)
        for a in d
        for b in t_
        if normalize(a.input) == normalize(b.input)
        or jaccard(shingles(a.input), shingles(b.input)) >= threshold
    }
    assert fast == brute
