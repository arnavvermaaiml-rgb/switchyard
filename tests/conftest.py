"""Fixtures shared across test modules."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.builders import N


@pytest.fixture
def toy_dataset(tmp_path: Path) -> Path:
    folder = tmp_path / "toy"
    folder.mkdir()
    (folder / "manifest.toml").write_text(
        'name = "toy"\ntask = "classification"\ndescription = "d"\nsource = "s"\n'
        'license = "CC0-1.0"\nlabels = ["a", "b"]\nprompt_template = "{input}"\n'
    )
    rows = []
    for i in range(N):
        slices = (["typo"] if i < 80 else []) + (["negation"] if i % 6 == 0 and i < 80 else [])
        rows.append({"id": f"e{i:02d}", "input": f"msg {i}", "gold": "a", "slices": slices})
    (folder / "examples.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return folder
