#!/usr/bin/env python3
"""Convert the BANKING77 CSVs into SwitchYard's dataset format.

Source: https://github.com/PolyAI-LDN/task-specific-datasets (banking_data/)
Pinned commit: 57ec275d8078af65b7731c2a98be812d844a6d6b
License: CC BY 4.0, checked in the repository's LICENSE file on 2026-12-11.

Download the three files from that commit into a folder, then run:
    python3 scripts/import_banking77.py <folder> data/banking77

The official train split becomes our dev split (for building and tuning) and
the official test split becomes our locked test split.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

COMMIT = "57ec275d8078af65b7731c2a98be812d844a6d6b"
BASE_URL = (
    f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{COMMIT}/banking_data"
)
PINNED_SHA256 = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    "categories.json": "53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63",
}

SYSTEM_PROMPT = (
    "You classify online banking customer messages by intent. "
    "Reply with exactly one label from the list, copied exactly, and nothing else."
)
TEMPLATE = "Labels:\n{labels}\n\nMessage: {input}\n\nLabel:"


def _toml_str(value: str) -> str:
    return json.dumps(value)  # a JSON string is a valid TOML basic string


def build(source: Path, out: Path, expected: dict[str, str] = PINNED_SHA256) -> int:
    for name, digest in expected.items():
        actual = hashlib.sha256((source / name).read_bytes()).hexdigest()
        if actual != digest:
            raise SystemExit(f"{name}: sha256 {actual} does not match pinned {digest}")

    labels: list[str] = json.loads((source / "categories.json").read_text("utf-8"))
    rows: list[dict[str, object]] = []
    for official, ours in (("train", "dev"), ("test", "test")):
        with (source / f"{official}.csv").open(newline="", encoding="utf-8") as fh:
            for i, row in enumerate(csv.DictReader(fh)):
                if row["category"] not in labels:
                    raise SystemExit(f"{official}.csv row {i}: unknown label {row['category']!r}")
                rows.append(
                    {
                        "id": f"{official}-{i:05d}",
                        "input": row["text"].strip(),
                        "gold": row["category"],
                        "split": ours,
                    }
                )

    out.mkdir(parents=True, exist_ok=True)
    with (out / "examples.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = "\n".join(
        [
            'name = "banking77"',
            'task = "classification"',
            'description = "Online banking customer messages labeled with one of 77 intents."',
            f"source = {_toml_str(BASE_URL)}",
            'license = "CC-BY-4.0"',
            'license_url = "https://github.com/PolyAI-LDN/task-specific-datasets/blob/master/LICENSE"',
            'citation = "Casanueva et al. 2020, Efficient Intent Detection with Dual Sentence '
            'Encoders, https://arxiv.org/abs/2003.04807"',
            f"labels = [{', '.join(_toml_str(label) for label in labels)}]",
            f"system_prompt = {_toml_str(SYSTEM_PROMPT)}",
            f"prompt_template = {_toml_str(TEMPLATE)}",
            "max_tokens = 512",
            "",
        ]
    )
    (out / "manifest.toml").write_text(manifest, encoding="utf-8")
    (out / "NOTICE.md").write_text(
        "# BANKING77\n\n"
        "This folder contains the BANKING77 dataset by PolyAI, converted to SwitchYard's format.\n"
        "Text and labels are unchanged; only the file layout differs, and each row got an id.\n\n"
        f"- Source: {BASE_URL}\n"
        "- License: Creative Commons Attribution 4.0 International (CC BY 4.0)\n"
        "- Paper: Casanueva, Temcinas, Gerz, Henderson, Vulic. Efficient Intent Detection with\n"
        "  Dual Sentence Encoders. 2020. https://arxiv.org/abs/2003.04807\n\n"
        "Rebuild with `python3 scripts/import_banking77.py <download folder> data/banking77`.\n",
        encoding="utf-8",
    )
    return len(rows)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    count = build(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"wrote {count} examples to {sys.argv[2]}")
