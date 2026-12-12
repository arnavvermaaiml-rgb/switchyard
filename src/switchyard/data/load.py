"""Load and validate a dataset folder. Every problem is reported with its line number."""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from switchyard.data.schema import Example, Manifest

MAX_REPORTED_ERRORS = 20


class DatasetError(ValueError):
    """The dataset folder is invalid. The message lists what is wrong."""


@dataclass(frozen=True)
class Dataset:
    manifest: Manifest
    examples: tuple[Example, ...]
    # SHA-256 of the manifest and examples bytes: which exact data a result came from.
    sha256: str = ""


def dataset_sha256(*parts: bytes) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(len(part).to_bytes(8, "big"))  # length prefix: no ambiguous joins
        digest.update(part)
    return digest.hexdigest()


def _short(err: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'value'}: {e['msg']}" for e in err.errors())


def load_dataset(folder: Path) -> Dataset:
    manifest_path = folder / "manifest.toml"
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = Manifest.model_validate(tomllib.loads(manifest_bytes.decode("utf-8")))
    except FileNotFoundError as exc:
        raise DatasetError(f"{manifest_path} not found") from exc
    except (tomllib.TOMLDecodeError, ValidationError) as exc:
        detail = _short(exc) if isinstance(exc, ValidationError) else str(exc)
        raise DatasetError(f"{manifest_path}: {detail}") from exc

    prompt_bytes = b""
    if manifest.system_prompt_file is not None:
        prompt_path = folder / manifest.system_prompt_file
        try:
            prompt_bytes = prompt_path.read_bytes()
        except FileNotFoundError as exc:
            raise DatasetError(f"{prompt_path} not found") from exc
        manifest = manifest.model_copy(
            update={
                "system_prompt": prompt_bytes.decode("utf-8").strip(),
                "system_prompt_file": None,
            }
        )

    path = folder / manifest.examples_file
    if not path.is_file():
        raise DatasetError(f"{path} not found")

    errors: list[str] = []
    examples: list[Example] = []
    seen: dict[str, int] = {}
    labels = set(manifest.labels or ())
    examples_bytes = path.read_bytes()
    for number, line in enumerate(examples_bytes.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path.name} line {number}"
        try:
            example = Example.model_validate(json.loads(line))
        except json.JSONDecodeError as exc:
            errors.append(f"{where}: not valid JSON ({exc.msg})")
            continue
        except ValidationError as exc:
            errors.append(f"{where}: {_short(exc)}")
            continue
        if example.id in seen:
            errors.append(
                f"{where}: duplicate id {example.id!r} (first on line {seen[example.id]})"
            )
        seen.setdefault(example.id, number)
        if manifest.task == "classification" and example.gold not in labels:
            errors.append(f"{where}: gold {example.gold!r} is not in the manifest labels")
        if manifest.task == "extraction" and not isinstance(example.gold, dict):
            errors.append(f"{where}: extraction gold must be a JSON object")
        if manifest.task == "generation" and not isinstance(example.gold, str):
            errors.append(f"{where}: generation gold must be a string")
        examples.append(example)

    if not examples and not errors:
        errors.append(f"{path.name}: no examples")
    if errors:
        shown = errors[:MAX_REPORTED_ERRORS]
        more = len(errors) - len(shown)
        tail = f"\n... and {more} more" if more else ""
        raise DatasetError(f"{len(errors)} problem(s) in {folder}:\n" + "\n".join(shown) + tail)
    return Dataset(
        manifest=manifest,
        examples=tuple(examples),
        sha256=dataset_sha256(manifest_bytes, examples_bytes, prompt_bytes),
    )
