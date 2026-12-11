"""Load and validate a dataset folder. Every problem is reported with its line number."""

from __future__ import annotations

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


def _short(err: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'value'}: {e['msg']}" for e in err.errors())


def load_dataset(folder: Path) -> Dataset:
    manifest_path = folder / "manifest.toml"
    try:
        manifest = Manifest.model_validate(tomllib.loads(manifest_path.read_text("utf-8")))
    except FileNotFoundError as exc:
        raise DatasetError(f"{manifest_path} not found") from exc
    except (tomllib.TOMLDecodeError, ValidationError) as exc:
        detail = _short(exc) if isinstance(exc, ValidationError) else str(exc)
        raise DatasetError(f"{manifest_path}: {detail}") from exc

    path = folder / manifest.examples_file
    if not path.is_file():
        raise DatasetError(f"{path} not found")

    errors: list[str] = []
    examples: list[Example] = []
    seen: dict[str, int] = {}
    labels = set(manifest.labels or ())
    for number, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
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
    return Dataset(manifest=manifest, examples=tuple(examples))
