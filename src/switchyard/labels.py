"""Label quality: agreement between two labelling passes by the same person.

Each pass is a CSV with an `id` column and a label column (default `label`),
and optionally a `labeled_on` column (YYYY-MM-DD). Cohen's kappa measures
agreement beyond what two passes would reach by chance:

    kappa = (observed agreement - chance agreement) / (1 - chance agreement)
"""

from __future__ import annotations

import csv
import datetime as dt
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

MIN_GAP_DAYS = 3

# Landis, J. R. and Koch, G. G. (1977). The measurement of observer agreement for
# categorical data. Biometrics 33(1), 159-174. Widely used, and only a convention.
BANDS = (
    (0.0, "poor"),
    (0.20, "slight"),
    (0.40, "fair"),
    (0.60, "moderate"),
    (0.80, "substantial"),
    (1.00, "almost perfect"),
)


class LabelFileError(ValueError):
    """A labelling CSV is malformed. The message names the file and line."""


@dataclass(frozen=True)
class LabelPass:
    labels: dict[str, str]
    dates: frozenset[dt.date]


def read_pass(path: Path, column: str = "label") -> LabelPass:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        for needed in ("id", column):
            if needed not in header:
                raise LabelFileError(f"{path}: no {needed!r} column (found {header})")
        labels: dict[str, str] = {}
        dates: set[dt.date] = set()
        for row in reader:
            where = f"{path} line {reader.line_num}"
            ex_id = (row.get("id") or "").strip()
            label = (row.get(column) or "").strip()
            if not ex_id:
                raise LabelFileError(f"{where}: empty id")
            if not label:
                raise LabelFileError(f"{where}: no label for {ex_id!r}")
            if ex_id in labels:
                raise LabelFileError(f"{where}: {ex_id!r} is labelled twice")
            labels[ex_id] = label
            when = (row.get("labeled_on") or "").strip()
            if when:
                try:
                    dates.add(dt.date.fromisoformat(when))
                except ValueError as exc:
                    raise LabelFileError(f"{where}: labeled_on {when!r} is not YYYY-MM-DD") from exc
    if not labels:
        raise LabelFileError(f"{path}: no labelled rows")
    return LabelPass(labels, frozenset(dates))


@dataclass(frozen=True)
class Kappa:
    n: int
    observed: float
    chance: float
    kappa: float | None  # None when chance agreement is 1 (every label identical)

    @property
    def band(self) -> str:
        if self.kappa is None:
            return "undefined"
        if self.kappa < 0:
            return "poor"
        for upper, name in BANDS[1:]:
            if self.kappa <= upper:
                return name
        return BANDS[-1][1]  # pragma: no cover - kappa cannot exceed 1


def cohen_kappa(first: Sequence[str], second: Sequence[str]) -> Kappa:
    if len(first) != len(second):
        raise ValueError("both passes must label the same items")
    n = len(first)
    if n == 0:
        raise ValueError("nothing to compare")
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    count_a, count_b = Counter(first), Counter(second)
    chance = sum(count_a[c] * count_b[c] for c in count_a.keys() | count_b.keys()) / (n * n)
    kappa = None if chance == 1 else (observed - chance) / (1 - chance)
    return Kappa(n, observed, chance, kappa)


@dataclass(frozen=True)
class Agreement:
    kappa: Kappa
    only_first: tuple[str, ...]  # ids labelled in pass 1 only
    only_second: tuple[str, ...]
    disagreements: tuple[tuple[str, str, str], ...]  # (id, pass 1, pass 2)
    confusion: Mapping[tuple[str, str], int]  # (pass 1, pass 2) -> count, disagreements only
    gap_days: int | None  # days between the latest date of pass 1 and earliest of pass 2

    @property
    def warnings(self) -> tuple[str, ...]:
        out = []
        if self.only_first or self.only_second:
            out.append(
                f"{len(self.only_first)} id(s) only in pass 1 and "
                f"{len(self.only_second)} only in pass 2 were left out"
            )
        if self.gap_days is None:
            out.append("no labeled_on dates, so the gap between passes is unknown")
        elif self.gap_days < MIN_GAP_DAYS:
            out.append(
                f"the passes are {self.gap_days} day(s) apart; at least {MIN_GAP_DAYS} "
                "keeps the second pass from repeating memory of the first"
            )
        return tuple(out)


def compare_passes(first: LabelPass, second: LabelPass) -> Agreement:
    shared = sorted(first.labels.keys() & second.labels.keys())
    if not shared:
        raise ValueError("the two passes share no ids")
    a = [first.labels[i] for i in shared]
    b = [second.labels[i] for i in shared]
    disagreements = tuple((i, x, y) for i, x, y in zip(shared, a, b, strict=True) if x != y)
    gap = (min(second.dates) - max(first.dates)).days if first.dates and second.dates else None
    return Agreement(
        kappa=cohen_kappa(a, b),
        only_first=tuple(sorted(first.labels.keys() - second.labels.keys())),
        only_second=tuple(sorted(second.labels.keys() - first.labels.keys())),
        disagreements=disagreements,
        confusion=dict(sorted(Counter((x, y) for _, x, y in disagreements).items())),
        gap_days=gap,
    )


def write_disagreements(
    path: Path, agreement: Agreement, inputs: Mapping[str, str] | None = None
) -> None:
    """A review sheet: fill in `final` for each row, then merge it into the dataset."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "input", "pass1", "pass2", "final"])
        for ex_id, x, y in agreement.disagreements:
            writer.writerow([ex_id, (inputs or {}).get(ex_id, ""), x, y, ""])


def agreement_text(agreement: Agreement) -> str:
    k = agreement.kappa
    value = "undefined (every label was the same)" if k.kappa is None else f"{k.kappa:.3f}"
    lines = [
        f"items compared: {k.n}",
        f"observed agreement: {k.observed:.1%}   chance agreement: {k.chance:.1%}",
        f"Cohen's kappa: {value} ({k.band}, Landis and Koch 1977)",
        f"disagreements: {len(agreement.disagreements)}",
    ]
    if agreement.gap_days is not None:
        lines.append(f"days between passes: {agreement.gap_days}")
    for (x, y), count in sorted(agreement.confusion.items(), key=lambda kv: -kv[1])[:10]:
        lines.append(f"  {count:>3} x  pass 1 {x!r} -> pass 2 {y!r}")
    lines += [f"warning: {w}" for w in agreement.warnings]
    return "\n".join(lines)
