"""Dev/test splits and the lock on the test set.

Tuning code takes a DevSet. The only way to get a TestSet is
SplitData.test(purpose="final_report", ...), which logs the access and refuses
a repeat look at the same configuration unless explicitly allowed.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal

from switchyard.data.load import Dataset
from switchyard.data.schema import Example, Split
from switchyard.providers.mock import unit_draw
from switchyard.store import Store


class TestSetAccessError(RuntimeError):
    """Raised when the test set is requested for anything but the final report."""

    __test__ = False  # not a pytest test class


def assign_split(dataset_name: str, example: Example, test_fraction: float) -> Split:
    """The example's own split if it has one, otherwise a stable hash of its id."""
    if example.split is not None:
        return example.split
    return "test" if unit_draw("split", dataset_name, example.id) < test_fraction else "dev"


@dataclass(frozen=True)
class DevSet:
    name: str
    examples: tuple[Example, ...]


@dataclass(frozen=True)
class TestSet:
    __test__ = False  # not a pytest test class

    name: str
    examples: tuple[Example, ...]


class SplitData:
    def __init__(self, dataset: Dataset) -> None:
        m = dataset.manifest
        self.name = m.name
        self._dev: list[Example] = []
        self._test: list[Example] = []
        for ex in dataset.examples:
            (
                self._test if assign_split(m.name, ex, m.test_fraction) == "test" else self._dev
            ).append(ex)

    def dev(self) -> DevSet:
        return DevSet(self.name, tuple(self._dev))

    def test(
        self,
        *,
        purpose: Literal["final_report"],
        store: Store,
        config_hash: str,
        allow_repeat: bool = False,
    ) -> TestSet:
        if purpose != "final_report":
            raise TestSetAccessError(
                f"the {self.name} test set is only for final reports, not {purpose!r}"
            )
        previous = store.test_access_count(self.name, config_hash)
        if previous and not allow_repeat:
            raise TestSetAccessError(
                f"the {self.name} test set was already used {previous} time(s) with this "
                "configuration. Looking again after changes is tuning on the test set. "
                "Pass allow_repeat=True only to re-run the identical report."
            )
        store.log_test_access(self.name, config_hash, purpose)
        return TestSet(self.name, tuple(self._test))

    def sizes(self) -> dict[str, int]:
        return {"dev": len(self._dev), "test": len(self._test)}

    def label_balance(self) -> dict[str, Counter[str]]:
        """Per-split label counts, to check a hash split did not skew the labels."""
        return {
            split: Counter(str(e.gold) for e in examples)
            for split, examples in (("dev", self._dev), ("test", self._test))
        }
