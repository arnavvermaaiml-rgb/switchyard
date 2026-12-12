"""Small builders shared by the decision, policy and report tests."""

from __future__ import annotations

from collections.abc import Sequence

from switchyard.decide import Outcomes
from switchyard.store import ResultRow, Store

N = 120  # examples in the toy report dataset


def outcomes(
    model: str,
    correct: Sequence[Sequence[bool]],
    cost: float | None = 1.0,
    errors: Sequence[int] = (),
) -> Outcomes:
    """correct[i] is per-repeat results for example i;
    `errors` lists examples whose calls failed."""
    by_example = {f"e{i:03d}": dict(enumerate(reps)) for i, reps in enumerate(correct)}
    errored = {
        f"e{i:03d}": {rep: i in errors for rep in range(len(reps))}
        for i, reps in enumerate(correct)
    }
    return Outcomes(model, by_example, errored, cost)


def flat(values: Sequence[bool]) -> list[list[bool]]:
    return [[v] for v in values]


def pattern(n: int, wrong: int, right_where_ref_wrong: int = 0) -> tuple[list[bool], list[bool]]:
    """Candidate wrong on `wrong` examples the reference got right, and right on
    `right_where_ref_wrong` examples the reference got wrong."""
    r = right_where_ref_wrong
    ref = [True] * wrong + [False] * r + [True] * (n - wrong - r)
    cand = [False] * wrong + [True] * r + [True] * (n - wrong - r)
    return ref, cand


def result(model: str, i: int, rep: int, correct: bool, usd: float | None) -> ResultRow:
    return ResultRow(
        run_id="run-x",
        example_id=f"e{i:02d}",
        model=model,
        repeat=rep,
        output="a" if correct else "b",
        parsed="a" if correct else "b",
        score=float(correct),
        correct=correct,
        error=None,
        attempts=1,
        input_tokens=20,
        output_tokens=2,
        usage_estimated=False,
        list_usd=usd,
        billed_usd=0.0,
        latency_ms=100.0 + i + 7 * rep,
        finish_reason="stop",
        cached=False,
    )


def fill(store: Store, sha: str | None, split: str = "test") -> None:
    config: dict[str, object] = {"dataset": "toy", "repeats": 2}
    if sha is not None:
        config["dataset_sha256"] = sha
    store.start_run("run-x", "toy", split, config)
    store.finish_run("run-x", "complete")
    store.conn.execute("UPDATE runs SET created_at = '2026-12-12T09:00:00+00:00'")
    for rep in range(2):
        for i in range(N):
            store.save_result(result("ref", i, rep, i not in (1, 2), 0.0020))
            # cheap is wrong on example 5, and on 3 and 4 in the second repeat only
            cheap_ok = not (i == 5 or (i in (3, 4) and rep == 1))
            store.save_result(result("cheap", i, rep, cheap_ok, 0.0004))
            store.save_result(result("bad", i, rep, i % 2 == 0, 0.0001))
            store.save_result(result("pricey", i, rep, i != 1, None))
