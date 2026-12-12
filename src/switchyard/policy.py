"""The routing policy file: what the harness decided, and the evidence behind it.

The gateway (phase 3) reads this file. A task's policy is "final" only when it
came from a complete run on the locked test split, on data whose hash matches
the hash the run recorded. Anything else is "provisional", with reasons.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from switchyard import __version__
from switchyard.decide import Decision

SCHEMA_VERSION = 1


class Evidence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate: str
    verdict: Literal["pass", "fail", "not_enough_evidence"]
    n_examples: int
    repeats: int
    reference_accuracy: float
    candidate_accuracy: float
    diff: float
    lower: float
    upper: float
    p_noninferior: float
    p_adjusted: float | None
    mcnemar_p: float | None
    mean_list_usd: float | None
    reasons: tuple[str, ...]


class TaskPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task: str
    status: Literal["final", "provisional"]
    status_reasons: tuple[str, ...]
    chosen_model: str
    reference_model: str
    fallbacks: tuple[str, ...]
    reason: str
    delta: float
    confidence: float
    run_id: str
    split: str
    dataset_sha256: str
    prices_checked: dict[str, str | None]
    decided_at: str
    evidence: tuple[Evidence, ...]


class RoutingPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = SCHEMA_VERSION
    generated_by: str = f"switchyard {__version__}"
    tasks: dict[str, TaskPolicy] = Field(default_factory=dict)


def task_policy(
    decision: Decision,
    *,
    task: str,
    run_id: str,
    split: str,
    run_status: str,
    dataset_sha256: str,
    run_dataset_sha256: str | None,
    prices_checked: dict[str, str | None],
    now: dt.datetime | None = None,
) -> TaskPolicy:
    reasons: list[str] = []
    if split != "test":
        reasons.append(f"decided on the {split} split; only a test-split run is final")
    if run_status != "complete":
        reasons.append(f"the run is {run_status}")
    if run_dataset_sha256 is None:
        reasons.append("the run did not record which data it used")
    elif run_dataset_sha256 != dataset_sha256:
        reasons.append("the dataset has changed since the run")
    evidence = tuple(
        Evidence(
            candidate=c.candidate,
            verdict=c.verdict,
            n_examples=c.n,
            repeats=c.repeats,
            reference_accuracy=c.reference_accuracy,
            candidate_accuracy=c.candidate_accuracy,
            diff=c.diff,
            lower=c.lower,
            upper=c.upper,
            p_noninferior=c.p_noninferior,
            p_adjusted=c.p_adjusted,
            mcnemar_p=None if c.mcnemar is None else c.mcnemar.p_value,
            mean_list_usd=decision.costs.get(c.candidate),
            reasons=c.reasons,
        )
        for c in decision.comparisons
    )
    stamp = (now or dt.datetime.now(dt.UTC)).isoformat(timespec="seconds")
    return TaskPolicy(
        task=task,
        status="provisional" if reasons else "final",
        status_reasons=tuple(reasons),
        chosen_model=decision.chosen,
        reference_model=decision.reference,
        fallbacks=decision.fallbacks,
        reason=decision.reason,
        delta=decision.config.delta,
        confidence=decision.config.confidence,
        run_id=run_id,
        split=split,
        dataset_sha256=dataset_sha256,
        prices_checked=dict(sorted(prices_checked.items())),
        decided_at=stamp,
        evidence=evidence,
    )


class PolicyError(ValueError):
    """The policy file is missing, unreadable, or from an unknown schema version."""


def load_policy(path: Path) -> RoutingPolicy:
    if not path.exists():
        return RoutingPolicy()
    try:
        data = json.loads(path.read_text("utf-8"))
    except json.JSONDecodeError as exc:
        raise PolicyError(f"{path}: not valid JSON ({exc.msg})") from exc
    if not isinstance(data, dict):
        raise PolicyError(f"{path}: expected a JSON object")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise PolicyError(
            f"{path}: schema version {data.get('schema_version')!r}, expected {SCHEMA_VERSION}"
        )
    try:
        return RoutingPolicy.model_validate(data)
    except ValidationError as exc:
        raise PolicyError(f"{path}: {exc.error_count()} invalid field(s): {exc}") from exc


def with_task(policy: RoutingPolicy, entry: TaskPolicy) -> RoutingPolicy:
    tasks = {**policy.tasks, entry.task: entry}
    return RoutingPolicy(tasks=dict(sorted(tasks.items())))


def render_policy(policy: RoutingPolicy) -> str:
    return json.dumps(policy.model_dump(mode="json"), indent=2) + "\n"


def save_policy(policy: RoutingPolicy, path: Path) -> None:
    """Write atomically: a crash never leaves the gateway a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(render_policy(policy))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
