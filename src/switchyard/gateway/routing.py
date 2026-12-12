"""Turn the `model` a client asked for into an ordered list of catalog models to try."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from switchyard.catalog import Catalog
from switchyard.policy import PolicyError, RoutingPolicy, TaskPolicy, load_policy

TASK_PREFIX = "task:"
log = logging.getLogger("switchyard.gateway")


class RouteError(LookupError):
    """No route for this model name. `code` follows OpenAI's error codes."""

    def __init__(self, message: str, code: str, status: int) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


@dataclass(frozen=True)
class Route:
    requested: str
    task: str | None  # None when a catalog model was named directly
    models: tuple[str, ...]  # in the order to try them
    policy_status: str | None  # "final", "provisional", or None for a direct model


def model_order(entry: TaskPolicy) -> tuple[str, ...]:
    """The chosen model, then the fallbacks, each once."""
    return tuple(dict.fromkeys((entry.chosen_model, *entry.fallbacks)))


def check_against_catalog(policy: RoutingPolicy, catalog: Catalog) -> None:
    for name, entry in policy.tasks.items():
        unknown = [m for m in model_order(entry) if m not in catalog.models]
        if unknown:
            raise PolicyError(f"task {name!r} names models not in the catalog: {unknown}")


class PolicyStore:
    """Holds the current routing policy and reloads it when the file changes.

    A file that fails to load is not applied: the last good policy keeps serving
    and `last_error` says what went wrong.
    """

    def __init__(self, path: Path, catalog: Catalog) -> None:
        self.path = path
        self.catalog = catalog
        self.last_error: str | None = None
        self._stamp: tuple[int, int] | None = None
        self.policy = RoutingPolicy()
        self.refresh(strict=True)

    def _file_stamp(self) -> tuple[int, int] | None:
        try:
            stat = os.stat(self.path)
        except FileNotFoundError:
            return None
        return (stat.st_mtime_ns, stat.st_size)

    def refresh(self, *, strict: bool = False) -> None:
        """Reload if the file changed. At startup (strict) a bad file raises instead."""
        stamp = self._file_stamp()
        if stamp == self._stamp:
            return
        try:
            policy = load_policy(self.path)
            check_against_catalog(policy, self.catalog)
        except (PolicyError, OSError) as exc:
            if strict:
                raise
            self.last_error = str(exc)
            self._stamp = stamp  # do not retry the same broken file on every request
            log.error("routing policy not reloaded, keeping the previous one: %s", exc)
            return
        self.policy = policy
        self._stamp = stamp
        self.last_error = None
        log.info("routing policy loaded: %d task(s)", len(policy.tasks))

    def route(self, requested: str, *, require_final: bool) -> Route:
        self.refresh()
        if requested.startswith(TASK_PREFIX):
            task = requested[len(TASK_PREFIX) :]
            entry = self.policy.tasks.get(task)
            if entry is None:
                known = ", ".join(TASK_PREFIX + t for t in sorted(self.policy.tasks)) or "none"
                raise RouteError(
                    f"no routing policy for task {task!r}; known: {known}", "model_not_found", 404
                )
            if require_final and entry.status != "final":
                raise RouteError(
                    f"task {task!r} only has a provisional decision and "
                    "GATEWAY_REQUIRE_FINAL is true",
                    "policy_not_final",
                    409,
                )
            return Route(requested, task, model_order(entry), entry.status)
        if requested in self.catalog.models:
            return Route(requested, None, (requested,), None)
        raise RouteError(
            f"unknown model {requested!r}: use 'task:<name>' or a catalog model name",
            "model_not_found",
            404,
        )

    def model_names(self) -> list[str]:
        """Everything a client may put in `model`: tasks first, then catalog models."""
        self.refresh()
        return [TASK_PREFIX + t for t in sorted(self.policy.tasks)] + sorted(self.catalog.models)
