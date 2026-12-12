"""Reports for one run: Markdown for people, JSON for tools, SVG for the Pareto plot.

Every number in a report comes from stored result rows. Nothing is estimated
or filled in; a value that cannot be computed is shown as "unknown" or "-".
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from html import escape

from switchyard.data.load import Dataset
from switchyard.decide import (
    Comparison,
    Decision,
    DecisionConfig,
    Outcomes,
    collect,
    compare_slices,
    decide,
)
from switchyard.runner import ModelSummary, summarize_rows
from switchyard.stats import bootstrap_mean
from switchyard.store import Store


class ReportError(ValueError):
    """The run cannot be reported as asked."""


@dataclass(frozen=True)
class ModelStats:
    model: str
    examples: int
    accuracy: float  # mean over examples of the mean over repeats
    ci_low: float
    ci_high: float
    mean_list_usd: float | None
    summary: ModelSummary
    repeat_accuracy: tuple[float, ...]
    repeat_sd: float | None  # spread of accuracy between repeats
    flip_rate: float | None  # share of examples whose correctness changed between repeats


@dataclass(frozen=True)
class RunReport:
    run_id: str
    dataset: str
    split: str
    run_status: str
    created_at: str
    dataset_sha256: str
    run_dataset_sha256: str | None
    models: tuple[ModelStats, ...]
    decision: Decision
    slices: Mapping[str, list[Comparison]]
    slice_sizes: Mapping[str, int]
    leaked: int | None  # test examples with a dev near-duplicate; None if not checked
    leak_free: Decision | None
    pareto: tuple[str, ...]  # models on the quality/cost frontier, cheapest first


def restrict(outcomes: Mapping[str, Outcomes], keep: Collection[str]) -> dict[str, Outcomes]:
    keep = set(keep)
    return {
        m: Outcomes(
            o.model,
            {i: r for i, r in o.by_example.items() if i in keep},
            {i: r for i, r in o.errored.items() if i in keep},
            o.mean_list_usd,
        )
        for m, o in outcomes.items()
    }


def model_stats(outcomes: Outcomes, summary: ModelSummary, config: DecisionConfig) -> ModelStats:
    per_example = [sum(r.values()) / len(r) for r in outcomes.by_example.values()]
    boot = bootstrap_mean(per_example, iterations=config.iterations, seed=config.seed)
    two_sided = 1 - (1 - config.confidence) / 2
    repeats = sorted({rep for r in outcomes.by_example.values() for rep in r})
    repeat_accuracy = tuple(
        sum(r[rep] for r in outcomes.by_example.values() if rep in r)
        / sum(1 for r in outcomes.by_example.values() if rep in r)
        for rep in repeats
    )
    multi = [r for r in outcomes.by_example.values() if len(r) > 1]
    return ModelStats(
        model=outcomes.model,
        examples=len(per_example),
        accuracy=boot.diff,
        ci_low=boot.lower(two_sided),
        ci_high=boot.upper(two_sided),
        mean_list_usd=outcomes.mean_list_usd,
        summary=summary,
        repeat_accuracy=repeat_accuracy,
        repeat_sd=statistics.stdev(repeat_accuracy) if len(repeat_accuracy) > 1 else None,
        flip_rate=(
            sum(1 for r in multi if len(set(r.values())) > 1) / len(multi) if multi else None
        ),
    )


def pareto_front(points: Mapping[str, tuple[float | None, float]]) -> tuple[str, ...]:
    """Models no other model beats on both cost (lower) and accuracy (higher).

    points maps model -> (cost, accuracy). Unknown costs are left out.
    """
    known = {m: (c, a) for m, (c, a) in points.items() if c is not None}
    front = [
        m
        for m, (c, a) in known.items()
        if not any(
            (c2 <= c and a2 >= a) and (c2 < c or a2 > a)
            for m2, (c2, a2) in known.items()
            if m2 != m
        )
    ]
    return tuple(sorted(front, key=lambda m: (known[m][0], m)))


def build_report(
    store: Store,
    run_id: str,
    dataset: Dataset,
    reference: str,
    config: DecisionConfig,
    leaked_ids: Collection[str] | None = None,
) -> RunReport:
    info = store.run_info(run_id)
    if info is None:
        raise ReportError(f"no run with id {run_id!r}")
    if info["dataset"] != dataset.manifest.name:
        raise ReportError(
            f"run {run_id} used dataset {info['dataset']!r}, not {dataset.manifest.name!r}"
        )
    rows = store.results(run_id)
    if not rows:
        raise ReportError(f"run {run_id} has no results")
    run_config = json.loads(info["config_json"])
    outcomes = collect(rows)
    if reference not in outcomes:
        raise ReportError(
            f"reference {reference!r} is not in run {run_id}; models: {', '.join(outcomes)}"
        )
    summaries = {s.model: s for s in summarize_rows(rows)}
    stats = tuple(model_stats(outcomes[m], summaries[m], config) for m in sorted(outcomes))
    decision = decide(outcomes, reference, config)

    run_ids = set().union(*(o.by_example for o in outcomes.values()))
    slice_ids: dict[str, set[str]] = {}
    for ex in dataset.examples:
        if ex.id in run_ids:
            origin = () if ex.written_by is None else (f"written_by:{ex.written_by}",)
            for name in (*ex.slices, *origin):
                slice_ids.setdefault(name, set()).add(ex.id)
    slices = compare_slices(outcomes, reference, slice_ids, config)

    leaked = leak_free = None
    if leaked_ids is not None:
        hit = run_ids & set(leaked_ids)
        leaked = len(hit)
        leak_free = decide(restrict(outcomes, run_ids - hit), reference, config)

    return RunReport(
        run_id=run_id,
        dataset=dataset.manifest.name,
        split=info["split"],
        run_status=info["status"],
        created_at=info["created_at"],
        dataset_sha256=dataset.sha256,
        run_dataset_sha256=run_config.get("dataset_sha256"),
        models=stats,
        decision=decision,
        slices=slices,
        slice_sizes={k: len(v) for k, v in sorted(slice_ids.items())},
        leaked=leaked,
        leak_free=leak_free,
        pareto=pareto_front({s.model: (s.mean_list_usd, s.accuracy) for s in stats}),
    )


# ---- formatting helpers ----


def _pct(x: float | None, signed: bool = False) -> str:
    if x is None:
        return "-"
    return f"{x * 100:+.1f}" if signed else f"{x * 100:.1f}%"


def _usd(x: float | None) -> str:
    return "unknown" if x is None else f"${x:.6f}"


def _ms(x: float | None) -> str:
    return "-" if x is None else f"{x:.0f}"


def _p(x: float | None) -> str:
    if x is None:
        return "-"
    return "<0.0001" if x < 0.0001 else f"{x:.4f}"


VERDICT_TEXT = {"pass": "pass", "fail": "fail", "not_enough_evidence": "not enough evidence"}


def _decision_table(decision: Decision) -> list[str]:
    lines = [
        "| Candidate | n | Reference acc. | Candidate acc. | Difference (points) "
        "| One-sided 95% bounds | p (Holm) | McNemar p | Verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in decision.comparisons:
        lines.append(
            f"| {c.candidate} | {c.n} | {_pct(c.reference_accuracy)} | "
            f"{_pct(c.candidate_accuracy)} | {_pct(c.diff, True)} | "
            f"{_pct(c.lower, True)} to {_pct(c.upper, True)} | {_p(c.p_adjusted)} | "
            f"{_p(None if c.mcnemar is None else c.mcnemar.p_value)} | "
            f"{VERDICT_TEXT[c.verdict]} |"
        )
    notes = [f"- {c.candidate}: {r}" for c in decision.comparisons for r in c.reasons]
    return lines + (["", *notes] if notes else [])


def render_markdown(report: RunReport) -> str:
    d = report.decision
    cfg = d.config
    hash_note = (
        "matches the run"
        if report.run_dataset_sha256 == report.dataset_sha256
        else "not recorded by the run"
        if report.run_dataset_sha256 is None
        else "DIFFERS from the data the run used"
    )
    out = [
        f"# Run report: {report.run_id}",
        "",
        f"- Dataset: `{report.dataset}`, split `{report.split}`, run status `{report.run_status}`,"
        f" started {report.created_at}",
        f"- Dataset SHA-256: `{report.dataset_sha256[:16]}` ({hash_note})",
        f"- Reference model: `{d.reference}`. Margin delta: {cfg.delta * 100:.1f} points. "
        f"Confidence: {cfg.confidence:.0%} one-sided. Bootstrap: {cfg.iterations} resamples, "
        f"seed {cfg.seed}.",
        "",
        "## Decision",
        "",
        f"**Route to `{d.chosen}`.** Reason: {d.reason}.",
        "",
        "Fallbacks, in order: " + (", ".join(f"`{m}`" for m in d.fallbacks) or "none") + ".",
        "",
        *_decision_table(d),
        "",
        "## Models",
        "",
        "| Model | Examples | Accuracy (95% CI) | Calls | Errors | Mean list $/call "
        "| List $/correct | Billed | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in report.models:
        out.append(
            f"| {s.model} | {s.examples} | {_pct(s.accuracy)} "
            f"({_pct(s.ci_low)} to {_pct(s.ci_high)}) | {s.summary.rows} | {s.summary.errors} | "
            f"{_usd(s.mean_list_usd)} | {_usd(s.summary.cost_per_correct_usd)} | "
            f"{_usd(s.summary.billed_usd)} | {_ms(s.summary.p50_ms)} | {_ms(s.summary.p95_ms)} |"
        )
    out += [
        "",
        "Latency percentiles leave out cached answers. List cost uses the catalog prices; "
        "billed cost is what was charged, which is $0 on free tiers.",
        "",
        "## Run-to-run variation",
        "",
    ]
    if all(s.repeat_sd is None for s in report.models):
        out.append("One repeat only, so run-to-run variation was not measured.")
    else:
        out += [
            "| Model | Accuracy by repeat | Spread (SD, points) | Flip rate |",
            "|---|---|---|---|",
        ]
        for s in report.models:
            by_rep = ", ".join(_pct(a) for a in s.repeat_accuracy)
            spread = "-" if s.repeat_sd is None else f"{s.repeat_sd * 100:.2f}"
            out.append(f"| {s.model} | {by_rep} | {spread} | {_pct(s.flip_rate)} |")
        out += [
            "",
            "Flip rate is the share of examples whose correctness changed between repeats. "
            "The decision averages repeats per example before resampling, so this variation "
            "is already inside its intervals.",
        ]
    out += ["", "## Slices", ""]
    if not report.slices:
        out.append("No examples in this run are tagged with slices.")
    for name, comparisons in report.slices.items():
        out += [f"### {name} ({report.slice_sizes[name]} examples)", ""]
        out += _decision_table(_as_decision(d, comparisons))
        out.append("")
    out.append(
        "Slice verdicts are descriptive: they use no multiple-testing correction "
        "and do not change the routing decision."
    )
    if report.leaked is not None and report.leak_free is not None:
        lf = report.leak_free
        out += [
            "",
            "## Without leaked examples",
            "",
            f"{report.leaked} example(s) in this run have a near-duplicate in the dev split. "
            f"Leaving them out, the decision is: route to `{lf.chosen}`.",
            "",
            *_decision_table(lf),
        ]
    out += [
        "",
        "## Quality versus cost",
        "",
        "On the Pareto frontier (no other model is both cheaper and more accurate): "
        + (", ".join(f"`{m}`" for m in report.pareto) or "none with known cost")
        + ".",
        "",
    ]
    return "\n".join(out)


def _as_decision(base: Decision, comparisons: list[Comparison]) -> Decision:
    return Decision(base.reference, base.reference, (), "", tuple(comparisons), {}, base.config)


def report_json(report: RunReport) -> str:
    def comparisons(cs: Sequence[Comparison]) -> list[dict[str, object]]:
        return [asdict(c) for c in cs]

    def decision(d: Decision) -> dict[str, object]:
        return {
            "reference": d.reference,
            "chosen": d.chosen,
            "fallbacks": list(d.fallbacks),
            "reason": d.reason,
            "config": asdict(d.config),
            "comparisons": comparisons(d.comparisons),
        }

    data = {
        "run_id": report.run_id,
        "dataset": report.dataset,
        "split": report.split,
        "run_status": report.run_status,
        "created_at": report.created_at,
        "dataset_sha256": report.dataset_sha256,
        "run_dataset_sha256": report.run_dataset_sha256,
        "decision": decision(report.decision),
        "models": [asdict(m) for m in report.models],
        "slices": {k: comparisons(v) for k, v in report.slices.items()},
        "slice_sizes": dict(report.slice_sizes),
        "leaked": report.leaked,
        "leak_free": None if report.leak_free is None else decision(report.leak_free),
        "pareto": list(report.pareto),
    }
    return json.dumps(data, indent=2) + "\n"


def render_svg(report: RunReport) -> str:
    """Accuracy against mean list cost per call, log cost axis, frontier joined."""
    width, height = 720, 420
    left, right, top, bottom = 70, 220, 30, 60
    pw, ph = width - left - right, height - top - bottom
    pts = [(s.model, s.mean_list_usd, s.accuracy) for s in report.models]
    known = [(m, c, a) for m, c, a in pts if c is not None and c > 0]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="12">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        f'<text x="{left}" y="18" font-size="14">Accuracy vs list cost per call: '
        f"{escape(report.run_id)}</text>",
    ]
    if not known:
        parts.append(f'<text x="{left}" y="{top + ph / 2}">No model has a known cost.</text>')
        return "\n".join([*parts, "</svg>"]) + "\n"

    lo = math.floor(math.log10(min(c for _, c, _ in known)))
    hi = math.ceil(math.log10(max(c for _, c, _ in known)))
    if hi == lo:
        hi = lo + 1

    def x(cost: float) -> float:
        return left + (math.log10(cost) - lo) / (hi - lo) * pw

    def y(acc: float) -> float:
        return top + (1 - acc) * ph

    axis = "#444"
    parts.append(
        f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="{axis}"/>'
    )
    for tick in range(0, 11, 2):
        acc = tick / 10
        parts.append(
            f'<line x1="{left}" y1="{y(acc):.1f}" x2="{left + pw}" y2="{y(acc):.1f}" '
            f'stroke="#ddd"/><text x="{left - 8}" y="{y(acc) + 4:.1f}" '
            f'text-anchor="end">{tick * 10}%</text>'
        )
    for power in range(lo, hi + 1):
        px = x(10.0**power)
        parts.append(
            f'<line x1="{px:.1f}" y1="{top}" x2="{px:.1f}" y2="{top + ph}" stroke="#ddd"/>'
            f'<text x="{px:.1f}" y="{top + ph + 18}" text-anchor="middle">1e{power}</text>'
        )
    parts.append(
        f'<text x="{left + pw / 2}" y="{height - 15}" text-anchor="middle">'
        "mean list cost per call, US$ (log scale)</text>"
        f'<text x="18" y="{top + ph / 2}" text-anchor="middle" '
        f'transform="rotate(-90 18 {top + ph / 2})">accuracy</text>'
    )
    front = [p for p in sorted(known, key=lambda p: p[1]) if p[0] in report.pareto]
    if len(front) > 1:
        path = " ".join(f"{x(c):.1f},{y(a):.1f}" for _, c, a in front)
        parts.append(
            f'<polyline points="{path}" fill="none" stroke="#1f6feb" stroke-width="2" '
            'stroke-dasharray="5 4"/>'
        )
    for i, (m, c, a) in enumerate(sorted(known, key=lambda p: (p[1], p[0]))):
        on_front = m in report.pareto
        colour = "#1f6feb" if on_front else "#888"
        parts.append(f'<circle cx="{x(c):.1f}" cy="{y(a):.1f}" r="5" fill="{colour}"/>')
        ly = top + 16 + i * 18
        parts.append(
            f'<circle cx="{left + pw + 16}" cy="{ly - 4}" r="4" fill="{colour}"/>'
            f'<text x="{left + pw + 26}" y="{ly}">{escape(m)} ({a * 100:.1f}%)</text>'
        )
    unknown = [m for m, c, _ in pts if c is None or c <= 0]
    if unknown:
        parts.append(
            f'<text x="{left}" y="{height - 2}" font-size="10">Not plotted (cost unknown): '
            f"{escape(', '.join(unknown))}</text>"
        )
    return "\n".join([*parts, "</svg>"]) + "\n"
