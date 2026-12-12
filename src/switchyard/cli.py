"""The `switchyard` command line. Run `switchyard --help` for the list of commands."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import httpx

from switchyard.catalog import DEFAULT_CATALOG, build_providers, load_catalog
from switchyard.config import load_settings
from switchyard.data.leakage import find_leaks
from switchyard.data.load import Dataset, load_dataset
from switchyard.data.splits import SplitData
from switchyard.decide import DecisionConfig, collect, decide
from switchyard.guards import QuotaGuard
from switchyard.labels import agreement_text, compare_passes, read_pass, write_disagreements
from switchyard.policy import PolicyError, load_policy, save_policy, task_policy, with_task
from switchyard.report import ReportError, build_report, render_markdown, render_svg, report_json
from switchyard.runner import RunConfig, Runner, summaries_json, summary_table
from switchyard.stats import sample_size_noninferiority, variance
from switchyard.store import ResultRow, Store

DEFAULT_DB = Path("runs/switchyard.sqlite")
DEFAULT_POLICY = Path("config/routing_policy.json")
DEFAULT_REPORTS = Path("runs/reports")
# Mock traffic must never count against the real providers' daily quotas.
MOCK_DB = Path("runs/mock-gateway.sqlite")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="switchyard", description="Benchmark LLMs on your own data.")
    p.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a dataset split through models")
    run.add_argument("--dataset", type=Path, required=True)
    run.add_argument("--models", nargs="+", required=True)
    run.add_argument("--split", choices=["dev", "test"], default="dev")
    run.add_argument(
        "--final-report", action="store_true", help="required to touch the locked test split"
    )
    run.add_argument("--allow-test-repeat", action="store_true")
    run.add_argument("--limit", type=int)
    run.add_argument("--repeats", type=int, default=1)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--run-id", help="resume this run")
    run.add_argument("--no-cache", action="store_true")
    run.add_argument("--json", action="store_true", help="print the summary as JSON")

    leak = sub.add_parser("leakage", help="find dev/test duplicates")
    leak.add_argument("--dataset", type=Path, required=True)
    leak.add_argument("--threshold", type=float, default=0.8)
    leak.add_argument("--show", type=int, default=5)

    def analysis(name: str, help_text: str) -> argparse.ArgumentParser:
        a = sub.add_parser(name, help=help_text)
        a.add_argument("--run-id", required=True)
        a.add_argument("--dataset", type=Path, required=True)
        a.add_argument("--reference", required=True, help="the model candidates must match")
        a.add_argument("--delta", type=float, default=0.05, help="margin, e.g. 0.05 = 5 points")
        a.add_argument("--confidence", type=float, default=0.95)
        a.add_argument("--iterations", type=int, default=10_000, help="bootstrap resamples")
        return a

    rep = analysis("report", "write Markdown, JSON and SVG reports for a run")
    rep.add_argument("--out", type=Path, default=DEFAULT_REPORTS)
    dec = analysis("decide", "decide a route and write it to the routing policy")
    dec.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    dec.add_argument("--task", help="policy entry name (default: the dataset name)")
    size = analysis("sample-size", "examples needed for the margin, from a pilot run")
    size.add_argument("--power", type=float, default=0.8)

    kappa = sub.add_parser("kappa", help="agreement between two labelling passes")
    kappa.add_argument("first", type=Path)
    kappa.add_argument("second", type=Path)
    kappa.add_argument("--column", default="label")
    kappa.add_argument("--disagreements", type=Path, help="write a review sheet here")
    kappa.add_argument("--dataset", type=Path, help="add each example's text to the sheet")

    sub.add_parser("models", help="list the model catalog")
    sub.add_parser("quota", help="requests used today per provider")

    serve = sub.add_parser("serve", help="run the OpenAI-compatible gateway")
    serve.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--mock", action="store_true", help="answer from the offline mock, $0")

    reqs = sub.add_parser("requests", help="recent gateway requests")
    reqs.add_argument("--limit", type=int, default=20)
    return p


async def _run(args: argparse.Namespace) -> int:
    if args.split == "test" and not args.final_report:
        print(
            "The test split is locked. Add --final-report if this is the final report.",
            file=sys.stderr,
        )
        return 2
    settings = load_settings()
    catalog = load_catalog(args.catalog)
    config = RunConfig(
        dataset_dir=args.dataset,
        models=tuple(args.models),
        split=args.split,
        limit=args.limit,
        repeats=args.repeats,
        seed=args.seed,
        temperature=args.temperature,
        use_cache=not args.no_cache,
        allow_test_repeat=args.allow_test_repeat,
    )
    store = Store(args.db)
    count = 0

    def progress(row: ResultRow) -> None:
        nonlocal count
        count += 1
        if count % 10 == 0:
            print(f"  {count} rows saved", file=sys.stderr)

    async with httpx.AsyncClient() as client:
        providers = build_providers(catalog, settings, client, list(config.models))
        runner = Runner(catalog, providers, store, settings, on_row=progress)
        result = await runner.run(config, run_id=args.run_id)
    print(summaries_json(result) if args.json else summary_table(result))
    return 0 if result.status == "complete" else 1


def _leakage(args: argparse.Namespace, store: Store) -> int:
    splits = SplitData(load_dataset(args.dataset))
    dev = splits.dev().examples
    # Reading test inputs to compare them is not tuning; it is logged like any access.
    test = splits.test(
        purpose="final_report", store=store, config_hash="leakage-check", allow_repeat=True
    ).examples
    leaks = find_leaks(dev, test, args.threshold)
    by_id = {e.id: e for e in (*dev, *test)}
    kinds = Counter(lk.kind for lk in leaks)
    affected = len({lk.test_id for lk in leaks})
    print(
        f"dev {len(dev)}, test {len(test)}; pairs at similarity >= {args.threshold}: "
        f"{kinds['exact']} exact, {kinds['near']} near"
    )
    print(f"test examples with a dev duplicate: {affected} ({affected / max(1, len(test)):.1%})")
    for lk in sorted(leaks, key=lambda x: -x.similarity)[: args.show]:
        print(
            f"  {lk.kind:5} {lk.similarity:.2f}  {by_id[lk.dev_id].input!r}  |  "
            f"{by_id[lk.test_id].input!r}"
        )
    return 0


def _config(args: argparse.Namespace) -> DecisionConfig:
    return DecisionConfig(delta=args.delta, confidence=args.confidence, iterations=args.iterations)


def _leaked_ids(dataset: Dataset, store: Store) -> set[str]:
    splits = SplitData(dataset)
    test = splits.test(
        purpose="final_report", store=store, config_hash="leakage-check", allow_repeat=True
    ).examples
    return {lk.test_id for lk in find_leaks(splits.dev().examples, test)}


def _report(args: argparse.Namespace, store: Store) -> int:
    dataset = load_dataset(args.dataset)
    info = store.run_info(args.run_id)
    leaked = _leaked_ids(dataset, store) if info is not None and info["split"] == "test" else None
    report = build_report(store, args.run_id, dataset, args.reference, _config(args), leaked)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / args.run_id
    for suffix, text in ((".md", render_markdown(report)), (".json", report_json(report)),
                         (".svg", render_svg(report))):  # fmt: skip
        stem.with_suffix(suffix).write_text(text, encoding="utf-8")
    d = report.decision
    print(f"route {report.dataset} to {d.chosen}: {d.reason}")
    for c in d.comparisons:
        print(f"  {c.candidate:42} {c.verdict:20} diff {c.diff * 100:+.1f} points, "
              f"lower bound {c.lower * 100:+.1f}")  # fmt: skip
    print(f"wrote {stem}.md, .json and .svg")
    return 0


def _decide(args: argparse.Namespace, store: Store) -> int:
    dataset = load_dataset(args.dataset)
    info = store.run_info(args.run_id)
    if info is None:
        raise ReportError(f"no run with id {args.run_id!r}")
    rows = store.results(args.run_id)
    outcomes = collect(rows)
    if args.reference not in outcomes:
        raise ReportError(f"reference {args.reference!r} is not in run {args.run_id}")
    decision = decide(outcomes, args.reference, _config(args))
    catalog = load_catalog(args.catalog)
    prices: dict[str, str | None] = {}
    for m in outcomes:
        checked = catalog.models[m].prices_checked if m in catalog.models else None
        prices[m] = None if checked is None else checked.isoformat()
    entry = task_policy(
        decision,
        task=args.task or dataset.manifest.name,
        run_id=args.run_id,
        split=info["split"],
        run_status=info["status"],
        dataset_sha256=dataset.sha256,
        run_dataset_sha256=json.loads(info["config_json"]).get("dataset_sha256"),
        prices_checked=prices,
    )
    save_policy(with_task(load_policy(args.policy), entry), args.policy)
    print(f"{entry.task}: route to {entry.chosen_model} ({entry.status})")
    print(f"  {entry.reason}")
    for reason in entry.status_reasons:
        print(f"  provisional because {reason}")
    print(f"wrote {args.policy}")
    return 0


def _sample_size(args: argparse.Namespace, store: Store) -> int:
    rows = store.results(args.run_id)
    outcomes = collect(rows)
    if args.reference not in outcomes:
        raise ReportError(f"reference {args.reference!r} is not in run {args.run_id}")
    cfg = _config(args)
    ref = outcomes[args.reference]
    print(
        f"margin {cfg.delta * 100:.1f} points, one-sided {cfg.confidence:.0%}, "
        f"power {args.power:.0%}; pilot run {args.run_id}"
    )
    for name, cand in outcomes.items():
        if name == args.reference:
            continue
        ids = sorted(ref.by_example.keys() & cand.by_example.keys())
        if len(ids) < 2:
            print(f"  {name}: too few shared examples in the pilot")
            continue
        d = [
            sum(cand.by_example[i].values()) / len(cand.by_example[i])
            - sum(ref.by_example[i].values()) / len(ref.by_example[i])
            for i in ids
        ]
        var = variance(d)
        observed = sum(d) / len(d)
        if_equal = sample_size_noninferiority(var, cfg.delta, alpha=cfg.alpha, power=args.power)
        line = (
            f"  {name}: pilot n {len(ids)}, observed diff {observed * 100:+.1f} points, "
            f"variance {var:.4f}; needs {if_equal} examples if truly equal"
        )
        if observed > -cfg.delta:
            at_observed = sample_size_noninferiority(
                var, cfg.delta, true_diff=observed, alpha=cfg.alpha, power=args.power
            )
            line += f", {at_observed} if the observed difference is the truth"
        else:
            line += "; at the observed difference it would not pass at any size"
        print(line)
    print("Assumes the pilot's disagreement pattern holds; a pilot of under ~100 is a rough guide.")
    return 0


def _kappa(args: argparse.Namespace) -> int:
    agreement = compare_passes(
        read_pass(args.first, args.column), read_pass(args.second, args.column)
    )
    print(agreement_text(agreement))
    if args.disagreements:
        inputs = (
            {e.id: e.input for e in load_dataset(args.dataset).examples} if args.dataset else None
        )
        write_disagreements(args.disagreements, agreement, inputs)
        print(f"wrote {len(agreement.disagreements)} row(s) to {args.disagreements}")
    return 0


def _models(args: argparse.Namespace) -> int:
    catalog = load_catalog(args.catalog)
    for m in catalog.models.values():
        price = (
            f"${m.input_usd_per_mtok}/${m.output_usd_per_mtok} per Mtok "
            f"(checked {m.prices_checked})"
            if m.has_prices
            else "price unknown"
        )
        print(f"{m.name:42} {'free' if m.free else 'PAID':5} {price}")
        if m.price_source:
            print(f"{'':42} source: {m.price_source}")
    return 0


def _quota(args: argparse.Namespace, store: Store) -> int:
    catalog = load_catalog(args.catalog)
    guard = QuotaGuard(store, catalog)
    for name, cfg in catalog.providers.items():
        limit = cfg.requests_per_day or "no limit"
        print(
            f"{name:12} {guard.used(name):>5} / {limit} requests on {guard.day(name)} "
            f"({cfg.quota_timezone} day)"
        )
    return 0


def _serve(args: argparse.Namespace) -> int:
    from switchyard.gateway.server import UnsafeBind, serve

    try:
        asyncio.run(
            serve(
                catalog=load_catalog(args.catalog),
                settings=load_settings(),
                db=MOCK_DB if args.mock and args.db == DEFAULT_DB else args.db,
                policy_path=args.policy,
                host=args.host,
                port=args.port,
                mock=args.mock,
            )
        )
    except (UnsafeBind, PolicyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _requests(args: argparse.Namespace, store: Store) -> int:
    rows = store.recent_requests(args.limit)
    if not rows:
        print("no gateway requests logged yet")
        return 0
    print(f"{'time (UTC)':<26} {'asked for':<28} {'served by':<30} {'status':>6} {'ms':>7}  tried")
    for r in rows:
        tried = " > ".join(f"{t['model']}:{t['result']}" for t in json.loads(r["tried_json"]))
        print(
            f"{r['created_at']:<26} {r['requested_model'][:28]:<28} "
            f"{(r['served_model'] or '-')[:30]:<30} {r['status_code']:>6} "
            f"{r['latency_ms']:>7.0f}  {tried or '-'}"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "run":
        return asyncio.run(_run(args))
    if args.command == "serve":
        return _serve(args)
    if args.command == "models":
        return _models(args)
    if args.command == "kappa":
        return _kappa(args)
    store = Store(args.db)
    handlers = {
        "leakage": _leakage,
        "quota": _quota,
        "report": _report,
        "decide": _decide,
        "sample-size": _sample_size,
        "requests": _requests,
    }
    try:
        return handlers[args.command](args, store)
    except ReportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        store.close()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
