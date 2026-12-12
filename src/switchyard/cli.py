"""Command line: `switchyard run | leakage | models | quota`."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import httpx

from switchyard.catalog import DEFAULT_CATALOG, build_providers, load_catalog
from switchyard.config import load_settings
from switchyard.data.leakage import find_leaks
from switchyard.data.load import load_dataset
from switchyard.data.splits import SplitData
from switchyard.guards import QuotaGuard
from switchyard.runner import RunConfig, Runner, summaries_json, summary_table
from switchyard.store import ResultRow, Store

DEFAULT_DB = Path("runs/switchyard.sqlite")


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

    sub.add_parser("models", help="list the model catalog")
    sub.add_parser("quota", help="requests used today per provider")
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


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "run":
        return asyncio.run(_run(args))
    if args.command == "models":
        return _models(args)
    store = Store(args.db)
    try:
        return _leakage(args, store) if args.command == "leakage" else _quota(args, store)
    finally:
        store.close()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
