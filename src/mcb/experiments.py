from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import click

from . import datasets as _datasets
from .io import PROJECT
from .runs.engine import FAILURES, run_slice
from .runs.reindex import reindex as _reindex
from .tasks.catalog import CATALOG
from .tasks.folds import REGIMES
from .transformations import load_pipeline

SIZES = {"20k": 20_000, "200k": 200_000, "700k": 700_000}

DATASETS_BY_SIZE = {
    "20k": ["ais_20k", "de_lijn_20k", "de_lijn_doors_20k"],
    "200k": ["ais_200k", "de_lijn_200k"],
    "700k": ["ais_700k"],   # scaling point only (analysis/scaling.py), not in the main figures
}

# The paper's methods. The single-pass variants (`*_1pass`), `naive` and the
# causal `kalman_filter` stay available through `mcb run --methods` but are not
# part of the paper sweep. TabPFN 2.5 also runs at 200k: its training context
# is a random 45k-row subsample (models/tabpfn.py TRAIN_CAP_BY_VERSION).
TIERS = {
    "fast": {
        "methods": ["xgboost", "kalman", "map_match"],
        "workers": {"20k": 6, "200k": 4, "700k": 1},
    },
    "tabpfn": {
        "methods": ["tabpfn_v2_5", "tabpfn_v3"],
        # Run only when named with --methods.
        "optional": ["tabpfn_v3_5"],
        "workers": {"20k": 1, "200k": 1, "700k": 1},
    },
    "random_forest": {
        "methods": ["random_forest"],
        "workers": {"20k": 2, "200k": 1, "700k": 1},
    },
    "baran": {
        "methods": ["baran"],
        "workers": {"20k": 1, "200k": 1, "700k": 1},
    },
}

TIER_ORDER = ["fast", "tabpfn", "random_forest", "baran"]

_PIPELINE_BY_PREFIX = [("de_lijn_doors", "de_lijn_doors.yaml"),
                       ("de_lijn", "de_lijn.yaml"),
                       ("ais", "ais.yaml")]


def csv_list(value: str | None) -> list[str]:
    if not value:
        return []
    return [x.strip() for x in value.split(",") if x.strip()]


def build_fingerprint(ds, transforms, seed: int) -> str:
    """Build (or reuse) the dirty data for one corruption seed; return its fingerprint."""
    dirty_p, _, _ = ds.build_dirty(transforms, seed=seed)
    return dirty_p.stem


def exit_on_failures(command: str) -> None:
    if FAILURES:
        click.echo(f"{command}: {len(FAILURES)} cell(s) FAILED", err=True)
        raise SystemExit(1)


def pipeline_for(dataset: str) -> Path:
    for prefix, name in _PIPELINE_BY_PREFIX:
        if dataset.startswith(prefix):
            return PROJECT / "pipelines" / name
    raise click.ClickException(f"No pipeline mapped for dataset {dataset!r}")


def _tier_offer(tier: str) -> list[str]:
    return TIERS[tier]["methods"] + TIERS[tier].get("optional", [])


def methods_for(tier: str, only: set[str] | None = None) -> list[str]:
    if only:
        return [m for m in _tier_offer(tier) if m in only]
    return list(TIERS[tier]["methods"])


@dataclass(frozen=True)
class _SweepPlan:
    size: str
    tiers: list[str]
    regimes: list[str]
    tasks: list[str] | None
    only_methods: set[str]
    workers: int | None
    skip_existing: bool


def _validate(plan: _SweepPlan, ds_names: list[str], seeds: list[int]) -> None:
    for name, vals in (("--tiers", plan.tiers), ("--regimes", plan.regimes),
                       ("--corruption-seeds", seeds)):
        if not vals:
            raise click.ClickException(f"{name} is empty")
    bad_regimes = sorted(set(plan.regimes) - set(REGIMES))
    if bad_regimes:
        raise click.ClickException(f"Unknown regime(s): {bad_regimes}; known: {list(REGIMES)}")
    unknown = [t for t in plan.tiers if t not in TIERS]
    if unknown:
        raise click.ClickException(f"Unknown tier(s): {unknown}; "
                                   f"known: {TIER_ORDER}")
    if plan.only_methods:
        offered = {m for t in plan.tiers for m in _tier_offer(t)}
        stray = sorted(plan.only_methods - offered)
        if stray:
            raise click.ClickException(
                f"--methods {stray} not in the selected tiers {plan.tiers} "
                f"(offered: {sorted(offered)})")
    bad_tasks = sorted(set(plan.tasks or []) - {t.id for t in CATALOG})
    if bad_tasks:
        raise click.ClickException(f"Unknown task(s): {bad_tasks}")
    allowed = DATASETS_BY_SIZE[plan.size]
    wrong = [d for d in ds_names if d not in allowed]
    if wrong:
        raise click.ClickException(f"{wrong} are not {plan.size} datasets "
                                   f"({allowed})")


def _sweep_fingerprint(plan: _SweepPlan, ds_name: str, seed: int) -> int:
    """Run every tier and regime on one (dataset, corruption seed); return the cell count."""
    fingerprint = build_fingerprint(_datasets.get(ds_name),
                                    load_pipeline(str(pipeline_for(ds_name)))[0], seed)
    click.echo(f"[seed {seed}] {ds_name} -> {fingerprint}")
    n_cells = 0
    for tier in plan.tiers:
        tier_methods = methods_for(tier, plan.only_methods)
        if not tier_methods:
            continue
        n_workers = plan.workers or TIERS[tier]["workers"][plan.size]
        for regime in plan.regimes:
            click.echo(f"  [{tier}] {ds_name}/{regime} "
                       f"({', '.join(tier_methods)}) workers={n_workers}")
            # Model seed = corruption seed. TabPFN's own random_state stays at its
            # default; its replicates vary through the data and the subsample.
            out = run_slice(
                dataset_name=ds_name, dirty_fingerprint=fingerprint,
                offset=0, limit=SIZES[plan.size], regime=regime,
                methods=tier_methods, tasks=plan.tasks, seed=seed,
                workers=n_workers, skip_existing=plan.skip_existing,
                corruption_seed=seed)
            n_cells += len(out)
    return n_cells


@click.command("sweep",
               help="Reproduce the paper sweep: build the dirty data per "
                    "corruption seed, then run every method tier over every "
                    "applicable task, dataset and hold-out regime.")
@click.option("--size", required=True, type=click.Choice(sorted(SIZES)),
              help="Row budget (20k, 200k; 700k: AIS scaling point). Selects datasets and slice limit.")
@click.option("--datasets", default=None,
              help="Comma list. Default: every dataset of the chosen size.")
@click.option("--tiers", default=",".join(TIER_ORDER),
              help="Comma list of method tiers, run in order. "
                   "Available: " + ", ".join(TIER_ORDER))
@click.option("--regimes", default=",".join(REGIMES),
              help="Comma list of hold-out regimes.")
@click.option("--corruption-seeds", default="0,1,2,3,4",
              help="Comma list of corruption seeds. Each seed rebuilds the "
                   "dirty data and yields its own fingerprint and run dirs.")
@click.option("--tasks", default=None,
              help="Comma list of task ids. Default: all applicable.")
@click.option("--methods", default=None,
              help="Comma list: keep only these methods of the selected tiers.")
@click.option("--workers", type=int, default=None,
              help="Override the per-tier worker count.")
@click.option("--skip-existing/--no-skip-existing", default=True,
              help="Skip cells with a successful run of the current code and seed.")
@click.option("--reindex/--no-reindex", default=True,
              help="Rebuild runs/index.parquet when the sweep finishes.")
def sweep(size, datasets, tiers, regimes, corruption_seeds, tasks, methods,
          workers, skip_existing, reindex):
    ds_names = csv_list(datasets) or DATASETS_BY_SIZE[size]
    seeds = [int(s) for s in csv_list(corruption_seeds)]
    plan = _SweepPlan(size=size, tiers=csv_list(tiers), regimes=csv_list(regimes),
                      tasks=csv_list(tasks) or None,
                      only_methods=set(csv_list(methods)),
                      workers=workers, skip_existing=skip_existing)
    _validate(plan, ds_names, seeds)

    started = time.time()
    n_cells = sum(_sweep_fingerprint(plan, ds_name, seed)
                  for seed in seeds for ds_name in ds_names)
    if reindex:
        _reindex()
    click.echo(f"\nsweep done: {n_cells} run dir(s) in "
               f"{(time.time() - started) / 60:.1f} min")
    exit_on_failures("sweep")
