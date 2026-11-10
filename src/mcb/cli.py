from __future__ import annotations

import click
import yaml

from . import datasets as _datasets
from .experiments import build_fingerprint, csv_list, exit_on_failures, sweep
from .runs.engine import run_slice
from .runs.reindex import reindex as _reindex
from .runs.runners import ALL_METHODS
from .tasks.folds import REGIMES
from .transformations import load_pipeline


def _resolve_fingerprint(dataset, fingerprint: str | None) -> str:
    if fingerprint:
        return fingerprint
    d = dataset.dirty_dir()
    candidates = [c for c in sorted(d.glob("*.parquet"))
                  if not c.name.endswith(".indicators.parquet")]
    if not candidates:
        raise click.ClickException(
            f"No dirty parquet found under {d}. Run `mcb build-dirty` first.")
    if len(candidates) > 1:
        raise click.ClickException(
            f"{len(candidates)} dirty versions under {d}: pass --fingerprint "
            f"or --pipeline with --corruption-seeds. Available: "
            + ", ".join(c.stem for c in candidates))
    return candidates[0].stem


def _dirty_seed(dataset, fp: str) -> int:
    """Corruption seed of a built dirty version: the run must carry it (it is
    the replicate key and the default model seed)."""
    f = dataset.dirty_dir() / f"{fp}.yaml"
    try:
        return int(yaml.safe_load(f.read_text())["seed"])
    except (OSError, TypeError, KeyError) as e:
        raise click.ClickException(f"no corruption seed in {f} ({e!r}): run with --pipeline "
                                   "and --corruption-seeds, or `mcb build-dirty --rebuild`")


@click.group(help="Two-pass mobility data cleaning benchmark "
                  "(corrupt -> recover -> score).")
def cli():
    pass


@cli.command("build-dirty",
             help="Apply a corruption pipeline to a dataset, writing the dirty "
                  "parquet and the per-row corruption indicators.")
@click.option("--dataset", required=True, type=click.Choice(sorted(_datasets.REGISTRY)))
@click.option("--pipeline", required=True, type=click.Path(exists=True))
@click.option("--rebuild", is_flag=True, help="Force re-run even if cached.")
@click.option("--rebuild-source", is_flag=True,
              help="Force rebuild of source.parquet from raw.")
def build_dirty(dataset, pipeline, rebuild, rebuild_source):
    ds = _datasets.get(dataset)
    if rebuild_source:
        ds.load_source(rebuild=True)
    transforms, seed, _ = load_pipeline(pipeline)
    dirty_p, indic_p, yaml_p = ds.build_dirty(transforms, seed=seed, rebuild=rebuild)
    click.echo(f"dirty       : {dirty_p}")
    click.echo(f"indicators  : {indic_p}")
    click.echo(f"resolved    : {yaml_p}")
    click.echo(f"fingerprint : {dirty_p.stem}")


@cli.command("run",
             help="Run one (task x method) sweep: fit on the contiguous train "
                  "block, score once on the held-out test block.")
@click.option("--dataset", required=True, type=click.Choice(sorted(_datasets.REGISTRY)))
@click.option("--fingerprint", default=None,
              help="Dirty parquet fingerprint. Required when dirty/ holds several.")
@click.option("--pipeline", default=None, type=click.Path(exists=True),
              help="Pipeline YAML. Required with --corruption-seeds; builds the "
                   "dirty data per seed before running.")
@click.option("--corruption-seeds", default=None,
              help="Comma list of corruption seeds (replicates). For each, the "
                   "dirty data is (re)built from --pipeline with that seed and "
                   "the sweep is run on it. Overrides --fingerprint.")
@click.option("--offset", type=int, default=0)
@click.option("--limit", type=int, required=True)
@click.option("--regime", type=click.Choice(sorted(REGIMES)), default="streaming",
              help="Contiguous-block hold-out regime.")
@click.option("--methods", default="random_forest,xgboost,tabpfn_v3",
              help="Comma list. Available: " + ", ".join(ALL_METHODS))
@click.option("--tasks", default=None, help="Comma list; default = all applicable.")
@click.option("--seed", type=int, default=None,
              help="Model seed (default: the corruption seed, else 0).")
@click.option("--workers", type=int, default=1,
              help="Run (task × method) cells concurrently in a thread pool "
                   "(overlaps TabPFN API latency).")
@click.option("--skip-existing", is_flag=True,
              help="Skip cells with a successful run of the current code and seed.")
def run(dataset, fingerprint, pipeline, corruption_seeds, offset, limit, regime,
        methods, tasks, seed, workers, skip_existing):
    ds = _datasets.get(dataset)
    cseeds = [int(s) for s in csv_list(corruption_seeds)]
    if cseeds:
        if not pipeline:
            raise click.ClickException("--corruption-seeds requires --pipeline")
        transforms, _, _ = load_pipeline(pipeline)
        fingerprints = [(cs, build_fingerprint(ds, transforms, cs)) for cs in cseeds]
    else:
        fp = _resolve_fingerprint(ds, fingerprint)
        fingerprints = [(_dirty_seed(ds, fp), fp)]

    for cs, fp in fingerprints:
        out = run_slice(
            dataset_name=dataset, dirty_fingerprint=fp,
            offset=offset, limit=limit, regime=regime,
            methods=csv_list(methods), tasks=csv_list(tasks) or None,
            seed=seed if seed is not None else cs,
            workers=workers, skip_existing=skip_existing, corruption_seed=cs)
        click.echo(f"\n[corruption seed {cs}] {len(out)} run dir(s) written under "
                   f"runs/{dataset}/{fp}/{regime}/")
    exit_on_failures("run")


@cli.command("reindex", help="Walk runs/ and rebuild runs/index.parquet.")
def reindex_cmd():
    _reindex()


cli.add_command(sweep)


if __name__ == "__main__":
    cli()
