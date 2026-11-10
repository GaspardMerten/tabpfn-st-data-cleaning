from __future__ import annotations

import json
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from ..datasets import get as get_dataset
from ..io import atomic_write
from ..tasks.catalog import DATASET_TASKS, Task, corrupt_mask, select_tasks
from ..tasks.folds import make_entity_window_folds, make_folds
from .evaluate import evaluate
from .persist import RunRecord, code_hash, run_dir, utc_iso, write_run
from .probe import PeakRSS, current_rss_mb, hardware, peak_rss_mb
from .runners import ALL_METHODS, Cell, fit_predict, method_supports

# Cells that failed in this process (the sweep exits non-zero if any did).
FAILURES: list[tuple] = []


def _task_fields(task: Task) -> dict:
    return dict(task_id=task.id, target_columns=list(task.target_columns),
                task_type=task.task_type, metric_family=task.metric_family)


def _run_one(cell: Cell, run_meta: dict):
    with PeakRSS() as mem:
        record, fold_results, preds = _timed_run(cell, run_meta)
    record.extras = {**record.extras, "cell_peak_rss_mb": round(mem.peak, 1),
                     "cell_rss_increase_mb": round(mem.peak - mem.baseline, 1)}
    return record, fold_results, preds


def _timed_run(cell: Cell, run_meta: dict):
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    cpu0 = time.process_time()
    started = utc_iso()

    # Imported for every method: importing it also loads the repo's .env.
    from ..models import tabpfn as _tp
    usage0 = dict(_tp.USAGE)
    fit_t0 = time.perf_counter()
    y_pred_df, n_train, model_class, hyper, extras = fit_predict(cell)
    time_fit = time.perf_counter() - fit_t0
    if cell.method.startswith("tabpfn"):
        extras = {**extras, "tabpfn_backend": _tp.BACKEND,
                  "tabpfn_usage": {k: _tp.USAGE[k] - usage0[k] for k in usage0}}

    fold_results, preds_df, n_dirty, n_clean = evaluate(cell, y_pred_df)

    time_total = time.perf_counter() - t0
    cpu_time = time.process_time() - cpu0
    record = RunRecord(
        **run_meta, **_task_fields(cell.task), method=cell.method, model_class=model_class,
        hyperparameters=hyper, seed=int(cell.seed), n_train=int(n_train),
        n_test=int(len(cell.folds.test_idx)),
        n_test_dirty=int(n_dirty), n_test_clean=int(n_clean),
        time_fit_s=float(time_fit), time_total_s=float(time_total),
        cpu_time_s=float(cpu_time),
        cpu_percent=(100.0 * cpu_time / time_total if time_total > 0 else None),
        rss_mb=current_rss_mb(), peak_rss_mb=peak_rss_mb(),
        started_at=started, finished_at=utc_iso(), extras=extras)
    return record, fold_results, preds_df


def method_dir(method: str) -> str:
    """Run directory name of a method. TabPFN through the hosted API gets its
    own directory, so local and API runs of a cell never overwrite or skip
    each other."""
    if method.startswith("tabpfn"):
        from ..models import tabpfn as _tp
        if _tp.BACKEND != "local":
            return f"{method}-{_tp.BACKEND}"
    return method


def _success_meta(d: Path) -> dict | None:
    """Metadata of the successful result stored in d, else None."""
    try:
        meta = json.loads((d / "run_metadata.json").read_text())
        if meta.get("error") or not json.loads((d / "metrics.json").read_text()).get("per_fold"):
            return None
        return meta
    except Exception:
        return None


def _failed_since(d: Path, meta: dict) -> bool:
    """last_failure.json is not older than the kept success (a success deletes
    it; the timestamp guards logs left by older code)."""
    f = d / "last_failure.json"
    try:
        return json.loads(f.read_text()).get("finished_at", "") >= meta.get("finished_at", "")
    except (OSError, ValueError):
        return False


def _cell_done(d: Path, *, seed: int | None = None) -> bool:
    """A successful result exists, produced by the current code, the same
    model seed and (map matching) the same OSRM graph and settings, with no
    later failed rerun."""
    meta = _success_meta(d)
    if meta is None:
        return False
    if seed is not None and meta.get("seed") != seed:
        return False
    if (meta.get("env") or {}).get("code_hash") != code_hash():
        return False
    if _failed_since(d, meta):
        return False  # a later rerun failed: the export drops the cell, so redo it
    mm = (meta.get("extras") or {}).get("map_match")
    if mm is not None:
        # Same road graph and settings (not the URL: its port changes per job).
        from ..models.map_match import OSRM_DATA, OSRM_MAX_POINTS, OSRM_MAX_RADIUS
        if ((mm.get("osrm_data"), mm.get("max_points"), mm.get("max_radius_m"))
                != (OSRM_DATA, OSRM_MAX_POINTS, OSRM_MAX_RADIUS)):
            return False
    return True


def _keeps_self_hosted(d: Path) -> bool:
    """A public-server map matching run would replace a self-hosted result."""
    from ..models.map_match import OSRM_DATA
    mm = ((_success_meta(d) or {}).get("extras") or {}).get("map_match") or {}
    return OSRM_DATA == "public server" and mm.get("osrm_data") not in (None, "public server")


def _same_values(a: pd.Series, b: pd.Series) -> bool:
    a, b = a.to_numpy(), b.to_numpy()
    if np.issubdtype(a.dtype, np.datetime64) and np.issubdtype(b.dtype, np.datetime64):
        a, b = a.astype("datetime64[ns]"), b.astype("datetime64[ns]")
    try:
        return bool(np.array_equal(a, b, equal_nan=True))
    except TypeError:
        return bool(np.array_equal(a, b))


def _load_paired(ds, dataset_name, dirty_fingerprint):
    """(source, dirty, indicators). Dirty rows are paired with the source by
    position: refuse dirty data built from another version of the source."""
    source = ds.load_source()
    dirty, indicators = ds.load_dirty(dirty_fingerprint)
    tcol = ds.ctx.time_col
    if len(dirty) != len(source) or not _same_values(dirty[tcol], source[tcol]):
        raise RuntimeError(f"dirty data {dirty_fingerprint} does not match the current "
                           f"{dataset_name} source; rebuild it (mcb build-dirty)")
    return source, dirty, indicators


def _task_folds(task, folds, sub_dirty, sub_indicators, entity_col):
    if task.granularity != "entity":
        return folds
    # As in the paper: vessels are held out by their observed (dirty) id, and
    # every corrupted vessel is held out. A row whose id is missing joins no
    # held-out vessel.
    n = len(sub_dirty)
    groups = sub_dirty[entity_col].to_numpy()
    mask = corrupt_mask(task, sub_indicators)
    corrupted = None
    if mask is not None:
        corrupted = [g for g in pd.unique(groups[mask]) if pd.notna(g)] or None
    return make_entity_window_folds(n, regime=folds.regime, groups=groups,
                                    test_groups=corrupted)


def _record_failure(d: Path, record: RunRecord):
    try:
        if _success_meta(d) is not None:
            # Keep any earlier successful result (whatever its code, seed or
            # OSRM settings); log the failure next to it.
            atomic_write(d / "last_failure.json", lambda p: p.write_text(
                json.dumps(record.to_dict(), indent=2, default=str)))
        else:
            write_run(d, record, {}, None)
            (d / "predictions.parquet").unlink(missing_ok=True)
    except Exception as e:
        print(f"[engine] could not record failure in {d}: {e!r}")


def _failed(cell: Cell, d: Path, error: Exception, run_meta: dict, extras: dict):
    extras = dict(extras)
    if cell.method.startswith("tabpfn"):
        # The export selects TabPFN rows by backend: failures need it too.
        from ..models import tabpfn as _tp
        extras["tabpfn_backend"] = _tp.BACKEND
    record = RunRecord(
        **run_meta, **_task_fields(cell.task), method=cell.method, model_class="",
        hyperparameters={}, seed=int(cell.seed),
        n_train=int(len(cell.folds.train_idx)), n_test=int(len(cell.folds.test_idx)),
        n_test_dirty=0, n_test_clean=0, time_fit_s=0.0, time_total_s=0.0,
        started_at=utc_iso(), finished_at=utc_iso(), error=repr(error),
        extras=extras)
    _record_failure(d, record)
    FAILURES.append((run_meta["dataset_name"], cell.task.id, cell.method, str(error)))
    print(f"  [run]  {cell.task.id:<22} {cell.method:<20} FAILED: {error}", flush=True)
    print(traceback.format_exc(), flush=True)


def _run_cell(job, *, data, ctx, seed, run_meta, extras, workers) -> Path | None:
    """Run, score and persist one (task, method) cell; None if it failed."""
    task, method, feat_cols, task_folds, d = job
    cell = Cell(task, method, *data, task_folds, feat_cols, ctx, seed)
    try:
        record, metrics_per_fold, preds = _run_one(cell, run_meta)
        record.extras = {**record.extras, **extras,
                         # >1 means cells shared the process: CPU time and
                         # memory are then not per cell.
                         "workers": int(workers or 1),
                         "hardware": hardware(gpu=method.startswith("tabpfn"))}
        write_run(d, record, metrics_per_fold, preds)
        print(f"  [run]  {task.id:<22} {method:<20} ok in {record.time_total_s:.1f}s",
              flush=True)
        return d
    except Exception as e:
        _failed(cell, d, e, run_meta, extras)
        return None


def _plan_jobs(selected, methods, data, folds, entity_col, cell_dir,
               skip_existing, seed) -> list[tuple]:
    """(task, method, feat_cols, task_folds, run dir) of every cell to run."""
    sub_dirty, sub_indicators, sub_source = data
    jobs = []
    for task in selected:
        feat_cols = [c for c in sub_dirty.columns
                     if c != "_row_index" and c not in task.drop_features]
        task_folds = _task_folds(task, folds, sub_dirty, sub_indicators, entity_col)
        for method in methods:
            if method not in ALL_METHODS:
                raise KeyError(f"Unknown method {method!r}; have {ALL_METHODS}")
            if not method_supports(method, task):
                print(f"  [skip] {task.id:<22} {method:<20} (not applicable)", flush=True)
                continue
            d = cell_dir(task.id, method_dir(method))
            if method == "map_match" and _keeps_self_hosted(d):
                print(f"  [skip] {task.id:<22} {method:<20} (self-hosted OSRM result kept; "
                      f"rerun with OSRM_SERVE=1 or delete {d})", flush=True)
                continue
            if skip_existing and _cell_done(d, seed=int(seed)):
                print(f"  [skip] {task.id:<22} {method:<20} (already done)", flush=True)
                continue
            jobs.append((task, method, feat_cols, task_folds, d))
    return jobs


def _dataset_tasks(dataset_name: str, tasks: list[str] | None) -> list[str] | None:
    if dataset_name not in DATASET_TASKS:
        return tasks
    allowed = DATASET_TASKS[dataset_name]
    return [t for t in (tasks or allowed) if t in allowed]


def run_slice(*, dataset_name: str, dirty_fingerprint: str,
              offset: int, limit: int, methods: list[str],
              tasks: list[str] | None = None, regime: str = "streaming",
              seed: int = 0, workers: int = 1,
              skip_existing: bool = False,
              corruption_seed: int | None = None) -> list[Path]:
    # Hash the code now, before any cell runs, so the stored hash is the code
    # this process loaded even if src/ is edited during a long job.
    code_hash()
    ds = get_dataset(dataset_name)
    source, dirty, indicators = _load_paired(ds, dataset_name, dirty_fingerprint)
    end = offset + limit
    if offset < 0 or limit <= 0 or end > len(dirty):
        raise ValueError(f"slice [{offset}, {end}) outside the {len(dirty)} available rows")
    data = tuple(df.iloc[offset:end].reset_index(drop=True)
                 for df in (dirty, indicators, source))
    sub_dirty, sub_indicators, _ = data

    tasks = _dataset_tasks(dataset_name, tasks)
    if tasks == []:
        print(f"[run_slice] {dataset_name}: no task left after DATASET_TASKS", flush=True)
        return []
    selected = select_tasks(sub_indicators, only=tasks, dirty=sub_dirty)
    slice_id = f"{regime}/s_{offset}_{end}"
    print(f"[run_slice] {dataset_name} {slice_id} ({limit} rows) "
          f"regime={regime} tasks={[t.id for t in selected]} methods={methods} "
          f"workers={workers}", flush=True)

    jobs = _plan_jobs(selected, methods, data, make_folds(limit, regime=regime),
                      ds.ctx.entity_col,
                      partial(run_dir, dataset_name, dirty_fingerprint, slice_id),
                      skip_existing, seed)
    run_meta = dict(dataset_name=dataset_name, dirty_fingerprint=dirty_fingerprint,
                    slice_id=slice_id, slice_rows=(offset, end))
    do = partial(_run_cell, data=data, ctx=ds.ctx, seed=seed, run_meta=run_meta,
                 workers=workers,
                 extras={"regime": regime, "corruption_seed": corruption_seed})
    if workers and workers > 1 and jobs:
        with ThreadPoolExecutor(max_workers=int(workers)) as ex:
            results = list(ex.map(do, jobs))
    else:
        results = [do(job) for job in jobs]
    return [d for d in results if d is not None]
