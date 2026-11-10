from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import pandas as pd

from ..io import PROJECT, tmp_path

# MCB_RUNS keeps throwaway runs (smoke tests) out of the paper results.
RUNS_ROOT = Path(os.environ.get("MCB_RUNS") or PROJECT / "runs")

_RELEVANT_PACKAGES = (
    "numpy", "pandas", "pyarrow", "duckdb", "scikit-learn", "xgboost",
    "torch", "tabpfn", "tabpfn-client", "raha", "pyyaml", "click",
    "mcb",
)

@cache
def code_hash() -> str:
    """sha256 over the source, the corruption pipelines and uv.lock (package
    versions are part of the code): identifies a run's exact code even when
    the working tree is not committed."""
    lock = PROJECT / "uv.lock"
    files = sorted([*(PROJECT / "src").rglob("*.py"),
                    *(PROJECT / "pipelines").glob("*.yaml"),
                    *([lock] if lock.exists() else [])])
    h = hashlib.sha256()
    for f in files:
        h.update(str(f.relative_to(PROJECT)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=PROJECT,
                                   stderr=subprocess.DEVNULL).decode().strip()


def _pkg_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _env_snapshot() -> dict[str, Any]:
    pkgs = {name: _pkg_version(name) for name in _RELEVANT_PACKAGES}
    git_commit, git_clean = None, None   # no repository (pushed copy): unknown
    try:
        git_commit = _git("rev-parse", "HEAD")
        git_clean = _git("status", "--porcelain") == ""
    except Exception:
        pass
    return {
        "python_version":  platform.python_version(),
        "platform":        platform.platform(),
        "packages":        pkgs,
        "code_hash":       code_hash(),
        "git_commit":      git_commit,
        "git_status_clean": git_clean,
    }


def utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class RunRecord:
    dataset_name:      str
    dirty_fingerprint: str
    slice_id:          str
    slice_rows:        tuple[int, int]
    task_id:           str
    target_columns:    list[str]
    task_type:         str
    metric_family:     str
    method:            str
    model_class:       str
    hyperparameters:   dict[str, Any]
    seed:              int
    n_train:           int
    n_test:            int
    n_test_dirty:      int
    n_test_clean:      int
    time_fit_s:        float
    time_total_s:      float
    cpu_time_s:        float | None = None
    cpu_percent:       float | None = None
    rss_mb:            float | None = None
    peak_rss_mb:       float | None = None
    started_at:        str = ""
    finished_at:       str = ""
    error:             str | None = None
    extras:            dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["env"] = _env_snapshot()
        return d


def run_dir(dataset_name: str, dirty_fp: str, slice_id: str,
            task_id: str, method: str) -> Path:
    p = RUNS_ROOT / dataset_name / dirty_fp / slice_id / task_id / method
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_run(
    out: Path,
    record: RunRecord,
    metrics_per_fold: dict[str, dict[str, float]],
    predictions: pd.DataFrame | None,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    files = {"metrics.json": lambda p: p.write_text(
                 json.dumps({"per_fold": metrics_per_fold}, indent=2, default=str)),
             "run_metadata.json": lambda p: p.write_text(
                 json.dumps(record.to_dict(), indent=2, default=str))}
    if predictions is not None:
        files = {"predictions.parquet": predictions.to_parquet, **files}
    tmp = {n: tmp_path(out / n) for n in files}
    # Every file is staged before the stored result is touched: a failed write
    # leaves the previous result whole (the engine logs the failure next to it).
    try:
        for n, write in files.items():
            write(tmp[n])
        # Metadata is removed first and renamed in last: a job killed midway never
        # leaves new metrics next to an older run's metadata (reindex would join
        # them). A success clears the failure log: a remaining one is newer.
        (out / "run_metadata.json").unlink(missing_ok=True)
        (out / "last_failure.json").unlink(missing_ok=True)
        for n in files:
            os.replace(tmp[n], out / n)
    finally:
        for t in tmp.values():
            t.unlink(missing_ok=True)
