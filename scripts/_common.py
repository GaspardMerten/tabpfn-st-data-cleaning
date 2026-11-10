"""Shared by the §5.2 experiment scripts: which dirty data to use (the paper's
corruption pipeline at a given seed), loading the AIS slice, the TabPFN/XGBoost
fits and where to write the results."""
import os
from pathlib import Path

import numpy as np

from mcb import datasets
from mcb.experiments import SIZES, pipeline_for
from mcb.metrics import haversine
from mcb.models.two_pass import TwoPassRecover
from mcb.runs.engine import _load_paired
from mcb.runs.persist import RUNS_ROOT
from mcb.tasks.catalog import CATALOG_BY_ID, corrupt_mask
from mcb.transformations import load_pipeline

OUT = RUNS_ROOT / "experiments"
REGIME = "historical"
# The corruption seed of the dirty data, also the model seed (as in the sweep).
SEED = int(os.environ.get("SEED", "0"))
TARGETS = ["Latitude", "Longitude"]
GAP_COL = "Latitude_was_gapped"          # lat/lon are gapped together
POSITION_TASK = CATALOG_BY_ID["recover_position"]


def dataset_slice(default: str) -> tuple[str, int, str]:
    """(DATASET or `default`, its full slice length, fingerprint of the dirty
    data the sweep built for it at SEED)."""
    ds = os.environ.get("DATASET", default)
    if not ds.startswith("ais_"):
        raise SystemExit(f"DATASET={ds}: these scripts are written for the AIS datasets")
    transforms, _, _ = load_pipeline(str(pipeline_for(ds)))
    return ds, SIZES[ds.rsplit("_", 1)[1]], datasets.get(ds).fingerprint(transforms, SEED)


def load_slice(dataset: str, fp: str, lim: int):
    """(source, dirty, indicators) of the first `lim` rows, reindexed from 0."""
    frames = _load_paired(datasets.get(dataset), dataset, fp)
    return tuple(f.iloc[:lim].reset_index(drop=True) for f in frames)


def corrupt_rows(ind) -> np.ndarray:
    """Rows the sweep's position task counts as corrupted (its denoise mask)."""
    return corrupt_mask(POSITION_TASK, ind)


def gapped_test_rows(ind, fold, lim: int) -> np.ndarray:
    """Position-gapped rows of the fold's test block (the benchmark's scored rows)."""
    test_mask = np.zeros(lim, bool)
    test_mask[fold.test_idx] = True
    return np.where(ind[GAP_COL].to_numpy().astype(bool) & test_mask)[0]


def true_positions(source, idx) -> tuple[np.ndarray, np.ndarray]:
    return tuple(source[c].to_numpy()[idx] for c in TARGETS)


def error_m(truth, pred) -> np.ndarray:
    """Haversine error (m) of a predicted position frame against `truth`."""
    return haversine(*truth, pred["Latitude"].to_numpy(), pred["Longitude"].to_numpy())


def model_frames(source, dirty):
    """(features, clean targets): every dirty column but the row id, and the
    source positions."""
    X = dirty[[c for c in dirty.columns if c != "_row_index"]].reset_index(drop=True)
    return X, source[TARGETS].reset_index(drop=True)


def two_pass(meth, X, clean, train_idx, eval_idx, corrupt_mask):
    """The benchmark's two-pass position gap-fill with the `meth` regressor."""
    two = TwoPassRecover(lambda: meth["reg_base"](SEED), TARGETS,
                         circular_cols=set(), to_matrix=meth["to_matrix"])
    return two.fit_predict(X, clean, train_idx, eval_idx, denoise_train_mask=corrupt_mask)


def out_csv(name: str, ds: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    # Dataset and TabPFN backend in the name, so runs never overwrite each other.
    be = os.environ.get("MCB_TABPFN_BACKEND", "local")
    return OUT / f"{name}_{ds}_{be}_seed{SEED}.csv"
