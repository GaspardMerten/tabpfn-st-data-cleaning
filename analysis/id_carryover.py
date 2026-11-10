"""Non-learned reference for the id tasks: carry over the observed id of the
nearest row at or before the same time (causal 1-NN in metres + seconds, 1 s counting as 1 m,
fixed a priori; look-back 2 h). It uses the dirty id column of other rows,
which the learned models do not see (the target is in drop_features) but any
deployed system has. Scored like the engine: corrupted test rows with a
defined label, rows without a position or a candidate get the training mode."""
from __future__ import annotations

import numpy as np
import pandas as pd

from mcb import datasets
from mcb.models.featurize import datetimes_to_seconds
from mcb.runs.engine import _load_paired
from mcb.runs.evaluate import _defined_mask, _label_fallback
from mcb.tasks.catalog import CATALOG_BY_ID, canonical_labels, corrupt_mask, true_labels
from mcb.tasks.folds import REGIMES, make_folds

SECONDS_TO_M = 1.0
LOOKBACK_S = 7200.0


def carry_over_accuracy(name: str, fingerprint: str, task_id: str) -> dict[str, float]:
    """Test-dirty accuracy per regime for one replicate."""
    ds, task = datasets.get(name), CATALOG_BY_ID[task_id]
    src, dirty, ind = _load_paired(ds, name, fingerprint)
    col, ctx = task.target_columns[0], ds.ctx
    y = true_labels(task, src, ind, col)
    obs = canonical_labels(dirty[col]).to_numpy(dtype=object)
    lat = pd.to_numeric(dirty[ctx.lat_col], errors="coerce").to_numpy(float)
    lon = pd.to_numeric(dirty[ctx.lon_col], errors="coerce").to_numpy(float)
    t = pd.to_numeric(datetimes_to_seconds(dirty[[ctx.time_col]]).iloc[:, 0]).to_numpy(float)
    X = np.c_[lat * 111_195, lon * 111_195 * np.cos(np.radians(np.nanmean(lat))), t * SECONDS_TO_M]
    pos = np.isfinite(X).all(axis=1)
    pool = np.where(pos & pd.notna(obs))[0]
    pool = pool[np.argsort(t[pool], kind="stable")]
    tp = t[pool]
    corrupt = corrupt_mask(task, ind)
    out = {}
    for regime in REGIMES:
        folds = make_folds(len(src), regime=regime)
        te = folds.test_idx
        rows = te[corrupt[te] & _defined_mask(task, y.iloc[te].to_frame(col).reset_index(drop=True))]
        pred = np.full(len(rows), _label_fallback(task, src, ind, col, folds.train_idx), dtype=object)
        for k, r in enumerate(rows):
            if not pos[r]:
                continue
            cand = pool[np.searchsorted(tp, t[r] - LOOKBACK_S):np.searchsorted(tp, t[r], side="right")]
            cand = cand[cand != r]
            if len(cand):
                pred[k] = obs[cand[np.argmin(((X[cand] - X[r]) ** 2).sum(axis=1))]]
        out[regime] = float(np.mean(pred == y.iloc[rows].to_numpy(dtype=object)))
    return out
