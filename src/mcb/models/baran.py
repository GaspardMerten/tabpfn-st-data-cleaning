from __future__ import annotations

import shutil
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..tasks.catalog import canonical_labels, is_identity_task, true_labels

if TYPE_CHECKING:
    from ..runs.runners import Cell

_RAHA_LOCK = threading.Lock()

BARAN_EXTRA_ATTRS: dict[str, tuple[str, ...]] = {
    "recover_length":       ("Width", "Draught", "Ship type"),
    "recover_draught":      ("Length", "Width", "Ship type"),
    "recover_shiptype":     ("Length", "Width", "Draught"),
    "recover_mmsi_static":  ("Ship type", "Length", "Width", "Draught"),
}

LABELING_BUDGET = 20
_CLASSIFICATION_MODEL = "ABC"


def _best_nonempty(app, model_dicts):
    agg: dict[str, float] = {}
    for m in model_dicts:
        for k, v in m.items():
            if k in ("", app.IGNORE_SIGN):
                continue
            agg[k] = agg.get(k, 0.0) + float(v)
    if not agg:
        return None
    return max(agg.items(), key=lambda kv: kv[1])[0]


def _fallback_candidate(app, d, cell):
    ed = {"column": cell[1], "old_value": d.dataframe.iloc[cell],
          "vicinity": list(d.dataframe.iloc[cell[0], :])}
    vicinity = app._vicinity_based_corrector(d.vicinity_models, ed)
    value = app._value_based_corrector(d.value_models, ed)
    domain = app._domain_based_corrector(d.domain_models, ed)
    return (_best_nonempty(app, vicinity)
            or _best_nonempty(app, value)
            or _best_nonempty(app, domain))


class _SerialPool:
    """Stand-in for raha's multiprocessing Pool: runs everything in-process."""

    def __init__(self, _workers=1, initargs=(), initializer=None):
        if initializer is not None:
            initializer(*initargs)

    def imap(self, func, iterable):
        return map(func, iterable)

    def close(self):
        pass

    def join(self):
        pass


def _build_frame(task, dirty, target_col, entity_col, extra_attr_cols) -> pd.DataFrame:
    """Baran's string frame; a classification target in canonical labels."""
    cols = [entity_col, target_col, *extra_attr_cols]
    cols = [c for c in dict.fromkeys(cols) if c in dirty.columns]
    df = dirty[cols].copy()
    for c in df.columns:
        df[c] = df[c].astype("string").fillna("").astype(str)
    if task.metric_family == "classification":
        df[target_col] = canonical_labels(dirty[target_col]).fillna("").astype(str).to_numpy()
    return df


def _extra_attrs(task, dirty, source, feat_cols, target_col, entity_col) -> tuple:
    curated = BARAN_EXTRA_ATTRS.get(task.id)
    if curated is not None:
        return tuple(c for c in curated if c in dirty.columns and c in source.columns)
    return tuple(c for c in feat_cols
                 if c in dirty.columns and c not in (target_col, entity_col, "_row_index"))


def _clean_target(task, source, indicators, target_col) -> np.ndarray:
    if is_identity_task(task) or task.metric_family == "classification":
        clean = true_labels(task, source, indicators, target_col)
    else:
        # Float64 first: an Int64 source column would print "50" against the
        # dirty float column's "50.0", and every row would look like an error.
        clean = source[target_col].astype("Float64").astype("string")
    return clean.fillna("").astype(str).to_numpy()


def _baran_frames(frame, target_col, dirty_target, clean_target, train_idx, test_idx):
    """Baran's dirty input (test targets blanked) and its clean reference
    (training targets clean)."""
    masked_tcol = dirty_target.copy()
    masked_tcol[test_idx] = ""
    clean_tcol = dirty_target.copy()
    clean_tcol[train_idx] = clean_target[train_idx]
    masked, clean = frame.copy(), frame.copy()
    masked[target_col] = masked_tcol
    clean[target_col] = clean_tcol
    return masked, clean


def _label_rows(train_idx, dirty_target, clean_target, seed, norm) -> list:
    """The labelled tuples: a seeded random sample of the erroneous training
    rows (not the first ones in time order)."""
    train_err = [i for i in train_idx.tolist()
                 if norm(str(dirty_target[i])) != norm(str(clean_target[i]))]
    k = min(LABELING_BUDGET, len(train_err))
    return sorted(np.random.default_rng(int(seed)).choice(
        train_err, size=k, replace=False).tolist()) if k else []


def _correction_app(correction_cls, label_rows):
    app = correction_cls()
    app.VERBOSE = False
    app.SAVE_RESULTS = False
    app.NUM_WORKERS = 1
    app.LABELING_BUDGET = max(len(label_rows), 1)
    app.CLASSIFICATION_MODEL = _CLASSIFICATION_MODEL
    return app


def _baran_corrections(app, d, label_rows) -> dict:
    app.initialize_dataset(d)
    app.initialize_models(d)
    for i in label_rows:
        d.sampled_tuple = int(i)
        app.label_with_ground_truth(d)
        app.update_models(d)
    d.labeled_tuples = {int(i): 1 for i in label_rows}
    if label_rows:
        app.predict_corrections(d)
    return dict(getattr(d, "corrected_cells", {}))


def _apply_fallbacks(app, d, corrected, test_idx, target_j) -> int:
    """Fill each empty correction with the best candidate of the corrector
    models; returns how many were filled."""
    n = 0
    for i in test_idx:
        cell = (int(i), target_j)
        if corrected.get(cell, "") in ("", None):
            best = _fallback_candidate(app, d, cell)
            if best is not None:
                corrected[cell] = best
                n += 1
    return n


def _correct(task, masked, clean_frame, test_idx, target_j, label_rows, seed):
    """Run Baran on the detected test cells, with candidate fallbacks.
    Returns (cells, n_fallback)."""
    import raha.correction as _rc
    from raha.dataset import Dataset
    _rc.Pool = _SerialPool
    work_dir = tempfile.mkdtemp(prefix="baran_")
    try:
        with _RAHA_LOCK:
            dirty_path = Path(work_dir) / "dirty.csv"
            clean_path = Path(work_dir) / "clean.csv"
            masked.to_csv(dirty_path, index=False)
            clean_frame.to_csv(clean_path, index=False)
            app = _correction_app(_rc.Correction, label_rows)
            np.random.seed(int(seed))
            d = Dataset({"name": task.id, "path": str(dirty_path),
                         "clean_path": str(clean_path)})
            d.detected_cells = {(int(i), target_j): "" for i in test_idx}
            corrected = _baran_corrections(app, d, label_rows)
            n_fallback = _apply_fallbacks(app, d, corrected, test_idx, target_j)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return corrected, n_fallback


def _predictions(task, dirty, source, target_col, test_idx, corrected, target_j):
    """Baran's output for each test row: its correction, else the dirty value
    it left in place. A cell left empty (e.g. a removed Length) is returned as
    missing, so the engine scores it with the same training fallback as every
    other method and counts it as unrepaired."""
    pred_lookup = {int(r): v for (r, c), v in corrected.items() if c == target_j}
    dirty_vals = dirty[target_col].to_numpy()
    preds = []
    for tid in test_idx:
        v = pred_lookup.get(int(tid))
        if v is None or v == "":
            v = dirty_vals[int(tid)]
        preds.append(v)
    y_pred = pd.Series(preds, dtype="object")
    if (task.metric_family != "classification"
            and pd.api.types.is_numeric_dtype(source[target_col])):
        y_pred = pd.to_numeric(y_pred, errors="coerce")
    else:
        y_pred = canonical_labels(y_pred)
    return pd.DataFrame({target_col: y_pred.to_numpy()})


def run_baran_task(cell: Cell) -> tuple[pd.DataFrame, int, dict]:
    """(y_pred_df, n_train, hyperparameters) of Baran on a cell."""
    from raha.dataset import Dataset

    task, dirty, source = cell.task, cell.dirty, cell.source
    target_col = task.target_columns[0]
    entity_col = cell.ctx.entity_col
    extra_attr_cols = _extra_attrs(task, dirty, source, cell.feat_cols, target_col, entity_col)
    train_idx = np.asarray(cell.folds.train_idx)
    test_idx = np.asarray(cell.folds.test_idx)

    frame = _build_frame(task, dirty, target_col, entity_col, extra_attr_cols)
    target_j = list(frame.columns).index(target_col)
    dirty_target = frame[target_col].to_numpy()
    clean_target = _clean_target(task, source, cell.indicators, target_col)
    masked, clean_frame = _baran_frames(frame, target_col, dirty_target, clean_target,
                                        train_idx, test_idx)
    label_rows = _label_rows(train_idx, dirty_target, clean_target, cell.seed,
                             Dataset.value_normalizer)
    corrected, n_fallback = _correct(task, masked, clean_frame, test_idx, target_j,
                                     label_rows, cell.seed)
    hyperparameters = {
        "labeling_budget": LABELING_BUDGET,
        "n_labeled": len(label_rows),
        "n_candidate_fallback": n_fallback,
        "classification_model": _CLASSIFICATION_MODEL,
        "extra_attr_cols": list(extra_attr_cols),
    }
    y_pred_df = _predictions(task, dirty, source, target_col, test_idx, corrected, target_j)
    return y_pred_df, len(train_idx), hyperparameters
