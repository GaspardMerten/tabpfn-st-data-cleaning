from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd

from ..metrics import circular_decompose, circular_reconstruct
from ..tasks.catalog import (
    CIRCULAR_COLS,
    Task,
    corrupt_mask,
    indicator_cols,
    is_identity_task,
    true_labels,
)
from ..tasks.scoring import score_task

_MISSING_LABELS = ["", "nan", "None", "<NA>"]


def _y_true_test(task: Task, source: pd.DataFrame, indicators: pd.DataFrame,
                 fold_idx: np.ndarray) -> pd.DataFrame:
    targets = task.target_columns
    if is_identity_task(task):
        cols = targets[:1]
    elif task.metric_family == "classification":
        cols = targets
    else:
        return source[targets].iloc[fold_idx].reset_index(drop=True)
    return pd.DataFrame({c: true_labels(task, source, indicators, c)
                         .iloc[fold_idx].to_numpy() for c in cols})


def _label_fallback(task, source, indicators, col, train_idx):
    ref = true_labels(task, source, indicators, col).iloc[train_idx].dropna()
    ref = ref[~ref.isin(_MISSING_LABELS)]
    return ref.mode().iloc[0] if len(ref) else ""


def _numeric_fallback(source, col, train_idx) -> float:
    ref = pd.to_numeric(source[col].iloc[train_idx], errors="coerce").to_numpy(dtype=float)
    ref = ref[np.isfinite(ref)]
    if not len(ref):
        return 0.0
    if col in CIRCULAR_COLS:
        s, c = circular_decompose(ref)
        return float(circular_reconstruct(s.mean(), c.mean()))
    return float(np.median(ref))


def _fill_unrepaired(cell, y_pred_df: pd.DataFrame):
    """A method that leaves a value missing has not repaired it. Score it as
    the training-label fallback (median, circular mean or mode) instead of
    dropping the row, and count it."""
    task, source = cell.task, cell.source
    train_idx = cell.folds.train_idx
    if not len(train_idx):
        train_idx = np.arange(len(source))
    pred = y_pred_df.copy()
    unrepaired = np.zeros(len(pred), dtype=bool)
    for col in task.target_columns:
        if task.metric_family == "classification":
            s = pred[col]
            miss = (s.isna() | s.astype(str).isin(_MISSING_LABELS)).to_numpy()
            if miss.any():
                s = s.astype(object).to_numpy(copy=True)
                s[miss] = _label_fallback(task, source, cell.indicators, col, train_idx)
                pred[col] = s
        else:
            v = pd.to_numeric(pred[col], errors="coerce").to_numpy(dtype=float)
            miss = ~np.isfinite(v)
            if miss.any():
                v = v.copy()
                v[miss] = _numeric_fallback(source, col, train_idx)
                pred[col] = v
        unrepaired |= miss
    return pred, unrepaired


def _defined_mask(task: Task, y_true_df: pd.DataFrame) -> np.ndarray:
    defined = np.ones(len(y_true_df), dtype=bool)
    for col in task.target_columns:
        yt = y_true_df[col]
        if task.metric_family == "classification":
            defined &= yt.notna().to_numpy()
        else:
            defined &= np.isfinite(pd.to_numeric(yt, errors="coerce").to_numpy(dtype=float))
    return defined


def _score(task, y_true_df, y_pred_df, mask) -> dict:
    return score_task(task, y_true_df[mask].reset_index(drop=True),
                      y_pred_df[mask].reset_index(drop=True))


def _dirty_subsets(cell, fold_ind, row_dirty, defined):
    """(name, mask) of the corrupted-row breakdowns."""
    task, dirty, fold_idx = cell.task, cell.dirty, cell.folds.test_idx
    entity_col = cell.ctx.entity_col
    # Split the corrupted rows by the state of the row's entity id:
    # trajectory methods can only use a track when they know whose it is.
    # id_spoofed rows carry a present but wrong id (another vessel's).
    if entity_col not in task.target_columns:
        id_missing = dirty[entity_col].iloc[fold_idx].isna().to_numpy()
        if "was_spoofed" in fold_ind.columns:
            spoofed = fold_ind["was_spoofed"].astype(bool).to_numpy()
        else:
            spoofed = np.zeros(len(fold_idx), dtype=bool)
        yield "id_known", row_dirty & ~id_missing & ~spoofed
        yield "id_missing", row_dirty & id_missing
        yield "id_spoofed", row_dirty & ~id_missing & spoofed
    for c in indicator_cols(task, fold_ind):
        yield c, fold_ind[c].astype(bool).to_numpy() & defined


def _predictions_frame(cell, y_pred_df, y_true_df, row_dirty, unrepaired) -> pd.DataFrame:
    fold_idx = cell.folds.test_idx
    pf = y_pred_df.add_prefix("y_pred_")
    pf["_row_index"] = cell.source["_row_index"].iloc[fold_idx].to_numpy()
    pf["_fold"] = "test"
    pf["_was_dirty"] = row_dirty
    pf["_unrepaired"] = unrepaired
    for col in cell.task.target_columns:
        pf[f"y_true_{col}"] = y_true_df[col].to_numpy()
        pf[f"y_dirty_{col}"] = cell.dirty[col].iloc[fold_idx].to_numpy()
    return pf


def _dirty_results(score, row_dirty, unrepaired, subsets) -> dict:
    n_dirty = int(row_dirty.sum())
    if not n_dirty:
        return {"test_dirty": {"n_dirty": 0}}
    out = {"test_dirty": {**score(row_dirty), "n_dirty": n_dirty,
                          "n_unrepaired": int((unrepaired & row_dirty).sum())}}
    for name, sub in subsets:
        if sub.any():
            out[f"test_dirty[{name}]"] = {**score(sub), "n": int(sub.sum()),
                                          "n_unrepaired": int((unrepaired & sub).sum())}
    return out


def evaluate(cell, y_pred_df: pd.DataFrame):
    """Score a cell's test predictions: (fold_results, predictions frame,
    n_dirty, n_clean)."""
    task, fold_idx = cell.task, cell.folds.test_idx
    y_pred_df, unrepaired = _fill_unrepaired(cell, y_pred_df.reset_index(drop=True))
    y_true_df = _y_true_test(task, cell.source, cell.indicators, fold_idx)

    # Only rows whose true value exists can be scored (e.g. Heading is often
    # missing in the source itself); counts and every subset use these rows.
    defined = _defined_mask(task, y_true_df)
    unrepaired = unrepaired & defined
    fold_ind = cell.indicators.iloc[fold_idx]
    corrupt = corrupt_mask(task, fold_ind)
    row_dirty = np.zeros(len(fold_idx), dtype=bool) if corrupt is None else corrupt & defined
    n_all = int(defined.sum())
    n_dirty = int(row_dirty.sum())
    n_clean = n_all - n_dirty

    score = partial(_score, task, y_true_df, y_pred_df)
    fold_results = {"test": {**score(defined), "n": n_all, "n_dirty": n_dirty,
                             "n_clean": n_clean, "n_unrepaired": int(unrepaired.sum())}}
    fold_results.update(_dirty_results(score, row_dirty, unrepaired,
                                       _dirty_subsets(cell, fold_ind, row_dirty, defined)))
    fold_results["test_clean"] = ({**score(~row_dirty & defined), "n_clean": n_clean}
                                  if n_clean else {"n_clean": 0})

    pf = _predictions_frame(cell, y_pred_df, y_true_df, row_dirty, unrepaired)
    return fold_results, pf, n_dirty, n_clean
