from __future__ import annotations

import os
from typing import NamedTuple

import numpy as np
import pandas as pd

from ..io import usable_cores
from ..models.featurize import to_float_matrix
from ..models.two_pass import Stage, TwoPassRecover, prep_features, row_select
from ..tasks.catalog import (
    BARAN,
    CIRCULAR_COLS,
    KALMAN,
    MAPMATCH,
    SINGLE_CLF,
    TWO_PASS,
    Task,
    corrupt_mask,
    true_labels,
)
from ..tasks.folds import Folds
from ..transformations.base import TransformContext

# Same core budget as XGBoost (the Slurm allocation; XGBoost always uses it),
# so runtimes compare like for like.
RF_NJOBS = int(os.environ.get("MCB_RF_NJOBS", str(usable_cores())))
RF_MAX_LEAF_NODES = int(os.environ.get("MCB_RF_MAX_LEAF_NODES", "4000"))


def _rf_reg_base(seed):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=RF_NJOBS)


def _rf_clf(seed):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=200, max_leaf_nodes=RF_MAX_LEAF_NODES,
                                  random_state=seed, n_jobs=RF_NJOBS)


def _xgb_reg_base(seed):
    from ..models.xgboost_models import XGBRegressorModel
    return XGBRegressorModel(seed)


def _xgb_clf(seed):
    from ..models.xgboost_models import XGBClassifierModel
    return XGBClassifierModel(seed)


def _tabpfn(kind: str, version: str):
    """Factory seed -> TabPFN model (kind 'Regressor' or 'Classifier'),
    subsampled to the version's training cap."""
    def make(seed):
        from ..models import tabpfn
        from ..models.wrappers import SamplingModelWrapper
        model = getattr(tabpfn, f"TabPFN{kind}Model")(version=version)
        return SamplingModelWrapper(model, max_rows=tabpfn.TRAIN_CAP_BY_VERSION[version], seed=seed)
    return make


BLACKBOX = {
    "random_forest": {"reg_base": _rf_reg_base, "clf": _rf_clf, "to_matrix": True},
    "xgboost":       {"reg_base": _xgb_reg_base, "clf": _xgb_clf, "to_matrix": True},
    **{f"tabpfn_{v}": {"reg_base": _tabpfn("Regressor", v),
                       "clf": _tabpfn("Classifier", v), "to_matrix": False}
       for v in ("v3", "v2_5", "v3_5")},
}

BASELINES = {"kalman", "kalman_filter", "baran", "map_match", "naive"}

ALL_METHODS = (list(BLACKBOX) + [f"{m}_1pass" for m in BLACKBOX]
               + sorted(BASELINES))


def base_method(method: str) -> str:
    return method.removesuffix("_1pass")


def method_supports(method: str, task: Task) -> bool:
    if method == "naive":
        return task.task_type == "regression" and TWO_PASS in task.methods
    if method in BASELINES:
        fam = {"kalman": KALMAN, "kalman_filter": KALMAN, "baran": BARAN,
               "map_match": MAPMATCH}[method]
        if fam not in task.methods:
            return False
        if method in ("kalman", "kalman_filter"):
            if task.metric_family == "haversine":
                return len(task.target_columns) == 2
            return len(task.target_columns) == 1
        return True
    if base_method(method) not in BLACKBOX:
        return False
    if method.endswith("_1pass") or task.task_type == "regression":
        return task.task_type == "regression" and TWO_PASS in task.methods
    return SINGLE_CLF in task.methods


class Cell(NamedTuple):
    """One (task, method) cell of a slice: everything a runner gets."""
    task: Task
    method: str
    dirty: pd.DataFrame
    indicators: pd.DataFrame
    source: pd.DataFrame
    folds: Folds
    feat_cols: list[str]
    ctx: TransformContext
    seed: int


def _features(cell: Cell, to_matrix: bool):
    return prep_features(cell.dirty[cell.feat_cols], to_matrix)


def _train_valid(y_df: pd.DataFrame, targets, train_idx):
    valid = np.ones(len(train_idx), dtype=bool)
    sub = y_df.iloc[train_idx].reset_index(drop=True)
    for col in targets:
        s = sub[col]
        if pd.api.types.is_numeric_dtype(s):
            valid &= np.isfinite(pd.to_numeric(s, errors="coerce").to_numpy(dtype=float))
        else:
            valid &= s.notna().to_numpy()
    return train_idx[valid]


def _run_two_pass(cell: Cell):
    meth = BLACKBOX[cell.method]
    targets = cell.task.target_columns
    cols = list(cell.feat_cols)
    for t in targets:
        if t not in cols and t in cell.dirty.columns:
            cols.append(t)
    tp = TwoPassRecover(lambda: meth["reg_base"](cell.seed), targets,
                        circular_cols=CIRCULAR_COLS & set(targets),
                        to_matrix=meth["to_matrix"])
    y_pred_df = tp.fit_predict(cell.dirty[cols].reset_index(drop=True),
                               cell.source[targets].reset_index(drop=True),
                               cell.folds.train_idx, cell.folds.test_idx,
                               denoise_train_mask=corrupt_mask(cell.task, cell.indicators))
    return y_pred_df, int(tp.n_denoise_train_), type(tp).__name__


def _run_single_clf(cell: Cell):
    meth = BLACKBOX[base_method(cell.method)]
    col = cell.task.target_columns[0]
    X_full = _features(cell, meth["to_matrix"])
    y_df = pd.DataFrame({col: true_labels(cell.task, cell.source, cell.indicators, col)
                         .to_numpy()})
    tr = _train_valid(y_df, [col], cell.folds.train_idx)
    model = meth["clf"](cell.seed)
    model.fit(row_select(X_full, tr), np.asarray(y_df[col].iloc[tr].astype(str)))
    pred = model.predict(row_select(X_full, cell.folds.test_idx))
    return pd.DataFrame({col: pred}), len(tr), type(model).__name__


def _run_single_reg(cell: Cell):
    meth = BLACKBOX[base_method(cell.method)]
    X_full = _features(cell, meth["to_matrix"])
    y_df = cell.source[cell.task.target_columns].reset_index(drop=True)
    corrupt = corrupt_mask(cell.task, cell.indicators)
    out = {}
    n_used = 0
    for col in cell.task.target_columns:
        tr = _train_valid(y_df, [col], cell.folds.train_idx)
        if corrupt is not None and corrupt[tr].any():
            tr = tr[corrupt[tr]]
        n_used = max(n_used, len(tr))
        model = Stage(lambda: meth["reg_base"](cell.seed), circular=col in CIRCULAR_COLS)
        model.fit(row_select(X_full, tr),
                  pd.to_numeric(y_df[col].iloc[tr], errors="coerce").to_numpy(float))
        out[col] = np.asarray(model.predict(row_select(X_full, cell.folds.test_idx)), float)
    # n_train: rows the model actually fit on (corrupted training rows).
    return pd.DataFrame(out), n_used, model.model_class


def _noise_var(r: np.ndarray) -> float:
    """Variance of the noise on the corrupted rows only (MAD of the nonzero
    residuals, at least 1): a per-point GPS error scale rather than an
    average over exact and noisy rows."""
    r = r[np.isfinite(r)]
    r = r[np.abs(r) > 1e-9]
    if len(r) < 2:
        return 1.0
    return max((1.4826 * float(np.median(np.abs(r)))) ** 2, 1.0)


def _gps_noise_sigma(cell: Cell, lat_col: str, lon_col: str) -> float:
    """Robust per-axis sigma (metres) of dirty - clean on the training rows."""
    from ..models.kalman import KalmanCV2D
    dirty, source, tr = cell.dirty, cell.source, cell.folds.train_idx
    m_lat, m_lon = KalmanCV2D._scales(np.nanmean(source[lat_col].to_numpy(float)))
    re = (dirty[lon_col].to_numpy(float)[tr] - source[lon_col].to_numpy(float)[tr]) * m_lon
    rn = (dirty[lat_col].to_numpy(float)[tr] - source[lat_col].to_numpy(float)[tr]) * m_lat
    return float(np.sqrt(0.5 * (_noise_var(re) + _noise_var(rn))))


def _run_map_match(cell: Cell):
    """Like the other runners, plus the run info (radius, sigma, OSRM stats)."""
    from ..models.map_match import (
        OSRM_DATA,
        OSRM_MAX_POINTS,
        OSRM_MAX_RADIUS,
        OSRM_URL,
        STATS,
        map_match_recover,
    )
    lat_col, lon_col = cell.task.target_columns
    ent, tcol = cell.ctx.entity_col, cell.ctx.time_col
    sub = cell.dirty[[ent, tcol, lat_col, lon_col]].reset_index(drop=True)
    sigma = _gps_noise_sigma(cell, lat_col, lon_col)
    radius = float(np.clip(sigma, 5.0, OSRM_MAX_RADIUS))  # server limit
    before = dict(STATS)
    # Only the trajectories of entities with scored (test) rows are matched:
    # the gate below then counts the chunks that matter, and OSRM (rate
    # limited) gets no calls whose answer is thrown away. Other rows keep
    # their dirty value (they are not scored).
    test_idx = cell.folds.test_idx
    keep = sub[ent].isin(pd.unique(sub[ent].iloc[test_idx].dropna())).to_numpy()
    y_full = sub[[lat_col, lon_col]].astype(float).copy()
    if keep.any():
        y_part = map_match_recover(sub[keep], ent, tcol, lat_col, lon_col, radius_m=radius)
        y_full.loc[keep, [lat_col, lon_col]] = y_part.to_numpy()
    n_ch = STATS["chunks"] - before["chunks"]
    n_err = STATS["chunks_error"] - before["chunks_error"]
    # Server failures (rate limits, timeouts) would silently turn map matching
    # into linear interpolation: fail the cell so it is rerun instead.
    if n_ch and n_err / n_ch > 0.02:
        raise RuntimeError(f"OSRM failed on {n_err}/{n_ch} chunks (>2%); rerun this cell")
    info = {"radius_m": radius, "sigma_m": sigma, "max_radius_m": OSRM_MAX_RADIUS,
            "osrm_url": OSRM_URL, "osrm_data": OSRM_DATA, "max_points": OSRM_MAX_POINTS, **{k: STATS[k] - before[k] for k in before}}
    return (y_full.iloc[test_idx].reset_index(drop=True), len(cell.folds.train_idx),
            "MapMatchRecover", info)


def _run_naive(cell: Cell):
    from ..models.naive import naive_recover
    ent, tcol = cell.ctx.entity_col, cell.ctx.time_col
    targets = cell.task.target_columns
    y_pred_df = naive_recover(cell.dirty, entity_col=ent, time_col=tcol,
                              target_cols=targets, test_idx=cell.folds.test_idx,
                              circular_cols=CIRCULAR_COLS & set(targets))
    return y_pred_df, 0, "NaiveRecover"


def _kalman_matrix(dirty, cols, entity, value_cols):
    """Float matrix of `cols` with gaps and missing ids as NaN. A missing id
    must stay NaN (never one shared fake trajectory)."""
    X_full = to_float_matrix(dirty, cols)
    for c in value_cols + [entity]:
        X_full[~dirty[c].notna().to_numpy(), cols.index(c)] = np.nan
    return X_full


def _run_kalman_2d(cell: Cell):
    from ..models.kalman import KalmanCV2D
    lat_col, lon_col = cell.task.target_columns
    entity, tcol = cell.ctx.entity_col, cell.ctx.time_col
    X_full = _kalman_matrix(cell.dirty, [tcol, entity, lat_col, lon_col], entity,
                            [lat_col, lon_col])
    model = KalmanCV2D(time_idx=-4, entity_idx=-3, lat_idx=-2, lon_idx=-1,
                       smooth=(cell.method != "kalman_filter"))
    y_df = cell.source[[lat_col, lon_col]].reset_index(drop=True)
    tr = _train_valid(y_df, [lat_col, lon_col], cell.folds.train_idx)
    model.fit(X_full[tr], y_df.iloc[tr].to_numpy(dtype=float))
    pred = model.predict(X_full[cell.folds.test_idx])
    return pd.DataFrame({lat_col: pred[:, 0], lon_col: pred[:, 1]}), len(tr), type(model).__name__


def _run_kalman(cell: Cell):
    if len(cell.task.target_columns) == 2:
        return _run_kalman_2d(cell)
    from ..models.kalman import KalmanCV
    target = cell.task.target_columns[0]
    entity, tcol = cell.ctx.entity_col, cell.ctx.time_col
    track = (tcol, entity, target)
    cols = [c for c in cell.feat_cols if c not in track] + list(track)
    X_full = _kalman_matrix(cell.dirty, cols, entity, [target])
    mode = "circular" if target in CIRCULAR_COLS else "linear"
    model = KalmanCV(noisy_target_idx=-1, entity_idx=-2, time_idx=-3, mode=mode,
                     smooth=(cell.method != "kalman_filter"))
    y_df = cell.source[[target]].reset_index(drop=True)
    tr = _train_valid(y_df, [target], cell.folds.train_idx)
    model.fit(X_full[tr], pd.to_numeric(y_df[target].iloc[tr], errors="coerce").to_numpy(float))
    pred = model.predict(X_full[cell.folds.test_idx])
    return pd.DataFrame({target: pred}), len(tr), type(model).__name__


def _runner_for(cell: Cell):
    method = cell.method
    if method == "naive":
        return _run_naive
    if method in ("kalman", "kalman_filter"):
        return _run_kalman
    if method.endswith("_1pass"):
        return _run_single_reg
    if cell.task.task_type == "classification":
        return _run_single_clf
    return _run_two_pass


def _hyperparameters(method: str) -> dict:
    """What a method was run with, stored in every run record."""
    base = base_method(method)
    if base == "random_forest":
        return {"n_estimators": 200, "clf_max_leaf_nodes": RF_MAX_LEAF_NODES,
                "n_jobs": RF_NJOBS, "missing": "native NaN"}
    if base == "xgboost":
        from ..models.xgboost_models import PARAMS
        return {**PARAMS, "missing": "native NaN"}
    if base.startswith("tabpfn"):
        from ..models import tabpfn as _tp
        v = base[len("tabpfn_"):]
        return {"version": v, "backend": _tp.BACKEND,
                "train_cap": _tp.TRAIN_CAP_BY_VERSION[v],
                "predict_chunk": _tp.PREDICT_ROW_CAP,
                "native_class_limit": _tp.NATIVE_CLASS_LIMIT[v]}
    return {}


def fit_predict(cell: Cell):
    """(y_pred_df, n_train, model_class, hyperparameters, extras)."""
    if cell.method == "baran":
        from ..models.baran import run_baran_task
        y_pred_df, n_train, hyper = run_baran_task(cell)
        return y_pred_df, n_train, "Baran", hyper, {}
    if cell.method == "map_match":
        y_pred_df, n_train, model_class, info = _run_map_match(cell)
        return y_pred_df, n_train, model_class, {}, {"map_match": info}
    return (*_runner_for(cell)(cell), _hyperparameters(cell.method), {})
