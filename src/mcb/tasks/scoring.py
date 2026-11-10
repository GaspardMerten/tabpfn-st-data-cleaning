from __future__ import annotations

import pandas as pd

from .. import metrics as M
from .catalog import Task


def score_task(task: Task, y_true: pd.DataFrame,
               y_pred: pd.DataFrame) -> dict[str, float]:
    family = task.metric_family
    col = task.target_columns[0]
    if family == "linear":
        m = M.regression_metrics(y_true[col], y_pred[col])
    elif family == "circular":
        m = {"circular_mae": M.circular_mae(y_true[col], y_pred[col]),
             "circular_median_ae": M.circular_median_ae(y_true[col], y_pred[col])}
        m.update({f"linear_{k}": v for k, v in
                  M.regression_metrics(y_true[col], y_pred[col]).items()})
    elif family == "haversine":
        lat, lon = task.target_columns
        m = M.haversine_metrics(y_true[lat], y_true[lon], y_pred[lat], y_pred[lon])
        m["latitude_mae"] = M.regression_metrics(y_true[lat], y_pred[lat])["mae"]
        m["longitude_mae"] = M.regression_metrics(y_true[lon], y_pred[lon])["mae"]
    elif family == "classification":
        # Case-insensitive: Baran (raha) may lower-case the values it returns.
        m = M.classification_metrics(y_true[col].astype(str).str.lower(),
                                     y_pred[col].astype(str).str.lower())
    else:
        raise ValueError(f"Unknown metric family: {family!r}")
    return m
