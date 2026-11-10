from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
)

EARTH_R_M = 6_371_000


def haversine(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return EARTH_R_M * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def circular_decompose(degrees) -> tuple[np.ndarray, np.ndarray]:
    rad = np.radians(np.asarray(degrees, dtype=float))
    return np.sin(rad), np.cos(rad)


def circular_reconstruct(sin_vals, cos_vals) -> np.ndarray:
    return np.degrees(np.arctan2(sin_vals, cos_vals)) % 360


def _circular_abs_diff(y_true_deg: np.ndarray, y_pred_deg: np.ndarray) -> np.ndarray:
    diff = np.mod(y_pred_deg - y_true_deg, 360.0)
    return np.minimum(diff, 360.0 - diff)


def _finite_pair(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    return yt[mask], yp[mask]


def _circular_agg(agg, y_true_deg, y_pred_deg) -> float:
    yt, yp = _finite_pair(y_true_deg, y_pred_deg)
    if not len(yt):
        return float("nan")
    return float(agg(_circular_abs_diff(yt, yp)))


def circular_mae(y_true_deg, y_pred_deg) -> float:
    return _circular_agg(np.mean, y_true_deg, y_pred_deg)


def circular_median_ae(y_true_deg, y_pred_deg) -> float:
    return _circular_agg(np.median, y_true_deg, y_pred_deg)


def classification_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy":        float(accuracy_score(y_true, y_pred)),
        "f1_macro":        float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted":     float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro":    float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    yt, yp = _finite_pair(y_true, y_pred)
    if len(yt) == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "median_ae": float("nan")}
    res = yt - yp
    return {
        "mae":       float(mean_absolute_error(yt, yp)),
        "rmse":      float(np.sqrt(np.mean(res ** 2))),
        "median_ae": float(np.median(np.abs(res))),
    }


def haversine_metrics(lat_true, lon_true, lat_pred, lon_pred) -> dict[str, float]:
    d = haversine(lat_true, lon_true, lat_pred, lon_pred)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return {"haversine_mae_m": float("nan"), "haversine_median_m": float("nan"),
                "haversine_p95_m": float("nan")}
    return {
        "haversine_mae_m":     float(np.mean(d)),
        "haversine_median_m":  float(np.median(d)),
        "haversine_p95_m":     float(np.percentile(d, 95)),
    }
