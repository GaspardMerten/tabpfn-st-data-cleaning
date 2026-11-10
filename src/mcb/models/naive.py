from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from ..metrics import circular_reconstruct
from .featurize import to_float


def _interp_entity(t: np.ndarray, vals: np.ndarray) -> np.ndarray:
    out = vals.copy()
    obs = np.isfinite(vals)
    miss = ~obs
    if not miss.any():
        return out
    if obs.sum() == 1:
        out[miss] = vals[obs][0]
        return out
    order = np.argsort(t[obs], kind="stable")
    out[miss] = np.interp(t[miss], t[obs][order], vals[obs][order])
    return out


def _interp_tracks(t: np.ndarray, vals: np.ndarray, groups, stat) -> np.ndarray:
    """Per-entity time interpolation; rows still missing get `stat` of the
    observed values (0 when there is none)."""
    fallback = float(stat(vals)) if np.isfinite(vals).any() else 0.0
    pred = vals.copy()
    for _, idx in groups.items():
        idx = np.asarray(idx, dtype=np.int64)
        sub = vals[idx]
        if np.isfinite(sub).any():
            pred[idx] = _interp_entity(t[idx], sub)
    pred[~np.isfinite(pred)] = fallback
    return pred


def naive_recover(
    dirty: pd.DataFrame,
    *,
    entity_col: str,
    time_col: str,
    target_cols: list[str],
    test_idx: np.ndarray,
    circular_cols: Iterable[str] = (),
) -> pd.DataFrame:
    circular = set(circular_cols)
    t = to_float(dirty[time_col])
    # Rows with a missing entity id belong to no track: they keep their own
    # value when observed and get the fallback otherwise (groupby drops NaN).
    ent = dirty[entity_col].to_numpy()
    groups = pd.Series(np.arange(len(dirty))).groupby(ent, dropna=True).groups

    out: dict[str, np.ndarray] = {}
    for c in target_cols:
        vals = pd.to_numeric(dirty[c], errors="coerce").to_numpy(dtype=float)
        if c in circular:
            rad = np.radians(vals)
            pred = circular_reconstruct(_interp_tracks(t, np.sin(rad), groups, np.nanmean),
                                        _interp_tracks(t, np.cos(rad), groups, np.nanmean))
        else:
            pred = _interp_tracks(t, vals, groups, np.nanmedian)
        out[c] = pred[np.asarray(test_idx, dtype=np.int64)]
    return pd.DataFrame(out)
