from __future__ import annotations

import numpy as np
import pandas as pd


def epoch_seconds(s: pd.Series) -> np.ndarray:
    """Datetime series as float epoch seconds, NaT as NaN."""
    arr = s.to_numpy(dtype="datetime64[ns]").astype("int64").astype(float) / 1e9
    arr[pd.isna(s).to_numpy()] = np.nan
    return arr


def to_float(s: pd.Series) -> np.ndarray:
    """Datetimes as epoch seconds, anything else coerced to float (NaN when
    not numeric)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return epoch_seconds(s)
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)


def _string_codes(s: pd.Series) -> np.ndarray:
    h = pd.util.hash_array(s.astype(str).to_numpy(), encoding="utf-8")
    arr = (h & ((1 << 53) - 1)).astype(np.int64).astype(float)
    arr[pd.isna(s).to_numpy()] = np.nan
    return arr


def to_float_matrix(df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    out = np.empty((len(df), len(feature_cols)), dtype=float)
    for i, col in enumerate(feature_cols):
        s = df[col]
        numeric = pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_numeric_dtype(s)
        arr = to_float(s) if numeric else _string_codes(s)
        # Missing stays NaN: RF (scikit-learn >= 1.4) and XGBoost handle it
        # natively. Encoding it as 0 would make a gapped SOG look like a
        # stationary vessel.
        out[:, i] = np.where(np.isfinite(arr), arr, np.nan)
    return out


def float32_safe(X: np.ndarray) -> np.ndarray:
    """Tree models (scikit-learn, XGBoost) and TabPFN v3 cast X to float32,
    whose spacing is 128 s at epoch ~1.7e9 and merges nearby MMSIs. Re-origin each column that
    float32 cannot hold exactly; dense-rank integer columns (ids) still lossy.
    Continuous columns stay shifted: merging values closer than float32
    spacing is harmless, while ranks would place a test row by the other rows
    in the matrix. The matrix must be built once for train and test together,
    as every caller does, so the maps agree."""
    X = X.copy()
    for j in range(X.shape[1]):
        c = X[:, j]
        fin = np.isfinite(c)
        u = np.unique(c[fin])
        if np.unique(u.astype(np.float32)).size == u.size:
            continue
        shifted = c - u[0]
        if (not np.all(u == np.round(u))
                or np.unique(shifted[fin].astype(np.float32)).size == u.size):
            X[:, j] = shifted
        else:
            X[:, j] = np.where(fin, np.searchsorted(u, c), np.nan)
    return X


def datetimes_to_seconds(df: pd.DataFrame) -> pd.DataFrame:
    """Frame for TabPFN: the local package refuses datetime columns. They
    become epoch seconds like the tree models' time (re-origined for float32
    by the caller), not TabPFN's calendar expansion, so every learned model
    sees the same information."""
    df = df.reset_index(drop=True)
    dt = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    if not dt:
        return df
    df = df.copy()
    for c in dt:
        df[c] = epoch_seconds(df[c])
    return df
