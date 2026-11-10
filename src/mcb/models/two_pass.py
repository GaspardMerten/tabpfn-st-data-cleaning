from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd

from ..metrics import circular_decompose, circular_reconstruct
from .featurize import datetimes_to_seconds, float32_safe, to_float_matrix


def row_select(X, idx):
    if isinstance(X, pd.DataFrame):
        return X.iloc[idx].reset_index(drop=True)
    return X[idx]


class Stage:
    """One model, or a sin/cos pair for a circular target in degrees."""

    def __init__(self, make_model: Callable[[], object], circular: bool):
        self.circular = circular
        if circular:
            self.m_sin = make_model()
            self.m_cos = make_model()
        else:
            self.m = make_model()

    @property
    def model_class(self) -> str:
        """Class name of the underlying model."""
        return type(self.m_sin if self.circular else self.m).__name__

    def fit(self, X, y_deg):
        y_deg = np.asarray(y_deg, dtype=float)
        if self.circular:
            s, c = circular_decompose(y_deg)
            self.m_sin.fit(X, s)
            self.m_cos.fit(X, c)
        else:
            self.m.fit(X, y_deg)
        return self

    def predict(self, X):
        if self.circular:
            return circular_reconstruct(self.m_sin.predict(X), self.m_cos.predict(X))
        return np.asarray(self.m.predict(X), dtype=float)


def prep_features(frame: pd.DataFrame, to_matrix: bool):
    """Model input: a float32-safe matrix for trees, or the frame for TabPFN
    with datetimes as epoch seconds and float32-safe numeric columns (TabPFN
    v3 casts to float32 before its GPU preprocessing); strings stay raw."""
    if to_matrix:
        return float32_safe(to_float_matrix(frame, list(frame.columns)))
    frame = datetimes_to_seconds(frame)
    num = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    if num:
        frame[num] = float32_safe(to_float_matrix(frame, num))
    return frame


class TwoPassRecover:
    """Stage 1 fills each target's gaps from the other columns; stage 2 learns
    clean targets from the filled frame on the (eligible) training rows."""

    def __init__(
        self,
        make_model: Callable[[], object],
        target_cols: list[str],
        *,
        circular_cols: Iterable[str] = (),
        to_matrix: bool = False,
    ):
        self.make_model = make_model
        self.target_cols = list(target_cols)
        self.circular_cols = set(circular_cols)
        self.to_matrix = bool(to_matrix)

    def _fill_gaps(self, X_frame: pd.DataFrame) -> dict[str, np.ndarray]:
        f1 = prep_features(X_frame[[x for x in X_frame.columns if x not in self.target_cols]],
                           self.to_matrix)
        filled = {}
        for c in self.target_cols:
            obs = X_frame[c].notna().to_numpy()
            col = pd.to_numeric(X_frame[c], errors="coerce").to_numpy(dtype=float)
            gap = ~obs
            if obs.sum() >= 2 and gap.any():
                obs_idx = np.where(obs)[0]
                stage1 = Stage(self.make_model, c in self.circular_cols).fit(
                    row_select(f1, obs_idx), col[obs_idx])
                gap_idx = np.where(gap)[0]
                col = col.copy()
                col[gap_idx] = stage1.predict(row_select(f1, gap_idx))
            filled[c] = col
        return filled

    def fit_predict(
        self,
        X_frame: pd.DataFrame,
        clean_targets: pd.DataFrame,
        train_idx: np.ndarray,
        test_idx: np.ndarray,
        denoise_train_mask: np.ndarray | None = None,
    ) -> pd.DataFrame:
        X_frame = X_frame.reset_index(drop=True)
        clean_targets = clean_targets.reset_index(drop=True)
        train_idx = np.asarray(train_idx, dtype=np.int64)
        test_idx = np.asarray(test_idx, dtype=np.int64)

        filled = self._fill_gaps(X_frame)
        df2 = X_frame.copy()
        for c in self.target_cols:
            df2[c] = filled[c]
        f2 = prep_features(df2, self.to_matrix)

        elig = train_idx
        if denoise_train_mask is not None:
            elig = elig[np.asarray(denoise_train_mask)[elig]]
        out: dict[str, np.ndarray] = {}
        self.n_denoise_train_ = 0   # rows the stage-2 denoiser fit on (max over targets)
        for c in self.target_cols:
            y_clean = pd.to_numeric(clean_targets[c], errors="coerce").to_numpy(dtype=float)
            valid = elig[np.isfinite(y_clean[elig])]
            if len(valid) == 0:
                out[c] = filled[c][test_idx]
                continue
            self.n_denoise_train_ = max(self.n_denoise_train_, len(valid))
            stage2 = Stage(self.make_model, c in self.circular_cols).fit(
                row_select(f2, valid), y_clean[valid])
            out[c] = stage2.predict(row_select(f2, test_idx))
        return pd.DataFrame({c: out[c] for c in self.target_cols})
