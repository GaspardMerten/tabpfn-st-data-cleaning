from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import (Transformation, TransformContext, _corrupt_column, _finisher, _perturb,
                   _require_columns)


def _median_consecutive_delta(s: pd.Series, entity: pd.Series) -> float:
    arr = pd.to_numeric(s, errors="coerce").to_numpy()
    diffs = pd.Series(arr).groupby(np.asarray(entity)).diff().abs().to_numpy()
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) == 0:
        return 0.0
    return float(np.median(diffs))


@dataclass
class ColumnNoise(Transformation):
    column: str
    intensity: float = 1.0
    percentage: float = 0.20
    clip_to_observed: bool = True
    sigma: float | None = None
    wrap_degrees: float | None = None

    kind = "ColumnNoise"

    def apply(self, df, rng, ctx: TransformContext):
        _require_columns(df, self.kind, [self.column])
        sigma = self._sigma(df[self.column], df[ctx.entity_col])

        def corrupt(old, arr):
            finish = _finisher(arr, self.clip_to_observed, self.wrap_degrees)
            return _perturb(old, lambda k: rng.normal(0.0, sigma, size=k), finish)

        out, mask = _corrupt_column(df, ctx, rng, self.column, self.percentage, corrupt)
        return out, {f"{self.column}_was_noised": mask.astype(np.int8)}

    def _sigma(self, col: pd.Series, entity: pd.Series) -> float:
        if self.sigma is not None:
            sigma = float(self.sigma)
        else:
            sigma = self.intensity * _median_consecutive_delta(col, entity)
        if sigma <= 0:
            arr = pd.to_numeric(col, errors="coerce").to_numpy()
            sigma = (np.nanstd(arr) or 1.0) * 0.01 * self.intensity
        return sigma
