from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import (Transformation, TransformContext, _column_iqr, _corrupt_column,
                   _finisher, _require_columns)


@dataclass
class ColumnSpike(Transformation):
    column: str
    intensity: float = 4.0
    percentage: float = 0.02
    clip_to_observed: bool = True
    # Angles: the spike is an offset of 90-180 deg with a random sign, wrapped
    # (an IQR multiple would exceed 360 deg and clip every spike to 0 or 359).
    wrap_degrees: float | None = None
    # Non-negative magnitudes (SOG): spike upwards only, so a spike never
    # clips to 0 and looks like a moored vessel.
    positive_only: bool = False

    kind = "ColumnSpike"

    def apply(self, df, rng, ctx: TransformContext):
        _require_columns(df, self.kind, [self.column])
        iqr = _column_iqr(df[self.column])

        def corrupt(old, arr):
            k = len(old)
            if self.wrap_degrees is not None:
                sign = rng.choice([-1.0, 1.0], size=k)
                new = old + sign * rng.uniform(90.0, 180.0, size=k)
            else:
                sign = np.ones(k) if self.positive_only else rng.choice([-1.0, 1.0], size=k)
                new = old + sign * self.intensity * iqr
            return _finisher(arr, self.clip_to_observed, self.wrap_degrees)(new)

        out, mask = _corrupt_column(df, ctx, rng, self.column, self.percentage, corrupt)
        return out, {f"{self.column}_was_spiked": mask.astype(np.int8)}
