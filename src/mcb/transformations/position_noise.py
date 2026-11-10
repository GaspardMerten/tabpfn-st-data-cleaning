from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import (Transformation, TransformContext, _finisher, _keep_changed,
                   _perturb, _require_columns, _select_rows)

_METRES_PER_DEGREE_LAT = 111_000.0


@dataclass
class PositionNoise(Transformation):
    sigma_m: float
    percentage: float = 0.20
    clip_to_observed: bool = True

    kind = "PositionNoise"

    def apply(self, df, rng, ctx: TransformContext):
        cols = [ctx.lat_col, ctx.lon_col]
        _require_columns(df, self.kind, cols)
        out = df.copy()
        lat, lon = (pd.to_numeric(out[c], errors="coerce").to_numpy() for c in cols)
        cos_lat = max(1e-6, float(np.cos(np.radians(float(np.nanmedian(lat))))))
        sigmas = (self.sigma_m / _METRES_PER_DEGREE_LAT,
                  self.sigma_m / (_METRES_PER_DEGREE_LAT * cos_lat))
        arrs = (lat.astype(float), lon.astype(float))
        mask = _select_rows(rng, ctx, cols, np.isfinite(arrs[0]) & np.isfinite(arrs[1]),
                            self.percentage)
        moved = [np.zeros(len(out), dtype=bool) for _ in cols]
        if mask.any():
            # Latitude perturbed (all redraws) before longitude.
            for arr, sigma, ch in zip(arrs, sigmas, moved):
                old = arr[mask].copy()
                new = _perturb(old, lambda k: rng.normal(0.0, sigma, size=k),
                               _finisher(arr, self.clip_to_observed))
                ch[mask] = new != old
                arr[mask] = new
            for c, arr in zip(cols, arrs):
                out[c] = arr
        mask = _keep_changed(ctx, cols, mask, moved[0] | moved[1])
        return out, {f"{c}_was_noised": (mask & ch).astype(np.int8)
                     for c, ch in zip(cols, moved)}
