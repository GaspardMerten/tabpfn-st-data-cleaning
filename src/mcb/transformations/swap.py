from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import Transformation, TransformContext, _keep_changed, _require_columns, _select_rows


@dataclass
class ColumnSwap(Transformation):
    column: str = ""
    percentage: float = 0.20

    kind = "ColumnSwap"

    def apply(self, df, rng, ctx: TransformContext):
        _require_columns(df, self.kind, [self.column])
        out = df.copy()
        present = out[self.column].notna().to_numpy()
        sel = _select_rows(rng, ctx, [self.column], present, self.percentage)
        changed = np.zeros(len(out), dtype=bool)
        idx = np.where(sel)[0]
        pool = np.where(present)[0]
        if len(idx) and len(pool) >= 2:
            col = out[self.column].to_numpy(copy=True)
            donor = self._donors(col, idx, pool, rng)
            done = donor >= 0
            col[idx[done]] = col[donor[done]]
            out[self.column] = col
            changed[idx[done]] = True
        changed = _keep_changed(ctx, [self.column], sel, changed)
        return out, {f"{self.column}_was_swapped": changed.astype(np.int8)}

    @staticmethod
    def _donors(col: np.ndarray, idx: np.ndarray, pool: np.ndarray,
                rng: np.random.Generator) -> np.ndarray:
        """For each selected row, a random present row holding a different
        value (-1 if none), so every swap is an actual error (a permutation
        among the selected rows would leave most values of a binary column
        unchanged)."""
        s = pd.Series(col)
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            s = s + 0.0          # -0.0 and 0.0 are the same value
        key = s.astype(str).to_numpy()
        donor = np.full(len(idx), -1, dtype=np.int64)
        pool_key = key[pool]
        for v in sorted(set(key[idx].tolist())):
            rows = np.where(key[idx] == v)[0]
            donors = pool[pool_key != v]
            if len(donors):
                donor[rows] = donors[rng.integers(0, len(donors), size=len(rows))]
        return donor
