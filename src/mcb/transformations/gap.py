from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .base import Transformation, TransformContext, _remove_values, _require_columns, _window_length


@dataclass
class ColumnGap(Transformation):
    columns: list[str] = field(default_factory=list)
    percentage: float = 0.10
    min_duration_s: int = 60
    max_duration_s: int = 900

    kind = "ColumnGap"

    def apply(self, df, rng, ctx: TransformContext):
        _require_columns(df, self.kind, self.columns)
        out = df.copy()
        if self.percentage >= 1.0:
            gap_mask = np.ones(len(out), dtype=bool)
        else:
            gap_mask = self._gap_mask(out[ctx.entity_col].to_numpy(), rng)
        return out, _remove_values(out, self.columns, gap_mask, "was_gapped")

    def _gap_mask(self, ent: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Non-overlapping windows of consecutive reports per entity, until
        `percentage` of its rows are covered (or 50 placement attempts)."""
        gap_mask = np.zeros(len(ent), dtype=bool)
        for idx in pd.Series(ent).groupby(ent).groups.values():
            idx = np.asarray(list(idx), dtype=np.int64)
            ne = len(idx)
            if ne < 2:
                continue
            target_rows = max(1, int(round(self.percentage * ne)))
            placed = 0
            for _ in range(50):
                if placed >= target_rows:
                    break
                length = _window_length(rng, self.min_duration_s, self.max_duration_s)
                length = min(length, target_rows - placed, ne - 1)
                if length <= 0:
                    break
                start = int(rng.integers(0, max(1, ne - length + 1)))
                window = idx[start:start + length]
                if not gap_mask[window].any():
                    gap_mask[window] = True
                    placed += length
        return gap_mask
