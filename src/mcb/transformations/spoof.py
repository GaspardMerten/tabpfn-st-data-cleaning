from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import (Transformation, TransformContext, _entities_to_pick, _require_columns,
                   _window_length)


@dataclass
class Spoofing(Transformation):
    identity_col: str = "MMSI"
    percentage_of_entities: float = 0.05
    min_duration_s: int = 60
    max_duration_s: int = 900

    kind = "Spoofing"

    def apply(self, df, rng, ctx: TransformContext):
        _require_columns(df, self.kind, [self.identity_col])
        out = df.copy()
        ids = out[self.identity_col].to_numpy()
        # A missing id is not an identity: never spoof it, never use it as impostor.
        entities = pd.Series(out[self.identity_col].dropna().unique())
        if len(entities) >= 2:
            out[self.identity_col], was_spoofed, true_id = self._spoof(ids, entities, rng)
        else:
            was_spoofed = np.zeros(len(out), dtype=np.int8)
            true_id = np.array([None] * len(out), dtype=object)
        return out, {"was_spoofed": was_spoofed, "spoofing_true_id": true_id}

    def _spoof(self, ids: np.ndarray, entities: pd.Series, rng: np.random.Generator
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(ids, was_spoofed, true_id): a window of each victim's reports
        carries another entity's id."""
        identity = ids.copy()
        was_spoofed = np.zeros(len(ids), dtype=np.int8)
        true_id = np.array([None] * len(ids), dtype=object)
        for victim in _entities_to_pick(rng, entities, self.percentage_of_entities):
            idx = np.where(ids == victim)[0]
            if len(idx) < 2:
                continue
            length = min(_window_length(rng, self.min_duration_s, self.max_duration_s),
                         len(idx))
            start = int(rng.integers(0, max(1, len(idx) - length + 1)))
            window = idx[start:start + length]
            impostor = rng.choice([e for e in entities if e != victim])
            true_id[window] = victim
            was_spoofed[window] = 1
            identity[window] = impostor
        return identity, was_spoofed, true_id
