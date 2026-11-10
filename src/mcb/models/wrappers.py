from __future__ import annotations

import numpy as np


class SamplingModelWrapper:
    """Fits on a seeded random subsample of at most max_rows rows."""

    def __init__(self, model, max_rows: int, seed: int):
        self.model = model
        self.max_rows = int(max_rows)
        self.seed = int(seed)

    def fit(self, X, y):
        if len(X) > self.max_rows:
            rng = np.random.RandomState(self.seed)
            idx = rng.choice(len(X), self.max_rows, replace=False)
            X = X[idx] if isinstance(X, np.ndarray) else X.iloc[idx]
            y = y[idx] if isinstance(y, np.ndarray) else y.iloc[idx]
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)
