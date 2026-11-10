from __future__ import annotations

import numpy as np

from ..io import usable_cores

# Fixed, untuned configuration (stored in every run record). NaN is XGBoost's
# native missing value.
PARAMS = {"n_estimators": 300, "max_depth": 8, "learning_rate": 0.1,
          "subsample": 0.9, "colsample_bytree": 0.9, "tree_method": "hist"}


def _make(cls_name: str, seed: int):
    import xgboost
    return getattr(xgboost, cls_name)(**PARAMS, random_state=seed, n_jobs=usable_cores())


class XGBRegressorModel:
    def __init__(self, seed: int):
        self._model = _make("XGBRegressor", seed)

    def fit(self, X, y):
        self._model.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
        return self

    def predict(self, X):
        return self._model.predict(np.asarray(X, dtype=float))


class XGBClassifierModel:
    """String labels encoded as 0..K-1 (XGBoost needs contiguous ints)."""

    def __init__(self, seed: int):
        self._model = _make("XGBClassifier", seed)
        self._classes: np.ndarray | None = None

    def fit(self, X, y):
        y = np.asarray(y).astype(str)
        self._classes, y_enc = np.unique(y, return_inverse=True)
        self._model.fit(np.asarray(X, dtype=float), y_enc)
        return self

    def predict(self, X):
        return self._classes[self._model.predict(np.asarray(X, dtype=float)).astype(int)]
