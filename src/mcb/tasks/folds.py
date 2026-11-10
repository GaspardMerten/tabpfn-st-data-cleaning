from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

REGIMES = ("streaming", "historical")
TEST_FRAC = 0.30


@dataclass
class Folds:
    train_idx: np.ndarray
    test_idx:  np.ndarray
    regime:    str = "streaming"


def _entity_order(groups: np.ndarray) -> np.ndarray:
    """Distinct non-missing group ids, in first-appearance order."""
    return pd.unique(pd.Series(groups).dropna())


def _is_held(groups: np.ndarray, test_groups) -> np.ndarray:
    # pd.isin matches NaN to NaN (set membership does not).
    return pd.Series(groups).isin(list(test_groups)).to_numpy()


def _nonzero(mask: np.ndarray) -> np.ndarray:
    return np.nonzero(mask)[0].astype(np.int64)


def _contiguous_folds(n: int, regime: str) -> Folds:
    n_test = min(max(1, int(round(n * TEST_FRAC))), n - 1)
    if regime == "streaming":
        split = n - n_test
        train_idx = np.arange(0, split, dtype=np.int64)
        test_idx = np.arange(split, n, dtype=np.int64)
    else:
        start = max(1, (n - n_test) // 2)
        end = min(n, start + n_test)
        test_idx = np.arange(start, end, dtype=np.int64)
        train_idx = np.concatenate([np.arange(0, start, dtype=np.int64),
                                    np.arange(end, n, dtype=np.int64)])
    return Folds(train_idx=train_idx, test_idx=test_idx, regime=regime)


def _group_folds(groups: np.ndarray, regime: str) -> Folds | None:
    """Hold out whole entities, picked by a contiguous split of their order.
    Rows without a group id never join a held-out entity."""
    order = _entity_order(groups)
    if len(order) < 2:
        return None
    ent = make_folds(len(order), regime=regime)
    is_test = _is_held(groups, order[ent.test_idx])
    test_idx, train_idx = _nonzero(is_test), _nonzero(~is_test)
    if not len(test_idx) or not len(train_idx):
        return None
    return Folds(train_idx=train_idx, test_idx=test_idx, regime=regime)


def make_folds(n: int, *, regime: str = "streaming",
               groups: np.ndarray | None = None) -> Folds:
    if n <= 0:
        raise ValueError(f"make_folds: n must be > 0 (got {n})")
    if regime not in REGIMES:
        raise ValueError(f"make_folds: regime must be one of {REGIMES} (got {regime!r})")
    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) != n:
            raise ValueError("make_folds: len(groups) must equal n")
        folds = _group_folds(groups, regime)
        if folds is not None:
            return folds
    return _contiguous_folds(n, regime)


def make_entity_window_folds(n: int, *, regime: str = "streaming",
                             groups: np.ndarray,
                             test_groups=None) -> Folds:
    groups = np.asarray(groups)
    if len(groups) != n:
        raise ValueError("make_entity_window_folds: len(groups) must equal n")
    window = make_folds(n, regime=regime)
    if test_groups is None:
        order = _entity_order(groups)
        if len(order) < 2:
            return make_folds(n, regime=regime, groups=groups)
        ent = make_folds(len(order), regime="historical")
        test_groups = order[ent.test_idx].tolist()
    in_window = np.zeros(n, dtype=bool)
    in_window[window.test_idx] = True
    is_held = _is_held(groups, test_groups)
    test_idx = _nonzero(in_window & is_held)
    train_idx = _nonzero(~in_window & ~is_held)
    if not len(test_idx) or not len(train_idx):
        return make_folds(n, regime=regime, groups=groups)
    return Folds(train_idx=train_idx, test_idx=test_idx, regime=regime)
