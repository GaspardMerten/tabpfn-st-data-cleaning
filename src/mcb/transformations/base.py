from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np
import pandas as pd


@dataclass
class TransformContext:
    entity_col: str
    time_col: str
    lat_col: str
    lon_col: str
    # column -> cells already corrupted by a value operator.
    _reserved: dict = field(default_factory=dict)


class Transformation(ABC):
    kind: str = ""

    @abstractmethod
    def apply(
        self,
        df: pd.DataFrame,
        rng: np.random.Generator,
        ctx: TransformContext,
    ) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
        pass

    def to_dict(self) -> dict:
        return {"kind": self.kind, **self._params()}

    def _params(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}


def _require_columns(df: pd.DataFrame, kind: str, columns: Iterable[str]) -> None:
    for c in columns:
        if c not in df.columns:
            raise KeyError(f"{kind}: column {c!r} not in frame")


def _remove_values(out: pd.DataFrame, columns: list[str], mask: np.ndarray,
                   suffix: str) -> dict[str, np.ndarray]:
    """Blank `mask` in `columns`; the indicator flags only values that were
    present (a value already missing in the input is not a corruption)."""
    present = {c: out[c].notna().to_numpy() for c in columns}
    for c in columns:
        # A bool column stays categorical (True/False/None), not 1.0/0.0/NaN.
        if (pd.api.types.is_numeric_dtype(out[c])
                and not pd.api.types.is_bool_dtype(out[c])):
            arr = pd.to_numeric(out[c], errors="coerce").to_numpy(dtype=float)
            arr[mask] = np.nan
            out[c] = arr
        else:
            col = out[c].astype("object").to_numpy()
            col[mask] = None
            out[c] = col
    return {f"{c}_{suffix}": (mask & present[c]).astype(np.int8) for c in columns}


def _window_length(rng: np.random.Generator, min_duration_s: int,
                   max_duration_s: int) -> int:
    """Window length in reports (at most one report per minute after the
    per-minute dedup of the sources)."""
    return int(rng.integers(max(1, min_duration_s // 60),
                            max(2, max_duration_s // 60) + 1))


def _entities_to_pick(
    rng: np.random.Generator,
    entities: Iterable,
    fraction: float,
) -> list:
    pool = pd.Series(list(entities)).dropna().unique()
    n = min(max(1, int(round(float(fraction) * len(pool)))), len(pool))
    chosen = rng.choice(pool, size=n, replace=False)
    # Sorted, so later RNG draws never depend on set hashing.
    return sorted(chosen.tolist(), key=str)


def _column_iqr(s: pd.Series) -> float:
    arr = pd.to_numeric(s, errors="coerce").to_numpy()
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return 1.0
    q1, q3 = np.percentile(arr, [25, 75])
    return float(q3 - q1) or 1.0


def _select_rows(rng: np.random.Generator, ctx: TransformContext,
                 columns: list[str], eligible: np.ndarray,
                 fraction: float) -> np.ndarray:
    """Exactly round(fraction * present) cells, present counted when the
    operator runs (after gaps, including cells corrupted by earlier value
    operators), drawn among the cells not yet corrupted, so later operators on
    a column still reach their rate. The selection is reserved in ctx."""
    taken = np.zeros(len(eligible), dtype=bool)
    for c in columns:
        if c in ctx._reserved:
            taken |= ctx._reserved[c]
    free = eligible & ~taken
    n_free = int(free.sum())
    k = 0
    if n_free and fraction > 0:
        k = min(n_free, int(round(float(fraction) * int((eligible | taken).sum()))))
    mask = np.zeros(len(eligible), dtype=bool)
    if k:
        mask[rng.choice(np.flatnonzero(free), size=k, replace=False)] = True
    for c in columns:
        prev = ctx._reserved.get(c)
        if prev is None:
            prev = np.zeros(len(mask), dtype=bool)
        mask = mask & ~prev
        ctx._reserved[c] = prev | mask
    return mask


def _resolution(reference: np.ndarray):
    """The value grid of a source column: ("round", d) when every value has at
    most d <= 6 decimals, ("round_f32", d) / ("float32", None) for float32
    storage, else None. Corrupted values are snapped to it, so their digits do
    not give the corruption away."""
    v = reference[np.isfinite(reference)]
    if len(v) == 0:
        return None
    if len(v) > 200_000:
        v = v[:: len(v) // 200_000 + 1]
    for d in range(7):
        if np.all(np.abs(v - np.round(v, d)) < 1e-9):
            return ("round", d)
    if np.all(v.astype(np.float32).astype(float) == v):
        # float32 storage of a decimal grid (De Lijn: 2-decimal bearings).
        for d in range(7):
            if np.all(np.round(v, d).astype(np.float32).astype(float) == v):
                return ("round_f32", d)
        return ("float32", None)
    return None


def _snap(values: np.ndarray, grid) -> np.ndarray:
    if grid is None:
        return values
    kind, d = grid
    if kind == "round":
        out = np.round(values, d)
    elif kind == "round_f32":
        out = np.round(values, d).astype(np.float32).astype(float)
    else:
        out = values.astype(np.float32).astype(float)
    return out + 0.0          # no -0.0 (it would compare as a different value)


def _snap_wrap(values: np.ndarray, grid, wrap: float) -> np.ndarray:
    """Wrap angles first, then snap (snapping after the modulo would put float
    error back), and map a value snapped up to `wrap` back to 0."""
    v = _snap(np.mod(values, wrap), grid)
    v[v >= wrap] -= wrap
    return v + 0.0


def _finisher(arr: np.ndarray, clip: bool, wrap: float | None = None) -> Callable:
    """Post-processing of perturbed values of `arr`: wrap or clip to the
    observed range, then snap to the column's grid."""
    grid = _resolution(arr)
    if wrap is not None:
        return lambda x: _snap_wrap(x, grid, float(wrap))
    if not clip:
        return lambda x: _snap(x, grid)
    lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    return lambda x: _snap(np.clip(x, lo, hi), grid)


def _perturb(old: np.ndarray, draw, finish, tries: int = 20) -> np.ndarray:
    """new = finish(old + draw(k)), redrawn for the cells that came out equal
    to the old value (clipped back to a bound, or snapped back), so the
    requested number of cells really changes."""
    new = finish(old + draw(len(old)))
    for _ in range(tries):
        same = new == old
        if not same.any():
            break
        new[same] = finish(old[same] + draw(int(same.sum())))
    return new


def _keep_changed(ctx: TransformContext, columns: list[str], mask: np.ndarray,
                  changed: np.ndarray) -> np.ndarray:
    """Indicator = rows whose value really changed (clipping or snapping can
    give the original back); unchanged rows are released for later operators."""
    final = mask & changed
    if mask.sum() and final.sum() < 0.99 * mask.sum():
        warnings.warn(f"{columns}: {int(mask.sum() - final.sum())} of {int(mask.sum())} "
                      "selected cells could not be changed (rate below the pipeline's)")
    for c in columns:
        if c in ctx._reserved:
            ctx._reserved[c] = ctx._reserved[c] & ~(mask & ~changed)
    return final


def _corrupt_column(df: pd.DataFrame, ctx: TransformContext, rng: np.random.Generator,
                    column: str, percentage: float,
                    corrupt: Callable[[np.ndarray, np.ndarray], np.ndarray],
                    ) -> tuple[pd.DataFrame, np.ndarray]:
    """Shared body of the numeric value operators: select present cells,
    replace them with corrupt(old_values, column_array), and return the frame
    and the mask of cells that really changed."""
    out = df.copy()
    arr = pd.to_numeric(out[column], errors="coerce").to_numpy(dtype=float)
    mask = _select_rows(rng, ctx, [column], np.isfinite(arr), percentage)
    changed = np.zeros(len(out), dtype=bool)
    if mask.any():
        old = arr[mask].copy()
        new = corrupt(old, arr)
        arr[mask] = new
        changed[mask] = new != old
        out[column] = arr
    return out, _keep_changed(ctx, [column], mask, changed)
