from __future__ import annotations

import dataclasses
import hashlib
import warnings
from abc import ABC, abstractmethod
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

from ..io import PROJECT, atomic_write
from ..transformations.base import Transformation, TransformContext

DATA_ROOT = PROJECT / "dataset"
# max_rows of a full raw scan (the bounded sources select from every row).
NO_ROW_LIMIT = 100_000_000


def _stable_yaml(obj) -> str:
    return yaml.safe_dump(obj, default_flow_style=False, sort_keys=True)


def _md5(*parts: str) -> str:
    h = hashlib.md5()
    for p in parts:
        h.update(p.encode("utf-8"))
    return h.hexdigest()


def _code_md5(package: str) -> str:
    """md5 of the .py files of mcb.<package> (datasets or transformations)."""
    root = Path(__file__).resolve().parents[1] / package
    h = hashlib.md5()
    for f in sorted(root.glob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _frame_md5(df: pd.DataFrame) -> str:
    """Content hash of a frame (independent of the parquet writer version)."""
    h = pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes()
    return hashlib.md5(h).hexdigest()


def dedup_per_minute(raw: Path, cols: list[str], where: str, entity: str,
                     ts: str, minute: str, max_rows: int) -> pd.DataFrame:
    """One report per (entity, minute) from a raw parquet, in (ts, entity) order.
    Ties inside a minute are broken on every kept column, so the kept row does
    not depend on DuckDB's thread scheduling (two builds would differ)."""
    sel = ", ".join(f'"{c}"' for c in cols)
    order = ", ".join(f'"{c}"' for c in [ts, *(c for c in cols if c not in (ts, entity))])
    sql = f"""
        WITH base AS (
            SELECT {sel} FROM read_parquet('{raw}') WHERE {where}
        ),
        ranked AS (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY "{entity}", {minute}
                ORDER BY {order}) AS rn
            FROM base
        )
        SELECT {sel} FROM ranked WHERE rn = 1
        ORDER BY "{ts}", "{entity}"
        LIMIT {max_rows}
    """
    con = duckdb.connect(":memory:")
    try:
        return con.execute(sql).fetchdf()
    finally:
        con.close()


def select_bbox_rows(
    df: pd.DataFrame,
    lat_col: str,
    lon_col: str,
    target_rows: int,
    *,
    center: tuple[float, float] | None = None,
    min_entities: int | None = None,
    entity_col: str | None = None,
) -> pd.DataFrame:
    """The smallest square around `center` (default: median position) holding
    `target_rows` rows (and `min_entities` entities), thinned evenly to
    exactly `target_rows`."""
    if target_rows >= len(df):
        return df.reset_index(drop=True)
    if min_entities is not None and entity_col is None:
        raise ValueError("select_bbox_rows: min_entities requires entity_col")
    lat = pd.to_numeric(df[lat_col], errors="coerce").to_numpy(dtype=float)
    lon = pd.to_numeric(df[lon_col], errors="coerce").to_numpy(dtype=float)
    if center is None:
        center = (float(np.nanmedian(lat)), float(np.nanmedian(lon)))
    clat, clon = center
    cos_lat = max(1e-2, float(np.cos(np.radians(clat))))
    entities = df[entity_col].to_numpy() if entity_col is not None else None

    def inside(half_side_km: float) -> np.ndarray:
        return ((np.abs(lat - clat) <= half_side_km / 111.0)
                & (np.abs(lon - clon) <= half_side_km / (111.0 * cos_lat)))

    def big_enough(half_side_km: float) -> bool:
        m = inside(half_side_km)
        if int(m.sum()) < target_rows:
            return False
        return min_entities is None or len(pd.unique(entities[m])) >= min_entities

    lo, hi = 0.1, 5_000.0
    if not big_enough(hi):
        sub = df.reset_index(drop=True)
    else:
        for _ in range(60):
            mid = (lo + hi) / 2.0
            if big_enough(mid):
                hi = mid
            else:
                lo = mid
        sub = df.loc[inside(hi)].reset_index(drop=True)
    return _thin_evenly(sub, target_rows)


def _thin_evenly(df: pd.DataFrame, target_rows: int) -> pd.DataFrame:
    n = len(df)
    if n <= target_rows:
        return df
    keep = np.floor(np.arange(target_rows) * (n / target_rows)).astype(np.int64)
    return df.iloc[keep].reset_index(drop=True)


def _pipeline_yaml(transforms: list[Transformation], seed) -> str:
    return _stable_yaml({"seed": seed, "pipeline": [t.to_dict() for t in transforms]})


class Dataset(ABC):
    DATASET_NAME: str = ""
    # None: the first rows of the raw data; else the smallest square holding
    # TARGET_ROWS rows of at least MIN_ENTITIES entities.
    TARGET_ROWS: int | None = None
    MIN_ENTITIES = 200
    ctx: TransformContext

    @property
    def root(self) -> Path:
        return DATA_ROOT / self.DATASET_NAME

    @property
    def source_path(self) -> Path:
        return self.root / "source.parquet"

    def dirty_dir(self) -> Path:
        d = self.root / "dirty"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @abstractmethod
    def _first_rows(self) -> pd.DataFrame:
        pass

    @abstractmethod
    def _all_rows(self) -> pd.DataFrame:
        pass

    def build_source(self) -> pd.DataFrame:
        if self.TARGET_ROWS is None:
            return self._first_rows()
        return select_bbox_rows(self._all_rows(), self.ctx.lat_col, self.ctx.lon_col,
                                self.TARGET_ROWS, min_entities=self.MIN_ENTITIES,
                                entity_col=self.ctx.entity_col)

    def load_source(self, *, rebuild: bool = False) -> pd.DataFrame:
        # The cached source is reused only if it was built by the current
        # dataset code (a fix to a builder must rebuild it).
        stamp = self.source_path.with_suffix(".code")
        fresh = (stamp.exists() and stamp.read_text().strip() == _code_md5("datasets"))
        if not rebuild and fresh and self.source_path.exists():
            return pd.read_parquet(self.source_path)
        df = self.build_source().reset_index(drop=True)
        if "_row_index" not in df.columns:
            df.insert(0, "_row_index", np.arange(len(df), dtype=np.int64))
        self.source_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(self.source_path, df.to_parquet)
        stamp.write_text(_code_md5("datasets"))
        return df

    def fingerprint(self, transforms: list[Transformation], seed: int,
                    src: pd.DataFrame | None = None) -> str:
        if src is None:
            src = self.load_source()
        schema = ",".join(f"{c}:{src[c].dtype}" for c in src.columns)
        # The corruption code is part of the fingerprint: a fix gives new
        # dirty data instead of silently reusing the old cache.
        return _md5(self.DATASET_NAME, schema, str(len(src)),
                    _frame_md5(src), _pipeline_yaml(transforms, seed),
                    _code_md5("transformations"), _code_md5("datasets"))

    def apply_pipeline(self, src: pd.DataFrame, transforms: list[Transformation],
                       seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Dirty frame and indicator frame; operator i draws from child i of
        the seed's generator."""
        children = np.random.default_rng(int(seed)).spawn(len(transforms))
        dirty = src.copy()
        ctx = dataclasses.replace(self.ctx, _reserved={})
        indicators: dict[str, np.ndarray] = {}
        for rng, t in zip(children, transforms):
            dirty, indic = t.apply(dirty, rng, ctx)
            for k, v in indic.items():
                if k in indicators:
                    warnings.warn(f"indicator {k!r} overwritten by {t.kind}")
                indicators[k] = v
        ind_df = pd.DataFrame({"_row_index": dirty["_row_index"].to_numpy(), **indicators})
        return dirty, ind_df

    def build_dirty(
        self,
        transforms: list[Transformation],
        seed: int = 0,
        *,
        rebuild: bool = False,
    ) -> tuple[Path, Path, Path]:
        src = self.load_source()
        fp = self.fingerprint(transforms, seed, src)
        d = self.dirty_dir()
        dirty_p = d / f"{fp}.parquet"
        indic_p = d / f"{fp}.indicators.parquet"
        resolved_p = d / f"{fp}.yaml"
        if not rebuild and dirty_p.exists() and indic_p.exists():
            return dirty_p, indic_p, resolved_p
        dirty, ind_df = self.apply_pipeline(src, transforms, seed)
        atomic_write(indic_p, ind_df.to_parquet)
        atomic_write(dirty_p, dirty.to_parquet)
        resolved_p.write_text(_pipeline_yaml(transforms, int(seed)))
        return dirty_p, indic_p, resolved_p

    def load_dirty(self, fingerprint: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        d = self.dirty_dir()
        return (pd.read_parquet(d / f"{fingerprint}.parquet"),
                pd.read_parquet(d / f"{fingerprint}.indicators.parquet"))
