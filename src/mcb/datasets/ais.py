import numpy as np
import pandas as pd

from ..io import PROJECT
from ..transformations.base import TransformContext
from .base import NO_ROW_LIMIT, Dataset, dedup_per_minute

RAW_AIS = PROJECT / "data" / "ais" / "aisdk-2024-03-01.parquet"

MOBILE_TYPES = ("Class A", "Class B")
START_TS = "2024-03-01 08:00:00"
MAX_ROWS = 200_000

LAT_MIN, LAT_MAX = 53.0, 59.0
LON_MIN, LON_MAX = 3.0, 18.0

KEEP_COLS = [
    "# Timestamp", "MMSI", "Latitude", "Longitude",
    "SOG", "COG", "Heading", "ROT",
    "Length", "Width", "Draught", "Ship type",
]


def _build_source(max_rows: int, *, start_ts: str | None = START_TS) -> pd.DataFrame:
    if not RAW_AIS.exists():
        raise FileNotFoundError(f"AIS raw parquet not found: {RAW_AIS}")
    types = ", ".join(repr(t) for t in MOBILE_TYPES)
    where = f"""
        "Type of mobile" IN ({types})
        AND "Latitude" IS NOT NULL AND "Longitude" IS NOT NULL
        AND "Latitude"  BETWEEN {LAT_MIN} AND {LAT_MAX}
        AND "Longitude" BETWEEN {LON_MIN} AND {LON_MAX}"""
    if start_ts:
        where += f' AND "# Timestamp" >= TIMESTAMP \'{start_ts}\''
    df = dedup_per_minute(RAW_AIS, KEEP_COLS, where, entity="MMSI", ts="# Timestamp",
                          minute='CAST(epoch("# Timestamp") / 60 AS BIGINT)',
                          max_rows=max_rows)
    # AIS "not available" sentinels -> missing (the DMA export mostly has
    # NaN already; a few SOG = 102.2/102.3 remain).
    df.loc[df["SOG"] >= 102.2, "SOG"] = np.nan
    df.loc[df["COG"] >= 360.0, "COG"] = np.nan
    df.loc[df["Heading"] >= 360.0, "Heading"] = np.nan
    return df


def _drop_static_vessels(df: pd.DataFrame) -> pd.DataFrame:
    med = df.groupby("MMSI")["SOG"].median()
    moving = med[med > 0].index
    return df[df["MMSI"].isin(moving)].reset_index(drop=True)


class Ais(Dataset):
    DATASET_NAME = "ais"
    ctx = TransformContext(
        entity_col="MMSI",
        time_col="# Timestamp",
        lat_col="Latitude",
        lon_col="Longitude",
    )

    def _first_rows(self) -> pd.DataFrame:
        return _build_source(MAX_ROWS)

    def _all_rows(self) -> pd.DataFrame:
        return _drop_static_vessels(_build_source(NO_ROW_LIMIT, start_ts=None))


class Ais20k(Ais):
    DATASET_NAME = "ais_20k"
    TARGET_ROWS = 20_000


class Ais200k(Ais):
    DATASET_NAME = "ais_200k"
    TARGET_ROWS = 200_000


class Ais700k(Ais):
    DATASET_NAME = "ais_700k"
    TARGET_ROWS = 700_000  # the full day holds 743k moving-vessel rows
