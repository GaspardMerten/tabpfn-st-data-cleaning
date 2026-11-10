import numpy as np
import pandas as pd

from ..io import PROJECT
from ..transformations.base import TransformContext
from .base import NO_ROW_LIMIT, Dataset, dedup_per_minute

RAW_DELIJN = PROJECT / "data" / "de-lijn" / "vp.parquet"

MAX_ROWS = 800_000

KEEP_COLS = [
    "vehicle_ts", "vehicle_id", "latitude", "longitude", "bearing", "speed",
    "trip_id", "route_id",
]


def _build_source(max_rows: int) -> pd.DataFrame:
    if not RAW_DELIJN.exists():
        raise FileNotFoundError(f"De Lijn raw parquet not found: {RAW_DELIJN}")
    return dedup_per_minute(RAW_DELIJN, KEEP_COLS,
                            "latitude IS NOT NULL AND longitude IS NOT NULL",
                            entity="vehicle_id", ts="vehicle_ts",
                            minute="CAST(vehicle_ts / 60 AS BIGINT)", max_rows=max_rows)


def _clean_de_lijn(df: pd.DataFrame) -> pd.DataFrame:
    if "speed" in df.columns and df["speed"].isna().all():
        return df.drop(columns=["speed"])
    return df


# Not mcb.metrics.haversine: that differs in the last bits and would change speed/door labels.
def _haversine_m(lat1, lon1, lat2, lon2):
    r = 6_371_000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


STOP_SPEED_MS = 1.0
# Consecutive reports further apart than this are a reporting hole: no speed
# is derived across it (the vehicle may have moved and stopped in between).
MAX_LINK_S = 180.0


def _link_speed(vid, ts, lat, lon) -> tuple[np.ndarray, np.ndarray]:
    """(link, speed): link[i] = row i-1 -> i is a usable step of one vehicle;
    speed in m/s from the incoming link, else the outgoing one, else NaN."""
    n = len(vid)
    same = np.empty(n, dtype=bool)
    same[0] = False
    same[1:] = vid[1:] == vid[:-1]
    dist = np.zeros(n, dtype=float)
    dist[1:] = _haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
    dt = np.zeros(n, dtype=float)
    dt[1:] = ts[1:] - ts[:-1]
    link = same & (dt > 0) & (dt <= MAX_LINK_S)
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = np.where(link, dist / dt, np.nan)
    nxt = np.full(n, np.nan)
    nxt[:-1] = np.where(link[1:], speed[1:], np.nan)
    return link, np.where(np.isfinite(speed), speed, nxt)


def _door_open(link: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """Stopped at this report and moving at the report just before or after,
    both reached through a real link (no stop locations: GTFS stops are not
    part of the data)."""
    with np.errstate(invalid="ignore"):
        stopped = np.isfinite(speed) & (speed < STOP_SPEED_MS)
    moving = np.isfinite(speed) & ~stopped
    prev_moving = np.empty(len(speed), dtype=bool)
    prev_moving[0] = False
    prev_moving[1:] = link[1:] & moving[:-1]
    next_moving = np.empty(len(speed), dtype=bool)
    next_moving[-1] = False
    next_moving[:-1] = link[1:] & moving[1:]
    return stopped & (prev_moving | next_moving)


def _add_speed_and_doors(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["vehicle_id", "vehicle_ts"]).reset_index(drop=True)
    link, speed = _link_speed(out["vehicle_id"].to_numpy(),
                              out["vehicle_ts"].to_numpy(dtype=float),
                              out["latitude"].to_numpy(dtype=float),
                              out["longitude"].to_numpy(dtype=float))
    out["speed"] = speed
    out["door_open"] = _door_open(link, speed)
    return out.sort_values(["vehicle_ts", "vehicle_id"]).reset_index(drop=True)


class DeLijn(Dataset):
    DATASET_NAME = "de_lijn"
    ctx = TransformContext(
        entity_col="vehicle_id",
        time_col="vehicle_ts",
        lat_col="latitude",
        lon_col="longitude",
    )

    def _first_rows(self) -> pd.DataFrame:
        return _build_source(MAX_ROWS)

    def _all_rows(self) -> pd.DataFrame:
        return _clean_de_lijn(_build_source(NO_ROW_LIMIT))


class DeLijn20k(DeLijn):
    DATASET_NAME = "de_lijn_20k"
    TARGET_ROWS = 20_000


class DeLijn200k(DeLijn):
    DATASET_NAME = "de_lijn_200k"
    TARGET_ROWS = 200_000


class DeLijnDoors(DeLijn):
    DATASET_NAME = "de_lijn_doors"
    TARGET_ROWS = 200_000

    def build_source(self) -> pd.DataFrame:
        return _add_speed_and_doors(super().build_source())


class DeLijnDoors20k(DeLijnDoors):
    DATASET_NAME = "de_lijn_doors_20k"
    TARGET_ROWS = 20_000
