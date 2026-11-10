from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

CIRCULAR_COLS = {"COG", "Heading", "bearing"}

TWO_PASS = "two_pass"
SINGLE_CLF = "single_clf"
KALMAN = "kalman"
BARAN = "baran"
MAPMATCH = "map_match"


@dataclass
class Task:
    id: str
    target_columns: list[str]
    task_type: str
    metric_family: str
    granularity: str
    indicator_columns: list[str]
    methods: list[str]
    drop_features: list[str] = field(default_factory=list)


def _flags(col: str, *kinds: str) -> list[str]:
    return [f"{col}_was_{k}" for k in kinds]


_KINEMATIC = ("noised", "spiked", "swapped", "gapped")
_MMSI_FLAGS = [*_flags("MMSI", "gapped", "swapped"), "was_spoofed"]
_DOOR_FLAGS = _flags("door_open", "gapped", "swapped")

CATALOG: list[Task] = [
    Task(id="recover_sog", target_columns=["SOG"],
         task_type="regression", metric_family="linear", granularity="row",
         indicator_columns=_flags("SOG", *_KINEMATIC), methods=[TWO_PASS, KALMAN]),
    Task(id="recover_cog", target_columns=["COG"],
         task_type="regression", metric_family="circular", granularity="row",
         indicator_columns=_flags("COG", *_KINEMATIC), methods=[TWO_PASS, KALMAN]),
    Task(id="recover_heading", target_columns=["Heading"],
         task_type="regression", metric_family="circular", granularity="row",
         indicator_columns=_flags("Heading", *_KINEMATIC), methods=[TWO_PASS, KALMAN]),
    Task(id="recover_position", target_columns=["Latitude", "Longitude"],
         task_type="regression", metric_family="haversine", granularity="row",
         indicator_columns=["Latitude_was_gapped", "Longitude_was_gapped",
                            "Latitude_was_noised", "Longitude_was_noised"],
         methods=[TWO_PASS, KALMAN]),
    Task(id="recover_mmsi", target_columns=["MMSI"],
         task_type="classification", metric_family="classification",
         granularity="row", indicator_columns=_MMSI_FLAGS,
         methods=[SINGLE_CLF, BARAN],
         drop_features=["MMSI", "Length", "Width", "Draught", "Ship type"]),
    Task(id="recover_mmsi_static", target_columns=["MMSI"],
         task_type="classification", metric_family="classification",
         granularity="row", indicator_columns=_MMSI_FLAGS,
         methods=[SINGLE_CLF, BARAN], drop_features=["MMSI"]),
    Task(id="recover_shiptype", target_columns=["Ship type"],
         task_type="classification", metric_family="classification",
         granularity="entity", indicator_columns=["Ship type_was_removed"],
         methods=[SINGLE_CLF, BARAN], drop_features=["Ship type"]),
    Task(id="recover_length", target_columns=["Length"],
         task_type="regression", metric_family="linear", granularity="entity",
         indicator_columns=["Length_was_removed"], methods=[TWO_PASS, BARAN]),
    Task(id="recover_draught", target_columns=["Draught"],
         task_type="regression", metric_family="linear", granularity="entity",
         indicator_columns=["Draught_was_removed"], methods=[TWO_PASS, BARAN]),
    Task(id="recover_bearing", target_columns=["bearing"],
         task_type="regression", metric_family="circular", granularity="row",
         indicator_columns=_flags("bearing", "noised", "swapped", "gapped"),
         methods=[TWO_PASS, KALMAN]),
    Task(id="recover_position_dl", target_columns=["latitude", "longitude"],
         task_type="regression", metric_family="haversine", granularity="row",
         indicator_columns=["latitude_was_gapped", "longitude_was_gapped",
                            "latitude_was_noised", "longitude_was_noised"],
         methods=[TWO_PASS, MAPMATCH]),
    Task(id="recover_vehicle_id", target_columns=["vehicle_id"],
         task_type="classification", metric_family="classification",
         granularity="row", indicator_columns=["vehicle_id_was_gapped"],
         methods=[SINGLE_CLF, BARAN],
         # trip_id (never corrupted) stays a feature: it maps almost 1:1 to a
         # vehicle, so the task measures high-cardinality key handling.
         drop_features=["vehicle_id"]),
    Task(id="recover_door_open", target_columns=["door_open"],
         task_type="classification", metric_family="classification",
         granularity="row", indicator_columns=_DOOR_FLAGS,
         methods=[SINGLE_CLF], drop_features=["door_open"]),
    Task(id="recover_door_open_nospeed", target_columns=["door_open"],
         task_type="classification", metric_family="classification",
         granularity="row", indicator_columns=_DOOR_FLAGS,
         methods=[SINGLE_CLF], drop_features=["door_open", "speed"]),
]
CATALOG_BY_ID: dict[str, Task] = {t.id: t for t in CATALOG}

# The doors dataset only serves the door-state tasks: its speed column is
# derived from clean positions, so position or id tasks on it would leak.
_DOOR_TASKS = ["recover_door_open", "recover_door_open_nospeed"]
DATASET_TASKS = {"de_lijn_doors_20k": _DOOR_TASKS, "de_lijn_doors": _DOOR_TASKS}


def is_identity_task(task: Task) -> bool:
    return "was_spoofed" in task.indicator_columns


def _canon_label(v) -> Any:
    if v is None or v is pd.NA:
        return pd.NA
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if np.isnan(f):
            return pd.NA
        return str(int(f)) if f.is_integer() else str(f)
    return str(v)


def canonical_labels(s: pd.Series) -> pd.Series:
    return s.astype("object").map(_canon_label).astype("string")


def compose_true_identity(source_col: pd.Series,
                          indicators: pd.DataFrame) -> pd.Series:
    y = source_col.astype("object").copy()
    if {"was_spoofed", "spoofing_true_id"} <= set(indicators.columns):
        spoofed = indicators["was_spoofed"].astype(bool).to_numpy()
        true_id = indicators["spoofing_true_id"].to_numpy()
        arr = y.to_numpy(copy=True)
        arr[spoofed] = true_id[spoofed]
        y = pd.Series(arr, index=source_col.index)
    return canonical_labels(y)


def true_labels(task: Task, source: pd.DataFrame, indicators: pd.DataFrame,
                col: str) -> pd.Series:
    """Canonical string labels (missing kept missing, never a "nan" class)."""
    if is_identity_task(task):
        return compose_true_identity(source[col], indicators)
    return canonical_labels(source[col])


def indicator_cols(task: Task, indicators: pd.DataFrame) -> list[str]:
    return [c for c in task.indicator_columns if c in indicators.columns]


def corrupt_mask(task: Task, indicators: pd.DataFrame) -> np.ndarray | None:
    """Rows corrupted for this task, or None when it has no indicator."""
    cols = indicator_cols(task, indicators)
    return indicators[cols].any(axis=1).to_numpy() if cols else None


def task_is_applicable(task: Task, indicators: pd.DataFrame,
                       dirty: pd.DataFrame | None = None) -> bool:
    have = indicator_cols(task, indicators)
    if not have or not bool(indicators[have].any().any()):
        return False
    return dirty is None or all(c in dirty.columns for c in task.target_columns)


def select_tasks(indicators: pd.DataFrame,
                 only: list[str] | None = None,
                 dirty: pd.DataFrame | None = None) -> list[Task]:
    if only is not None:
        unknown = set(only) - CATALOG_BY_ID.keys()
        if unknown:
            raise KeyError(f"Unknown task(s): {sorted(unknown)}")
    cands = CATALOG if only is None else [t for t in CATALOG if t.id in set(only)]
    return [t for t in cands if task_is_applicable(t, indicators, dirty)]
