from __future__ import annotations

from typing import Any

import yaml

from .base import Transformation
from .noise import ColumnNoise
from .position_noise import PositionNoise
from .spike import ColumnSpike
from .gap import ColumnGap
from .swap import ColumnSwap
from .static import RemovePerEntity
from .spoof import Spoofing

REGISTRY: dict[str, type[Transformation]] = {
    cls.kind: cls
    for cls in (ColumnNoise, PositionNoise, ColumnSpike, ColumnGap,
                ColumnSwap, RemovePerEntity, Spoofing)
}


def make(kind: str, **kwargs) -> Transformation:
    if kind not in REGISTRY:
        raise KeyError(f"Unknown transformation {kind!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[kind](**kwargs)


def load_pipeline(path) -> tuple[list[Transformation], int, dict[str, Any]]:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or "pipeline" not in cfg:
        raise ValueError(f"{path}: expected a top-level dict with a 'pipeline' key")
    return [make(**entry) for entry in cfg["pipeline"]], int(cfg.get("seed", 0)), cfg
