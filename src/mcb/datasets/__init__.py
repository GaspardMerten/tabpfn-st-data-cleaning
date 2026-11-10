from .ais import Ais, Ais20k, Ais200k, Ais700k
from .base import Dataset
from .de_lijn import DeLijn, DeLijn20k, DeLijn200k, DeLijnDoors, DeLijnDoors20k

REGISTRY: dict[str, type[Dataset]] = {
    cls.DATASET_NAME: cls
    for cls in (Ais, Ais20k, Ais200k, Ais700k, DeLijn, DeLijn20k, DeLijn200k,
                DeLijnDoors, DeLijnDoors20k)
}


def get(name: str) -> Dataset:
    if name not in REGISTRY:
        raise KeyError(f"Unknown dataset {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name]()

