"""Backs the identity-ablation claim: the share of vessels whose static
attributes (Length, Width, Draught, Ship type) identify them uniquely in the clean
source, so a model that sees them can read the MMSI off them.

Run:  DATASET=ais_20k uv run python scripts/static_uniqueness.py
"""
import os

from mcb import datasets

STATIC = ["Length", "Width", "Draught", "Ship type"]  # the attributes recover_mmsi drops
DS = os.environ.get("DATASET", "ais_20k")


def main():
    src = datasets.get(DS).load_source()
    # One static tuple per vessel (its most frequent one; missing values are a value).
    per_vessel = (src[["MMSI"] + STATIC].astype(str)
                  .groupby(["MMSI"] + STATIC, dropna=False).size().reset_index(name="n")
                  .sort_values("n", ascending=False).drop_duplicates("MMSI"))
    key = per_vessel[STATIC].agg("|".join, axis=1)
    unique = key.map(key.value_counts()) == 1
    rows = src["MMSI"].astype(str).map(dict(zip(per_vessel["MMSI"], unique)))
    print(f"{DS}: {len(per_vessel)} vessels, {unique.mean():.1%} uniquely identified by "
          f"{STATIC}; {rows.mean():.1%} of rows belong to such vessels")


if __name__ == "__main__":
    main()
