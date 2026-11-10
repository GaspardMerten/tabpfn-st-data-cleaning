#!/bin/bash
# Build every benchmark source twice and compare (determinism), then build it a third time to keep
# it as dataset/<name>/source.parquet, then build the dirty data for each seed.
#SBATCH --job-name=mcb-build
#SBATCH --output=logs/%x-%j.out
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
source "${MCB_HPC:-hpc}/env.sh"
$PY - <<'PY'
import hashlib, os
import pandas as pd
from mcb import datasets
from mcb.experiments import pipeline_for
from mcb.transformations import load_pipeline

def h(df):
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()[:16]

# Lists separated by "+" (sbatch --export splits on commas) or ",".
names = os.environ.get("DSETS", "ais_20k+ais_200k+de_lijn_20k+de_lijn_200k+de_lijn_doors_20k").replace("+", ",").split(",")
seeds = [int(s) for s in os.environ.get("SEEDS", "0+1+2+3+4").replace("+", ",").split(",")]
for name in names:
    ds = datasets.get(name)
    a = ds.build_source().reset_index(drop=True)
    b = ds.build_source().reset_index(drop=True)
    print(f"[determinism] {name}: rows={len(a)} build1={h(a)} build2={h(b)} same={a.equals(b)}", flush=True)
    assert a.equals(b), f"{name}: the source build is not deterministic"
    src = ds.load_source(rebuild=True)
    print(f"[source] {name}: {len(src)} rows, entities={src[ds.ctx.entity_col].nunique()}", flush=True)
    saved = pd.read_parquet(ds.source_path).drop(columns=["_row_index"], errors="ignore").reset_index(drop=True)
    # Informational (the parquet round trip may change dtypes): the saved build
    # should hold the same values as the two compared builds.
    print(f"[source] {name}: saved build matches build1 = {saved.astype(str).equals(a.astype(str))}", flush=True)
    transforms, _, _ = load_pipeline(str(pipeline_for(name)))
    for s in seeds:
        p, _, _ = ds.build_dirty(transforms, seed=s, rebuild=True)
        print(f"[dirty] {name} seed={s} -> {p.stem}", flush=True)
PY
