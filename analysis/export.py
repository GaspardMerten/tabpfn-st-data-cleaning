"""Every number in the paper, from runs/index.parquet (run `mcb reindex` first).

Values are means over corruption seeds (std and seed count alongside), on the
corrupted test rows (`test_dirty`), per regime and averaged over the two regimes,
as in the paper. Writes CSVs to runs/figure_data/ (same columns as the paper's
figure_data/ where a figure already exists) and prints a seed-coverage check.

    uv run python analysis/export.py [--code-hash HASH ...]   # default: the current code

Several --code-hash: a cell rerun under a later hash replaces the earlier one
(e.g. the main sweep, then the cells a fix touched). Hashes joined by "=" form
one tier: code that differs only in tasks every cell of which was rerun under
the later hash; within a tier each cell takes its latest run.
"""
from __future__ import annotations

import argparse
import functools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import id_carryover
from mcb import datasets
from mcb.datasets.base import _frame_md5
from mcb.experiments import DATASETS_BY_SIZE, SIZES, TIERS, pipeline_for
from mcb.metrics import _circular_abs_diff, classification_metrics, haversine
from mcb.runs.engine import _load_paired
from mcb.runs.persist import RUNS_ROOT, code_hash
from mcb.runs.runners import method_supports
from mcb.tasks.catalog import CATALOG_BY_ID, DATASET_TASKS, canonical_labels
from mcb.tasks.folds import REGIMES, make_folds

OUT = RUNS_ROOT / "figure_data"
# Tasks every dataset must have results for (the coverage check also adds any
# task seen in the runs), so a dataset or task that never ran is reported.
EXPECTED_TASKS = {   # keyed by pipeline (experiments.pipeline_for)
    "ais": ["recover_mmsi", "recover_mmsi_static", "recover_length", "recover_draught",
            "recover_shiptype", "recover_sog", "recover_cog", "recover_heading",
            "recover_position"],
    "de_lijn": ["recover_vehicle_id", "recover_position_dl", "recover_bearing"],
}
N_SEEDS = 5   # corruption seeds per cell (the `mcb sweep` default)
# Per-vessel tasks score ~20 vessels per seed and regime at 20k (11-28 of 30-39
# corrupted), so at 20k they (and the id tasks, row-scored) get 20 seeds; 200k
# scores many more vessels per seed and keeps the 5 seeds of every task.
ENTITY_TASKS = {"recover_length", "recover_draught", "recover_shiptype", "recover_mmsi",
                "recover_mmsi_static", "recover_vehicle_id"}
ENTITY_SEEDS = 20
LABEL = {"baran": "Baran", "random_forest": "RF", "xgboost": "XGBoost",
         "tabpfn_v2_5": "TabPFN2.5", "tabpfn_v3": "TabPFN3", "tabpfn_v3_5": "TabPFN3.5",
         "kalman": "Kalman", "map_match": "MapMatch",
         "no_repair": "No repair",   # reference only (spatial, temporal splits), not a method
         "majority": "Majority (always closed)",   # reference only (door)
         "id_carry_over": "ID carry-over"}   # reference only (id_carryover.py)
ORDER = list(LABEL)
CELL = ["rows", "regime", "method"]
MAIN_SIZES = ("20k", "200k")   # the paper's grid


def load(hashes: list[str] | None, backend: str, sizes=MAIN_SIZES) -> pd.DataFrame:
    """The paper's cells, one record per (dataset, replicate, task, method, regime),
    from the runs of `hashes` (None: any code), a later hash taking precedence."""
    if hashes and "any" in hashes:
        raise SystemExit("--code-hash any must be given alone (it already includes every hash)")
    tiers = [tier.split("=") for tier in hashes or []]
    prio = {h: i for i, tier in enumerate(tiers) for h in tier}
    hashes = list(prio) or None
    idx = RUNS_ROOT / "index.parquet"
    if not idx.exists():
        raise SystemExit(f"{idx} not found: run a sweep, then `mcb reindex`")
    df = pd.read_parquet(idx)
    # A hash inside a tier may have no runs (its cells were all rerun under a
    # later hash of the tier); a whole tier without runs is an error.
    have = set(df["code_hash"])
    if none := ["=".join(t) for t in tiers if not have & set(t)]:
        raise SystemExit(f"no runs of code hash {none} in {idx} (default: the current code)")
    if hashes:
        df = df[df["code_hash"].isin(hashes)]
    df = df[df["method"].isin(LABEL)]
    rows = df["dataset_name"].str.extract(r"_(\d+k)$")[0]
    # The full 20k / 200k slice only, not a debug --limit.
    full = rows.map(SIZES)
    keep = (df["slice_id"].astype(str).str.split("/").str[-1]
            == "s_0_" + full.fillna(-1).astype(int).astype(str))
    if "tabpfn_backend" in df:
        keep &= ~df["method"].str.startswith("tabpfn") | (df["tabpfn_backend"] == backend)
    df = df[keep & rows.isin(sizes)].assign(rows=rows)
    # The corruption seed identifies a replicate (the fingerprint also changes
    # with the source bytes).
    df["replicate"] = df["corruption_seed"].astype("Int64").astype(str)
    extra = ~((df["rows"] == "20k") & df["task_id"].isin(ENTITY_TASKS))
    big = extra & (df["corruption_seed"].astype("Int64") >= N_SEEDS).fillna(False)
    if big.any():
        print(f"[load] {int(big.sum())} run(s) with seed >= {N_SEEDS} left out "
              "(20 seeds only for the per-vessel and id tasks at 20k)")
        df = df[~big]
    # Model seed = corruption seed; a manual `mcb run --seed` overwrites the
    # sweep cell (same run dir), so it shows as missing rather than as a replicate.
    off = df["seed"].astype("Int64").ne(df["corruption_seed"].astype("Int64")).fillna(True)
    if off.any():
        print(f"[load] dropping {int(off.sum())} run(s) whose model seed is not the corruption seed:\n"
              + df.loc[off, ["dataset_name", "task_id", "method", "regime", "seed",
                             "corruption_seed"]].to_string(index=False))
        df = df[~off]
    # A cell rerun on the same replicate counts once: the run of the latest
    # hash, then the latest run.
    key = ["dataset_name", "replicate", "task_id", "method", "regime"]
    df["_prio"] = df["code_hash"].map(prio).fillna(0)
    df = df.sort_values(["_prio", "finished_at"]).drop_duplicates(key, keep="last")
    df = drop_failed(drop_stale(df), key).drop(columns="_prio")
    check_consistency(df)
    df["family"] = np.where(df["dataset_name"].str.startswith("ais"), "AIS",
                            np.where(df["dataset_name"].str.startswith("de_lijn_doors"),
                                     "De Lijn doors", "De Lijn"))
    return df


def drop_failed(df: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    """A cell whose latest run failed is left out (and listed), never replaced
    by an earlier success: the coverage check then reports it missing."""
    failed = df["error"].notna() & (df["error"] != "")
    if failed.any():
        print(f"[load] {int(failed.sum())} cell(s) whose latest run failed, left out:")
        print(df.loc[failed, key + ["code_hash"]].to_string(index=False))
    return df[~failed]


def drop_stale(df: pd.DataFrame) -> pd.DataFrame:
    """Within one (dataset, task, method), every cell must come from the latest
    hash that ran it: a rerun that missed a seed or regime must not fall back
    to the old code silently. Stale cells are left out and listed."""
    newest = df.groupby(["dataset_name", "task_id", "method"])["_prio"].transform("max")
    stale = df["_prio"] < newest
    if stale.any():
        print(f"[load] {int(stale.sum())} cell(s) older than their method's rerun, left out:")
        print(df[stale].groupby(["dataset_name", "task_id", "method", "code_hash"])
                .size().to_string())
    hashes = df[~stale].groupby(["task_id", "method"])["code_hash"].agg(lambda h: ",".join(sorted(set(h))))
    if hashes.nunique() > 1:
        print("[load] code hash per (task, method):\n" + hashes.to_string())
    return df[~stale]


def check_consistency(df: pd.DataFrame) -> None:
    """One dirty dataset per replicate, and one package version (and OSRM
    graph and settings) per method.
    Fingerprints change with the dataset code, so a replicate with several of
    them is accepted only if their dirty data are identical."""
    fps = df.groupby(["dataset_name", "replicate"])["dirty_fingerprint"].unique()
    for (name, rep), fp in fps[fps.str.len() > 1].items():
        ds = datasets.get(name)
        try:
            md5 = {_frame_md5(pd.concat(ds.load_dirty(f), axis=1)) for f in fp}
        except FileNotFoundError as e:
            raise SystemExit(f"{name} replicate {rep}: cannot compare fingerprints {list(fp)}: {e}")
        if len(md5) > 1:
            raise SystemExit(f"{name} replicate {rep}: dirty data differ between "
                             f"fingerprints {list(fp)} (rerun the stale cells)")
    for col, pref in (("pkg__tabpfn", "tabpfn"), ("pkg__torch", "tabpfn"),
                      ("pkg__xgboost", "xgboost"), ("pkg__scikit-learn", "random_forest"),
                      ("pkg__raha", "baran"), ("map_match__osrm_data", "map_match"),
                      ("map_match__max_points", "map_match"),
                      ("map_match__max_radius_m", "map_match")):
        if col not in df:
            continue
        # A map_match row without the setting (older code) counts as its own value.
        n = (df[df["method"].str.startswith(pref)].groupby("method")[col]
             .nunique(dropna=not col.startswith("map_match__")))
        if (n > 1).any():
            raise SystemExit(f"several {col} values within a method:\n{n[n > 1]}")
    mm = df[df["method"] == "map_match"]
    osrm = mm.get("map_match__osrm_data", pd.Series(index=mm.index, dtype=object))
    if (osrm == "public server").any():
        print("[load] WARNING: map_match cells from the public OSRM server "
              "(10-point chunks, 40 m radius), not the self-hosted graph")
    elif len(mm) and osrm.isna().all():
        print("[load] WARNING: map_match cells without an OSRM graph label (older code)")


def paired_replicates(runs: pd.DataFrame, label: str):
    """(family, rows, replicate, src, dirty, indicators) of each replicate in `runs`."""
    skipped = []
    for (name, fam, rows_, rep), g in runs.groupby(
            ["dataset_name", "family", "rows", "replicate"]):
        # Several fingerprints hold identical dirty data (check_consistency).
        fps = g["dirty_fingerprint"].dropna().unique()
        if not len(fps):
            continue
        try:
            yield fam, rows_, rep, *_load_paired(datasets.get(name), name, fps[0])
        except (FileNotFoundError, RuntimeError) as e:
            skipped.append(f"{name}/{rep}: {e}")
    if skipped:
        print(f"[{label}] {len(skipped)} replicate(s) left out of the reference, e.g. {skipped[0]}")


def test_mask(n: int, regime: str) -> np.ndarray:
    m = np.zeros(n, bool)
    m[make_folds(n, regime=regime).test_idx] = True
    return m


def no_repair_reference(pos: pd.DataFrame) -> pd.DataFrame | None:
    """Reference line for Fig. 3c: the error of keeping the noised positions
    as they are (haversine dirty vs clean) on the noised test rows of each
    regime, from the dirty data of each replicate used in the figure."""
    out = []
    for fam, rows_, rep, src, dirty, ind in paired_replicates(pos, "no_repair"):
        lat, lon = ("Latitude", "Longitude") if fam == "AIS" else ("latitude", "longitude")
        noised = ind[f"{lat}_was_noised"].to_numpy(bool)
        noised &= dirty[lat].notna().to_numpy() & dirty[lon].notna().to_numpy()
        for regime in REGIMES:
            m = test_mask(len(src), regime) & noised
            d = haversine(src[lat].to_numpy(float)[m], src[lon].to_numpy(float)[m],
                          dirty[lat].to_numpy(float)[m], dirty[lon].to_numpy(float)[m])
            out.append({"dataset": fam, "rows": rows_, "regime": regime, "replicate": rep,
                        "value": float(np.mean(d)), "median": float(np.median(d)),
                        "n": int(m.sum())})
    if not out:
        return None
    r = pd.DataFrame(out).groupby(["dataset", "rows", "regime"]).agg(
        haversine_mae_m=("value", "mean"), std=("value", "std"),
        haversine_median_m=("median", "mean"), std_median=("median", "std"), n_seeds=("value", "count"), n_mean=("n", "mean")).reset_index()
    r["method"] = "no_repair"; r["error_type"] = "noised"
    return r


# Cached: identity() and significance() both need it, and it reloads the data.
carry_over_accuracy = functools.cache(id_carryover.carry_over_accuracy)


def carry_over_reference(ident: pd.DataFrame,
                         keys=("dataset_name", "dataset", "rows", "variant", "task_id", "replicate")
                         ) -> pd.DataFrame:
    """id_carryover.py per replicate of the id tasks, as rows like `ident`'s."""
    out, skipped, keys = [], [], list(keys)
    for k, g in ident.groupby(keys):
        rec = dict(zip(keys, k))
        try:
            acc = carry_over_accuracy(rec["dataset_name"], g["dirty_fingerprint"].iloc[0], rec["task_id"])
        except (FileNotFoundError, RuntimeError) as e:
            skipped.append(f"{rec['dataset_name']}/{rec['replicate']}: {e}")
            continue
        out += [{**rec, "method": "id_carry_over", "regime": r, "test_dirty__accuracy": a}
                for r, a in acc.items()]
    if skipped:
        print(f"[carry_over] {len(skipped)} replicate(s) left out, e.g. {skipped[0]}")
    return pd.DataFrame(out)


def agg(df: pd.DataFrame, col: str, by: list[str], lead: tuple = (), **tags) -> pd.DataFrame:
    """Mean/std/count over seeds per group; `lead` = (column, value) put first,
    `tags` constant columns appended."""
    if col not in df:
        s = pd.DataFrame(columns=by + ["value", "std", "n_seeds"])
    else:
        d = df[by + ["replicate", col]].dropna(subset=[col])
        s = d.groupby(by)[col].agg(value="mean", std="std", n_seeds="count").reset_index()
    if lead:
        s.insert(0, *lead)
    return s.assign(**tags)


def regime_mean(df, col, by):
    """Per replicate, the mean of the two regimes (replicates that ran both)."""
    if col not in df:   # no run has this metric (e.g. a partial export)
        return pd.DataFrame(columns=[*by, "replicate", col])
    d = df[by + ["regime", "replicate", col]].dropna(subset=[col])
    w = d.pivot_table(index=by + ["replicate"], columns="regime", values=col)
    return w.reindex(columns=list(REGIMES)).dropna().mean(axis=1).rename(col).reset_index()


def per_regime_wide(df, col, by, name):
    """<name>_<regime> columns + their mean, like the paper's figure_data CSVs,
    with the std over seeds of each (the mean's std is over per-replicate
    regime means)."""
    a = agg(df, col, by + ["regime"])
    w = a.pivot_table(index=by, columns="regime", values=["value", "std"]).reindex(
        columns=pd.MultiIndex.from_product([["value", "std"], REGIMES]))
    w.columns = [f"{name}_{r}" if k == "value" else f"{name}_std_{r}" for k, r in w.columns]
    w = w.reset_index()
    # NaN when a regime is missing: never a silent one-regime "mean".
    w[f"{name}_mean"] = w[[f"{name}_{r}" for r in REGIMES]].mean(axis=1, skipna=False)
    m = agg(regime_mean(df, col, by), col, by)[by + ["std"]]
    w = w.merge(m.rename(columns={"std": f"{name}_std_mean"}), on=by, how="left")
    # A missing regime counts as 0 seeds.
    n = (a.pivot_table(index=by, columns="regime", values="n_seeds", aggfunc="min")
          .reindex(columns=REGIMES).fillna(0).min(axis=1).astype(int)
          .reset_index(name="n_seeds_min"))
    return w.merge(n, on=by)


def sort_methods(df):
    if df is None or not len(df) or "method" not in df:
        return df
    df = df.copy()
    df["_o"] = df["method"].map({m: i for i, m in enumerate(ORDER)})
    df["_r"] = df["rows"].map({"20k": 0, "200k": 1}) if "rows" in df else 0
    keys = [c for c in ("family", "dataset", "dataset_name", "attribute", "error_type", "task", "task_id")
            if c in df.columns]
    df = df.sort_values(keys + ["_r", "_o"])
    df["method"] = df["method"].map(LABEL)
    return df.drop(columns=["_o", "_r"])


def cat(frames):
    frames = [f for f in frames if len(f)]
    return pd.concat(frames) if frames else pd.DataFrame()


def write(df, name, out):
    if df is None or not len(df):
        print(f"[export] {name}.csv: no data, not written")
        return
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=False)
    print(f"[export] {name}.csv ({len(df)} rows)")


def identity(df):
    """Fig. 2a (AIS spatiotemporal only) and 2b (every variant)."""
    ident = df[df["task_id"].isin(["recover_mmsi_static", "recover_mmsi", "recover_vehicle_id"])
               & (df["family"] != "De Lijn doors")].copy()
    ident["dataset"] = np.where(ident["family"] == "AIS", "AIS (MMSI)", "De Lijn (vehicle ID)")
    ident["variant"] = np.select(
        [ident["task_id"] == "recover_mmsi", ident["task_id"] == "recover_mmsi_static"],
        ["spatiotemporal only", "+ static attributes"],
        default="spatiotemporal")
    ident = cat([ident, carry_over_reference(ident)])
    w = per_regime_wide(ident, "test_dirty__accuracy", ["dataset", "rows", "variant", "method"], "accuracy")
    sel = (w["dataset"] == "AIS (MMSI)") & (w["variant"] == "spatiotemporal only")
    return {"identity": sort_methods(w[sel].drop(columns="variant")),
            "identity_static": sort_methods(w)}


def attributes(df, specs):
    """One block per (attribute, task, metric)."""
    return sort_methods(cat([agg(df[df["task_id"] == task], f"test_dirty__{metric}", CELL,
                                 lead=("attribute", attr), metric=metric)
                             for attr, task, metric in specs]))


def static(df):
    """Fig. 2c: static attributes (AIS)."""
    return {"static": attributes(df, [("length", "recover_length", "mae"),
                                      ("draught", "recover_draught", "mae"),
                                      ("shiptype", "recover_shiptype", "accuracy")])}


def temporal(df):
    """Fig. 3a: temporal attributes (AIS)."""
    return {"temporal": attributes(df, [("sog", "recover_sog", "mae"),
                                        ("cog", "recover_cog", "circular_mae"),
                                        ("heading", "recover_heading", "circular_mae")])}


# AIS kinematics and De Lijn bearing (bearing only runs on de_lijn, so no
# dataset key is needed).
TEMPORAL_SPLIT = (("sog", "recover_sog", "mae", "SOG"),
                  ("cog", "recover_cog", "circular_mae", "COG"),
                  ("heading", "recover_heading", "circular_mae", "Heading"),
                  ("bearing", "recover_bearing", "circular_mae", "bearing"))
MEDIAN = {"mae": "median_ae", "circular_mae": "circular_median_ae"}


def value_no_repair(runs: pd.DataFrame, attr: str, col: str, metric: str) -> pd.DataFrame:
    """No-repair reference per corruption type: the dirty value kept as it is,
    on the rows evaluate() scores (flagged test rows with a clean value; the
    dirty value is never missing there). Gapped rows have no dirty value."""
    out = []
    for _, rows_, rep, src, dirty, ind in paired_replicates(runs, f"no_repair {attr}"):
        t = pd.to_numeric(src[col], errors="coerce").to_numpy(float)
        x = pd.to_numeric(dirty[col], errors="coerce").to_numpy(float)
        err = _circular_abs_diff(t, x) if metric == "circular_mae" else np.abs(x - t)
        for et in ("noised", "spiked", "swapped"):
            if f"{col}_was_{et}" not in ind:
                continue
            flag = ind[f"{col}_was_{et}"].to_numpy(bool) & np.isfinite(t)
            if not np.isfinite(x[flag]).all():
                raise RuntimeError(f"{attr} {et}: missing dirty values, the reference would not match")
            for regime in REGIMES:
                if (m := test_mask(len(src), regime) & flag).any():
                    out.append({"rows": rows_, "regime": regime, "replicate": rep,
                                "error_type": et, "v": float(err[m].mean()),
                                "med": float(np.median(err[m]))})
    if not out:
        return pd.DataFrame()
    r = pd.DataFrame(out).groupby(["rows", "regime", "error_type"]).agg(
        value=("v", "mean"), std=("v", "std"), median=("med", "mean"), std_median=("med", "std"),
        n_seeds=("v", "count")).reset_index()
    return r.assign(attribute=attr, method="no_repair", metric=metric)


def temporal_id_split(df):
    """Temporal attributes on corrupted rows split by whether the entity id is
    known (on rows without an id Kalman keeps the observed value, or the
    fallback where it is gapped)."""
    keys, rows = ["attribute"] + CELL, []
    for attr, task, metric, _ in TEMPORAL_SPLIT:
        d = df[df["task_id"] == task].assign(attribute=attr)
        for split in ("id_known", "id_missing", "id_spoofed"):
            if (c := f"test_dirty[{split}]__{metric}") in d and d[c].notna().any():
                n = agg(d, f"test_dirty[{split}]__n", keys)[keys + ["value"]].rename(columns={"value": "n_mean"})
                rows.append(agg(d, c, keys, split=split, metric=metric).merge(n, on=keys, how="left"))
    return {"temporal_id_split": sort_methods(cat(rows))} if rows else {}


def temporal_split(df):
    """Temporal attributes per corruption type, with the no-repair reference
    (the flags are disjoint; COG is only noised or gapped, bearing never spiked).
    The median too: on noised rows a heavy tail can put a method's mean above
    no repair while its median is below. Per type only: a median pooled over
    all corrupted rows rewards leaving a minority corruption type unrepaired."""
    rows = []
    for attr, task, metric, col in TEMPORAL_SPLIT:
        d = df[df["task_id"] == task]
        cols = {et: c for et in ("noised", "spiked", "swapped", "gapped")
                if (c := f"test_dirty[{col}_was_{et}]__{metric}") in d and d[c].notna().any()}
        for et, c in cols.items():
            md = agg(d, f"test_dirty[{col}_was_{et}]__{MEDIAN[metric]}", CELL)[CELL + ["value", "std"]]
            rows.append(agg(d, c, CELL, lead=("attribute", attr), error_type=et, metric=metric)
                        .merge(md.rename(columns={"value": "median", "std": "std_median"}),
                               on=CELL, how="left"))
        if cols:
            rows.append(value_no_repair(d, attr, col, metric))
    return {"temporal_split": sort_methods(cat(rows))} if rows else {}


def door_majority(runs: pd.DataFrame) -> pd.DataFrame:
    """Reference: always predict "closed" on the rows evaluate() scores, scored
    like the methods (labels lower-cased, as score_task does)."""
    out = []
    for _, rows_, rep, src, _, ind in paired_replicates(runs, "majority"):
        y = canonical_labels(src["door_open"]).str.lower()
        sw, gp = (ind[f"door_open_was_{e}"].to_numpy(bool) & y.notna().to_numpy()
                  for e in ("swapped", "gapped"))
        for regime in REGIMES:
            t = test_mask(len(src), regime)
            for sub, flag in (("all", sw | gp), ("swapped", sw), ("gapped", gp)):
                if (m := t & flag).any():
                    sc = classification_metrics(y[m].to_numpy(object), np.full(m.sum(), "false", object))
                    out += [{"rows": rows_, "regime": regime, "replicate": rep, "rows_subset": sub,
                             "metric": k, "v": sc[k]} for k in ("accuracy", "f1_macro")]
    if not out:
        return pd.DataFrame()
    r = (pd.DataFrame(out).groupby(["rows", "regime", "rows_subset", "metric"])["v"]
           .agg(value="mean", std="std", n_seeds="count").reset_index())
    return r.assign(method="majority")


def door(df):
    """De Lijn door state on all corrupted rows, swapped only and gapped only.
    door_open is ~5% positive: accuracy alone rewards "always closed", so
    macro F1 is exported next to it (column `metric`), with the always-closed
    reference (its accuracy differs by subset)."""
    rows = []
    for task in ("recover_door_open", "recover_door_open_nospeed"):
        d = df[df["task_id"] == task]
        for metric in ("accuracy", "f1_macro"):
            for sub, pre in [("all", "test_dirty"),
                             ("swapped", "test_dirty[door_open_was_swapped]"),
                             ("gapped", "test_dirty[door_open_was_gapped]")]:
                col = f"{pre}__{metric}"
                if col in d and d[col].notna().any():
                    rows.append(agg(d, col, CELL, lead=("task", task),
                                    rows_subset=sub, metric=metric))
        if len(d):
            rows.append(door_majority(d).assign(task=task))
    return {"door": sort_methods(cat(rows))} if rows else {}


def position_runs(df):
    pos = df[df["task_id"].isin(["recover_position", "recover_position_dl"])
             & (df["family"] != "De Lijn doors")].copy()
    pos["dataset"] = pos["family"]
    return pos


def spatial(df):
    """Fig. 3b: position error (mean and median)."""
    pos = position_runs(df)
    by = ["dataset", "rows", "method"]
    return {name: sort_methods(per_regime_wide(pos, f"test_dirty__{m}", by, m))
            for name, m in (("spatial", "haversine_mae_m"),
                            ("spatial_median", "haversine_median_m"))}


def spatial_split(df):
    """Fig. 3c: gap vs noise, with the no-repair reference. The median too: the
    gap mean of the trajectory methods is mostly the fallback on id-missing rows."""
    pos = position_runs(df)
    keys = ["dataset"] + CELL
    rows = []
    for et, flag in [("gap", "was_gapped"), ("noised", "was_noised")]:
        for fam, latcol in [("AIS", f"Latitude_{flag}"), ("De Lijn", f"latitude_{flag}")]:
            c = f"test_dirty[{latcol}]__haversine_mae_m"
            sub = pos[pos["family"] == fam]
            if c in sub and sub[c].notna().any():
                s = agg(sub, c, keys).rename(columns={"value": "haversine_mae_m"})
                s["error_type"] = et
                md = agg(sub, f"test_dirty[{latcol}]__haversine_median_m", keys)[keys + ["value", "std"]]
                nm = agg(sub, f"test_dirty[{latcol}]__n", keys)[keys + ["value"]]
                rows.append(s.merge(md.rename(columns={"value": "haversine_median_m", "std": "std_median"}),
                                    on=keys, how="left")
                             .merge(nm.rename(columns={"value": "n_mean"}), on=keys, how="left"))
    ref = no_repair_reference(pos)
    if ref is not None:
        rows.append(ref)
    return {"spatial_split": sort_methods(cat(rows))}


def spatial_id_split(df):
    """Position error on corrupted rows split by whether the entity id is known."""
    pos, keys = position_runs(df), ["dataset"] + CELL
    rows = []
    for split in ("id_known", "id_missing", "id_spoofed"):   # n_mean: few spoofed rows
        n = agg(pos, f"test_dirty[{split}]__n", keys)[keys + ["value"]].rename(columns={"value": "n_mean"})
        rows += [agg(pos, c, keys, split=split, metric=m).merge(n, on=keys, how="left")
                 for m in ("haversine_mae_m", "haversine_median_m")
                 if (c := f"test_dirty[{split}]__{m}") in pos]
    return {"spatial_id_split": sort_methods(cat(rows))} if rows else {}


# Row-level tasks: the learned denoisers' stage 2 trains on corrupted rows only,
# so their cost on clean rows is reported next to the corrupted-row figures.
ROW_TASK_METRIC = {"recover_sog": "mae", "recover_cog": "circular_mae",
                   "recover_heading": "circular_mae", "recover_bearing": "circular_mae",
                   "recover_position": "haversine_mae_m", "recover_position_dl": "haversine_mae_m"}


def all_rows(df):
    """Error on every test row, the clean ones and the corrupted ones."""
    rows = [agg(df[df["task_id"] == task], f"{pre}__{metric}", CELL,
                lead=("task", task), rows_subset=sub, metric=metric)
            for task, metric in ROW_TASK_METRIC.items()
            for sub, pre in (("all", "test"), ("clean", "test_clean"), ("corrupted", "test_dirty"))
            if f"{pre}__{metric}" in df and df.loc[df["task_id"] == task, f"{pre}__{metric}"].notna().any()]
    return {"all_rows": sort_methods(cat(rows))} if rows else {}


def unrepaired(df):
    """Unrepaired predictions (NaN outputs scored as fallback), any task."""
    col = "test_dirty__n_unrepaired"
    if col not in df:
        return {}
    u = df.groupby(["dataset_name", "task_id", "method"])[
        [c for c in (col, "n_test_dirty") if c in df]].sum().reset_index()
    if "n_test_dirty" in u:
        u["share"] = u[col] / u["n_test_dirty"]
    return {"unrepaired": u[u[col] > 0]}


def runtime(df):
    """Runtime / memory / TabPFN usage per task, regime, method and size
    (median over the cleanly timed cells): methods cover different tasks, so a
    per-method median would compare different task mixes. peak_rss_mb is the
    process RSS; rss_increase_mb is the cell's own. Every (dataset, task,
    regime, method) group keeps a row: medians are NaN where no cell was
    cleanly timed; cells_timed / cells_warmup / cells_all count the cells and
    all_cells_wall_h sums the wall time of every cell."""
    cols = {"time_total_s": "wall_s", "cpu_time_s": "cpu_s", "cell_peak_rss_mb": "peak_rss_mb",
            "cell_rss_increase_mb": "rss_increase_mb",
            "hardware__gpu_peak_mem_gb": "gpu_peak_gb", "tabpfn_usage__fit_rows": "tabpfn_fit_rows",
            "tabpfn_usage__predict_rows": "tabpfn_predict_rows"}
    have = {k: v for k, v in cols.items() if k in df}
    by = ["dataset_name", "task_id", "regime", "method"]
    # Concurrent cells share a process: only single-worker cells give clean times.
    # A record without a worker count is not trusted for timing either.
    w = (pd.to_numeric(df["workers"], errors="coerce") if "workers" in df
         else pd.Series(np.nan, index=df.index))
    timed = w == 1
    if (~timed).any():
        print(f"[runtime] {int((~timed).sum())} cell(s) not run with one worker: not timed "
              f"(still counted in cells_all / all_cells_wall_h): "
              f"{sorted(df.loc[~timed, 'method'].unique())}")
    # A Slurm job is one process: its first classifier and first regressor cell
    # of each TabPFN version also pay the start-up and that checkpoint's load.
    warm = pd.Series(False, index=df.index)
    if "hardware__slurm_job_id" in df:
        tab = df[df["method"].str.startswith("tabpfn") & df["hardware__slurm_job_id"].notna()]
        if len(tab):
            # Job ids repeat across clusters (runs merged from Lyra and Hercules).
            cluster = tab.get("hardware__slurm_cluster", pd.Series("", index=tab.index)).fillna("")
            first = (tab.assign(_k=tab["task_type"], _c=cluster).sort_values("started_at")
                     .groupby(["_c", "hardware__slurm_job_id", "method", "_k"]).head(1).index)
            warm[first] = True
            print(f"[runtime] {len(first)} TabPFN warm-up cell(s) not timed")
    timed &= ~warm
    # The paper's runtime table is one hardware setup (Lyra): cells run on
    # Hercules2 (other GPUs) are not timed.
    if "hardware__node" in df:
        her = df["hardware__node"].fillna("").astype(str).str.startswith("her2")
        if her.any():
            print(f"[runtime] {int(her.sum())} Hercules cell(s) not timed")
        timed &= ~her
    allg = df.groupby(by)
    rt = pd.DataFrame(index=allg.size().index)
    rt[list(have.values())] = df[timed].groupby(by)[list(have)].median().rename(columns=have)
    rt["cells_timed"] = timed.groupby([df[c] for c in by]).sum().astype(int)
    rt["cells_warmup"] = warm.groupby([df[c] for c in by]).sum().astype(int)
    rt["cells_all"] = allg.size()
    if "time_total_s" in df:
        rt["all_cells_wall_h"] = allg["time_total_s"].sum(min_count=1) / 3600
    for c in ("hardware__cpu_model", "hardware__gpu", "hardware__n_cpus"):
        if c in df:
            rt[c.split("__")[1]] = allg[c].agg(lambda s: "; ".join(sorted({str(v) for v in s.dropna()})))
    untimed = rt["cells_timed"] == 0
    if untimed.any():
        print(f"[runtime] {int(untimed.sum())} group(s) with no cleanly timed cell (medians NaN)")
    return {"runtime": sort_methods(rt.reset_index())}


def coverage(df) -> pd.Series:
    """Seeds per cell of the expected grid: every paper method that applies to
    a task the dataset has, both regimes. Missing cells count as 0."""
    paper = [m for t in TIERS.values() for m in t["methods"]]
    seen = df.groupby("dataset_name")["task_id"].agg(set).to_dict()
    exp = []
    for d in (d for s in MAIN_SIZES for d in DATASETS_BY_SIZE[s]):
        tasks = set(DATASET_TASKS.get(d) or EXPECTED_TASKS[pipeline_for(d).stem])
        if d not in DATASET_TASKS:
            tasks |= seen.get(d, set())
        for t in sorted(tasks & set(CATALOG_BY_ID)):
            exp += [(d, t, m, r) for m in paper if method_supports(m, CATALOG_BY_ID[t])
                    for r in REGIMES]
    got = df.groupby(["dataset_name", "task_id", "method", "regime"])["replicate"].nunique()
    return pd.Series([int(got.get(k, 0)) for k in exp],
                     index=pd.MultiIndex.from_tuples(exp, names=got.index.names), name="n_seeds")


# Primary metric per task, and whether higher is better.
PRIMARY = {**ROW_TASK_METRIC, "recover_length": "mae", "recover_draught": "mae",
           **dict.fromkeys(["recover_shiptype", "recover_mmsi", "recover_mmsi_static",
                            "recover_vehicle_id"], "accuracy"),
           **dict.fromkeys(["recover_door_open", "recover_door_open_nospeed"], "f1_macro")}
HIGHER = {"accuracy", "f1_macro"}


def holm(p):
    """Holm-adjusted p-values (NaN entries left out)."""
    p = np.asarray(p, float)
    out, ok = np.full_like(p, np.nan), np.isfinite(p)
    q = p[ok]; o = np.argsort(q); m = len(q)
    adj = np.empty(m)
    adj[o] = np.maximum.accumulate((m - np.arange(m)) * q[o]).clip(max=1)
    out[ok] = adj
    return out


PAPER_METHODS = [m for t in TIERS.values() for m in t["methods"]]
# Tested columns per task: the primary metric first; for position also the
# median and the id-known mean, which the paper leads with (the overall mean
# is driven by the trajectory methods' fallback on id-missing rows).
SIG_COLS = {t: [f"test_dirty__{m}"] for t, m in PRIMARY.items()}
for _t in ("recover_position", "recover_position_dl"):
    SIG_COLS[_t] += ["test_dirty__haversine_median_m", "test_dirty[id_known]__haversine_mae_m"]
ID_REF_TASKS = ("recover_mmsi", "recover_mmsi_static", "recover_vehicle_id")   # tasks with the ID carry-over reference


def _p_values(d):
    """Two-sided paired t-test and exact sign test (ties dropped) on the
    differences d. A constant difference has no t statistic: the sign test
    p is used for both."""
    from scipy.stats import binomtest, ttest_1samp
    nz = d[d != 0]
    p_sign = float(binomtest(int((nz > 0).sum()), len(nz)).pvalue) if len(nz) else 1.0
    if np.ptp(d) <= 1e-12 * max(1.0, float(np.abs(d).max())):
        return p_sign, p_sign
    return float(ttest_1samp(d, 0.0).pvalue), p_sign


def significance(df, headline="tabpfn_v3"):
    """Paired tests per (dataset, task, regime, tested column), regimes plus
    their per-replicate mean, among the paper's methods (TIERS; optional
    models such as TabPFN 3.5 are left out). Methods are ranked by their mean
    over their own replicates, as in the figures; each pair is tested on the
    replicates both ran (same dirty data, same test rows; n per pair). Pairs:
    best vs runner-up, the headline model vs the best non-TabPFN method, and
    on the id tasks the headline model vs the ID carry-over reference.
    diff_a_better > 0 means a is better; p_holm is Holm-adjusted within each
    comparison, separately for the primary metric and the secondary columns.
    Replicates vary the corruption and the model seed (= corruption seed);
    with 5 replicates the sign test cannot go below p = 0.0625."""
    d0 = df[df["method"].isin(PAPER_METHODS)]
    ref = carry_over_reference(d0[d0["task_id"].isin(ID_REF_TASKS)],
                               keys=("dataset_name", "task_id", "replicate"))
    rows = []
    for (name, task), g in cat([d0, ref]).groupby(["dataset_name", "task_id"]):
        for i, col in enumerate(SIG_COLS.get(task, [])):
            if col not in g or g[col].isna().all():
                continue
            subset, metric = col.split("__")
            hi = metric in HIGHER
            per = {r: g[g["regime"] == r].pivot_table(index="replicate", columns="method", values=col)
                   for r in REGIMES}
            per["mean"] = regime_mean(g, col, ["method"]).pivot_table(
                index="replicate", columns="method", values=col)
            for regime, w in per.items():
                n_rep = w.notna().sum()
                few = sorted(m for m in w if n_rep[m] < 2)
                if few:   # a mean over one replicate must not take a pair slot
                    print(f"[significance] {name} {task} {regime} {subset} {metric}: fewer than 2 "
                          f"replicates, not ranked: {few}")
                    w = w.drop(columns=few)
                if w.empty:
                    continue
                order = [m for m in w.mean().dropna().sort_values(ascending=not hi).index
                         if m != "id_carry_over"]
                base = [m for m in order if not m.startswith("tabpfn")]
                pairs = [("best_vs_runner_up", *order[:2])] if len(order) > 1 else []
                if headline in order and base:
                    pairs.append(("headline_vs_best_baseline", headline, base[0]))
                if headline in order and "id_carry_over" in w:
                    pairs.append(("headline_vs_id_carry_over", headline, "id_carry_over"))
                for kind, a, b in pairs:
                    ab = w[[a, b]].dropna()
                    if len(ab) < 2:
                        continue
                    d = ((ab[a] - ab[b]) * (1 if hi else -1)).to_numpy(float)
                    p_t, p_s = _p_values(d)
                    rows.append({"dataset": name, "task": task, "regime": regime,
                                 "comparison": kind, "primary": i == 0, "rows_subset": subset,
                                 "metric": metric, "a": LABEL.get(a, a), "b": LABEL.get(b, b),
                                 "n": len(ab), "n_a": int(w[a].notna().sum()),
                                 "n_b": int(w[b].notna().sum()), "diff_a_better": float(d.mean()),
                                 "wins_a": int((d > 0).sum()), "ties": int((d == 0).sum()),
                                 "p_ttest": p_t, "p_sign": p_s})
    if not rows:
        return {}
    s = pd.DataFrame(rows)
    s["p_holm"] = np.nan
    s["p_sign_holm"] = np.nan
    for i in s.groupby(["comparison", "primary"]).groups.values():
        s.loc[i, "p_holm"] = holm(s.loc[i, "p_ttest"])
        s.loc[i, "p_sign_holm"] = holm(s.loc[i, "p_sign"])
    return {"significance": s}


FIGURES = [identity, static, temporal, temporal_split, temporal_id_split, door, spatial, spatial_split, spatial_id_split,
           all_rows, unrepaired, runtime, significance]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-hash", action="append", default=None,
                    help="Only runs of this code, repeatable, later ones take precedence "
                         "(default: current code; 'any' for all).")
    ap.add_argument("--out", default=None,
                    help="Output directory (default runs/figure_data[_<backend>]).")
    ap.add_argument("--backend", default="local", choices=["local", "api"],
                    help="TabPFN backend to report (default: local open weights).")
    a = ap.parse_args()
    out = (Path(a.out) if a.out
           else OUT.with_name(f"figure_data_{a.backend}") if a.backend != "local" else OUT)
    h = None if a.code_hash == ["any"] else (a.code_hash or [code_hash()])
    df = load(h, a.backend)
    if df.empty:
        sys.exit(f"no runs for code_hash={h}; {out} left as it was")
    # Start clean: a figure with no data now must not keep an older CSV.
    if out.exists():
        for f in out.glob("*.csv"):
            f.unlink()
    for fig in FIGURES:
        for name, frame in fig(df).items():
            write(frame, name, out)
    cov = coverage(df)
    write(cov.reset_index(), "seed_coverage", out)
    want = [ENTITY_SEEDS if t in ENTITY_TASKS and d.endswith("_20k") else N_SEEDS
            for d, t in zip(cov.index.get_level_values("dataset_name"),
                            cov.index.get_level_values("task_id"))]
    off = cov[cov.to_numpy() != want]
    print(f"[coverage] {len(cov)} expected cells, {len(off)} without their expected seed count")
    if len(off):
        print("[coverage] INCOMPLETE: the figures above are missing cells")
        print(off.to_string())


if __name__ == "__main__":
    main()
