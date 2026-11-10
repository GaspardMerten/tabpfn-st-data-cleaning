"""Per-trajectory vs multi-trajectory position gap-filling (AIS 200k, historical).

Observation under test: for AIS position gap-filling, a learner trained and
predicting on a SINGLE trajectory can beat the same learner trained on the whole
pooled dataset (many trajectories).

Setup (apples-to-apples — both regimes are scored on the *same* gapped rows):
  * Ships with gapped rows in the AIS 200k historical test block: all of them
    (SELECT=all), N_SHIPS at random, or the N_SHIPS where the pooled TabPFN-V3
    did best (SELECT=best, the paper's original, favourable choice).
  * Evaluation rows for a ship = its gapped position rows that fall in the
    global historical test block (so a saved global prediction exists).
  * MULTI-TRAJECTORY: the saved global model prediction (trained on the pooled
    200k historical train block) on those rows.
  * PER-TRAJECTORY: the SAME learner (two-pass gap-fill) trained on ONLY that
    ship's other rows (two-sided context — observed fixes before and after the
    gap), predicting the same rows.

Both TabPFN-V3 and XGBoost are reported, so we can see whether the effect is
TabPFN-specific. Lower haversine (m) is better.

A trajectory is the rows carrying the ship's DIRTY MMSI (what a practitioner
has): rows whose MMSI was gapped belong to no ship, spoofed rows join the
impostor's track.

Needs the sweep's historical recover_position runs (tabpfn_v3, xgboost) for
this DATASET and SEED (their saved predictions are the pooled model).

Run:  SEED=0 SELECT=all uv run python scripts/per_trajectory_position.py
Env:  DATASET (default ais_200k), SEED (0: corruption and model seed), SELECT=all|random|best (all),
      N_SHIPS (10, for random/best)
"""
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from _common import (
    GAP_COL,
    REGIME,
    SEED,
    corrupt_rows,
    dataset_slice,
    error_m,
    load_slice,
    model_frames,
    out_csv,
    true_positions,
    two_pass,
)

from mcb.metrics import haversine
from mcb.runs.engine import method_dir
from mcb.runs.persist import RUNS_ROOT
from mcb.runs.runners import BLACKBOX
from mcb.tasks.folds import make_folds

DS, LIM, FP = dataset_slice("ais_200k")
# SELECT=best reproduces the paper's choice (the N ships where the pooled
# TabPFN did best, a favourable subset); SELECT=all / random avoid that bias.
SELECT = os.environ.get("SELECT", "all")
N_SHIPS, MIN_EVAL = int(os.environ.get("N_SHIPS", "10")), 5
METHODS = ("tabpfn_v3", "xgboost")
COLS = ["tabpfn_v3_self", "tabpfn_v3_multi", "xgboost_self", "xgboost_multi"]


def pooled_predictions(rowpos):
    """method -> {slice position: (pred_lat, pred_lon)} from the sweep's saved run."""
    glob = {}
    for m in METHODS:
        f = (RUNS_ROOT / DS / FP / f"{REGIME}/s_0_{LIM}" / "recover_position"
             / method_dir(m) / "predictions.parquet")
        if not f.exists():
            sys.exit(f"missing {f}: run the sweep (historical, {m}) for {DS} seed first")
        p = pd.read_parquet(f)
        p = p[p["_was_dirty"]]
        pos = p["_row_index"].map(rowpos).to_numpy()
        glob[m] = dict(zip(pos, zip(p["y_pred_Latitude"].to_numpy(),
                                    p["y_pred_Longitude"].to_numpy())))
    return glob


def pick_ships(tp, source, mmsi, gapped):
    """(mmsi, mean pooled TabPFN error, eval positions) per ship with >= MIN_EVAL
    gapped test rows, ranked by that error, then subset by SELECT."""
    err_by_ship = {}
    for sp, (pla, plo) in tp.items():
        if not gapped[sp] or not np.isfinite(mmsi[sp]):
            continue
        e = haversine(source["Latitude"].iloc[sp], source["Longitude"].iloc[sp], pla, plo)
        err_by_ship.setdefault(mmsi[sp], []).append((sp, e))
    cand = [(m, np.mean([e for _, e in v]), [s for s, _ in v])
            for m, v in err_by_ship.items() if len(v) >= MIN_EVAL]
    cand.sort(key=lambda r: r[1])
    if SELECT == "best":
        return cand[:N_SHIPS]
    if SELECT == "random":
        pick = np.random.default_rng(SEED).choice(len(cand), size=min(N_SHIPS, len(cand)), replace=False)
        return [cand[i] for i in sorted(pick)]
    return cand


def report(df):
    pd.set_option("display.width", 200, "display.float_format", lambda v: f"{v:8.0f}")
    print("Per-ship haversine error (m), lower is better "
          "[self = trained on this ship only; multi = pooled global model]:\n")
    print(df[["mmsi", "n_eval"] + COLS].to_string(index=False))
    # A ship with too few fixes can leave a NaN in one column: summarise the
    # same ships for every column.
    full = df.dropna(subset=COLS)
    if len(full) < len(df):
        print(f"\n[{len(df) - len(full)} ship(s) without every prediction left out of the summary]")
    # With < 2 corrupted training rows the self arm has no denoiser (stage 1
    # only) while multi always has one: report those ships apart.
    for label, part in (("all ships", full), ("self denoised", full[full["denoised"]]),
                        ("self stage 1 only", full[~full["denoised"]])):
        print(f"\n--- summary (mean over ships): {label}, n={len(part)} ---")
        for name in METHODS if len(part) else ():
            s, mu = part[f"{name}_self"].mean(), part[f"{name}_multi"].mean()
            wins = int((part[f"{name}_self"] < part[f"{name}_multi"]).sum())
            print(f"{name:10}  self={s:7.0f} m   multi={mu:7.0f} m   "
                  f"self better on {wins}/{len(part)} ships   "
                  f"(self/multi = {s/mu:.2f}x)")


@dataclass
class Pool:
    """Slice-wide inputs shared by every ship."""
    mmsi: np.ndarray
    source: pd.DataFrame
    X: pd.DataFrame
    clean: pd.DataFrame
    corrupt_mask: np.ndarray
    train: np.ndarray
    glob: dict


def score_ship(m, eval_pos, pool: Pool):
    """Mean error of the pooled and the ship-only fit of every method on the
    ship's eval rows."""
    eval_pos = np.array(sorted(eval_pos), dtype=np.int64)
    ship_pos = np.sort(np.where(pool.mmsi == m)[0])
    # Ship-local frames: passing the full frame would make stage 1 impute
    # every gap in the dataset (slow, and not a single trajectory).
    g2l = {g: i for i, g in enumerate(ship_pos)}
    X_ship = pool.X.iloc[ship_pos].reset_index(drop=True)
    clean_ship = pool.clean.iloc[ship_pos].reset_index(drop=True)
    eval_local = np.array([g2l[g] for g in eval_pos], dtype=np.int64)
    train_local = np.array([i for g, i in g2l.items() if pool.train[g]], dtype=np.int64)
    truth = true_positions(pool.source, eval_pos)
    # TabPFN cannot fit on one row: a ship with < 2 corrupted training rows
    # keeps its stage-1 fill, as the benchmark does with none.
    denoise = pool.corrupt_mask[ship_pos]
    if denoise[train_local].sum() < 2:
        denoise = np.zeros_like(denoise)
    rec = {"mmsi": m, "n_eval": len(eval_pos), "ship_rows": len(ship_pos),
           "denoised": bool(denoise.any())}
    for name in METHODS:
        gp = np.array([pool.glob[name][sp] for sp in eval_pos])
        rec[f"{name}_multi"] = haversine(*truth, gp[:, 0], gp[:, 1]).mean()
        pred = two_pass(BLACKBOX[name], X_ship, clean_ship, train_local, eval_local, denoise)
        rec[f"{name}_self"] = error_m(truth, pred).mean()
    return rec


def main():
    source, dirty, ind = load_slice(DS, FP, LIM)
    mmsi = dirty["MMSI"].to_numpy()        # dirty id: no oracle track membership
    gapped = ind[GAP_COL].to_numpy().astype(bool)
    # Same allowed rows for both: the per-trajectory denoiser trains only on
    # this ship's rows in the historical TRAIN block, as the pooled one did.
    # Stage 1 (imputation) is transductive in both runs, so both see the
    # observed fixes around each gap.
    global_train = np.zeros(LIM, dtype=bool)
    global_train[make_folds(LIM, regime=REGIME).train_idx] = True
    X, clean = model_frames(source, dirty)
    rowpos = {ri: i for i, ri in enumerate(source["_row_index"].to_numpy())}
    pool = Pool(mmsi, source, X, clean, corrupt_rows(ind),
                global_train, pooled_predictions(rowpos))
    ships = pick_ships(pool.glob["tabpfn_v3"], source, mmsi, gapped)
    print(f"Picked {len(ships)} ships (>= {MIN_EVAL} gapped rows in the global "
          f"historical test block), ranked by global TabPFN error.\n")
    rows = []
    for k, (m, _gerr, eval_pos) in enumerate(ships, 1):
        print(f"  [ship {k}/{len(ships)}] mmsi={m} ...", flush=True)
        rows.append(score_ship(m, eval_pos, pool))
    if not rows:
        sys.exit("no ship has enough gapped test rows to compare")
    df = pd.DataFrame(rows)
    df.to_csv(out_csv(f"per_trajectory_{SELECT}" + ("" if SELECT == "all" else f"{N_SHIPS}"), ds=DS), index=False)
    report(df)


if __name__ == "__main__":
    main()
