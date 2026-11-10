"""Observation 2 — TabPFN's sensitivity to coordinate outliers (AIS position).

The benchmark source is filtered to a Danish-waters bounding box, so junk fixes
(AIS "position not available" sentinels such as (91, 0) or (0, 90), and other
out-of-range coordinates) are removed. This script measures what happens to
TabPFN position gap-filling if such outlier ships are RETAINED in the training
pool, versus removed.

Controlled A/B on identical evaluation rows (TabPFN-V3 only), on the
historical regime of the slice; evaluation rows = the position-gapped rows of
the held-out test block:
  * CLEAN:         train the two-pass gap-filler on the slice.
  * WITH OUTLIERS: append N synthetic junk ships to the TRAINING pool (real
    train rows, so normal kinematics, with AIS sentinel positions and fresh
    MMSIs), then refit.

Run:  SEED=0 uv run python scripts/outlier_sensitivity.py
Env:  DATASET (default ais_20k), SEED (0: corruption and model seed),
      OUTLIER_CORRUPT=1: each junk row carries its donor row's corruption (gap
      or noise offset on the position, and its flag), as real junk rows in the
      feed would, so they also reach the stage-2 denoiser (default 0: junk
      rows are clean, stage-1 context only)
"""
import os

import numpy as np
import pandas as pd
from _common import (
    REGIME,
    SEED,
    TARGETS,
    corrupt_rows,
    dataset_slice,
    error_m,
    gapped_test_rows,
    load_slice,
    model_frames,
    out_csv,
    true_positions,
    two_pass,
)

from mcb.runs.runners import BLACKBOX
from mcb.tasks.folds import make_folds

DS, LIM, FP = dataset_slice("ais_20k")
N_OUTLIER_SHIPS, ROWS_PER_OUTLIER = 10, 40
CORRUPT_JUNK = os.environ.get("OUTLIER_CORRUPT", "0") == "1"
# AIS sentinel / out-of-range junk coordinates seen in the raw feed.
JUNK_COORDS = [(91.0, 0.0), (0.0, 90.0), (0.0, 0.0), (91.0, 181.0), (-91.0, 200.0)]


def run_tabpfn(X_frame, clean, corrupt_mask, train_idx, eval_idx):
    return two_pass(BLACKBOX["tabpfn_v3"], X_frame, clean, train_idx, eval_idx, corrupt_mask)


def with_outliers(X, clean, train_idx, corrupt_mask):
    """N junk-coordinate ships: real train rows (realistic kinematics) whose
    position is overwritten with AIS sentinels, each under an unused MMSI.
    Returns the junk rows' features, clean targets and corruption mask."""
    rng = np.random.default_rng(SEED)
    donor = rng.choice(train_idx, size=N_OUTLIER_SHIPS * ROWS_PER_OUTLIER, replace=True)
    out_X = X.iloc[donor].reset_index(drop=True)
    out_clean = clean.iloc[donor].reset_index(drop=True)
    junk = np.array([JUNK_COORDS[k % len(JUNK_COORDS)] for k in range(N_OUTLIER_SHIPS)])
    junk = np.repeat(junk, ROWS_PER_OUTLIER, axis=0)
    out_clean[TARGETS] = junk
    if CORRUPT_JUNK:    # donor's dirty - clean: NaN where gapped, offset where noised
        delta = X.iloc[donor][TARGETS].to_numpy(float) - clean.iloc[donor][TARGETS].to_numpy(float)
        out_X[TARGETS] = junk + delta
        junk_mask = corrupt_mask[donor]
    else:
        out_X[TARGETS] = junk
        junk_mask = np.zeros(len(donor), bool)
    base = float(np.nanmax(pd.to_numeric(X["MMSI"], errors="coerce"))) + 1
    out_X["MMSI"] = base + np.repeat(np.arange(N_OUTLIER_SHIPS), ROWS_PER_OUTLIER)
    return out_X, out_clean, junk_mask


def report(err_clean, err_out):
    c, o = err_clean.mean(), err_out.mean()
    print("\n--- TabPFN-V3 position gap-fill, haversine error (m) ---")
    print(f"{'':26}{'clean':>10}{'w/outliers':>12}")
    for name, fn in [("mean", np.mean), ("median", np.median),
                     ("p90", lambda a: np.percentile(a, 90)), ("max", np.max)]:
        print(f"  {name:24}{fn(err_clean):10.0f}{fn(err_out):12.0f}")
    for thr in (5_000, 50_000):
        print(f"  rows > {thr//1000:>3} km{'':14}{int((err_clean>thr).sum()):10d}"
              f"{int((err_out>thr).sum()):12d}   (of {len(err_clean)})")
    print(f"\n  mean change from removal: {c - o:+.0f} m ({(c - o) / o * 100:+.1f}%)")
    worsened = err_out - err_clean
    big = worsened > 5_000
    print(f"  rows whose error grew by >5 km when outliers were kept: {int(big.sum())}/{len(err_clean)}")
    if worsened.sum() > 0:
        print(f"  (they account for {worsened[big].sum() / worsened.sum() * 100:.0f}% of the total increase)")


def main():
    source, dirty, ind = load_slice(DS, FP, LIM)
    corrupt_mask = corrupt_rows(ind)
    X, clean = model_frames(source, dirty)
    fold = make_folds(LIM, regime=REGIME)
    train_idx = fold.train_idx
    eval_idx = gapped_test_rows(ind, fold, LIM)
    truth = true_positions(source, eval_idx)
    print(f"{DS} {REGIME}: {len(eval_idx)} gapped eval rows, "
          f"{len(train_idx)} train rows.\n")

    print("[1/2] CLEAN (no outliers) ...", flush=True)
    pc = run_tabpfn(X, clean, corrupt_mask, train_idx, eval_idx)
    err_clean = error_m(truth, pc)

    print("[2/2] WITH OUTLIERS (junk-coordinate ships retained) ...", flush=True)
    out_X, out_clean, junk_mask = with_outliers(X, clean, train_idx, corrupt_mask)
    X_aug = pd.concat([X, out_X], ignore_index=True)
    clean_aug = pd.concat([clean, out_clean], ignore_index=True)
    mask_aug = np.concatenate([corrupt_mask, junk_mask])
    train_aug = np.concatenate([train_idx, np.arange(LIM, LIM + len(out_X))])
    po = run_tabpfn(X_aug, clean_aug, mask_aug, train_aug, eval_idx)
    err_out = error_m(truth, po)

    pd.DataFrame({"err_clean_m": err_clean, "err_with_outliers_m": err_out}).to_csv(
        out_csv("outlier_sensitivity" + ("_corrupt" if CORRUPT_JUNK else ""), ds=DS), index=False)
    report(err_clean, err_out)


if __name__ == "__main__":
    main()
