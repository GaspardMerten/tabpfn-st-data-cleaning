"""Observation 3 — predicting position (lat, lon) with TabPFN, which has no
native multi-target support.

Position is two correlated targets. With a single-target model two choices arise:
  (1) which coordinate to predict first (latitude or longitude), and
  (2) whether to feed the first predicted coordinate as an input feature when
      predicting the second.

This replicates the benchmark's transductive gap-fill (stage-1 imputation: fit on
ALL observed fixes across the slice, predict the gapped ones) and layers the two
choices on top. TabPFN-V3 only. Lower haversine (m) is better.

  * order:     predict Latitude first vs Longitude first.
  * feedback:  when predicting the second coordinate, append the first as a
               feature — observed value on observed rows, predicted value on
               gapped rows (so the gap rows actually use the stage-1 output).

Run:  SEED=0 uv run python scripts/position_target_order.py
Env:  DATASET (default ais_20k), SEED (0: corruption and model seed)
"""
import numpy as np
import pandas as pd
from _common import (
    REGIME,
    SEED,
    TARGETS,
    dataset_slice,
    gapped_test_rows,
    load_slice,
    out_csv,
    true_positions,
)

from mcb.metrics import haversine
from mcb.models.two_pass import prep_features
from mcb.runs.runners import BLACKBOX
from mcb.tasks.folds import make_folds

DS, LIM, FP = dataset_slice("ais_20k")


def _fit_predict(Xtr, ytr, Xte):
    m = BLACKBOX["tabpfn_v3"]["reg_base"](SEED)
    m.fit(Xtr.reset_index(drop=True), np.asarray(ytr, float))
    return np.asarray(m.predict(Xte.reset_index(drop=True)), float)


def impute(Xbase, y, observed, extra=None):
    """`y` where observed, else predicted from every observed row (transductive);
    `extra` = an optional (name, values) feature column."""
    Xf = Xbase if extra is None else Xbase.assign(**{extra[0]: extra[1]})
    full = y.copy()
    full[~observed] = _fit_predict(Xf.iloc[observed], y[observed], Xf.iloc[~observed])
    return full


def report(results):
    print("\n--- summary (haversine m, lower better) ---")
    for tag, err in sorted(results.items(), key=lambda kv: kv[1]):
        print(f"  {tag}:  {err:8.0f} m")
    base = results["independent"]
    for tag, err in results.items():
        if tag != "independent":
            print(f"  {tag} vs independent: {(err - base) / base * 100:+.1f}%")


def main():
    source, dirty, ind = load_slice(DS, FP, LIM)
    Xbase = prep_features(dirty[[c for c in dirty.columns if c not in (["_row_index"] + TARGETS)]], False)
    eval_idx = gapped_test_rows(ind, make_folds(LIM, regime=REGIME), LIM)
    truth = true_positions(source, eval_idx)
    print(f"{DS} {REGIME}: {len(eval_idx)} gapped eval rows (transductive imputation).\n")

    obs = {c: dirty[c].notna().to_numpy() for c in TARGETS}
    val = {c: pd.to_numeric(dirty[c], errors="coerce").to_numpy(float) for c in TARGETS}

    # Without feedback the two targets are independent fits, so order cannot
    # matter: one baseline; with feedback, the second target sees the first.
    indep = {c: impute(Xbase, val[c], obs[c]) for c in TARGETS}

    def score(pred):
        return haversine(*truth, pred["Latitude"][eval_idx], pred["Longitude"][eval_idx]).mean()

    results = {"independent": score(indep)}
    for first, second in (TARGETS, TARGETS[::-1]):
        fed = impute(Xbase, val[second], obs[second], (first, indep[first]))
        results[f"{first[:3].lower()}-first feedback"] = score({first: indep[first], second: fed})
    pd.Series(results, name="haversine_mae_m").rename_axis("setting").to_csv(
        out_csv("position_target_order", ds=DS))
    report(results)


if __name__ == "__main__":
    main()
