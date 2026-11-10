from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..io import atomic_write
from .persist import RUNS_ROOT


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _flatten_metrics(per_fold: dict) -> dict:
    out = {}
    for fold, metrics in per_fold.items():
        if not isinstance(metrics, dict):
            continue
        for k, v in metrics.items():
            out[f"{fold}__{k}"] = v
    return out


def _index_row(meta: dict, per_fold: dict) -> dict:
    env = meta.get("env") or {}
    row = {k: v for k, v in meta.items() if k != "env"}
    row["code_hash"] = env.get("code_hash")
    for pkg, ver in (env.get("packages") or {}).items():
        row[f"pkg__{pkg}"] = ver
    # Regime, hardware, per-cell memory and TabPFN usage as plain columns.
    for k, v in (row.get("extras") or {}).items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                row[f"{k}__{k2}"] = v2
        else:
            row[k] = v
    row.update(_flatten_metrics(per_fold))
    return row


def _nested_to_json(df: pd.DataFrame) -> pd.DataFrame:
    nested = (dict, list, tuple)
    for col in df.columns:
        if df[col].map(lambda v: isinstance(v, nested)).any():
            df[col] = df[col].map(
                lambda v: json.dumps(v, default=str) if isinstance(v, nested) else v)
    return df


def reindex(root: Path = RUNS_ROOT) -> Path:
    out = root / "index.parquet"
    rows = []
    for meta_path in root.rglob("run_metadata.json"):
        meta = _read_json(meta_path)
        if meta is None:
            continue
        metrics = _read_json(meta_path.parent / "metrics.json")
        per_fold = metrics.get("per_fold", {}) if isinstance(metrics, dict) else {}
        rows.append(_index_row(meta, per_fold))
        # A failed rerun that kept an earlier success: index the failure too,
        # so the export's newest-run-wins rule sees it.
        failure = _read_json(meta_path.parent / "last_failure.json")
        if failure is not None and failure.get("finished_at", "") >= meta.get("finished_at", ""):
            rows.append(_index_row(failure, {}))
    if not rows:
        return out
    df = _nested_to_json(pd.DataFrame(rows))
    atomic_write(out, df.to_parquet)
    print(f"[reindex] wrote {len(df)} rows → {out}")
    return out


if __name__ == "__main__":
    reindex()
