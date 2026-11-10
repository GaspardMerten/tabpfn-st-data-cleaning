from __future__ import annotations

import math
import os
import random
import re
import time

import numpy as np
import pandas as pd

from ..io import PROJECT

_VERSIONS = {"v3": "V3", "v3_5": "V3_5", "v2_5": "V2_5"}
TRAIN_CAP_BY_VERSION = {"v3": 200_000, "v3_5": 200_000, "v2_5": 45_000}
NATIVE_CLASS_LIMIT = {"v3": 100, "v3_5": 100, "v2_5": 10}
PREDICT_ROW_CAP = 45_000

_TRANSIENT_PHRASES = ("conflict", "composing the upload", "please try again",
                      "timeout", "timed out", "temporarily", "gateway",
                      "unavailable", "rate limit")
_TRANSIENT_CODES = re.compile(r"\b(409|429|500|502|503|504)\b")
_FATAL_PHRASES = ("exceeds the maximum", "split the test set")

# Calls and data volume sent to TabPFN, per process. The engine snapshots it
# around each cell so every run records what it cost (API rows/cells, or
# forward passes on local weights).
USAGE = {"fit_calls": 0, "predict_calls": 0, "fit_rows": 0, "predict_rows": 0,
         "fit_cells": 0, "predict_cells": 0}
# The API token last handed to tabpfn-client (None: not yet).
_token_applied: str | None = None
_RETRIES = 6
_RETRY_BASE_S = 2.0


def _is_transient(e: Exception) -> bool:
    s = str(e).lower()
    if any(p in s for p in _FATAL_PHRASES):
        return False
    if any(p in s for p in _TRANSIENT_PHRASES):
        return True
    return bool(_TRANSIENT_CODES.search(s))


def _row_chunks(X, cap: int):
    for i in range(0, len(X), cap):
        yield X.iloc[i:i + cap] if hasattr(X, "iloc") else X[i:i + cap]


def _chunked_predict(predict_fn, X):
    if len(X) <= PREDICT_ROW_CAP:
        return _with_retry(predict_fn, X)
    return np.concatenate([np.asarray(_with_retry(predict_fn, c))
                           for c in _row_chunks(X, PREDICT_ROW_CAP)], axis=0)


def _count(fn, args) -> None:
    name = getattr(fn, "__name__", "")
    kind = "fit" if name == "fit" else ("predict" if name.startswith("predict") else None)
    if kind is None or not args:
        return
    X = args[0]
    try:
        rows, cols = len(X), (X.shape[1] if hasattr(X, "shape") and len(X.shape) > 1 else 1)
    except Exception:
        return
    USAGE[f"{kind}_calls"] += 1
    USAGE[f"{kind}_rows"] += int(rows)
    USAGE[f"{kind}_cells"] += int(rows) * int(cols)


def _with_retry(fn, *args):
    _count(fn, args)
    for i in range(_RETRIES):
        try:
            return fn(*args)
        except Exception as e:
            if i == _RETRIES - 1 or not _is_transient(e):
                raise
            delay = _RETRY_BASE_S * (2 ** i) + random.uniform(0, 1.0)
            print(f"  [tabpfn-retry] transient error ({e}); "
                  f"retry {i+1}/{_RETRIES-1} in {delay:.1f}s", flush=True)
            time.sleep(delay)


def _load_dotenv() -> None:
    """Read KEY=VALUE lines from the repo's .env without overriding the
    environment (no extra dependency)."""
    p = PROJECT / ".env"
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()
# The open weights of TabPFN 3 / 3.5 check, once per download, that the license
# was accepted on ux.priorlabs.ai, with the same PriorLabs key as the API.
if os.environ.get("TABPFN3_KEY"):
    os.environ.setdefault("TABPFN_TOKEN", os.environ["TABPFN3_KEY"])

# "local" runs the open weights from Hugging Face with the `tabpfn` package
# (GPU when available); "api" uses the hosted PriorLabs API (tabpfn-client).
BACKEND = os.environ.get("MCB_TABPFN_BACKEND", "local")


def _apply_token() -> None:
    global _token_applied
    tok = os.environ.get("TABPFN3_KEY")
    if not tok or _token_applied == tok:
        return
    try:
        from tabpfn_client import set_access_token
        set_access_token(tok)
        _token_applied = tok
    except Exception as e:
        print(f"[tabpfn] set_access_token failed ({e}); relying on cached login.")


def _model_version(version: str):
    if version not in _VERSIONS:
        raise ValueError(f"unknown TabPFN version {version!r}; use one of {sorted(_VERSIONS)}")
    if BACKEND == "local":
        from tabpfn.constants import ModelVersion
    else:
        from tabpfn_client.constants import ModelVersion
    return getattr(ModelVersion, _VERSIONS[version])


def _local_kwargs() -> dict:
    import torch
    # No silent CPU fallback: the runtime table assumes one GPU type.
    # MCB_TABPFN_DEVICE=cpu runs on CPU on purpose (slow).
    device = os.environ.get("MCB_TABPFN_DEVICE", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("TabPFN local backend: no CUDA device visible (set "
                           "MCB_TABPFN_DEVICE=cpu to run on CPU anyway)")
    return {"device": device, "ignore_pretraining_limits": True}


def _make(cls_name: str, version: str):
    if BACKEND == "local":
        import tabpfn
        return getattr(tabpfn, cls_name).create_default_for_version(
            _model_version(version), **_local_kwargs())
    _apply_token()
    import tabpfn_client
    return getattr(tabpfn_client, cls_name).create_default_for_version(
        _model_version(version))


def make_classifier(version: str):
    return _make("TabPFNClassifier", version)


def make_regressor(version: str):
    return _make("TabPFNRegressor", version)


class TabPFNClassifierModel:

    def __init__(self, version: str):
        self.version = version
        self._model = make_classifier(version)

    def fit(self, X, y):
        y_arr = np.asarray(y)
        cap = NATIVE_CLASS_LIMIT[self.version]
        if pd.Series(y_arr).nunique() <= cap:
            _with_retry(self._model.fit, X, y_arr)
            return self
        self._model = LogClassClassifier(lambda: make_classifier(self.version), cap)
        self._model.fit(X, y_arr)
        return self

    def predict(self, X):
        if isinstance(self._model, LogClassClassifier):
            # The digit estimators count their own (retried) calls; chunk
            # without wrapping again so rows are not counted twice.
            parts = [self._model.predict(c) for c in _row_chunks(X, PREDICT_ROW_CAP)]
            return np.concatenate(parts) if parts else np.array([], dtype=object)
        return _chunked_predict(self._model.predict, X)


class LogClassClassifier:
    """More classes than the model supports natively: write each class id in
    base A (A = native class limit) and fit one classifier per digit. At
    prediction, the class whose digits have the highest joint probability is
    returned, so an invalid digit combination is never produced."""

    def __init__(self, base_factory, alphabet_size: int):
        self.base_factory = base_factory
        self.alphabet_size = int(alphabet_size)
        self.classes_: list = []
        self.estimators_: list = []
        self.L_ = 0

    def fit(self, X, y):
        y_arr = np.asarray(y)
        self.classes_ = sorted(set(y_arr.tolist()), key=str)
        A = self.alphabet_size
        self.L_ = max(1, math.ceil(math.log(len(self.classes_)) / math.log(A)))
        cls_to_id = {c: i for i, c in enumerate(self.classes_)}
        ids = np.array([cls_to_id[c] for c in y_arr], dtype=int)
        self.estimators_ = []
        for i in range(self.L_):
            digits = (ids // (A ** i)) % A
            if len(np.unique(digits)) < 2:
                self.estimators_.append(("const", int(digits[0])))
                continue
            est = self.base_factory()
            _with_retry(est.fit, X, digits)
            self.estimators_.append(est)
        return self

    def predict(self, X):
        A = self.alphabet_size
        n, K = len(X), len(self.classes_)
        class_ids = np.arange(K)
        logp = np.zeros((n, K), dtype=np.float32)   # n x K can be large (ids)
        for i, est in enumerate(self.estimators_):
            digit_of_class = (class_ids // (A ** i)) % A
            if isinstance(est, tuple) and est[0] == "const":
                logp[:, digit_of_class != est[1]] = -np.inf
                continue
            proba = np.asarray(_with_retry(est.predict_proba, X), dtype=float)
            col = {int(c): j for j, c in enumerate(est.classes_)}
            p_digit = np.full((n, A), 1e-12, dtype=np.float32)
            for c, j in col.items():
                p_digit[:, c] = np.maximum(proba[:, j], 1e-12)
            logp += np.log(p_digit)[:, digit_of_class]
        ids = np.argmax(logp, axis=1)
        return np.array([self.classes_[i] for i in ids], dtype=object)


class TabPFNRegressorModel:
    def __init__(self, version: str):
        self.version = version
        self._model = make_regressor(version)

    def fit(self, X, y):
        _with_retry(self._model.fit, X, y)
        return self

    def predict(self, X):
        return _chunked_predict(self._model.predict, X)
