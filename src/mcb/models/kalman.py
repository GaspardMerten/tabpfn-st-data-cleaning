from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseRegressor

_BIG_VAR = 1e6
_MIN_DT = 1e-3


def _rts_smooth_cv(t: np.ndarray, obs: np.ndarray, R: float, q: float,
                   smooth: bool = True) -> np.ndarray:
    n = len(obs)
    if n == 0:
        return obs.copy()

    finite = np.isfinite(obs)
    if not finite.any():
        return obs.copy()
    x = np.array([obs[finite][0], 0.0])
    P = np.array([[R, 0.0], [0.0, _BIG_VAR]])

    xf = np.empty((n, 2)); Pf = np.empty((n, 2, 2))
    xp = np.empty((n, 2)); Pp = np.empty((n, 2, 2))
    Fs = np.empty((n, 2, 2))

    for i in range(n):
        if i == 0:
            F = np.eye(2)
        else:
            dt = max(float(t[i] - t[i - 1]), _MIN_DT)
            F = np.array([[1.0, dt], [0.0, 1.0]])
            Q = q * np.array([[dt ** 3 / 3.0, dt ** 2 / 2.0],
                              [dt ** 2 / 2.0, dt]])
            x = F @ x
            P = F @ P @ F.T + Q
        Fs[i] = F
        xp[i] = x; Pp[i] = P
        if finite[i]:
            S = P[0, 0] + R
            K = P[:, 0] / S
            x = x + K * (obs[i] - x[0])
            P = P - np.outer(K, P[0, :])
        xf[i] = x; Pf[i] = P

    if not smooth:
        return xf[:, 0]

    xs = xf.copy()
    for i in range(n - 2, -1, -1):
        Pp1 = Pp[i + 1] + np.eye(2) * 1e-12
        C = Pf[i] @ Fs[i + 1].T @ np.linalg.inv(Pp1)
        xs[i] = xf[i] + C @ (xs[i + 1] - xp[i + 1])
    return xs[:, 0]


def _estimate_q(t: np.ndarray, y: np.ndarray, ent: np.ndarray,
                fallback: float = 1e-4) -> float:
    samples = []
    for e in pd.unique(ent):
        idx = np.where(ent == e)[0]
        te, ye = t[idx], y[idx]
        ok = np.isfinite(te) & np.isfinite(ye)
        te, ye = te[ok], ye[ok]
        if len(te) < 3:
            continue
        dt = np.diff(te)
        good = dt > 0
        if good.sum() < 2:
            continue
        v = np.diff(ye)[good] / dt[good]
        dv = np.diff(v)
        dtv = dt[good][1:]
        m = dtv > 0
        if m.any():
            samples.append(dv[m] ** 2 / dtv[m])
    if not samples:
        return fallback
    q = float(np.median(np.concatenate(samples)))
    return max(q, 1e-12)


_M_PER_DEG_LAT = 111_320.0


class KalmanCV2D(BaseRegressor):

    def __init__(self, *, time_idx: int = -4, entity_idx: int = -3,
                 lat_idx: int = -2, lon_idx: int = -1, smooth: bool = True):
        self.time_idx = time_idx
        self.entity_idx = entity_idx
        self.lat_idx = lat_idx
        self.lon_idx = lon_idx
        self.smooth = smooth
        self._R: float | None = None
        self._q: float | None = None
        self._fallback: tuple[float, float] = (0.0, 0.0)

    @staticmethod
    def _scales(lat0: float) -> tuple[float, float]:
        m_lat = _M_PER_DEG_LAT
        m_lon = _M_PER_DEG_LAT * max(np.cos(np.deg2rad(lat0)), 1e-2)
        return m_lat, m_lon

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y, dtype=float)
        t = X[:, self.time_idx].astype(float)
        ent = X[:, self.entity_idx]
        noisy_lat = X[:, self.lat_idx].astype(float)
        noisy_lon = X[:, self.lon_idx].astype(float)
        clean_lat, clean_lon = y[:, 0], y[:, 1]

        lat_ref = float(np.nanmean(clean_lat)) if np.isfinite(clean_lat).any() else 0.0
        m_lat, m_lon = self._scales(lat_ref)

        re = (noisy_lon - clean_lon) * m_lon
        rn = (noisy_lat - clean_lat) * m_lat
        mask = np.isfinite(re) & np.isfinite(rn)
        if mask.any():
            self._R = float(max(np.mean(re[mask] ** 2 + rn[mask] ** 2) / 2.0, 1e-2))
        else:
            self._R = 25.0 ** 2

        qe = _estimate_q(t, clean_lon * m_lon, ent)
        qn = _estimate_q(t, clean_lat * m_lat, ent)
        self._q = max(qe, qn)

        ok = np.isfinite(clean_lat) & np.isfinite(clean_lon)
        self._fallback = ((float(np.median(clean_lat[ok])),
                           float(np.median(clean_lon[ok]))) if ok.any()
                          else (0.0, 0.0))
        return self

    def predict(self, X):
        X = np.asarray(X)
        n = len(X)
        if self._R is None or self._q is None:
            raise RuntimeError("KalmanCV2D was not fit")
        t = X[:, self.time_idx].astype(float)
        ent = X[:, self.entity_idx]
        noisy_lat = X[:, self.lat_idx].astype(float)
        noisy_lon = X[:, self.lon_idx].astype(float)

        out = np.empty((n, 2), dtype=float)
        out[:, 0] = self._fallback[0]
        out[:, 1] = self._fallback[1]

        for e in pd.unique(ent):
            idx = np.where(ent == e)[0]
            order = np.argsort(t[idx], kind="stable")
            idx = idx[order]
            lat_e, lon_e = noisy_lat[idx], noisy_lon[idx]
            finite = np.isfinite(lat_e) & np.isfinite(lon_e)
            if not finite.any():
                continue
            lat0 = float(np.nanmean(lat_e[finite]))
            lon0 = float(np.nanmean(lon_e[finite]))
            m_lat, m_lon = self._scales(lat0)
            east = (lon_e - lon0) * m_lon
            north = (lat_e - lat0) * m_lat
            es = _rts_smooth_cv(t[idx], east, self._R, self._q, self.smooth)
            ns = _rts_smooth_cv(t[idx], north, self._R, self._q, self.smooth)
            out[idx, 0] = lat0 + ns / m_lat
            out[idx, 1] = lon0 + es / m_lon
        # A row without an entity id is on no track: keep its own observation.
        own = ~np.isfinite(ent.astype(float)) & np.isfinite(noisy_lat) & np.isfinite(noisy_lon)
        out[own, 0], out[own, 1] = noisy_lat[own], noisy_lon[own]
        return out


class KalmanCV(BaseRegressor):
    def __init__(
        self, *,
        noisy_target_idx: int,
        entity_idx: int = -2,
        time_idx: int = -3,
        mode: str = "linear",
        smooth: bool = True,
    ):
        if mode not in ("linear", "circular"):
            raise ValueError(f"Unknown mode {mode!r}")
        self.smooth = smooth
        self.noisy_target_idx = noisy_target_idx
        self.entity_idx = entity_idx
        self.time_idx = time_idx
        self.mode = mode
        self._R: float | None = None
        self._q: float | None = None
        self._fallback: float = 0.0


    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y, dtype=float)
        noisy = X[:, self.noisy_target_idx].astype(float)
        t = X[:, self.time_idx].astype(float)
        ent = X[:, self.entity_idx]

        if self.mode == "linear":
            mask = np.isfinite(noisy) & np.isfinite(y)
            residuals = noisy[mask] - y[mask]
            self._R = float(max(np.std(residuals), 1e-3)) ** 2
            self._q = _estimate_q(t, y, ent)
            self._fallback = float(np.median(y[np.isfinite(y)])) \
                if np.isfinite(y).any() else 0.0
        else:
            ny = np.deg2rad(noisy)
            ty = np.deg2rad(y)
            ds = np.sin(ny) - np.sin(ty)
            dc = np.cos(ny) - np.cos(ty)
            mask = np.isfinite(ds) & np.isfinite(dc)
            std = float(max(
                np.sqrt(np.mean(ds[mask] ** 2 + dc[mask] ** 2) / 2.0), 1e-3))
            self._R = std ** 2
            qs = _estimate_q(t, np.sin(ty), ent)
            qc = _estimate_q(t, np.cos(ty), ent)
            self._q = max(qs, qc)
            ok = np.isfinite(ty)
            self._fallback = float(np.rad2deg(np.arctan2(
                np.mean(np.sin(ty[ok])), np.mean(np.cos(ty[ok]))))) % 360.0 \
                if ok.any() else 0.0
        return self

    def predict(self, X):
        X = np.asarray(X)
        n = len(X)
        if self._R is None or self._q is None:
            raise RuntimeError("KalmanCV was not fit")

        ent = X[:, self.entity_idx]
        noisy = X[:, self.noisy_target_idx].astype(float)
        t = X[:, self.time_idx].astype(float)
        out = np.full(n, self._fallback, dtype=float)

        for e in pd.unique(ent):
            idx = np.where(ent == e)[0]
            order = np.argsort(t[idx], kind="stable")
            idx = idx[order]
            obs = noisy[idx]
            if not np.isfinite(obs).any():
                continue
            if self.mode == "linear":
                out[idx] = _rts_smooth_cv(t[idx], obs, self._R, self._q,
                                          self.smooth)
            else:
                rad = np.deg2rad(obs)
                s = _rts_smooth_cv(t[idx], np.sin(rad), self._R, self._q,
                                   self.smooth)
                c = _rts_smooth_cv(t[idx], np.cos(rad), self._R, self._q,
                                   self.smooth)
                out[idx] = np.rad2deg(np.arctan2(s, c)) % 360.0
        own = ~np.isfinite(ent.astype(float)) & np.isfinite(noisy)   # see KalmanCV2D
        out[own] = noisy[own]
        return out
