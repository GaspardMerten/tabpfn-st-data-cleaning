from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

OSRM_URL = os.environ.get("OSRM_URL", "https://router.project-osrm.org")
# The public demo server refuses /match calls above 10 coordinates ("TooBig");
# a self-hosted OSRM (hpc/osrm.sh) takes larger chunks.
OSRM_MAX_POINTS = int(os.environ.get("OSRM_MAX_POINTS", "10"))
# Pause between OSRM calls: the public demo server asks for about 1 request/s.
_SLEEP_S = float(os.environ.get("OSRM_MIN_INTERVAL", "1.0"))
# The public demo server refuses search radiuses above ~40 m ("TooBig");
# raise this for a self-hosted OSRM.
OSRM_MAX_RADIUS = float(os.environ.get("OSRM_MAX_RADIUS", "40"))
# Road graph of a self-hosted server (extract name and md5, set by hpc/osrm.sh).
OSRM_DATA = os.environ.get("OSRM_DATA", "public server")

NO_MATCH = ("NoMatch", "NoSegment")

# Per process; the runner snapshots it around each cell and stores the delta.
STATS = {"calls": 0, "retries": 0, "chunks": 0, "chunks_failed": 0,
         "chunks_error": 0, "entities_linear": 0}
# A server that stopped answering fails the cell now, not after every chunk's
# retries (the 2% gate would fail it anyway, hours later).
MAX_ERRORS_IN_A_ROW = 20
_errors_in_a_row = 0


def _haversine(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


def _cumdist(coords):
    cum = [0.0]
    for (lo0, la0), (lo1, la1) in zip(coords, coords[1:]):
        cum.append(cum[-1] + float(_haversine(la0, lo0, la1, lo1)))
    return np.asarray(cum)


def _point_at(coords, cum, d):
    """[lon, lat] at arc length d along a polyline."""
    if d <= 0:
        return coords[0]
    if d >= cum[-1]:
        return coords[-1]
    j = int(np.searchsorted(cum, d) - 1)
    seg = cum[j + 1] - cum[j]
    f = 0.0 if seg <= 0 else (d - cum[j]) / seg
    (lo0, la0), (lo1, la1) = coords[j], coords[j + 1]
    return [lo0 + (lo1 - lo0) * f, la0 + (la1 - la0) * f]


def _osrm_match(coords, timestamps, radius_m):
    """One /match call. `radius_m` is the GPS noise standard deviation OSRM's
    HMM assumes (its default is 5 m). Retries rate limits and server errors."""
    import requests
    path = ";".join(f"{lo:.6f},{la:.6f}" for lo, la in coords)
    ts = ";".join(str(int(t)) for t in timestamps)
    rad = ";".join(f"{radius_m:.1f}" for _ in coords)
    url = (f"{OSRM_URL}/match/v1/driving/{path}"
           f"?geometries=geojson&overview=full&gaps=ignore&tidy=false"
           f"&timestamps={ts}&radiuses={rad}")
    for i in range(5):
        STATS["calls"] += 1
        try:
            r = requests.get(url, timeout=30)
        except (requests.Timeout, requests.ConnectionError):
            if i == 4:
                raise
        else:
            if r.status_code not in (429, 500, 502, 503, 504) or i == 4:
                # 400 NoMatch / NoSegment: nothing to snap; any other 400
                # (TooBig, InvalidValue...) is a setup error.
                if r.status_code != 400 or r.json().get("code") not in NO_MATCH:
                    r.raise_for_status()
                return r.json()
        STATS["retries"] += 1
        time.sleep(2.0 * 2 ** i)


def _linear_fill(t, lat, lon, obs_idx):
    """Time interpolation between the observations, which are kept as is."""
    ot = t[obs_idx]
    lat_pred = np.interp(t, ot, lat[obs_idx])
    lon_pred = np.interp(t, ot, lon[obs_idx])
    lat_pred[obs_idx] = lat[obs_idx]
    lon_pred[obs_idx] = lon[obs_idx]
    return lat_pred, lon_pred


def _match_chunk(ch, t, lat, lon, radius_m):
    """Match one chunk of observed rows. Returns each row's snapped point, its
    anchor (matching index, arc length along that matching's geometry) and the
    geometries used, as (snapped, anchor, geoms)."""
    global _errors_in_a_row
    STATS["chunks"] += 1
    try:
        js = _osrm_match([(lon[i], lat[i]) for i in ch], t[ch], radius_m)
    except Exception as e:      # this chunk only; others still match
        STATS["chunks_failed"] += 1
        STATS["chunks_error"] += 1      # server/network failure, not NoMatch
        print(f"  [map-match] chunk failed ({str(e)[:120]})", flush=True)
        _errors_in_a_row += 1
        if _errors_in_a_row >= MAX_ERRORS_IN_A_ROW:
            raise RuntimeError(f"OSRM: {_errors_in_a_row} chunks failed in a row") from e
        return {}, {}, {}
    _errors_in_a_row = 0
    time.sleep(_SLEEP_S)
    if js.get("code") != "Ok":
        STATS["chunks_failed"] += 1
        return {}, {}, {}
    tps = js.get("tracepoints", [])
    matchings = js.get("matchings", [])
    snapped, anchor, geoms, last = {}, {}, {}, {}
    for local_i, row in enumerate(ch):
        tp = tps[local_i] if local_i < len(tps) else None
        if not tp:
            continue
        loc = tp.get("location")
        if loc:
            snapped[row] = (loc[0], loc[1])
        mi = tp.get("matchings_index")
        if mi is None or mi >= len(matchings):
            continue
        if mi not in geoms:
            g = matchings[mi]["geometry"]["coordinates"]
            geoms[mi] = (g, _cumdist(g))
        g, cum = geoms[mi]
        pll = loc if loc else (lon[row], lat[row])
        # Nearest vertex at or after the previous point's: a route passing the
        # same street twice (out and back) must not anchor on the other pass.
        start = last.get(mi, 0)
        gv = np.array(g[start:])
        d2 = (gv[:, 0] - pll[0]) ** 2 + (gv[:, 1] - pll[1]) ** 2
        last[mi] = start + int(np.argmin(d2))
        anchor[row] = (mi, float(cum[last[mi]]))
    return snapped, anchor, geoms


def _snap_entity(t, lat, lon, obs_idx, radius_m):
    """Chunk-wise matches merged, matchings keyed by (chunk, matching index)."""
    # Balanced chunks of at most OSRM_MAX_POINTS: never a 1-point tail
    # chunk, which OSRM cannot match.
    n_ch = max(1, -(-len(obs_idx) // OSRM_MAX_POINTS))
    chunks = [c for c in np.array_split(np.asarray(obs_idx), n_ch) if len(c)]
    snapped, anchor, geoms = {}, {}, {}
    for gid, ch in enumerate(chunks):
        s, a, g = _match_chunk(ch, t, lat, lon, radius_m)
        snapped.update(s)
        anchor.update({row: ((gid, mi), d) for row, (mi, d) in a.items()})
        geoms.update({(gid, mi): v for mi, v in g.items()})
    return snapped, anchor, geoms


def _route_gaps(t, observed, obs_idx, lat_pred, lon_pred, anchor, geoms):
    """A gap between two observations anchored on the same matching follows
    the road geometry (time-proportional arc length); others keep the linear
    fill already in lat_pred/lon_pred."""
    for row in np.where(~observed)[0]:
        k = int(np.searchsorted(obs_idx, row))
        if k == 0 or k == len(obs_idx):
            continue
        a, b = obs_idx[k - 1], obs_idx[k]
        if not (a in anchor and b in anchor and anchor[a][0] == anchor[b][0]):
            continue
        key, da = anchor[a]
        _, db = anchor[b]
        g, cum = geoms[key]
        frac = (t[row] - t[a]) / (t[b] - t[a]) if t[b] > t[a] else 0.0
        lo, la = _point_at(g, cum, da + (db - da) * frac)
        lat_pred[row], lon_pred[row] = la, lo


def _recover_entity(t, lat, lon, observed, radius_m):
    obs_idx = np.where(observed)[0]
    if len(obs_idx) < 2:
        lat_pred = np.array(lat, dtype=float)
        lon_pred = np.array(lon, dtype=float)
        if len(obs_idx):
            lat_pred[:] = lat[obs_idx[0]]
            lon_pred[:] = lon[obs_idx[0]]
        return lat_pred, lon_pred
    # Server failures are handled per chunk; anything raised here is a bug.
    snapped, anchor, geoms = _snap_entity(t, lat, lon, obs_idx, radius_m)
    lat_pred, lon_pred = _linear_fill(t, lat, lon, obs_idx)
    if not snapped and not anchor:
        STATS["entities_linear"] += 1
        return lat_pred, lon_pred
    for row, (lo, la) in snapped.items():
        lon_pred[row], lat_pred[row] = lo, la
    _route_gaps(t, observed, obs_idx, lat_pred, lon_pred, anchor, geoms)
    return lat_pred, lon_pred


def map_match_recover(df: pd.DataFrame, entity_col: str, time_col: str,
                      lat_col: str, lon_col: str, radius_m: float) -> pd.DataFrame:
    global _errors_in_a_row
    _errors_in_a_row = 0    # per cell
    lat_out = np.array(df[lat_col], dtype=float)
    lon_out = np.array(df[lon_col], dtype=float)
    for _, g in df.groupby(entity_col, sort=False):
        order = g.sort_values(time_col)
        t = order[time_col].to_numpy(dtype=float)
        la = order[lat_col].to_numpy(dtype=float)
        lo = order[lon_col].to_numpy(dtype=float)
        obs = order[lat_col].notna().to_numpy() & order[lon_col].notna().to_numpy()
        loc = df.index.get_indexer(order.index.to_numpy())
        lat_out[loc], lon_out[loc] = _recover_entity(t, la, lo, obs, radius_m)
    return pd.DataFrame({lat_col: lat_out, lon_col: lon_out})
