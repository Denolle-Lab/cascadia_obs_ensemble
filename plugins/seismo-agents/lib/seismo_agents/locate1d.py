"""1-D travel times and depth-sensitivity tests (lessons L037, L039).

Commands
  tt          P and S first-arrival times in a flat layered model (direct and head waves).
  swap-test   Locate the same picks in two or more 1-D models; flag a large depth change at equal misfit.
  jackknife   Drop each station in turn; flag a depth that rests on the nearest station.

Model CSV: columns depth_km (km below sea level, positive down), vp, vs. By default each row is the top
of a layer with constant velocity down to the next row (the last row is a half-space). With
--interp linear the rows are nodes of a piecewise-linear profile, resampled into thin layers.
A velocity <= 0 (S in water) makes a layer impassable for that phase.

Picks CSV: event_id, station, phase (P*, S*), time (ISO 8601 or seconds), optional err or weight.
Stations CSV: station, lat, lon and one of elev_m, elevation_m, elev_km, elevation_km, depth_km.
Epicentres CSV: event_id, lat, lon (a canonical catalog works).
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from ._common import EXIT_OK, CheckResult, emit
from .depth import attach_details, emit_check

EARTH_RADIUS_KM = 6371.0
KM_PER_DEG = np.pi * EARTH_RADIUS_KM / 180.0


# ----------------------------------------------------------------------------------------------
# layered model
# ----------------------------------------------------------------------------------------------
@dataclass
class Layered1D:
    """Flat layers: z_top (km below sea level, increasing) and one velocity per layer (km/s).

    The first layer extends upward without limit, the last one downward (half-space)."""

    z_top: np.ndarray
    v: np.ndarray

    def __post_init__(self) -> None:
        self.z_top = np.asarray(self.z_top, float)
        self.v = np.asarray(self.v, float)
        if self.z_top.ndim != 1 or self.z_top.shape != self.v.shape or self.z_top.size == 0:
            raise ValueError("z_top and v must be 1-D arrays of the same non-zero length")
        if np.any(np.diff(self.z_top) <= 0):
            raise ValueError("layer tops must increase strictly")
        self._lo = np.r_[-np.inf, self.z_top[1:]]
        self._hi = np.r_[self.z_top[1:], np.inf]

    def thickness_between(self, za: float, zb: float) -> np.ndarray:
        """Thickness of each layer inside [za, zb]."""
        lo, hi = min(za, zb), max(za, zb)
        return np.clip(np.minimum(self._hi, hi) - np.maximum(self._lo, lo), 0.0, None)

    def layer_index(self, z: float) -> int:
        return int(np.searchsorted(self.z_top, z, side="right") - 1) if z >= self.z_top[0] else 0

    def flattened(self, radius: float = EARTH_RADIUS_KM) -> "Layered1D":
        """Earth-flattening transform (z' = R ln(R/(R-z)), v' = v R/(R-z)), velocity at layer tops."""
        zf = flatten_depth(self.z_top, radius)
        vf = self.v * radius / (radius - self.z_top)
        return Layered1D(zf, vf)


def flatten_depth(z, radius: float = EARTH_RADIUS_KM):
    z = np.asarray(z, float)
    return radius * np.log(radius / (radius - z))


def model_from_frame(df: pd.DataFrame, phase: str, interp: str = "step", dz: float = 0.25,
                     z_bottom: float | None = None) -> Layered1D:
    """Build the P or S layered model from a table with depth_km, vp, vs."""
    col = {"P": "vp", "S": "vs"}[phase.upper()[0]]
    cols = {c.lower(): c for c in df.columns}
    if "depth_km" not in cols or col not in cols:
        raise ValueError(f"model table needs columns depth_km and {col}")
    z = df[cols["depth_km"]].to_numpy(float)
    v = df[cols[col]].to_numpy(float)
    order = np.argsort(z, kind="stable")
    z, v = z[order], v[order]
    if interp == "step":
        # keep the last row at each depth (a repeated depth is a discontinuity)
        keep = np.r_[np.diff(z) > 0, True]
        return Layered1D(z[keep], v[keep])
    if interp == "linear":
        zb = float(z_bottom) if z_bottom is not None else float(z[-1]) + 10 * dz
        tops = np.arange(z[0], zb, dz)
        mids = tops + dz / 2
        vv = np.empty_like(mids)
        for i, zm in enumerate(mids):
            j = np.searchsorted(z, zm, side="right")
            if j == 0:
                vv[i] = v[0]
            elif j >= len(z):
                vv[i] = v[-1]
            else:
                z0, z1, v0, v1 = z[j - 1], z[j], v[j - 1], v[j]
                vv[i] = v0 if z1 == z0 else v0 + (v1 - v0) * (zm - z0) / (z1 - z0)
        return Layered1D(tops, vv)
    raise ValueError("interp must be 'step' or 'linear'")


def read_model(path: str | Path, interp: str = "step", dz: float = 0.25) -> dict[str, Layered1D]:
    df = pd.read_csv(path)
    return {ph: model_from_frame(df, ph, interp=interp, dz=dz) for ph in ("P", "S")}


# ----------------------------------------------------------------------------------------------
# travel times
# ----------------------------------------------------------------------------------------------
def _direct(model: Layered1D, zs: float, zr: float, x: np.ndarray) -> np.ndarray:
    """Direct (up- or down-going, no turning) ray between depths zs and zr at distances x."""
    h = model.thickness_between(zs, zr)
    m = h > 0
    if not m.any():
        vk = model.v[model.layer_index(zs)]
        return x / vk if vk > 0 else np.full_like(x, np.inf)
    hv, vv = h[m], model.v[m]
    if np.any(vv <= 0):
        return np.full_like(x, np.inf)
    vmax = vv.max()
    pmax = 1.0 / vmax

    def X(p):
        q = np.sqrt(np.clip(1.0 - (p[:, None] * vv[None, :]) ** 2, 1e-300, None))
        return (hv * vv * p[:, None] / q).sum(1), (hv / (vv * q)).sum(1)

    # sweep of ray parameters, dense near grazing incidence; T(X) by cubic Hermite interpolation
    # with the exact slope dT/dX = p at every node (error well below a microsecond at 0.1-1 km steps)
    u = np.linspace(0.0, 1.0, 3001)[:-1]
    ps = (1.0 - (1.0 - u) ** 4) * pmax
    xs, ts = X(ps)
    i = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, xs.size - 2)
    h = xs[i + 1] - xs[i]
    s = np.clip((x - xs[i]) / np.where(h > 0, h, 1.0), 0.0, 1.0)
    h00, h10, h01, h11 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    t = h00 * ts[i] + h10 * h * ps[i] + h01 * ts[i + 1] + h11 * h * ps[i + 1]
    beyond = x > xs[-1]
    t[beyond] = ts[-1] + (x[beyond] - xs[-1]) * ps[-1]
    return t


def _heads(model: Layered1D, zs: float, zr: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fastest head wave along any interface below source and receiver that is faster than every
    layer the ray crosses above it. Returns (time, interface depth) per distance (inf, nan if none)."""
    zdeep = max(zs, zr)
    ks = np.nonzero(model.z_top > zdeep)[0]
    ks = ks[(ks >= 1) & (model.v[ks] > 0)]
    if ks.size == 0:
        return np.full_like(x, np.inf), np.full_like(x, np.nan)
    zi = model.z_top[ks][:, None]                       # (nk, 1)
    lo, hi, v = model._lo[None, :], model._hi[None, :], model.v[None, :]
    hup = np.clip(np.minimum(hi, zi) - np.maximum(lo, zr), 0.0, None)
    hdn = np.clip(np.minimum(hi, zi) - np.maximum(lo, zs), 0.0, None)
    hh = hup + hdn                                       # (nk, nl)
    vk = model.v[ks][:, None]
    crossed = hh > 0
    ok = ~np.any(crossed & ((v <= 0) | (v >= vk)), axis=1)
    r = np.where(crossed & ok[:, None], v / vk, 0.0)
    ti = (hh * np.where(r > 0, np.sqrt(np.clip(1.0 / np.where(r > 0, v, 1.0) ** 2 - 1.0 / vk ** 2, 0, None)),
                        0.0)).sum(1)
    xc = (hh * r / np.sqrt(1.0 - r ** 2)).sum(1)
    ti, xc, vkk, zz = ti[ok], xc[ok], vk[ok, 0], zi[ok, 0]
    if zz.size == 0:
        return np.full_like(x, np.inf), np.full_like(x, np.nan)
    T = np.where(x[None, :] >= xc[:, None], x[None, :] / vkk[:, None] + ti[:, None], np.inf)
    j = np.argmin(T, axis=0)
    t = T[j, np.arange(x.size)]
    return t, np.where(np.isfinite(t), zz[j], np.nan)


def first_arrival(model: Layered1D, zs: float, zr: float, x, flatten: bool = False,
                  radius: float = EARTH_RADIUS_KM) -> tuple[np.ndarray, np.ndarray]:
    """First-arrival time (s) and wave label ('direct' or 'head@<z>') for source depth zs and
    receiver depth zr (km below sea level) at epicentral distances x (km)."""
    x = np.atleast_1d(np.asarray(x, float))
    if flatten:
        model = model.flattened(radius)
        zs, zr = float(flatten_depth(zs, radius)), float(flatten_depth(zr, radius))
    t = _direct(model, zs, zr, x)
    label = np.full(x.shape, "direct", dtype=object)
    th, zh = _heads(model, zs, zr, x)
    better = th < t
    t = np.where(better, th, t)
    for i in np.nonzero(better)[0]:
        label[i] = f"head@{zh[i]:g}"
    return t, label


def tt_table(model: Layered1D, zs_grid, zr: float, x_grid, flatten: bool = False) -> np.ndarray:
    """T[i_zs, i_x] first-arrival table for one receiver depth."""
    zs_grid = np.asarray(zs_grid, float)
    x_grid = np.asarray(x_grid, float)
    if flatten:
        model = model.flattened()
        zs_grid, zr = flatten_depth(zs_grid), float(flatten_depth(zr))
    out = np.empty((zs_grid.size, x_grid.size))
    for i, zs in enumerate(zs_grid):
        out[i] = np.minimum(_direct(model, float(zs), zr, x_grid), _heads(model, float(zs), zr, x_grid)[0])
    return out


# ----------------------------------------------------------------------------------------------
# picks, stations, grid-search location
# ----------------------------------------------------------------------------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _col(df: pd.DataFrame, *names: str) -> str | None:
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


def prepare_stations(st: pd.DataFrame) -> pd.DataFrame:
    """station, lat, lon, zr (receiver depth, km below sea level)."""
    c_sta, c_lat, c_lon = _col(st, "station", "sta", "code"), _col(st, "lat", "latitude"), \
        _col(st, "lon", "longitude")
    if not (c_sta and c_lat and c_lon):
        raise ValueError("stations table needs station, lat, lon")
    out = pd.DataFrame({"station": st[c_sta].astype(str), "lat": st[c_lat].astype(float),
                        "lon": st[c_lon].astype(float)})
    if (c := _col(st, "depth_km")) is not None:
        out["zr"] = st[c].astype(float).to_numpy()
    elif (c := _col(st, "elev_km", "elevation_km")) is not None:
        out["zr"] = -st[c].astype(float).to_numpy()
    elif (c := _col(st, "elev_m", "elevation_m", "elevation", "elev")) is not None:
        out["zr"] = -st[c].astype(float).to_numpy() / 1000.0
    else:
        out["zr"] = 0.0
    return out.drop_duplicates("station").set_index("station")


def prepare_picks(pk: pd.DataFrame, err_floor: float = 0.01) -> pd.DataFrame:
    """event_id, station, phase (P|S), t (s, relative to the event's earliest pick), w (weight)."""
    c_ev, c_sta = _col(pk, "event_id", "id", "evid"), _col(pk, "station", "sta")
    c_ph, c_t = _col(pk, "phase", "pha"), _col(pk, "time", "arrival_time", "t", "obs")
    if not (c_ev and c_sta and c_ph and c_t):
        raise ValueError("picks table needs event_id, station, phase, time")
    out = pd.DataFrame({"event_id": pk[c_ev].astype(str), "station": pk[c_sta].astype(str),
                        "phase": pk[c_ph].astype(str).str.strip().str.upper().str[0]})
    t = pk[c_t]
    if pd.api.types.is_numeric_dtype(t):
        secs = t.astype(float).to_numpy()
    else:
        ts = pd.to_datetime(t, utc=True, format="ISO8601")
        secs = (ts - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()
    out["t_abs"] = secs
    if (c := _col(pk, "weight", "w")) is not None:
        out["w"] = pk[c].astype(float).to_numpy()
    elif (c := _col(pk, "err", "sigma", "uncertainty", "err_s")) is not None:
        out["w"] = 1.0 / np.maximum(pk[c].astype(float).to_numpy(), err_floor) ** 2
    else:
        out["w"] = 1.0
    out = out[out.phase.isin(["P", "S"])].copy()
    out["t"] = out.t_abs - out.groupby("event_id").t_abs.transform("min")
    # one pick per station and phase (the earliest)
    out = out.sort_values("t").drop_duplicates(["event_id", "station", "phase"])
    return out.drop(columns="t_abs").reset_index(drop=True)


class TableSet:
    """Cached travel-time tables per (model name, phase, receiver depth) on a depth and distance grid."""

    def __init__(self, z_grid, x_max: float, dx: float = 0.1, flatten: bool = False):
        self.z_grid = np.asarray(z_grid, float)
        self.x_grid = np.arange(0.0, x_max + 2 * dx, dx)
        self.flatten = flatten
        self._cache: dict = {}

    def get(self, name: str, model: Layered1D, zr: float) -> np.ndarray:
        key = (name, id(model), round(float(zr), 4))
        if key not in self._cache:
            self._cache[key] = tt_table(model, self.z_grid, float(zr), self.x_grid, self.flatten)
        return self._cache[key]


def depth_scan(picks: pd.DataFrame, stations: pd.DataFrame, lat0: float, lon0: float,
               models: dict[str, Layered1D], tables: TableSet, name: str = "model",
               box_km: float = 0.0, box_step: float = 1.0) -> pd.DataFrame:
    """Misfit curve over the depth grid for one event: rows z, rms, ot, dx_km, dy_km.

    Origin time is the weighted mean residual; the epicentre is fixed (box_km = 0) or searched
    on a grid of half-width box_km (km east/north offsets)."""
    p = picks[picks.station.isin(stations.index)]
    if p.empty:
        raise ValueError("no picks at known stations")
    sta = stations.loc[p.station]
    obs = p.t.to_numpy(float)
    w = p.w.to_numpy(float)
    if box_km > 0:
        off = np.arange(-box_km, box_km + 1e-9, box_step)
        DX, DY = np.meshgrid(off, off, indexing="ij")
        DX, DY = DX.ravel(), DY.ravel()
    else:
        DX = DY = np.zeros(1)
    la = lat0 + DY / KM_PER_DEG
    lo = lon0 + DX / (KM_PER_DEG * np.cos(np.radians(lat0)))
    dist = haversine_km(la[None, :], lo[None, :], sta.lat.to_numpy()[:, None], sta.lon.to_numpy()[:, None])
    tabs = [tables.get(name + ph, models[ph], zr) for ph, zr in zip(p.phase, sta.zr)]
    rows = []
    for iz, z in enumerate(tables.z_grid):
        T = np.stack([np.interp(dist[k], tables.x_grid, tabs[k][iz]) for k in range(len(obs))])
        R = obs[:, None] - T
        ok = np.all(np.isfinite(R), axis=0)
        if not ok.any():
            rows.append(dict(z=z, rms=np.inf, ot=np.nan, dx_km=np.nan, dy_km=np.nan))
            continue
        ot = (w[:, None] * np.where(np.isfinite(R), R, 0)).sum(0) / w.sum()
        rms = np.sqrt((w[:, None] * (R - ot) ** 2).sum(0) / w.sum())
        rms = np.where(ok, rms, np.inf)
        j = int(np.argmin(rms))
        rows.append(dict(z=z, rms=float(rms[j]), ot=float(ot[j]), dx_km=float(DX[j]), dy_km=float(DY[j])))
    return pd.DataFrame(rows)


def summarize_scan(scan: pd.DataFrame, width_abs: float = 0.01, width_rel: float = 0.10) -> dict:
    """Best depth, minimum RMS, and the width of the depth range within the misfit tolerance."""
    finite = scan[np.isfinite(scan.rms)]
    if finite.empty:
        return dict(best_depth_km=np.nan, rms_s=np.nan, width_km=np.nan, at_edge=True)
    j = finite.rms.idxmin()
    rmin = float(finite.rms[j])
    tol = max(width_abs, width_rel * rmin)
    near = finite[finite.rms <= rmin + tol]
    zb = float(finite.z[j])
    zg = scan.z.to_numpy()
    return dict(best_depth_km=zb, rms_s=rmin, width_km=float(near.z.max() - near.z.min()),
                at_edge=bool(np.isclose(zb, zg.min()) or np.isclose(zb, zg.max())),
                dx_km=float(finite.dx_km[j]), dy_km=float(finite.dy_km[j]))


def _epicentres(df: pd.DataFrame) -> pd.DataFrame:
    c_ev, c_lat, c_lon = _col(df, "event_id", "id", "evid"), _col(df, "lat", "latitude"), \
        _col(df, "lon", "longitude")
    if not (c_ev and c_lat and c_lon):
        raise ValueError("epicentres table needs event_id, lat, lon")
    out = pd.DataFrame({"event_id": df[c_ev].astype(str), "lat": df[c_lat].astype(float),
                        "lon": df[c_lon].astype(float)})
    if (c := _col(df, "depth_km")) is not None:
        out["catalog_depth_km"] = df[c].astype(float).to_numpy()
    return out.drop_duplicates("event_id").set_index("event_id")


def _max_distance(picks, stations, epis, box_km):
    p = picks.join(epis[["lat", "lon"]], on="event_id").join(
        stations[["lat", "lon"]].rename(columns={"lat": "slat", "lon": "slon"}), on="station")
    p = p.dropna(subset=["lat", "slat"])
    if p.empty:
        raise ValueError("no picks match both an epicentre and a station")
    return float(haversine_km(p.lat, p.lon, p.slat, p.slon).max()) + 2 * box_km + 5.0


# ----------------------------------------------------------------------------------------------
# swap test
# ----------------------------------------------------------------------------------------------
def swap_test(picks: pd.DataFrame, stations: pd.DataFrame, epicentres: pd.DataFrame,
              models: dict[str, dict[str, Layered1D]], z_grid=None, box_km: float = 0.0,
              box_step: float = 1.0, depth_tol: float = 3.0, rms_tol: float = 0.02,
              rms_rel_tol: float = 0.10, min_picks: int = 4, max_share: float = 0.0,
              flatten: bool = False, out: str | Path | None = None) -> tuple[CheckResult, pd.DataFrame]:
    """Locate the same picks in every model; flag events whose best depth changes by more than
    depth_tol between two models whose RMS differs by at most rms_tol (s) or rms_rel_tol (fraction).

    picks, stations, epicentres: raw tables (see module doc). models: name -> {'P': ..., 'S': ...}."""
    if len(models) < 2:
        return CheckResult("LOCATE1D_SWAP_TEST", "error", ["L037", "L039"], "major",
                           message="The swap test needs at least two models."), pd.DataFrame()
    pk, st, ep = prepare_picks(picks), prepare_stations(stations), _epicentres(epicentres)
    z_grid = np.arange(0.0, 40.0 + 1e-9, 0.25) if z_grid is None else np.asarray(z_grid, float)
    tables = TableSet(z_grid, _max_distance(pk, st, ep, box_km), flatten=flatten)
    rows, ev_rows = [], []
    for eid, p in pk.groupby("event_id"):
        if eid not in ep.index or p.station.isin(st.index).sum() < min_picks:
            continue
        res = {}
        for name, m in models.items():
            s = summarize_scan(depth_scan(p, st, ep.lat[eid], ep.lon[eid], m, tables, name, box_km, box_step))
            res[name] = s
            rows.append(dict(event_id=eid, model=name, n_picks=len(p), **s))
        flagged, worst = False, (None, None, 0.0, np.nan)
        for a, b in combinations(models, 2):
            dz = abs(res[a]["best_depth_km"] - res[b]["best_depth_km"])
            ra, rb = res[a]["rms_s"], res[b]["rms_s"]
            drms = abs(ra - rb)
            equal = drms <= rms_tol or drms <= rms_rel_tol * max(min(ra, rb), 1e-12)
            if dz > depth_tol and equal:
                flagged = True
            if dz > worst[2]:
                worst = (a, b, dz, drms)
        rms = {k: v["rms_s"] for k, v in res.items() if np.isfinite(v["rms_s"])}
        ev_rows.append(dict(event_id=eid, model_controlled=flagged, pair=f"{worst[0]}|{worst[1]}",
                            max_depth_change_km=worst[2], rms_change_s=worst[3],
                            lowest_rms_model=min(rms, key=rms.get) if rms else None))
    per_model = pd.DataFrame(rows)
    per_event = pd.DataFrame(ev_rows)
    if per_event.empty:
        return CheckResult("LOCATE1D_SWAP_TEST", "error", ["L037", "L039"], "major",
                           message=f"No event had at least {min_picks} picks at known stations "
                                   "and an epicentre."), per_model
    table = per_model.merge(per_event, on="event_id")
    evidence = []
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        evidence.append(str(out))
    share = float(per_event.model_controlled.mean())
    n_flag = int(per_event.model_controlled.sum())
    status = "fail" if share > max_share else "pass"
    msg = (f"{n_flag} of {len(per_event)} events change depth by more than {depth_tol:g} km between "
           f"models at equal misfit: their depth is set by the model, not by the data."
           if n_flag else
           f"No event changes depth by more than {depth_tol:g} km at equal misfit across "
           f"{len(models)} models.")
    res = CheckResult("LOCATE1D_SWAP_TEST", status, ["L037", "L039"], "major", value=round(share, 4),
                      threshold=f"share of events with |dz| > {depth_tol:g} km at |dRMS| <= "
                                f"{rms_tol:g} s or {rms_rel_tol:.0%} <= {max_share:g}",
                      unit="fraction", message=msg, evidence=evidence)
    attach_details(res, dict(n_events=len(per_event), n_flagged=n_flag, models=list(models),
                             events=table.head(200).to_dict("records")))
    return res, table


# ----------------------------------------------------------------------------------------------
# jackknife
# ----------------------------------------------------------------------------------------------
def jackknife(picks: pd.DataFrame, stations: pd.DataFrame, epicentres: pd.DataFrame,
              model: dict[str, Layered1D], z_grid=None, box_km: float = 0.0, box_step: float = 1.0,
              depth_tol: float = 3.0, unconstrained_width: float = 10.0, min_picks: int = 3,
              max_share: float = 0.0, flatten: bool = False,
              out: str | Path | None = None) -> tuple[CheckResult, pd.DataFrame]:
    """Drop each station in turn and relocate in depth. Flag events whose depth moves by more than
    depth_tol (or becomes unconstrained: misfit flat over more than unconstrained_width km, or the
    best depth on the grid edge) when the nearest station is dropped."""
    pk, st, ep = prepare_picks(picks), prepare_stations(stations), _epicentres(epicentres)
    z_grid = np.arange(0.0, 40.0 + 1e-9, 0.25) if z_grid is None else np.asarray(z_grid, float)
    tables = TableSet(z_grid, _max_distance(pk, st, ep, box_km), flatten=flatten)
    rows, ev_rows = [], []
    for eid, p in pk.groupby("event_id"):
        p = p[p.station.isin(st.index)]
        if eid not in ep.index or len(p) < min_picks + 1:
            continue
        lat0, lon0 = ep.lat[eid], ep.lon[eid]
        full = summarize_scan(depth_scan(p, st, lat0, lon0, model, tables, "m", box_km, box_step))
        dist = haversine_km(lat0, lon0, st.loc[p.station.unique()].lat, st.loc[p.station.unique()].lon)
        dist = pd.Series(np.asarray(dist), index=p.station.unique())
        nearest = dist.idxmin()
        moves = {}
        for sta in dist.index:
            q = p[p.station != sta]
            if len(q) < min_picks:
                continue
            s = summarize_scan(depth_scan(q, st, lat0, lon0, model, tables, "m", box_km, box_step))
            moves[sta] = s
            rows.append(dict(event_id=eid, dropped=sta, dist_km=float(dist[sta]), **s,
                             depth_change_km=s["best_depth_km"] - full["best_depth_km"]))
        if not moves:
            continue
        dz = {k: abs(v["best_depth_km"] - full["best_depth_km"]) for k, v in moves.items()}
        most = max(dz, key=dz.get)
        depths = [v["best_depth_km"] for v in moves.values()]
        nr = moves.get(nearest)
        nearest_dz = dz.get(nearest, np.nan)
        unconstrained = bool(nr is not None and (nr["width_km"] > unconstrained_width or nr["at_edge"]))
        flag = bool(nr is not None and (nearest_dz > depth_tol or unconstrained))
        ev_rows.append(dict(event_id=eid, full_depth_km=full["best_depth_km"], full_rms_s=full["rms_s"],
                            depth_min_km=min(depths), depth_max_km=max(depths),
                            depth_range_km=max(depths) - min(depths), most_influential=most,
                            most_influential_change_km=dz[most], nearest_station=nearest,
                            nearest_dist_km=float(dist[nearest]), nearest_change_km=nearest_dz,
                            nearest_drop_unconstrained=unconstrained, flag=flag))
    per_event = pd.DataFrame(ev_rows)
    if per_event.empty:
        return CheckResult("LOCATE1D_JACKKNIFE", "error", ["L037"], "major",
                           message=f"No event had more than {min_picks} picks at known stations "
                                   "and an epicentre."), per_event
    evidence = []
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        per_event.to_csv(out, index=False)
        drops = Path(out).with_name(Path(out).stem + "_drops.csv")
        pd.DataFrame(rows).to_csv(drops, index=False)
        evidence += [str(out), str(drops)]
    n_flag = int(per_event.flag.sum())
    share = n_flag / len(per_event)
    status = "fail" if share > max_share else "pass"
    msg = (f"Dropping the nearest station moves the depth by more than {depth_tol:g} km, or leaves it "
           f"unconstrained, for {n_flag} of {len(per_event)} events: these depths rest on one station."
           if n_flag else
           f"Dropping the nearest station moves no depth by more than {depth_tol:g} km.")
    res = CheckResult("LOCATE1D_JACKKNIFE", status, ["L037"], "major", value=round(share, 4),
                      threshold=f"share of events with |dz(drop nearest)| > {depth_tol:g} km or "
                                f"unconstrained <= {max_share:g}",
                      unit="fraction", message=msg, evidence=evidence)
    attach_details(res, dict(n_events=len(per_event), n_flagged=n_flag,
                             events=per_event.head(200).to_dict("records")))
    return res, per_event


# ----------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------
def _floats(s: str) -> np.ndarray:
    if ":" in s:
        a, b, c = (float(x) for x in s.split(":"))
        return np.arange(a, b + 1e-9, c)
    return np.array([float(x) for x in s.split(",") if x.strip()])


def _zgrid(a) -> np.ndarray:
    return np.arange(a.zmin, a.zmax + 1e-9, a.dz)


def _parse_models(specs: list[str], interp: str, dz: float) -> dict[str, dict[str, Layered1D]]:
    out = {}
    for i, s in enumerate(specs):
        name, path = s.split("=", 1) if "=" in s else (Path(s).stem or f"m{i}", s)
        out[name] = read_model(path, interp=interp, dz=dz)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m seismo_agents.locate1d", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common_model(p):
        p.add_argument("--interp", choices=["step", "linear"], default="step")
        p.add_argument("--layer-dz", type=float, default=0.25, help="layer thickness for --interp linear")
        p.add_argument("--flatten", action="store_true", help="apply the Earth-flattening transform")

    t = sub.add_parser("tt", help="first-arrival travel times")
    t.add_argument("--model", required=True)
    t.add_argument("--depths", required=True, help="source depths, km bsl: list a,b,c or start:stop:step")
    t.add_argument("--distances", required=True, help="epicentral distances, km: list or start:stop:step")
    t.add_argument("--receiver-depth", type=float, default=0.0, help="km below sea level")
    t.add_argument("--phases", default="P,S")
    t.add_argument("--out", help="CSV of the table")
    common_model(t)

    def common_loc(p):
        p.add_argument("--picks", required=True)
        p.add_argument("--stations", required=True)
        p.add_argument("--epicentres", required=True, help="event_id, lat, lon (e.g. the catalog)")
        p.add_argument("--events", help="comma-separated event ids to use (default all)")
        p.add_argument("--zmin", type=float, default=0.0)
        p.add_argument("--zmax", type=float, default=40.0)
        p.add_argument("--dz", type=float, default=0.25)
        p.add_argument("--box-km", type=float, default=0.0, help="epicentre search half-width (0: fixed)")
        p.add_argument("--box-step", type=float, default=1.0)
        p.add_argument("--depth-tol", type=float, default=3.0)
        p.add_argument("--max-share", type=float, default=0.0)
        p.add_argument("--out", help="CSV of per-event results")
        common_model(p)

    s = sub.add_parser("swap-test", help="same picks, two or more 1-D models")
    common_loc(s)
    s.add_argument("--model", action="append", required=True, help="name=path.csv (repeat)")
    s.add_argument("--rms-tol", type=float, default=0.02, help="s")
    s.add_argument("--rms-rel-tol", type=float, default=0.10)

    j = sub.add_parser("jackknife", help="drop each station in turn")
    common_loc(j)
    j.add_argument("--model", required=True)
    j.add_argument("--unconstrained-width", type=float, default=10.0)

    a = ap.parse_args(argv)
    try:
        if a.cmd == "tt":
            m = read_model(a.model, interp=a.interp, dz=a.layer_dz)
            zs, xs = _floats(a.depths), _floats(a.distances)
            rows = []
            for ph in [p.strip().upper() for p in a.phases.split(",")]:
                for z in zs:
                    tt, lab = first_arrival(m[ph], float(z), a.receiver_depth, xs, flatten=a.flatten)
                    rows += [dict(phase=ph, source_depth_km=float(z), distance_km=float(x),
                                  time_s=(None if not np.isfinite(v) else round(float(v), 6)), wave=w)
                             for x, v, w in zip(xs, tt, lab)]
            if a.out:
                pd.DataFrame(rows).to_csv(a.out, index=False)
            emit({"command": "tt", "receiver_depth_km": a.receiver_depth, "rows": rows,
                  "out": a.out}, EXIT_OK)
        picks = pd.read_csv(a.picks)
        if a.events:
            keep = {e.strip() for e in a.events.split(",")}
            picks = picks[picks[_col(picks, "event_id", "id", "evid")].astype(str).isin(keep)]
        stations, epis = pd.read_csv(a.stations), pd.read_csv(a.epicentres)
        if a.cmd == "swap-test":
            models = _parse_models(a.model, a.interp, a.layer_dz)
            res, _ = swap_test(picks, stations, epis, models, _zgrid(a), a.box_km, a.box_step,
                               a.depth_tol, a.rms_tol, a.rms_rel_tol, max_share=a.max_share,
                               flatten=a.flatten, out=a.out)
        else:
            model = read_model(a.model, interp=a.interp, dz=a.layer_dz)
            res, _ = jackknife(picks, stations, epis, model, _zgrid(a), a.box_km, a.box_step,
                               a.depth_tol, a.unconstrained_width, max_share=a.max_share,
                               flatten=a.flatten, out=a.out)
        emit_check(res)
    except SystemExit:
        raise
    except Exception as exc:  # could not run
        emit_check(CheckResult(f"LOCATE1D_{a.cmd.upper().replace('-', '_')}", "error", ["L037"], "major",
                               message=f"could not run: {type(exc).__name__}: {exc}"))


if __name__ == "__main__":
    main(sys.argv[1:])
