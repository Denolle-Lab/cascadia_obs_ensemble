"""Vertical times under the ocean-bottom stations of the D-B158 pilot tiles on the tomoDD node values (check of
D-B160: b5_start_model.py nodes, ca479c24; and its second form, nodes --strip-sediment + seddelay, 7b69c978).

For every OBS of blanco_m0g and ridges_north_v2 (station.dat of the pilot arms, tomoDD frame mapped back to geographic
with the tile's forward.json; the station's depth = its seafloor), one-way vertical P and S time from the seafloor to
10 and 20 km below it:
  exact  the product's rule on 5 m depth samples under the station (the b5_start_model_qc.Model approach: rule.blend
         on the trilinear model values and resolution masks, the D-B073 cap per sample as the builder applies it),
         with the station's depth as the seafloor of the rule;
  (b) point   the tile MOD from the product's point node values, as tomoDD reads it: rock continuation on the
         product lattice, bilinear to the tile nodes (the pilot MOD writer, pilot_v4b.product_mod, reimplemented here
         and checked against the pilot's start_MOD_*.npz), bilinear in lon/lat to the station and linear in depth
         (tomoDD vel3 interpolates velocity; Vs = Vp / (Vp/Vs) at the nodes);
  (c) cell    the same from the D-B160 cell nodes (the pilot's MOD_Anomc / MOD_v050c);
  (d) nosed   v0.5.0 only: the stripped cell nodes (MOD_v050s) plus the seddelay station delay (seddelay_v0.5.0_<tile>.csv),
         against the exact column; (d') the same with the delay recomputed at the station's geographic position and
         depth (= stripped nodes against the exact stripped column).
Why (c) - exact is not 0 (S and P): 1-D tests on the station's own exact column with the product depth nodes (cells
as cmd_nodes with the cap on the cell means; cap inside the average; top rock cell from the seafloor; linear in
slowness instead of velocity; 0.5 km nodes), and the full pipeline with the model share and resolution mask
interpolated inside the cell, with the top rock cell from the seafloor, and with the cap inside the average (each
checked: with cmd_nodes' choices the recomputation reproduces the node files).
Oblique rays (the pilot's S residuals of shallow events): 1-D first-arrival S times (ray-parameter sweep, 25 m layers)
in each station's columns, sources 0.5-3 km below the seafloor, 2-40 km away; nodes minus exact.
Outputs (<out> = start_model_v050.staging/qc/nodes; figure and CSV copied to start_model/v0.5.0):
  tomodd_nodes_vertical_times.csv (one row per station and model), tomodd_nodes_vertical_times.png,
  tomodd_nodes_qc.json (distributions, checks, oblique-ray table, stations off by more than 0.3 s in S with the
  reason), manifest. Station coordinates only (no catalog data).

  python b5_tomodd_nodes_qc.py [--out DIR]
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import oceanic_rule as OR  # noqa: E402
from manifest import load_params, write_manifest  # noqa: E402

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)   # the per-station frame grows column by column
P = load_params()
S = P["start_model_v050"]
RUNS = Path(P["tomodd"]["runs"])
SUB = float(P["b4"]["oceanic_cell_sub_km"])
PILOT = Path("/wd4/mdenolle_pilot")
REC = HERE / "start_model" / "v0.5.0"
TILES = ("blanco_m0g", "ridges_north_v2")
ARM = "5"                                   # station.dat is the same in every arm of a tile (md5 checked in run)
MODELS = {
    "column A": dict(product=Path("/wd4/mdenolle_v62/sens/models/cascadia_obs_tomo/v0.4.3Anom.nc"),
                     nodes=Path("/wd4/mdenolle_model05/tomodd_nodes/v0.4.3Anom_tomodd_nodes.nc"),
                     mod_point="Anom", mod_cell="Anomc"),
    "v0.5.0": dict(product=Path(S["staging"]) / "models/cascadia_obs_tomo/v0.5.0.nc",
                   nodes=Path(S["staging"]) / "tomodd_nodes/v0.5.0_tomodd_nodes.nc",
                   mod_point=None, mod_cell="v050c",
                   # case (d): b5_start_model.py nodes --strip-sediment + seddelay (7b69c978)
                   nodes_nosed=Path(S["staging"]) / "tomodd_nodes/v0.5.0_tomodd_nodes_nosed.nc", mod_nosed="v050s",
                   delays=str(Path(S["staging"]) / "tomodd_nodes/seddelay_v0.5.0_{tile}.csv"))}
DZ = 0.005                                  # km, exact column and node-column integration step
ZMAX = 30.0                                 # km below the seafloor (cells down to the 27 km edge are needed)
LENS = (10, 20)
THR = 0.3                                   # s, S error listed per station
FINE_NODES = np.r_[np.arange(-3.0, 10.01, 0.5), 12.0, 15.0, 18.0, 21.0, 25.0, 29.0, 34.0]
OBL_DZ = 0.025                              # km, layers of the oblique-ray test
OBL_ZMAX = 20.0                             # km below the seafloor
OBL_SRC = (0.5, 1.0, 2.0, 3.0)              # km below the seafloor
OBL_X = (2.0, 5.0, 10.0, 20.0)              # km epicentral distance


# ---------------------------------------------------------------- inputs
def stations(tile):
    """OBS of the tile: station.dat (tomoDD frame) -> geographic (inverse of forward.json's ellipsoid map)."""
    s = pd.read_csv(PILOT / tile / ARM / "Input_Files" / "station.dat", sep=r"\s+", header=None,
                    names=["code", "lat_t", "lon_t", "elev_m"])
    fw = json.loads((RUNS / tile / "inputs" / "forward.json").read_text())
    assert fw["coords"] == "ellipsoid"
    clat, clon = fw["center"]
    s["lat"] = clat + (s.lat_t - clat) / fw["lat_scale_M_over_R"]
    s["lon"] = clon + (s.lon_t - clon) / fw["lon_scale_N_over_R"]
    c = pd.read_csv(RUNS / tile / "inputs" / "station_codes.csv")
    s = s.merge(c[["code", "station", "is_obs", "sta_lat", "sta_lon"]], on="code", how="left", validate="1:1")
    dmax = float(np.nanmax(np.abs(np.r_[s.lat - s.sta_lat, s.lon - s.sta_lon])))
    assert dmax < 1e-5, f"{tile}: station.dat inverse differs from station_codes.csv by {dmax} deg"
    s = s[(s.elev_m < 0) & s.is_obs.astype(bool)].reset_index(drop=True)
    s["sf"] = -s.elev_m / 1e3
    s["tile"] = tile
    return s[["tile", "code", "station", "lat", "lon", "lat_t", "lon_t", "sf"]], dmax


def mod_nodes(d, lon, lat, z):
    """pilot_v4b.product_mod (wt_pilot c4ea4924) up to the tile-node values: water and air nodes take the shallowest
    rock node of their column on the product lattice, then bilinear to the tile nodes. d: Dataset with Vp, Vs, medium
    (depth, latitude, longitude). Returns vp, vs (lon, lat, z)."""
    assert np.abs(d.depth.sel(depth=z, method="nearest").values - z).max() < 1e-6
    d = d.sel(depth=z, method="nearest").sel(longitude=slice(lon.min() - 0.2, lon.max() + 0.2),
                                             latitude=slice(lat.min() - 0.2, lat.max() + 0.2))
    vp = d.Vp.transpose("longitude", "latitude", "depth").values.astype(float)
    vs = d.Vs.transpose("longitude", "latitude", "depth").values.astype(float)
    rock = d.medium.transpose("longitude", "latitude", "depth").values == 0
    assert rock[:, :, -1].all()
    k0 = np.argmax(rock, axis=2)
    ix, iy = np.meshgrid(np.arange(vp.shape[0]), np.arange(vp.shape[1]), indexing="ij")
    above = np.arange(len(z))[None, None, :] < k0[:, :, None]
    assert (rock | above).all()
    vp = np.where(above, vp[ix, iy, k0][:, :, None], vp)
    vs = np.where(above, vs[ix, iy, k0][:, :, None], vs)
    assert np.isfinite(vp).all() and np.isfinite(vs).all() and (vs > 0).all()
    g = xr.Dataset({"vp": (("longitude", "latitude", "depth"), vp), "vs": (("longitude", "latitude", "depth"), vs)},
                   coords={"longitude": d.longitude.values, "latitude": d.latitude.values, "depth": z})
    gi = g.interp(longitude=lon, latitude=lat, method="linear")
    return gi.vp.values, gi.vs.values


def pilot_mod(tile, name):
    m = np.load(PILOT / tile / f"start_MOD_{name}.npz")
    return m["vp"], m["vp"] / m["vpvs"]


def at_stations(vp, vs, lon, lat, st):
    """bilinear in lon/lat to the stations (tomoDD vel3; outside the interior box the MOD's edge padding = clip)."""
    g = xr.Dataset({"vp": (("lon", "lat", "z"), vp), "vs": (("lon", "lat", "z"), vs)},
                   coords={"lon": lon, "lat": lat})
    q = dict(lon=xr.DataArray(np.clip(st.lon.values, lon.min(), lon.max()), dims="s"),
             lat=xr.DataArray(np.clip(st.lat.values, lat.min(), lat.max()), dims="s"))
    gi = g.interp(**q, method="linear")
    return gi.vp.values, gi.vs.values                                  # (station, z)


# ---------------------------------------------------------------- columns and times
def node_profile(zn, vn, sf, zbsf):
    """node values vn (station, node) at depths zn, linear in velocity (tomoDD), at depths sf + zbsf."""
    return np.stack([np.interp(sf[i] + zbsf, zn, vn[i]) for i in range(len(sf))])


def node_times(zn, vn, sf, L, mode="v"):
    """vertical time sf -> sf + L through node values vn (station, node) at depths zn: linear in velocity (tomoDD)
    or in slowness (mode 's'), constant outside the node range. 5 m midpoint sums."""
    zf = (np.arange(int(round(L / DZ))) + 0.5) * DZ
    if mode == "v":
        return np.sum(DZ / node_profile(zn, vn, sf, zf), axis=1)
    return np.sum(DZ * node_profile(zn, 1.0 / vn, sf, zf), axis=1)


def rock_continue(zn, v, sf):
    """node values (rock nodes only, NaN above the seafloor) with the shallowest rock node copied upward."""
    k0 = int(np.argmax(zn >= sf))
    v = v.copy()
    v[:k0] = v[k0]
    return v


def col_interp(A, dep, z):
    """A (depth, column) linear in depth at z (column, sample): the trilinear value at a node column."""
    kk = np.clip(np.searchsorted(dep, z) - 1, 0, len(dep) - 2)
    t = np.clip((z - dep[kk]) / (dep[kk + 1] - dep[kk]), 0.0, 1.0)
    c = np.arange(z.shape[0])[:, None]
    return A[kk, c] * (1.0 - t) + A[kk + 1, c] * t


class Exact:
    """The product's rule at fine depth under given columns (b5_start_model_qc.Model.columns, with the seafloor
    given instead of read from surface_elevation, and the parts the node tests need)."""

    def __init__(self, path, strip=False):
        import b4_time_grids as TG
        self.path = Path(path)
        self.ds = xr.open_dataset(path).load()
        self.rule = OR.Rule.from_dataset(self.ds, store=self.path.parent)
        if strip:                                       # 7b69c978: the slow oceanic top replaced by its base value
            import b5_start_model as B5
            B5.strip_sediment(self.rule)
        self.proj = TG.proj()
        a = self.ds.attrs
        self.g, self.h = float(a["shallow_crust_vpvs"]), float(a["shallow_crust_thickness_km"])
        self.weighted = (self.rule.prm.get("column") or {}).get("shallow_cap") == "weighted"

    def cap(self, vp, vs, ws, area):
        c = np.minimum(vs, vp / self.g)
        if self.weighted:
            c = ws * vs + (1.0 - ws) * c
        return np.where(area, c, vs)

    def columns(self, lat, lon, sf, zbsf):
        ds = self.ds
        xk, yk = (v / 1e3 for v in self.proj(lon, lat))
        col = self.rule.columns(xk, yk)
        zt = sf[:, None] + zbsf[None, :]
        pts = dict(latitude=xr.DataArray(np.repeat(lat, zt.shape[1]).reshape(zt.shape), dims=("c", "z")),
                   longitude=xr.DataArray(np.repeat(lon, zt.shape[1]).reshape(zt.shape), dims=("c", "z")),
                   depth=xr.DataArray(zt, dims=("c", "z")))
        vpm = ds.Vp_tomography.interp(**pts).values
        vsm = ds.Vs_tomography.interp(**pts).values
        rp = (ds.resolution_p > 0).astype("f8").interp(**pts).values
        rs = (ds.resolution_s > 0).astype("f8").interp(**pts).values
        c2 = {k: np.asarray(v)[:, None] for k, v in col.items()}
        vp, _ = self.rule.blend(vpm, "P", zt, sf[:, None], c2, rp)
        vs, ws = self.rule.blend(vsm, "S", zt, sf[:, None], c2, rs)
        off = ds.offshore.interp(latitude=xr.DataArray(lat, dims="c"), longitude=xr.DataArray(lon, dims="c"),
                                 method="nearest").values == 1
        area = off[:, None] & (zbsf[None, :] <= self.h)
        return dict(zt=zt, vp=vp, vs=vs, ws=ws, vs_cap=self.cap(vp, vs, ws, area), off=off, col=col)

    def sf_model(self, lat, lon):
        return -self.ds.surface_elevation.interp(latitude=xr.DataArray(lat, dims="c"),
                                                 longitude=xr.DataArray(lon, dims="c")).values

    # ---------------------------------------------------------- cell nodes on the product lattice (full pipeline)
    def cell_nodes(self, lon_rng, lat_rng, top_to_seafloor=False, cap_inside=False, interp_model=False):
        """node values on the product lattice inside the box: slowness mean of the rule over each rock node's depth
        cell (half-way to the neighbours, as cmd_nodes). Options: the shallowest rock node's cell starts at the
        seafloor; the D-B073 cap on every sub-sample before the average (default: on the cell means, node-depth area,
        mean weight, as cmd_nodes); the model share and resolution mask linear in depth inside the cell as the exact
        field has them (default: the node's values over the whole cell, as cmd_nodes). Dataset (Vp, Vs, medium)."""
        d = self.ds.sel(longitude=slice(*lon_rng), latitude=slice(*lat_rng))
        lat, lon, dep = d.latitude.values, d.longitude.values, d.depth.values
        LO, LA = np.meshgrid(lon, lat)
        xk, yk = (v.ravel() / 1e3 for v in self.proj(LO, LA))
        col = self.rule.columns(xk, yk)
        c2 = {k: np.asarray(v)[:, None] for k, v in col.items()}
        sf = -d.surface_elevation.values.ravel()
        off = d.offshore.values.ravel() == 1
        edges = np.r_[dep[0] - (dep[1] - dep[0]) / 2, (dep[1:] + dep[:-1]) / 2, dep[-1] + (dep[-1] - dep[-2]) / 2]
        rock = d.medium.values == 0
        first = np.argmax(rock, axis=0).ravel()
        nd = len(dep)
        full = {v: d[v].values.reshape(nd, -1).astype("f8") for v in ("Vp_tomography", "Vs_tomography")}
        for ph in ("p", "s"):
            full[f"r{ph}"] = (d[f"resolution_{ph}"].values > 0).reshape(nd, -1).astype("f8")
        vp_o, vs_o, ws_o = (np.full(rock.shape, np.nan) for _ in range(3))
        for k in range(nd):
            top = np.full(sf.shape, edges[k])
            if top_to_seafloor:
                top = np.where(first == k, sf, top)
            wet = edges[k + 1] <= sf
            a = np.where(wet, sf, np.maximum(top, sf))
            b = np.where(wet, sf, edges[k + 1])
            n_sub = int(min(400, max(8, np.ceil((edges[k + 1] - min(edges[k], np.min(a))) / SUB))))
            u = (np.arange(n_sub) + 0.5) / n_sub
            z = a[:, None] + (b - a)[:, None] * u[None, :]
            if interp_model:
                vpm, vsm = (col_interp(full[v], dep, z) for v in ("Vp_tomography", "Vs_tomography"))
                rp, rs = (col_interp(full[r], dep, z) for r in ("rp", "rs"))
            else:
                vpm, vsm = (full[v][k][:, None] for v in ("Vp_tomography", "Vs_tomography"))
                rp, rs = full["rp"][k][:, None], full["rs"][k][:, None]
            vp, _ = self.rule.blend(vpm, "P", z, sf[:, None], c2, rp)
            vs, ws = self.rule.blend(vsm, "S", z, sf[:, None], c2, rs)
            if cap_inside:
                vs = self.cap(vp, vs, ws, off[:, None] & (z - sf[:, None] <= self.h) & (z >= 0))
            r = rock[k].ravel()
            vp_o[k] = np.where(r, 1.0 / np.mean(1.0 / vp, axis=1), np.nan).reshape(LA.shape)
            vs_o[k] = np.where(r, 1.0 / np.mean(1.0 / vs, axis=1), np.nan).reshape(LA.shape)
            ws_o[k] = np.where(r, ws.mean(axis=1), np.nan).reshape(LA.shape)
        if not cap_inside:                     # cmd_nodes: cap on the cell means, area by the node's depth
            area = (rock & (d.offshore.values[None] == 1) & (dep[:, None, None] >= 0)
                    & (dep[:, None, None] + d.surface_elevation.values[None] <= self.h))
            vs_o = np.where(area, self.cap(vp_o, vs_o, ws_o, True), vs_o)
        dims = ("depth", "latitude", "longitude")
        return xr.Dataset({"Vp": (dims, vp_o), "Vs": (dims, vs_o), "medium": d.medium},
                          coords={"depth": dep, "latitude": lat, "longitude": lon})


def cells_1d(e, i, zn, sf, ex, top_to_seafloor, cap_inside):
    """node values of one station's own exact column (fine samples e[...][i]) on depth nodes zn: slowness means over
    the rock nodes' cells (half-way edges), top cell from the seafloor or from its edge, cap inside or on the means."""
    zt = e["zt"][i]
    edges = np.r_[zn[0] - (zn[1] - zn[0]) / 2, (zn[1:] + zn[:-1]) / 2, zn[-1] + (zn[-1] - zn[-2]) / 2]
    vp_n, vs_n = np.full(len(zn), np.nan), np.full(len(zn), np.nan)
    k0 = int(np.argmax(zn >= sf))
    for k in range(k0, len(zn)):
        lo = sf if (top_to_seafloor and k == k0) else max(edges[k], sf)
        sel = (zt >= lo) & (zt < edges[k + 1])
        if not sel.any():
            break                                  # below the exact column
        vp_n[k] = 1.0 / np.mean(1.0 / e["vp"][i][sel])
        if cap_inside:
            vs_n[k] = 1.0 / np.mean(1.0 / e["vs_cap"][i][sel])
        else:
            vs = 1.0 / np.mean(1.0 / e["vs"][i][sel])
            ws = np.mean(e["ws"][i][sel])
            area = e["off"][i] and zn[k] >= 0 and zn[k] - sf <= ex.h
            vs_n[k] = float(ex.cap(vp_n[k], vs, ws, area))
    ok = np.isfinite(vp_n) | (np.arange(len(zn)) < k0)
    zn2, vp_n, vs_n = zn[ok], vp_n[ok], vs_n[ok]
    return zn2, rock_continue(zn2, vp_n, sf), rock_continue(zn2, vs_n, sf)


def point_1d(e, i, zn, sf):
    zt = e["zt"][i]
    ok = zn <= zt[-1]
    zn2 = zn[ok]
    vp = np.where(zn2 >= sf, np.interp(zn2, zt, e["vp"][i]), np.nan)
    vs = np.where(zn2 >= sf, np.interp(zn2, zt, e["vs_cap"][i]), np.nan)
    return zn2, rock_continue(zn2, vp, sf), rock_continue(zn2, vs, sf)


# ---------------------------------------------------------------- oblique rays (1-D first arrivals)
def layers(v5):
    """5 m samples (station, sample) -> OBL_DZ layers down to OBL_ZMAX (slowness means)."""
    m = int(round(OBL_DZ / DZ))
    n = int(round(OBL_ZMAX / OBL_DZ))
    return 1.0 / (1.0 / v5[:, : n * m]).reshape(len(v5), n, m).mean(axis=2)


def first_arrivals(v, ks, xs, n_p=1600, dz=None):
    """1-D first-arrival times (s) from a source ks layers below a receiver at the top of layer 0 to receivers xs km
    away. Ray-parameter sweep of the direct (upgoing) branch and the turning branch (down from the source, turning in
    the first layer with p v >= 1), with extra ray parameters just below 1 / v at every new velocity maximum under the
    source. At every crossing X(p) = x of either branch the time is p x + tau(p), tau = sum dz sqrt(1/v^2 - p^2)
    interpolated in p: tau is continuous where X jumps (a velocity step), and there p x + tau is the head-wave time.
    Minimum over the crossings; NaN if none."""
    dz = OBL_DZ if dz is None else dz
    up, below = v[:ks], v[ks:]
    pm = 1.0 / up.max()
    u = np.r_[np.linspace(0.0, 1.0, n_p // 2, endpoint=False), 1.0 - np.logspace(-8, -0.3, n_p // 2)]
    rmax = np.maximum.accumulate(below)
    new = np.unique(rmax[np.r_[True, np.diff(rmax) > 0]])
    pt = (1.0 / new)[:, None] * (1.0 - np.array([1e-6, 1e-4, 1e-3, 1e-2]))[None, :]
    p = np.unique(np.r_[pm * u, pt.ravel()])
    p = p[p < pm]
    pv = p[:, None] * up[None, :]
    q = np.sqrt(1.0 - pv ** 2)
    xd, taud = (dz * pv / q).sum(1), (dz * q / up[None, :]).sum(1)
    pb = p[:, None] * below[None, :]
    turn = pb >= 1.0
    has = turn.any(1)
    j = np.where(has, turn.argmax(1), below.size)
    m = np.arange(below.size)[None, :] < j[:, None]
    qb = np.sqrt(np.clip(1.0 - pb ** 2, 0.0, None))
    xt = np.where(has, xd + 2.0 * np.where(m, dz * pb / np.maximum(qb, 1e-12), 0.0).sum(1), np.nan)
    taut = taud + 2.0 * np.where(m, dz * qb / below[None, :], 0.0).sum(1)
    # head waves along the top of every new velocity maximum v_n under the source: p_n = 1 / v_n, valid beyond the
    # critical distance X_c (the reflection at that top); p_n x + tau_c is a physical arrival of the layered column
    pn = 1.0 / new[new > up.max()]
    if pn.size:
        pvn = pn[:, None] * up[None, :]
        qn = np.sqrt(1.0 - pvn ** 2)
        pbn = pn[:, None] * below[None, :]
        jn = (pbn >= 1.0 - 1e-12).argmax(1)
        mn = np.arange(below.size)[None, :] < jn[:, None]
        qbn = np.sqrt(np.clip(1.0 - pbn ** 2, 1e-12, None))
        xc = (dz * pvn / qn).sum(1) + 2.0 * np.where(mn, dz * pbn / qbn, 0.0).sum(1)
        tauc = (dz * qn / up[None, :]).sum(1) + 2.0 * np.where(mn, dz * qbn / below[None, :], 0.0).sum(1)
    out = []
    for x in xs:
        best = np.inf
        for X, tau in ((xd, taud), (xt, taut)):
            f = X - x
            ok = np.isfinite(f[:-1]) & np.isfinite(f[1:]) & (np.sign(f[:-1]) != np.sign(f[1:]))
            for i in np.flatnonzero(ok):
                w = (x - X[i]) / (X[i + 1] - X[i])
                ps = p[i] + w * (p[i + 1] - p[i])
                best = min(best, ps * x + tau[i] + w * (tau[i + 1] - tau[i]))
        if pn.size and (xc <= x).any():
            best = min(best, float(np.min((pn * x + tauc)[xc <= x])))
        out.append(best if np.isfinite(best) else np.nan)
    return np.asarray(out)


def oblique(profiles, delay=None):
    """profiles: {case: S velocity (station, 25 m layer)} with 'exact' among them -> {case: errors (station, src, x)}."""
    res = {k: np.full((len(profiles["exact"]), len(OBL_SRC), len(OBL_X)), np.nan) for k in profiles}
    for k, v in profiles.items():
        for i in range(len(v)):
            for a, zs in enumerate(OBL_SRC):
                res[k][i, a] = first_arrivals(v[i], int(round(zs / OBL_DZ)), OBL_X)
    if delay is not None and "nosed" in res:
        res["nosed"] = res["nosed"] + delay[:, None, None]
    return {k: r - res["exact"] for k, r in res.items() if k != "exact"}


# ---------------------------------------------------------------- run
def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    checks = {"station_dat_distinct_md5_per_tile": {
        t: len({hashlib.md5(p.read_bytes()).hexdigest() for p in (PILOT / t).glob("*/Input_Files/station.dat")})
        for t in TILES}}
    rows, obl_rows = [], []
    zbsf = (np.arange(int(round(ZMAX / DZ))) + 0.5) * DZ
    z10 = zbsf[: int(round(10.0 / DZ))]
    for mname, M in MODELS.items():
        ex = Exact(M["product"])
        ex_s = Exact(M["product"], strip=True) if "nodes_nosed" in M else None
        nodes = xr.open_dataset(M["nodes"]).load()
        nosed = xr.open_dataset(M["nodes_nosed"]).load() if ex_s else None
        prod = ex.ds[["Vp", "Vs", "medium"]]
        assert np.array_equal(nodes.medium.values, prod.medium.values)
        for tile in TILES:
            st, dmax = stations(tile)
            checks[f"station_inverse_max_deg_{tile}"] = dmax
            g = np.load(PILOT / tile / f"start_MOD_{M['mod_cell']}.npz")
            lon, lat, z = g["lon"], g["lat"], g["z"]
            # ---- the MOD writer reimplemented, against the pilot's MODs
            mods = {"cell": pilot_mod(tile, M["mod_cell"])}
            chk = lambda mine, ref: float(max(np.abs(mine[0] - ref[0]).max(), np.abs(mine[1] - ref[1]).max()))  # noqa: E731
            checks[f"mod_writer_vs_pilot_{M['mod_cell']}_{tile}"] = chk(mod_nodes(nodes, lon, lat, z), mods["cell"])
            vpp = mod_nodes(prod, lon, lat, z)
            if M["mod_point"]:
                mods["point"] = pilot_mod(tile, M["mod_point"])
                checks[f"mod_writer_vs_pilot_{M['mod_point']}_{tile}"] = chk(vpp, mods["point"])
            else:
                mods["point"] = vpp
            if ex_s:
                mods["nosed"] = pilot_mod(tile, M["mod_nosed"])
                checks[f"mod_writer_vs_pilot_{M['mod_nosed']}_{tile}"] = chk(mod_nodes(nosed, lon, lat, z), mods["nosed"])
            # ---- cell nodes recomputed (cmd_nodes' choices: must equal the node files), and the variants
            box = ((lon.min() - 0.2, lon.max() + 0.2), (lat.min() - 0.2, lat.max() + 0.2))
            nb = nodes.sel(longitude=slice(*box[0]), latitude=slice(*box[1]))
            rk = nb.medium.values == 0
            dif = lambda r, n: float(max(np.abs(r.Vp.values - n.Vp.values)[rk].max(),  # noqa: E731
                                         np.abs(r.Vs.values - n.Vs.values)[rk].max()))
            checks[f"cell_nodes_recomputed_vs_node_file_{mname}_{tile}"] = dif(ex.cell_nodes(*box), nb)
            if ex_s:
                checks[f"nosed_nodes_recomputed_vs_node_file_{tile}"] = dif(
                    ex_s.cell_nodes(*box), nosed.sel(longitude=slice(*box[0]), latitude=slice(*box[1])))
            ci = ex.cell_nodes(*box, interp_model=True)
            dv = np.abs(ci.Vs.values - nb.Vs.values)[rk & (nb.offshore.values[None] == 1)]
            checks[f"cell_interp_model_minus_cell_max_dVs_kms_{mname}_{tile}"] = round(float(dv.max()), 4)
            mods["cell_interp"] = mod_nodes(ci, lon, lat, z)
            mods["fix_top"] = mod_nodes(ex.cell_nodes(*box, top_to_seafloor=True), lon, lat, z)
            mods["fix_topcap"] = mod_nodes(ex.cell_nodes(*box, top_to_seafloor=True, cap_inside=True), lon, lat, z)
            # ---- exact columns under the stations (seafloor = station depth), and at the product's seafloor
            sf = st.sf.values
            e = ex.columns(st.lat.values, st.lon.values, sf, zbsf)
            sfm = ex.sf_model(st.lat.values, st.lon.values)
            e_m = ex.columns(st.lat.values, st.lon.values, sfm, z10)
            if mname == "v0.5.0" and tile == TILES[0]:   # this class against b5_start_model_qc.Model (product seafloor)
                import b5_start_model_qc as QC
                zq = np.arange(0.05, 20.0, 0.1)
                _, vs_q, _ = QC.Model(M["product"], mname).columns(st.lat.values, st.lon.values, zq)
                e_q = ex.columns(st.lat.values, st.lon.values, sfm, zq)
                checks["exact_vs_b5_start_model_qc_Model_max_kms"] = float(np.abs(e_q["vs_cap"] - vs_q).max())
            base = st.copy()
            base["model"] = mname
            base["sf_model"] = sfm.round(4)
            k0 = np.array([np.argmax(z >= s) for s in sf])
            base["first_rock_node"] = z[k0]
            base["top_cell_gap_km"] = np.maximum(0.0, (z[k0] + z[k0 - 1]) / 2 - sf)
            base["sed_km"] = np.where(e["col"]["domain"] == 1, np.maximum(e["col"]["sed_km"], 0.0), 0.0).round(3)
            if ex_s:
                import b5_start_model as B5
                base["strip_km"] = B5.strip_depth_bsf(ex.rule, sf, e["col"]).round(3)
                e_s = ex_s.columns(st.lat.values, st.lon.values, sf, zbsf)
                e_sm = ex_s.columns(st.lat.values, st.lon.values, sfm, z10)
                dl = pd.read_csv(M["delays"].format(tile=tile))
                assert set(st.code) <= set(dl.code), "delay file lacks stations"
                dl = dl.set_index(["code", "phase"])
                frame = np.abs(np.r_[dl.xs("P", level="phase").loc[st.code, "lat"].values - st.lat_t.values,
                                     dl.xs("P", level="phase").loc[st.code, "lon"].values - st.lon_t.values]).max()
                checks[f"seddelay_coords_equal_tomoDD_frame_max_deg_{tile}"] = float(frame)
            sh = {}                                   # station-column node profiles for the oblique test
            for L in LENS:
                n = int(round(L / DZ))
                for ph, vk, ix in (("P", "vp", 0), ("S", "vs_cap", 1)):
                    te = np.sum(DZ / e[vk][:, :n], axis=1)
                    base[f"t{ph}{L}_exact"] = te
                    if L == 10:
                        base[f"t{ph}{L}_exact_at_model_seafloor"] = np.sum(DZ / e_m[vk], axis=1)
                    for key, (vp_, vs_) in mods.items():
                        col = at_stations(vp_, vs_, lon, lat, st)[ix]
                        tn = node_times(z, col, sf, L)
                        if key == "nosed":
                            d_file = dl.xs(ph, level="phase").loc[st.code, "delay_s"].values
                            ts = np.sum(DZ / e_s[vk][:, :n], axis=1)
                            d_sta = te - ts                       # delay at the station's position and depth
                            base[f"delay{ph}_file"] = d_file
                            base[f"delay{ph}_station"] = d_sta
                            if L == 10:                           # seddelay's own definition at the true position
                                base[f"delay{ph}_geo_model_seafloor"] = (np.sum(DZ / e_m[vk], axis=1)
                                                                         - np.sum(DZ / e_sm[vk], axis=1))
                            base[f"err{ph}{L}_nosed"] = tn + d_file - te
                            base[f"err{ph}{L}_nosed_stadelay"] = tn + d_sta - te
                        else:
                            base[f"err{ph}{L}_{key}"] = tn - te
                        if ph == "S" and L == LENS[0]:
                            sh[key] = col
                    tests = {}
                    for i in range(len(st)):
                        for key, fn in (("cmd", lambda: cells_1d(e, i, z, sf[i], ex, False, False)),
                                        ("capin", lambda: cells_1d(e, i, z, sf[i], ex, False, True)),
                                        ("top", lambda: cells_1d(e, i, z, sf[i], ex, True, True)),
                                        ("fine", lambda: cells_1d(e, i, FINE_NODES, sf[i], ex, True, True)),
                                        ("point", lambda: point_1d(e, i, z, sf[i]))):
                            zn, vpn, vsn = fn()
                            vn = (vpn if ph == "P" else vsn)[None]
                            tests.setdefault(key, []).append(node_times(zn, vn, sf[i:i + 1], L)[0])
                            if key in ("top", "cmd"):
                                tests.setdefault(f"{key}_slow", []).append(node_times(zn, vn, sf[i:i + 1], L, "s")[0])
                    for key, v in tests.items():
                        base[f"err{ph}{L}_1d_{key}"] = np.asarray(v) - te
            # ---- oblique rays: S first arrivals in the station's own columns
            zo = (np.arange(int(round(OBL_ZMAX / DZ))) + 0.5) * DZ
            prof = {"exact": layers(e["vs_cap"][:, : len(zo)])}
            for key in ("point", "cell", "fix_top") + (("nosed",) if ex_s else ()):
                prof[key] = layers(node_profile(z, sh[key], sf, zo))
            ob = oblique(prof, delay=base["delayS_file"].values if ex_s else None)
            for zs in (0.5, 1.0, 1.5, 2.0):          # local S slowness excess of the node column (s/km of path)
                kz = int(zs / DZ)
                for key in ("point", "cell", "fix_top") + (("nosed",) if ex_s else ()):
                    vn = node_profile(z, sh[key], sf, zo[kz:kz + 1])[:, 0]
                    base[f"dslowS_{key}_at{zs:g}bsf"] = 1.0 / vn - 1.0 / e["vs_cap"][:, kz]
                base[f"vsS_exact_at{zs:g}bsf"] = e["vs_cap"][:, kz]
            for key, r in ob.items():
                for a_, zs in enumerate(OBL_SRC):
                    for b_, x in enumerate(OBL_X):
                        base[f"errS_obl_{key}_src{zs:g}_x{x:g}"] = r[:, a_, b_]
                        obl_rows.append(dict(model=mname, tile=tile, case=key, src_bsf_km=zs, x_km=x,
                                             n_nan=int(np.isnan(r[:, a_, b_]).sum()),
                                             median=np.nanmedian(r[:, a_, b_]), p05=np.nanpercentile(r[:, a_, b_], 5),
                                             p95=np.nanpercentile(r[:, a_, b_], 95), min=np.nanmin(r[:, a_, b_]),
                                             max=np.nanmax(r[:, a_, b_])))
            rows.append(base.copy())
            print(f"{mname} {tile}: {len(st)} OBS ({time.time() - t0:.0f} s)", flush=True)
    D = pd.concat(rows, ignore_index=True)

    # ---- reasons for the stations still off in S (cell nodes)
    def reason(r):
        L = 10 if abs(r["errS10_cell"]) >= abs(r["errS20_cell"]) else 20
        terms = {"D-B073 cap applied to the cell means instead of inside the average":
                     r[f"errS{L}_1d_cmd"] - r[f"errS{L}_1d_capin"],
                 f"top rock cell starts {r['top_cell_gap_km']:.2f} km below the seafloor (rock above its edge in no cell)":
                     r[f"errS{L}_1d_capin"] - r[f"errS{L}_1d_top"],
                 "tomoDD interpolates velocity, not slowness, between cell-mean nodes":
                     r[f"errS{L}_1d_top"] - r[f"errS{L}_1d_top_slow"],
                 "model share and resolution mask held at the node value over the cell":
                     r[f"errS{L}_cell"] - r[f"errS{L}_cell_interp"],
                 f"lateral interpolation between node columns of other seafloor depths (station - model seafloor "
                 f"{r['sf'] - r['sf_model']:+.2f} km)": r[f"errS{L}_cell_interp"] - r[f"errS{L}_1d_cmd"]}
        k = max(terms, key=lambda t: abs(terms[t]))
        return L, k, {t: round(float(v), 3) for t, v in terms.items()}
    listed = []
    for _, r in D[(D.errS10_cell.abs() > THR) | (D.errS20_cell.abs() > THR)].iterrows():
        L, k, terms = reason(r)
        x = dict(model=r.model, tile=r.tile, code=r.code, station=r.station, lat=round(r.lat, 4), lon=round(r.lon, 4),
                 seafloor_km=round(r.sf, 3), seafloor_model_km=round(r.sf_model, 3), sed_km=r.sed_km,
                 errS10_cell=round(r.errS10_cell, 3), errS20_cell=round(r.errS20_cell, 3),
                 errS10_point=round(r.errS10_point, 3), errS10_fix_top=round(r.errS10_fix_top, 3),
                 worst_L=L, main_reason=k, terms_s=terms)
        if "errS10_nosed" in r and np.isfinite(r.errS10_nosed):
            x["errS10_nosed"] = round(r.errS10_nosed, 3)
        listed.append(x)
    D["S_off_gt_0.3s_cell"] = (D.errS10_cell.abs() > THR) | (D.errS20_cell.abs() > THR)
    D["S_reason"] = ""
    for x in listed:
        D.loc[(D.model == x["model"]) & (D.tile == x["tile"]) & (D.code == x["code"]), "S_reason"] = x["main_reason"]
    D.drop(columns=["lat_t", "lon_t"]).round(4).to_csv(out / "tomodd_nodes_vertical_times.csv", index=False)

    # ---- distributions
    def dist(v):
        v = np.asarray(v, "f8")
        v = v[np.isfinite(v)]
        return {"median": round(float(np.median(v)), 3), "p05": round(float(np.percentile(v, 5)), 3),
                "p95": round(float(np.percentile(v, 95)), 3), "min": round(float(v.min()), 3),
                "max": round(float(v.max()), 3), "max_abs": round(float(np.abs(v).max()), 3),
                "n_abs_gt_0.3": int((np.abs(v) > THR).sum()), "n": int(v.size)}
    keys = ["point", "cell", "nosed", "nosed_stadelay", "cell_interp", "fix_top", "fix_topcap", "1d_point", "1d_cmd",
            "1d_cmd_slow", "1d_capin", "1d_top", "1d_top_slow", "1d_fine"]
    summ = {}
    for (mname, tile), g in list(D.groupby(["model", "tile"], sort=False)) + [((m, "both tiles"), g) for m, g in
                                                                              D.groupby("model", sort=False)]:
        for L in LENS:
            for ph in ("P", "S"):
                summ[f"{mname} | {tile} | {ph} 0-{L} km bsf"] = {
                    k: dist(g[f"err{ph}{L}_{k}"]) for k in keys if f"err{ph}{L}_{k}" in g and g[f"err{ph}{L}_{k}"].notna().any()}
    v5 = D[D.model == "v0.5.0"]
    delays = {f"{ph}_{k}": dist(v5[f"delay{ph}_file"] - v5[f"delay{ph}_{k}"]) for ph in ("P", "S")
              for k in ("geo_model_seafloor", "station")}
    q = {"what": "vertical one-way times seafloor -> 10 / 20 km below it under the OBS of the D-B158 pilot tiles: "
                 "tomoDD node columns minus the exact rule column (s; negative = nodes too fast). point = product "
                 "nodes (b), cell = D-B160 cell nodes (c), nosed = stripped cell nodes + seddelay delay (d), "
                 "nosed_stadelay = stripped nodes + delay at the station's geographic position and depth (d'), "
                 "cell_interp = cells with the model share and resolution linear in depth, fix_top = cells with the "
                 "top rock cell from the seafloor, fix_topcap = also the cap inside the average; 1d_* = node tests on "
                 "the station's own exact column (product depth nodes unless fine), *_slow = linear in slowness.",
         "seafloor": "station depth from station.dat (exact column referenced to it; tomoDD columns start there)",
         "dz_km": DZ, "checks": checks, "distributions": summ,
         "seddelay_file_minus_recomputed_s": delays,
         "band_S_slowness_excess_s_per_km": {f"{m} | {c[7:]}": dist(g[c]) for m, g in D.groupby("model", sort=False)
                                             for c in g.columns if c.startswith("dslowS_") and g[c].notna().any()},
         "oblique_S_first_arrival_errors_s": pd.DataFrame(obl_rows).round(3).to_dict(orient="records"),
         f"stations_S_off_gt_{THR}s_cell": listed,
         "inputs": {m: {k: str(v) for k, v in M.items()} for m, M in MODELS.items()},
         "sha256": {f"{m} {k}": OR.sha256(M[k]) for m, M in MODELS.items() for k in ("product", "nodes", "nodes_nosed")
                    if k in M},
         "seconds": round(time.time() - t0)}
    (out / "tomodd_nodes_qc.json").write_text(json.dumps(q, indent=1))
    figure(D, out / "tomodd_nodes_vertical_times.png")
    REC.mkdir(parents=True, exist_ok=True)
    for f in ("tomodd_nodes_vertical_times.csv", "tomodd_nodes_vertical_times.png"):
        shutil.copy2(out / f, REC / f)
    write_manifest("b5_tomodd_nodes_qc", out,
                   inputs=[M[k] for M in MODELS.values() for k in ("product", "nodes", "nodes_nosed") if k in M]
                   + [Path(MODELS["v0.5.0"]["delays"].format(tile=t)) for t in TILES]
                   + [PILOT / t / f"start_MOD_{n}.npz" for t in TILES for n in ("Anom", "Anomc", "v050c", "v050s")]
                   + [PILOT / t / ARM / "Input_Files/station.dat" for t in TILES],
                   outputs=[out / f for f in ("tomodd_nodes_vertical_times.csv", "tomodd_nodes_vertical_times.png",
                                              "tomodd_nodes_qc.json")],
                   params={"dz_km": DZ, "lens_km": LENS, "threshold_s": THR, "sub_km": SUB,
                           "fine_nodes": FINE_NODES.tolist(), "oblique": {"dz_km": OBL_DZ, "zmax_km": OBL_ZMAX,
                                                                          "src_bsf_km": OBL_SRC, "x_km": OBL_X}},
                   counts={"rows": len(D), "listed": len(listed)})
    for k, v in summ.items():
        if "both" in k and " S " in k:
            print(k, {kk: (vv["median"], vv["p05"], vv["p95"], vv["min"], vv["max"], vv["n_abs_gt_0.3"])
                      for kk, vv in v.items()})
    print(json.dumps(checks, indent=1))
    print(json.dumps(delays))
    print(f"{len(listed)} station rows off by > {THR} s in S (cell)")


def figure(D, path):
    import matplotlib.pyplot as plt
    import b5_start_model_qc as QC
    QC._style()
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.8), sharey=True)
    sty = {"point": dict(label="(b) point nodes (before)", marker="o", mfc="none", mec="#9c9c9c", ms=5, mew=1.0, ls="none"),
           "cell": dict(label="(c) cell nodes, D-B160 (after)", marker="o", mfc="#1b64be", mec="white", ms=5.5, mew=0.6,
                        ls="none"),
           "nosed": dict(label="(d) stripped cell nodes + seddelay delay", marker="D", mfc="#191919", mec="white", ms=4.5,
                         mew=0.6, ls="none"),
           "fix_top": dict(label="test: cell nodes with the top rock cell from the seafloor", marker="^", mfc="#f47230",
                           mec="white", ms=5.5, mew=0.6, ls="none")}
    for r, mname in enumerate(MODELS):
        for c, tile in enumerate(TILES):
            ax = axs[r, c]
            g = D[(D.model == mname) & (D.tile == tile)]
            for k0 in (1.0, 3.0, 5.0):                       # seafloor in (k0, k0 + 1): top rock cell starts below it
                ax.axvspan(k0, k0 + 1, color="#f4f4f4", zorder=0, lw=0)
            ax.axhspan(-THR, THR, color="#e6eef8", zorder=0, lw=0)
            ax.axhline(0, color="#666666", lw=0.6)
            lines = []
            for k, s in sty.items():
                col = f"errS10_{k}"
                if col not in g or g[col].isna().all():
                    continue
                ax.plot(g.sf, g[col], **s)
                v = g[col].values
                lines.append(f"{s['label'].split(' ')[0] if k != 'fix_top' else 'test'}: median {np.median(v):+.2f} s, "
                             f"5-95 % [{np.percentile(v, 5):+.2f}, {np.percentile(v, 95):+.2f}]")
            ax.text(0.01, 0.02, "\n".join(lines), transform=ax.transAxes, fontsize=7, color="#444444", va="bottom")
            ax.set_title(f"{mname} | {tile} ({len(g)} OBS)")
            ax.set_xlim(0, 5)
            if r == 1:
                ax.set_xlabel("Station depth = seafloor (km bsl)")
            if c == 0:
                ax.set_ylabel("S time error, seafloor to 10 km below (s)")
    cols = [f"errS10_{k}" for k in sty if f"errS10_{k}" in D]
    lo, hi = np.nanmin(D[cols].values), np.nanmax(D[cols].values)
    for ax in axs.ravel():
        ax.set_ylim(min(-1.0, lo - 0.1), max(1.0, hi + 0.1))
    h, lab = [], []
    for ax in axs.ravel():
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="upper center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 1.04))
    fig.text(0.01, -0.035, "Vertical one-way S time on the tile MOD as tomoDD reads it (bilinear to the station, linear "
             "in velocity in depth, rock continuation above the shallowest rock node) minus the exact rule column "
             "under the station (seafloor = station depth); negative = too fast. Grey bands: seafloor 1-2, 3-4 km, "
             "where the shallowest rock node's cell starts below the seafloor. Blue band: +-0.3 s.",
             fontsize=7.2, color="#666666", wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def main():
    global REC
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(S["staging"]) / "qc" / "nodes"))
    ap.add_argument("--v2", action="store_true", help="the fixed node files (tomodd_nodes_v2, pilot MODs v050c2/v050s2)")
    a = ap.parse_args()
    if a.v2:
        d2 = Path(S["staging"]) / "tomodd_nodes_v2"
        MODELS.pop("column A")
        MODELS["v0.5.0"].update(nodes=d2 / "v0.5.0_tomodd_nodes.nc", mod_cell="v050c2",
                                nodes_nosed=d2 / "v0.5.0_tomodd_nodes_nosed.nc", mod_nosed="v050s2",
                                delays=str(d2 / "seddelay_v0.5.0_{tile}.csv"))
        REC = REC / "v2"
        REC.mkdir(exist_ok=True)
        if a.out == ap.get_default("out"):
            a.out = str(Path(S["staging"]) / "qc" / "nodes_v2")
    run(a)


if __name__ == "__main__":
    main()
