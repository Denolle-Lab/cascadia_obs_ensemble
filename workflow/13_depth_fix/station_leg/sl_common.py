"""F2a stage 1 (depth-fix study, plan EL-125): a corrected OBS station leg for the NonLinLoc time grids of v0.5.2.

Station column (what the corrected grids assume under each station):
* The station sits at its inventory elevation z_sta (km below sea level, positive down), on the seafloor.
* Its sediment column is the v0.5.2 sediment column at the station's (x, y) hung from z_sta: the plate rule and the
  D-B073 cap evaluated with seafloor = z_sta (v052_model.velocity(..., sf=z_sta)), down to z_bs = z_sta + sed.
* Below z_bs the column is v0.5.2 as it is (seafloor = the merged surface sf_m), with the crust-top value of v0.5.2
  between z_bs and v0.5.2's own sediment base z_bm = sf_m + sed when z_bs < z_bm (station above sf_m). When z_bs > z_bm
  the top (z_bs - z_bm) of v0.5.2's crust is replaced by hung sediment. |z_bs - z_bm| = |z_sta - sf_m| (0.03 km or less
  at the tile OBS).
* Land stations: sed = 0, so z_bs = z_sta and the column is v0.5.2 below the station (crust-top value in a gap above
  the merged surface).
* That is the 'gap' definition (VW2-A's column route). The 'hung' definition (COLUMN, env F2A_COLUMN) references the
  whole rule column, sediment and crust, to the station depth: velocity(..., sf=z_sta) at every depth.

Recipe (option b' of the F2a card, details in sl_grid): T(station, node) = T_strip(B, node) + tau_sta(p) where
B = (x_sta, y_sta, z_src), z_src = z_bs + delta (delta 2 km at OBS, 0 on land), is the Grid2Time source, T_strip is
computed in a field without the slow top near the station, p is the horizontal slowness at the node (|grad_h T_strip|)
and tau_sta(p) = int_{z_sta}^{z_src} sqrt(u(z)^2 - p^2) dz over the station column (Earth-flattened). This module
holds the column, the flattened layering, tau(p) and the exact 1D reference (VW2-B's vb_exact, loaded from the study
folder at run time; not copied).
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FM = HERE.parent / "fmtomo"
sys.path.insert(0, str(FM))
import nll_side as N  # noqa: E402

RE = N.RE
STUDY = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix")
VB_PATH = STUDY / "W/W2/verify_B/scripts/vb_exact.py"
INVENTORY = Path("/wd1/mdenolle_data/picks_share/stations/stations_ver5_v6.csv")
TILE_OBS = ["J63A.7D", "J63B.7D", "J63C.7D", "J69C.7D", "J68A.7D", "J68C.7D", "J61A.7D", "J61C.7D", "KEMF.NV",
            "NCHR.NV"]
LAND_CONTROL = "OZB.CN"          # certainly on land (VW2-A: BIB.CN is a water-bottom station)
G6 = {"P": (0.02, 0.05), "S": (0.035, 0.0875)}       # median, p95 |dt| (s)
# Station-column definition (F2A_COLUMN):
#   'hung' : the whole v0.5.2 rule column referenced to the station depth (velocity(sf=z_sta) at every depth): the
#            station is the seafloor, sediment and crust follow it (|z_sta - sf_m| <= 0.03 km at the tile OBS);
#   'gap'  : sediment hung from the station, crust at v0.5.2's own depth (merged surface), crust-top value in any gap
#            (VW2-A's column route, va_fwd.ref_column).
COLUMN = os.environ.get("F2A_COLUMN", "gap")
assert COLUMN in ("hung", "gap"), COLUMN


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def vb():
    spec = importlib.util.spec_from_file_location("vb_exact", VB_PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.selftest() == "ok"
    return m


@dataclass
class Station:
    name: str
    sx: float            # Lambert km (production header)
    sy: float
    sz_prod_flat: float  # production GTSRCE depth (flattened km)
    elev_m: float        # inventory elevation (m, positive up)
    z_sta: float         # true depth of the station (km bsl, positive down) = -elev / 1000
    sf_m: float          # merged solid surface under the station (km bsl, positive down)
    sed: float           # v0.5.2 sediment thickness at the station (km; 0 on land)
    z_bs: float          # hung sediment base under the station = z_sta + sed (Grid2Time source depth, true km)
    z_bm: float          # v0.5.2 sediment base = sf_m + sed
    d: float             # z_sta - sf_m
    land: bool
    delta: float = 0.0   # Grid2Time source this far below z_bs (km); the station leg covers z_sta..z_src
    z_src: float = float("nan")

    def __post_init__(self):
        self.z_src = self.z_bs + self.delta

    def asdict(self):
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in asdict(self).items()}


@lru_cache(maxsize=1)
def inventory():
    inv = pd.read_csv(INVENTORY)
    inv["sta"] = inv.station + "." + inv.network
    return inv


@lru_cache(maxsize=256)
def station(name, delta=0.0) -> Station:
    import v052_model as V
    base = N.grid_path("S", name, "fine")
    if not Path(str(base) + ".hdr").exists():
        base = N.grid_path("S", name, "wide")
    h = N.read_hdr(str(base) + ".hdr")
    inv = inventory()
    e = inv.loc[inv.sta == name, "elev_m"].astype(float).unique()
    if len(e) != 1:
        raise ValueError(f"{name}: {len(e)} distinct inventory elevations {e}")
    x, y = np.array([h["sx"]]), np.array([h["sy"]])
    sf = float(-V.surface_km(x, y)[0])
    rule, _, _, _ = V.load()
    col = rule.columns(x, y)
    land = not (float(np.asarray(col.get("domain", [1]))[0]) > 0)
    sed = float(col["sed_km"][0])
    if land or not np.isfinite(sed):
        sed = 0.0
    z_sta = -float(e[0]) / 1e3
    return Station(name, h["sx"], h["sy"], h["sz"], float(e[0]), z_sta, sf, sed, z_sta + sed, sf + sed, z_sta - sf,
                   land, float(delta))


def model_v(x, y, z, sf=None):
    """v0.5.2 point velocities (vp, vs) at Lambert (x, y) and true depth z (km); sf as v052_model.velocity."""
    import v052_model as V
    vp, vs, _, _ = V.velocity(x, y, z, sf=sf)
    return vp, vs


def crust_top(x, y, sf):
    """v0.5.2 velocities just below the sediment base of columns (x, y) whose merged surface is sf."""
    import v052_model as V
    rule, _, _, _ = V.load()
    col = rule.columns(np.atleast_1d(x), np.atleast_1d(y))
    sed = np.nan_to_num(np.asarray(col["sed_km"], float), nan=0.0)
    land = ~(np.asarray(col.get("domain", np.ones(sed.shape)), float) > 0)
    sed = np.where(land, 0.0, sed)
    zb = np.asarray(sf, float) + sed
    vp, vs = model_v(x, y, zb + 1e-4, sf=sf)
    return vp, vs, zb, sed


def boundaries(z_top, z_bot, marks=(), fine=0.004, coarse=0.02, fine_thick=1.5):
    z = np.r_[np.arange(z_top, z_top + fine_thick, fine), np.arange(z_top + fine_thick, z_bot, coarse), z_bot,
              list(marks)]
    z = np.unique(np.round(z[(z >= z_top - 1e-9) & (z <= z_bot + 1e-9)], 9))
    return z


def value_below(zb, v, z):
    """Velocity of the layer just below depth z."""
    return v[np.clip(np.searchsorted(zb, z + 1e-9, side="right") - 1, 0, len(v) - 1)]


def station_column(st: Station, zmax=100.0):
    """Layers of the station column (module docstring) from z_sta down to zmax: (bounds (n+1), vp (n), vs (n), kind
    (n): 'sed' hung sediment, 'gap' crust-top fill, 'model' v0.5.2). Definition: COLUMN."""
    zb = boundaries(st.z_sta, zmax, marks=[st.z_bs, st.z_src] + ([st.z_bm] if st.z_bm > st.z_sta else []))
    zm = 0.5 * (zb[:-1] + zb[1:])
    vp = np.empty(zm.shape)
    vs = np.empty(zm.shape)
    if COLUMN == "hung":
        kind = np.where(zm < st.z_bs, "sed", "model")
        vp[:], vs[:] = model_v(np.full(zm.shape, st.sx), np.full(zm.shape, st.sy), zm, sf=st.z_sta)
        return zb, vp, vs, kind
    kind = np.where(zm < st.z_bs, "sed", np.where(zm < st.z_bm, "gap", "model"))
    xs, ys = np.full(zm.shape, st.sx), np.full(zm.shape, st.sy)
    m = kind == "sed"
    if m.any():
        vp[m], vs[m] = model_v(xs[m], ys[m], zm[m], sf=st.z_sta)
    m = kind == "model"
    vp[m], vs[m] = model_v(xs[m], ys[m], zm[m], sf=st.sf_m)
    m = kind == "gap"
    if m.any():
        cp, cs, _, _ = crust_top(np.array([st.sx]), np.array([st.sy]), np.array([st.sf_m]))
        vp[m], vs[m] = cp[0], cs[0]
    return zb, vp, vs, kind


def flatten_layers(zb, v):
    """Earth-flattened layer tops (km) and velocities: z' = flat(z), v' = v Re / (Re - z_mid)."""
    zm = 0.5 * (zb[:-1] + zb[1:])
    return N.flat(zb[:-1]), v * RE / (RE - zm)


def tau(zb, v, z_a, z_b, p):
    """int_{z_a}^{z_b} sqrt(u'^2 - p^2) dz' over the flattened layers (true depths zb, velocities v); p (s/km)
    broadcast. Layers are clipped to [z_a, z_b]; u' = 1/v'."""
    za, zbb = N.flat(np.clip(zb[:-1], z_a, z_b)), N.flat(np.clip(zb[1:], z_a, z_b))
    h = zbb - za
    zm = 0.5 * (zb[:-1] + zb[1:])
    u = (RE - zm) / (RE * v)
    sel = h > 0
    p = np.asarray(p, float)
    q = np.sqrt(np.clip(u[sel][None, :] ** 2 - np.ravel(p)[:, None] ** 2, 0.0, None))
    return (q * h[sel][None, :]).sum(1).reshape(p.shape)


def xsed(zb, v, z_a, z_b, p):
    """Horizontal reach X_s(p) = int p / sqrt(u'^2 - p^2) dz' and dX_s/dp = int u'^2 / (u'^2 - p^2)^(3/2) dz' over
    the flattened layers between z_a and z_b."""
    za, zbb = N.flat(np.clip(zb[:-1], z_a, z_b)), N.flat(np.clip(zb[1:], z_a, z_b))
    h = zbb - za
    zm = 0.5 * (zb[:-1] + zb[1:])
    u = (RE - zm) / (RE * v)
    sel = h > 0
    p = np.asarray(p, float)
    q2 = np.clip(u[sel][None, :] ** 2 - np.ravel(p)[:, None] ** 2, 1e-12, None)
    X = (np.ravel(p)[:, None] / np.sqrt(q2) * h[sel][None, :]).sum(1).reshape(p.shape)
    dX = (u[sel][None, :] ** 2 / q2 ** 1.5 * h[sel][None, :]).sum(1).reshape(p.shape)
    return X, dX


def exact(zb, v, zs, zr, X):
    """Exact first arrival (vb_exact) in the flattened layer stack, source and receiver at TRUE depths zs, zr."""
    tops, vf = flatten_layers(zb, v)
    return vb().first_arrival(tops, vf, float(N.flat(zs)), float(N.flat(zr)), np.asarray(X, float))
