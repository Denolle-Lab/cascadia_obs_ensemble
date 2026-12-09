"""F2a stage 1b (depth-fix study, plan EL-155; draft/test run): shared helpers.

Paths come from a JSON config kept in the stage run folder (env SL1B_CONFIG), never from this file:
  {"run": <stage1b run folder>, "work": <heavy-file folder>, "f2a_work": <F2a stage 1 work folder>,
   "f2a_run": <F2a stage 1 run folder>, "nll_bin": <NonLinLoc bin folder>, "seismo": <seismo launcher>}
The station column, the flattened layering, tau(p) and the exact layered reference are F2a's (sl_common, which loads
VW2-B's vb_exact at run time). The column definition is switched per call (set_column), not per process.
"""
from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl_common as C  # noqa: E402

N = C.N
RE = C.RE
G6 = C.G6
TILE_OBS = C.TILE_OBS
LAND = C.LAND_CONTROL
STATIONS = TILE_OBS + [LAND]


@lru_cache(maxsize=1)
def cfg():
    p = os.environ.get("SL1B_CONFIG")
    if not p:
        raise SystemExit("set SL1B_CONFIG to the stage 1b config.json")
    d = json.loads(Path(p).read_text())
    return {k: (Path(v) if isinstance(v, str) and v.startswith("/") else v) for k, v in d.items()}


def set_column(col):
    assert col in ("hung", "gap"), col
    C.COLUMN = col


def read_grid(root):
    h = N.read_hdr(f"{root}.hdr")
    t = np.fromfile(f"{root}.buf", "<f4").reshape(h["nx"], h["ny"], h["nz"])
    return h, t


def node_xyz(h, i, j, k):
    return h["x0"] + h["dx"] * i, h["y0"] + h["dy"] * j, h["z0"] + h["dz"] * k


def trilinear(h, t, x, y, zf):
    """Trilinear reading at (x, y, flattened z), as NLLoc reads a TIME grid; NaN outside."""
    from scipy.ndimage import map_coordinates
    x, y, zf = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(zf, float))
    c = np.vstack([((x - h["x0"]) / h["dx"]).ravel(), ((y - h["y0"]) / h["dy"]).ravel(),
                   ((zf - h["z0"]) / h["dz"]).ravel()])
    ok = ((c[0] >= 0) & (c[0] <= h["nx"] - 1) & (c[1] >= 0) & (c[1] <= h["ny"] - 1) & (c[2] >= 0)
          & (c[2] <= h["nz"] - 1))
    out = np.full(c.shape[1], np.nan)
    out[ok] = map_coordinates(t, c[:, ok], order=1, mode="nearest")
    return out.reshape(x.shape)


def column(st, ph):
    zb, vp, vs, kind = C.station_column(st, zmax=120.0)
    return zb, (vp if ph == "P" else vs)


def exact_from(zb, v, z_src_true, z_nodes_true, r):
    """Exact first arrival between a point at z_src_true and points at depths z_nodes_true (array) and horizontal
    distances r (same shape), in the flattened layer stack (zb, v). Groups by unique depth."""
    z_nodes_true = np.asarray(z_nodes_true, float)
    r = np.asarray(r, float)
    out = np.full(r.shape, np.nan)
    for z in np.unique(z_nodes_true):
        m = z_nodes_true == z
        out[m] = C.exact(zb, v, float(z), float(z_src_true), r[m])
    return out


def offaxis(az_deg):
    """Angle to the nearest grid axis (0-45 degrees)."""
    a = np.mod(np.asarray(az_deg, float), 90.0)
    return np.minimum(a, 90.0 - a)


def g6_stats(dt, ph):
    a = np.asarray(dt, float)
    a = a[np.isfinite(a)]
    tol = G6[ph]
    if a.size == 0:
        return dict(n=0, median=None, p95abs=None, maxabs=None, passes=None, verdict="error: 0 rows")
    med, p95 = float(np.median(a)), float(np.quantile(np.abs(a), 0.95))
    ok = abs(med) <= tol[0] and p95 <= tol[1]
    return dict(n=int(a.size), median=round(med, 4), p95abs=round(p95, 4), maxabs=round(float(np.abs(a).max()), 4),
                passes=bool(ok), verdict="pass" if ok else "fail")
