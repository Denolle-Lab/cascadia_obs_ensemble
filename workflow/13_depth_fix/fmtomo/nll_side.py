"""Read-only access to the production v0.5.2 NonLinLoc side (fields and time grids) for the F1 FMTOMO forward check.

* Fields: work_time_v6_v0.5.2/field_<dx>.<P|S>.buf (b4_time_grids.build_field, git 6780325c): cell-centred,
  Earth-flattened SLOW_LEN = dx / (v exp(z'/Re)) on the D-B005 Lambert lattice (x0 -513, y0 -709, z0' -5 km), cell
  centres at x0 + dx (i + 1/2). True depth z = Re (1 - exp(-z'/Re)), true velocity v = dx / (SLOW_LEN exp(z'/Re)).
  field_1.<ph>.rock.buf: the rock rule at every cell (no water or air), 1 km only.
* Time grids: time_v6_v0.5.2 (fine, 1 km nodes) and wide_time_v6_v0.5.2 (2 km nodes): NLL TIME FLOAT, nodes at
  x0 + i dx, depth axis = flattened depth z'. NLLoc interpolates trilinearly between nodes; so does tt_at().
* Projection: LCC lat_0 45, lon_0 -125.8, lat_1 41, lat_2 49, WGS84 (b4_time_grids.proj).
Nothing here writes to the production folders.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

RE = 6371.0
RUN = Path("/wd4/mdenolle_v63_v052/run")
WORK = RUN / "work_time_v6_v0.5.2"
FINE = RUN / "time_v6_v0.5.2"
WIDE = RUN / "wide_time_v6_v0.5.2"
LAT0 = dict(x0=-513.0, y0=-709.0, z0=-5.0)
SHAPES = {1.0: (971, 1434, 86), 0.5: (1941, 2867, 171)}


@lru_cache(maxsize=1)
def proj():
    from pyproj import Proj
    return Proj(proj="lcc", lat_0=45.0, lon_0=-125.8, lat_1=41.0, lat_2=49.0, ellps="WGS84")


def to_xy(lon, lat):
    x, y = proj()(np.asarray(lon, float), np.asarray(lat, float))
    return np.asarray(x) / 1e3, np.asarray(y) / 1e3


def to_lonlat(x, y):
    lon, lat = proj()(np.asarray(x, float) * 1e3, np.asarray(y, float) * 1e3, inverse=True)
    return np.asarray(lon), np.asarray(lat)


def flat(z):
    return RE * np.log(RE / (RE - np.asarray(z, float)))


def unflat(zf):
    return RE * (1 - np.exp(-np.asarray(zf, float) / RE))


@lru_cache(maxsize=8)
def field(ph, dx=0.5, rock=False):
    shape = SHAPES[dx]
    f = WORK / f"field_{dx:g}.{ph}{'.rock' if rock else ''}.buf"
    return np.memmap(f, dtype="<f4", mode="r", shape=shape)


def field_axes(dx):
    nx, ny, nz = SHAPES[dx]
    return (LAT0["x0"] + dx * (np.arange(nx) + 0.5), LAT0["y0"] + dx * (np.arange(ny) + 0.5),
            LAT0["z0"] + dx * (np.arange(nz) + 0.5))


def true_velocity(ph, x, y, z, dx=0.5, rock=False):
    """True-frame velocity (km/s) at points (x, y in Lambert km; z true depth km), trilinear between cell centres
    of the field's true velocities (the field itself is piecewise constant per cell for Podvin-Lecomte)."""
    from scipy.ndimage import map_coordinates
    a = field(ph, dx, rock)
    zf = flat(z)
    fx = (np.asarray(x) - LAT0["x0"]) / dx - 0.5
    fy = (np.asarray(y) - LAT0["y0"]) / dx - 0.5
    fz = (zf - LAT0["z0"]) / dx - 0.5
    i0, i1 = int(np.floor(np.min(fx))) - 1, int(np.ceil(np.max(fx))) + 2
    j0, j1 = int(np.floor(np.min(fy))) - 1, int(np.ceil(np.max(fy))) + 2
    k0, k1 = max(int(np.floor(np.min(fz))) - 1, 0), min(int(np.ceil(np.max(fz))) + 2, a.shape[2])
    blk = np.asarray(a[i0:i1, j0:j1, k0:k1], "f8")
    zc = LAT0["z0"] + dx * (np.arange(k0, k1) + 0.5)
    vblk = dx / (blk * np.exp(zc / RE)[None, None, :])            # true velocity (SLOW_LEN = dx / (v e^{z'/Re}))
    return map_coordinates(vblk, [np.ravel(fx - i0), np.ravel(fy - j0), np.ravel(fz - k0)], order=1,
                           mode="nearest").reshape(np.shape(fx))


def cell_velocity(ph, x, y, z, dx=0.5, rock=False):
    """True velocity of the cell that contains each point (what Podvin-Lecomte sees)."""
    a = field(ph, dx, rock)
    zf = flat(z)
    i = np.floor((np.asarray(x) - LAT0["x0"]) / dx).astype(int)
    j = np.floor((np.asarray(y) - LAT0["y0"]) / dx).astype(int)
    k = np.floor((zf - LAT0["z0"]) / dx).astype(int)
    zc = LAT0["z0"] + dx * (k + 0.5)
    return dx / (np.asarray(a[i, j, k], "f8") * np.exp(zc / RE))


def read_hdr(path):
    l = Path(path).read_text().split("\n")
    h = l[0].split()
    s = l[1].split()
    return dict(nx=int(h[0]), ny=int(h[1]), nz=int(h[2]), x0=float(h[3]), y0=float(h[4]), z0=float(h[5]),
                dx=float(h[6]), dy=float(h[7]), dz=float(h[8]), sta=s[0], sx=float(s[1]), sy=float(s[2]),
                sz=float(s[3]))


def grid_path(ph, sta, kind):
    return (FINE if kind == "fine" else WIDE) / f"cascadia3d.{ph}.{sta}.time"


def tt_at(ph, sta, kind, x, y, zt):
    """NLL grid time at points (Lambert x, y km; TRUE depth km, converted to z'), trilinear as NLLoc."""
    from scipy.ndimage import map_coordinates
    base = grid_path(ph, sta, kind)
    h = read_hdr(str(base) + ".hdr")
    a = np.memmap(str(base) + ".buf", dtype="<f4", mode="r", shape=(h["nx"], h["ny"], h["nz"]))
    zf = flat(zt)
    fx = (np.asarray(x, float) - h["x0"]) / h["dx"]
    fy = (np.asarray(y, float) - h["y0"]) / h["dy"]
    fz = (zf - h["z0"]) / h["dz"]
    ok = (fx >= 0) & (fx <= h["nx"] - 1) & (fy >= 0) & (fy <= h["ny"] - 1) & (fz >= 0) & (fz <= h["nz"] - 1)
    out = np.full(np.shape(fx), np.nan)
    if ok.any():
        i0, i1 = int(np.floor(fx[ok].min())), min(int(np.ceil(fx[ok].max())) + 1, h["nx"])
        j0, j1 = int(np.floor(fy[ok].min())), min(int(np.ceil(fy[ok].max())) + 1, h["ny"])
        blk = np.asarray(a[i0:i1, j0:j1, :], "f8")
        out[ok] = map_coordinates(blk, [fx[ok] - i0, fy[ok] - j0, fz[ok]], order=1, mode="nearest")
    return out, h
