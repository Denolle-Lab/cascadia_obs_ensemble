"""F2a stage 1b: laterally homogeneous test worlds for the forward checks (draft/test run).

A world is a layer column (bounds zb from the station depth down, vp, vs) copied laterally; the strip zone
(r <= R_STRIP, above z_src) holds the column's value just below z_src, and water / air sit above the station depth,
exactly as F2a's lathom world (sl_grid.station_profiles / station_field).

Worlds:
- 'ref'   : the station column itself (sl_common.station_column, the column definition in force).
- 'tile'  : the station column above z_src + 1 km, the v0.5.2 column under the tile centre (absolute depth) below
            z_src + 3 km, linear in slowness between: deep structure of the region the tile paths cross.
- 'pert'  : the station column above z_src + 1 km; below, velocities x (1 + 0.04 sin(2 pi (z - z_src - 1) / 14)) and
            the Moho moved 1.5 km deeper (depths below z_src + 3 km stretched).
- 'otherX': the station column above z_src + 1 km, the column of another tile OBS (station X, its own definition)
            below z_src + 3 km (absolute depth).
The station leg (z_sta .. z_src + 1 km) is the station's own in every world, so the recipe's station leg is right in
each world and the exact layered time of the world is the exact answer for that recipe.
"""
from __future__ import annotations

import numpy as np

import sl1b_common as B
import sl_grid as G

C, N = B.C, B.N
TILE_CENTRE = (-250.0, 428.5)


def column_ref(st):
    zb, vp, vs, kind = C.station_column(st, zmax=120.0)
    return zb, vp, vs


def _blend(st, zb, vp, vs, vp2, vs2, z1, z2):
    zm = 0.5 * (zb[:-1] + zb[1:])
    w = np.clip((zm - z1) / (z2 - z1), 0, 1)
    vpo = 1.0 / ((1 - w) / vp + w / vp2)
    vso = 1.0 / ((1 - w) / vs + w / vs2)
    return zb, vpo, vso


def column_world(st, kind):
    zb, vp, vs = column_ref(st)
    if kind == "ref":
        return zb, vp, vs
    zm = 0.5 * (zb[:-1] + zb[1:])
    z1, z2 = st.z_src + 1.0, st.z_src + 3.0
    if kind == "tile":
        x, y = TILE_CENTRE
        vp2, vs2 = C.model_v(np.full(zm.shape, x), np.full(zm.shape, y), np.maximum(zm, 0.0))
        return _blend(st, zb, vp, vs, vp2, vs2, z1, z2)
    if kind == "pert":
        # deep structure 1.5 km deeper below z2 + 3 km (Moho deeper), times a smooth +-4 % pattern
        zq = zm - 1.5 * np.clip((zm - z2) / 3.0, 0, 1)
        k = np.clip(np.searchsorted(zb, zq, side="right") - 1, 0, vp.size - 1)
        f = 1.0 + 0.04 * np.sin(2 * np.pi * (zm - z1) / 14.0)
        return _blend(st, zb, vp, vs, vp[k] * f, vs[k] * f, z1, z2)
    if kind.startswith("other"):
        o = C.station(kind[5:], 0.0 if C.station(kind[5:]).land else 2.0)
        zo, vpo, vso = column_ref(o)
        k = np.clip(np.searchsorted(zo, zm, side="right") - 1, 0, vpo.size - 1)
        return _blend(st, zb, vp, vs, vpo[k], vso[k], z1, z2)
    raise ValueError(kind)


def profiles(st, col, z):
    """(outside, strip) x (vp, vs) of a world column at true depths z (as sl_grid.station_profiles)."""
    zb, vp, vs = col
    k = np.clip(np.searchsorted(zb, z, side="right") - 1, 0, len(vp) - 1)
    vpo, vso = vp[k].copy(), vs[k].copy()
    top = z < st.z_sta
    vpo[top], vso[top] = G.fluid_v("P", z[top]), G.fluid_v("S", z[top])
    vps, vss = vp[k].copy(), vs[k].copy()
    up = z < st.z_src
    vps[up], vss[up] = C.value_below(zb, vp, st.z_src), C.value_below(zb, vs, st.z_src)
    return dict(out=(vpo, vso), strip=(vps, vss))


def field(st, box, col):
    """SLOW_LEN {P, S} of a laterally homogeneous world on a computational box (as sl_grid.station_field, lathom)."""
    dx = box["dx"]
    xc = box["x0"] + dx * (np.arange(box["nx"]) + 0.5)
    yc = box["y0"] + dx * (np.arange(box["ny"]) + 0.5)
    r = np.hypot(xc[:, None] - st.sx, yc[None, :] - st.sy)
    strip = r <= G.R_STRIP
    zc, zs = G.cell_depths(box["z0"], box["nz"], dx)
    m = np.isfinite(zs)
    prof = profiles(st, col, np.where(m, zs, 1.0).ravel())
    out = {}
    for n, ph in enumerate("PS"):
        vo = np.where(m.ravel(), prof["out"][n], np.nan).reshape(box["nz"], -1)
        vst = np.where(m.ravel(), prof["strip"][n], np.nan).reshape(box["nz"], -1)
        lo, ls = G.slow_len(vo, zc, dx), G.slow_len(vst, zc, dx)
        f = np.empty((box["nx"], box["ny"], box["nz"]), "<f4")
        f[:] = lo[None, None, :]
        f[strip] = ls[None, :]
        out[ph] = f
    return out


def exact_table(col, ph, z_end, z_rows, r, flatten=True):
    """Exact first arrival between the point at true depth z_end and points at true depths z_rows (m,) and
    horizontal distances r (n,): (m, n) table (fast vectorised solver, sl1b_exact)."""
    import sl1b_exact as E
    zb, vp, vs = col
    v = vp if ph == "P" else vs
    tops, vf = C.flatten_layers(zb, v)
    out = np.empty((len(z_rows), len(r)))
    ze = float(N.flat(z_end))
    for i, z in enumerate(z_rows):
        out[i] = E.first_arrival(tops, vf, float(N.flat(max(z, zb[0] + 1e-6))), ze, r)
    return out
