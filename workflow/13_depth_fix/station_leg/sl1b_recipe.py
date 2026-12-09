#!/usr/bin/env python
"""F2a stage 1b (draft/test run): the reference-difference recipe 'D1D' (route c of the stage 1b plan).

    T(node) = R_world(node) + [E_sta(node) - R_lat(node)]

R_world: F2a's recipe (sl_grid.correct: T_B from Grid2Time at B = (station x, y, z_src), plus the slant station delay
tau_sta(p) with p = |grad_h T_B|, event side above the local sediment base) WITHOUT the near-zone replacement, in the
field of the world (the real v0.5.2 field, or a laterally homogeneous test world).
R_lat: the same recipe on the SAME box, lattice, source position and strip, in the station's own column copied
laterally (F2a's lathom field).
E_sta: exact layered first arrival between the station and the node in the station column (top layer continued
upward above the station, as the recipe's event side continues the local top value).
In the lathom world T = E_sta at every node (so a lathom check of D1D is vacuous, AP-04: the checks use other worlds).
Nothing is replaced, so there is no splice. The term in brackets is the recipe's own error in the station's 1-D world
with the sign reversed; it cancels the Podvin-Lecomte start-up and angular lateness to the extent that the error is the
same in the world and in the station column (tested in sl1b_g6.py).

recipe_points(): F2a's recipe at arbitrary lattice nodes (same arithmetic as sl_grid.correct with the near zone off;
checked against sl_grid.correct by check_against_correct()).
"""
from __future__ import annotations

import numpy as np

import sl1b_common as B
import sl1b_exact as E
import sl_grid as G

C, N = B.C, B.N
RE = C.RE


def use_work_cache():
    """Local-column caches of sl_grid go to the stage 1b work folder, never into F2a's."""
    G.WORK = B.cfg()["work"]


def station_col_ext(st, ph, z_top=-6.0, zmax=120.0):
    """Station column (definition in force) with the top layer continued upward to z_top (true km)."""
    zb, vp, vs, kind = C.station_column(st, zmax=zmax)
    v = vp if ph == "P" else vs
    return np.r_[z_top, zb], np.r_[v[0], v]


def exact_table(zb, v, z_end, z_levels, r_max, r_min=0.0, r_fine=10.0, dr_fine=0.02, dr=0.1):
    """Exact first arrival between true depth z_end and each true depth in z_levels, on an r grid (0.02 km below
    10 km, 0.1 km beyond; only [r_min, r_max] is tabulated). Returns (r_grid, table (n_levels, n_r))."""
    rg = np.unique(np.r_[np.arange(0.0, r_fine, dr_fine), np.arange(r_fine, r_max + dr, dr)])
    lo = np.searchsorted(rg, r_min, side="right") - 2
    rg = rg[max(lo, 0):]
    tops, vf = C.flatten_layers(zb, v)
    ze = float(N.flat(z_end))
    out = np.empty((len(z_levels), rg.size))
    for i, z in enumerate(z_levels):
        out[i] = E.first_arrival(tops, vf, float(N.flat(z)), ze, rg)
    return rg, out


def exact_points(zb, v, z_end, z_true, r):
    """Exact times at points (true depth z_true, distance r), by depth level, linear in r on exact_table's grid."""
    z_true = np.asarray(z_true, float)
    r = np.asarray(r, float)
    lev, inv = np.unique(np.round(z_true, 9), return_inverse=True)
    rg, tab = exact_table(zb, v, z_end, lev, float(r.max()) + 0.2, r_min=float(r.min()))
    out = np.empty(r.shape)
    for i in range(lev.size):
        m = inv == i
        out[m] = np.interp(r[m], rg, tab[i])
    return out


def _P(T, I, J, K, dx):
    px = (T[I + 1, J, K].astype(float) - T[I - 1, J, K]) / (2 * dx)
    py = (T[I, J + 1, K].astype(float) - T[I, J - 1, K]) / (2 * dx)
    return np.hypot(px, py)


def recipe_points(st, mode, h, T, ph, I, J, K):
    """F2a's recipe without the near zone at lattice nodes (I, J, K) of T (header h). mode 'lathom' (also the
    laterally homogeneous test worlds: their columns equal the station column above z_src + 1 km) or 'real'."""
    I, J, K = (np.asarray(a, int).ravel() for a in (I, J, K))
    dx = h["dx"]
    x, y = h["x0"] + dx * I, h["y0"] + dx * J
    r = np.hypot(x - st.sx, y - st.sy)
    strip = r <= G.R_STRIP
    if mode == "lathom":
        zbase = np.full(I.size, st.z_bs)
    else:
        cu, ci = np.unique(np.c_[I, J], axis=0, return_inverse=True)
        ci = ci.ravel()
        zbase = G.real_columns(h["x0"] + dx * cu[:, 0], h["y0"] + dx * cu[:, 1])["zb"][ci]
    z_lim = np.where(strip, zbase + st.delta, zbase)
    kb = np.clip(np.ceil((N.flat(z_lim) - h["z0"]) / dx - 1e-9).astype(int), 0, h["nz"] - 2)
    kp = kb + 1
    pt, tt = G.tau_table(st, ph)
    out = np.empty(I.size)
    below = K >= kb
    if below.any():
        b = np.nonzero(below)[0]
        pn = _P(T, I[b], J[b], np.maximum(K[b], kp[b]), dx)
        out[b] = T[I[b], J[b], K[b]] + np.interp(pn, pt, tt)
    a = np.nonzero(~below)[0]
    if a.size:
        # event side: unique columns, as sl_grid.correct
        cu, ci = np.unique(np.c_[I[a], J[a]], axis=0, return_inverse=True)
        ci = ci.ravel()
        first = np.zeros(cu.shape[0], int)
        first[ci[::-1]] = a[::-1]                     # one representative point per column
        kb_c, kp_c = kb[first], kp[first]
        Ic, Jc = cu[:, 0], cu[:, 1]
        p_col = _P(T, Ic, Jc, kp_c, dx)
        Tb = T[Ic, Jc, kb_c] + np.interp(p_col, pt, tt)
        z_top = float(N.unflat(h["z0"])) - 0.02           # as sl_grid.correct (output z0 = grid z0): same z lattice
        z_bot = max(8.0, float(N.unflat(h["z0"] + dx * kb_c.max())) + 0.05)
        xc, yc = h["x0"] + dx * Ic, h["y0"] + dx * Jc
        zl, ul, sf, _ = G.local_columns(st, mode, xc.astype(float), yc.astype(float), ph, z_top, z_bot)
        zf_l = N.flat(zl)
        eta = np.sqrt(np.clip(ul ** 2 - p_col[:, None] ** 2, 0.0, None))
        cum = np.concatenate([np.zeros((cu.shape[0], 1)),
                              np.cumsum(0.5 * (eta[:, 1:] + eta[:, :-1]) * np.diff(zf_l)[None, :], axis=1)], axis=1)

        def cum_at(zf_q, cols):
            i = np.clip(np.searchsorted(zf_l, zf_q), 1, zf_l.size - 1)
            w = (zf_q - zf_l[i - 1]) / (zf_l[i] - zf_l[i - 1])
            return cum[cols, i - 1] * (1 - w) + cum[cols, i] * w

        cidx = np.arange(cu.shape[0])
        cum_kb = cum_at(h["z0"] + dx * kb_c, cidx)
        out[a] = Tb[ci] + cum_kb[ci] - cum_at(h["z0"] + dx * K[a], ci)
    return out


def corners(h, x, y, zf):
    """Lattice corners and trilinear weights of points (x, y, flattened z): I, J, K (n, 8), w (n, 8)."""
    fx, fy, fz = (x - h["x0"]) / h["dx"], (y - h["y0"]) / h["dx"], (zf - h["z0"]) / h["dx"]
    i0, j0, k0 = np.floor(fx).astype(int), np.floor(fy).astype(int), np.floor(fz).astype(int)
    ax, ay, az = fx - i0, fy - j0, fz - k0
    I, J, K, W = [], [], [], []
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                I.append(i0 + di)
                J.append(j0 + dj)
                K.append(k0 + dk)
                W.append((ax if di else 1 - ax) * (ay if dj else 1 - ay) * (az if dk else 1 - az))
    return np.stack(I, 1), np.stack(J, 1), np.stack(K, 1), np.stack(W, 1)


def e_sta_nodes(st, ph, h, I, J, K):
    """E_sta at lattice nodes (exact station-to-node time in the station column, top continued upward)."""
    zb, v = station_col_ext(st, ph)
    x, y = h["x0"] + h["dx"] * np.asarray(I), h["y0"] + h["dx"] * np.asarray(J)
    zt = N.unflat(h["z0"] + h["dx"] * np.asarray(K))
    return exact_points(zb, v, st.z_sta, zt, np.hypot(x - st.sx, y - st.sy))


def check_against_correct(st, mode, h, T, ph, n=4000, seed=3):
    """recipe_points against sl_grid.correct (near zone off) on a small regular output grid: max |difference|."""
    rdir = G.R_DIR
    G.R_DIR = -1.0
    try:
        rng = np.random.default_rng(seed)
        i0 = int(rng.integers(2, h["nx"] - 14))
        j0 = int(rng.integers(2, h["ny"] - 14))
        spec = dict(x0=h["x0"] + h["dx"] * i0, y0=h["y0"] + h["dx"] * j0, z0=h["z0"], nx=10, ny=10,
                    nz=min(h["nz"] - 1, 120), d=h["dx"])
        g, _ = G.correct(st, mode, h, T, ph, spec, near_mode="replace")
    finally:
        G.R_DIR = rdir
    ii, jj, kk = np.meshgrid(np.arange(10) + i0, np.arange(10) + j0, np.arange(spec["nz"]), indexing="ij")
    p = recipe_points(st, mode, h, T, ph, ii.ravel(), jj.ravel(), kk.ravel())
    return float(np.max(np.abs(p - g.ravel().astype(float))))
