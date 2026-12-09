#!/usr/bin/env python
"""F2a stage 1: corrected NonLinLoc time grids for OBS in v0.5.2 (option b of the F2a card), and their 3D check copies.

Recipe, per station and phase (option b' of the F2a card; see sl_common for the station column):
1. Field (cell-centred, Earth-flattened SLOW_LEN = dx exp(-z'/Re) <1/v>, the slowness mean of sub-samples every
   0.05 km in cells above 20 km z', the centre value below), at dx = 0.25 km on a lattice with integer-km origin:
   - outside the strip zone: v0.5.2 below the merged surface; water (P 1.5, S 0.4) or air (0.3) above it, as in the
     production fields;
   - strip zone (columns within R_STRIP km of the station): v0.5.2's value just below z_src (= local base + delta)
     everywhere above that depth (no water, no sediment, no gradient near the source), v0.5.2 below.
2. Grid2Time (production binary, Podvin-Lecomte, GT_PLFD 1e-3), source B at the station's (x, y) and
   z_src = z_bs + DELTA_OBS (2 km below the hung sediment base at OBS; at the station on land); no Richardson step.
   The source sits below the slow top because Podvin-Lecomte start-up lateness grows when the source is in or just
   under a strong gradient (S +0.067 s at the sediment base, +0.020 s 2 km below it, 0.25 km cells).
3. Every output node N (a subset of the computational nodes):
   - at or below the first computational node k_b under the local v0.5.2 sediment base (under base + delta in the
     strip zone): T(N) = T_B(N) + tau_sta(p), p = |grad_h T_B| (central differences, at k_b + 1 or deeper), tau_sta
     the slant (tau-p) time of the station column from z_sta to z_src;
   - above it (the event in or above the local sediment, or in the strip fill):
       T(N) = T_B(k_b) + tau_sta(p_col) + int_{z_N}^{z(k_b)} sqrt(u_loc^2 - p_col^2) dz'
     with u_loc the local v0.5.2 column (its top value continued above the seafloor, as v052_model returns);
   - near zone, r <= R_DIR km and from the local seafloor down to z_src + Z_NEAR: the exact first arrival in the
     station column (vb_exact) replaces the above (near_mode 'replace'), because there rays need not pass below z_src
     under the station; above the seafloor the column value is continued with the local top slowness. This zone is
     1D by construction (sl_lateral.py, sl_nearcheck.py measure what that costs in 3D).
4. Output: NLL TIME FLOAT grids on the production tile LOCGRID box at 1, 0.5 and 0.25 km nodes, station line = the
   production (x, y) and the flattened inventory depth. Only the 0.25 km nodes pass G6 (sl_check.py).
Modes: 'real' (v0.5.2 in 3D, tile box output) and 'lathom' (the station column copied laterally, for the forward
check against exact layered times at the production lateral offsets).
Usage:
  python sl_grid.py field --dx 0.25 [--tag obs|land --stations ...]   # union field for the tile stations (real mode)
  python sl_grid.py station --sta J69C.7D --dx 0.25 --mode real|lathom [--delta 2] [--near replace|min]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl_common as C  # noqa: E402

N = C.N
RE = C.RE
NLL_BIN = Path("/wd1/mdenolle_data/reloc_v5/src/NonLinLoc/src/bin")
WORK = Path(os.environ.get("F2A_WORK", "/wd4/mdenolle_depthfix/F/F2a"))
FLUID = {"P": {"water": 1.5, "air": 0.3}, "S": {"water": 0.4, "air": 0.3}}
TILE_BOX = dict(x0=-283.0, y0=396.0, z0=-5.0, nx=66, ny=66, nz=86, d=1.0)  # LOCGRID of tile t10_45 (v63 nlloc.in)
TRANSFORM = ("TRANSFORM  LAMBERT RefEllipsoid WGS-84  LatOrig 45.000000  LongOrig -125.800000  FirstStdParal 41.000000"
             "  SecondStdParal 49.000000  RotCW 0.000000")
R_STRIP = 3.0
R_DIR = 8.0           # near zone: exact first arrival in the station column (see correct())
Z_NEAR = 2.0          # ... from the local seafloor down to z_src + Z_NEAR
DELTA_OBS = 2.0       # Grid2Time source this far below the sediment base at OBS (0 at land stations)
Z_SUB = 20.0          # cells with centre z' above this are sub-sampled
SUB = 0.05
MARGIN = 10.0
ZMAX_REAL = 82.0
LATHOM = dict(west=25.0, east=155.0, ns=25.0, zmax=45.0)


# ---------------------------------------------------------------- velocities per (column, true depth)
def fluid_v(ph, z):
    return np.where(z < 0, FLUID[ph]["air"], FLUID[ph]["water"])


def real_columns(x, y, delta=0.0):
    """Per column: merged surface sf (km bsl), v0.5.2 sediment base zb, the fill depth zf = zb + delta and the
    v0.5.2 velocities just below it (cp, cs)."""
    import v052_model as V
    sf = -V.surface_km(x, y)
    cp, cs, zb, sed = C.crust_top(x, y, sf)
    if delta > 0:
        cp, cs = C.model_v(x, y, zb + delta + 1e-4, sf=sf)
    return dict(sf=sf, zb=zb, zf=zb + delta, cp=cp, cs=cs, sed=sed)


def real_velocity(x, y, z, cols, strip):
    """(vp, vs) at columns (x, y: (n,)) and true depths z ((n, m)); strip: (n,) bool."""
    vp, vs = C.model_v(x[:, None], y[:, None], z, sf=cols["sf"][:, None])
    above_sf = z < cols["sf"][:, None]
    above_b = z < cols["zf"][:, None]
    s = strip[:, None]
    vp = np.where(s & above_b, cols["cp"][:, None], np.where(above_sf, fluid_v("P", z), vp))
    vs = np.where(s & above_b, cols["cs"][:, None], np.where(above_sf, fluid_v("S", z), vs))
    return vp, vs


def station_profiles(st, z):
    """Laterally homogeneous copy of the station column at true depths z (m,): (outside, strip) x (vp, vs)."""
    zb, vp, vs, kind = C.station_column(st, zmax=max(100.0, float(z.max()) + 1))
    k = np.clip(np.searchsorted(zb, z, side="right") - 1, 0, len(vp) - 1)
    vpo, vso = vp[k].copy(), vs[k].copy()
    top = z < st.z_sta
    vpo[top], vso[top] = fluid_v("P", z[top]), fluid_v("S", z[top])
    vps, vss = vp[k].copy(), vs[k].copy()
    up = z < st.z_src
    vps[up], vss[up] = C.value_below(zb, vp, st.z_src), C.value_below(zb, vs, st.z_src)
    return dict(out=(vpo, vso), strip=(vps, vss))


def cell_depths(z0, nz, dx):
    """Flattened cell centres and the true depths of their sub-samples ((nz, nsub) with NaN padding)."""
    zc = z0 + dx * (np.arange(nz) + 0.5)
    nsub = max(1, int(round(dx / SUB)))
    off = dx * ((np.arange(nsub) + 0.5) / nsub - 0.5)
    zs = zc[:, None] + off[None, :]
    zs = np.where(zc[:, None] < Z_SUB, zs, np.where(np.arange(nsub)[None, :] == 0, zc[:, None], np.nan))
    return zc, N.unflat(zs)


def slow_len(v_sub, zc, dx):
    """SLOW_LEN of cells from sub-sample true velocities ((..., nz, nsub), NaN = unused)."""
    return (dx * np.nanmean(1.0 / v_sub, axis=-1) * np.exp(-zc / RE)).astype("<f4")


# ---------------------------------------------------------------- union field (real mode)
def union_box(stations, dx):
    xs = [C.station(s).sx for s in stations] + [TILE_BOX["x0"], TILE_BOX["x0"] + (TILE_BOX["nx"] - 1) * TILE_BOX["d"]]
    ys = [C.station(s).sy for s in stations] + [TILE_BOX["y0"], TILE_BOX["y0"] + (TILE_BOX["ny"] - 1) * TILE_BOX["d"]]
    x0, x1 = np.floor(min(xs) - MARGIN - 2), np.ceil(max(xs) + MARGIN + 2)
    y0, y1 = np.floor(min(ys) - MARGIN - 2), np.ceil(max(ys) + MARGIN + 2)
    nx, ny = int(round((x1 - x0) / dx)) + 1, int(round((y1 - y0) / dx)) + 1
    nz = int(round((ZMAX_REAL - TILE_BOX["z0"]) / dx)) + 1
    return dict(x0=float(x0), y0=float(y0), z0=TILE_BOX["z0"], nx=nx, ny=ny, nz=nz, dx=dx)


def _field_chunk(args):
    i0, i1, box = args
    dx = box["dx"]
    xc = box["x0"] + dx * (np.arange(i0, i1) + 0.5)
    yc = box["y0"] + dx * (np.arange(box["ny"]) + 0.5)
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    x, y = X.ravel(), Y.ravel()
    cols = real_columns(x, y)
    zc, zs = cell_depths(box["z0"], box["nz"], dx)
    m = np.isfinite(zs).ravel()
    zz = zs.ravel()[m]
    vp, vs = real_velocity(x, y, np.broadcast_to(zz, (x.size, zz.size)), cols, np.zeros(x.size, bool))
    out = {}
    for ph, v in (("P", vp), ("S", vs)):
        full = np.full((x.size, m.size), np.nan)
        full[:, m] = v
        out[ph] = slow_len(full.reshape(x.size, box["nz"], -1), zc, dx).reshape(i1 - i0, box["ny"], box["nz"])
    return i0, i1, out, {k: cols[k].reshape(i1 - i0, box["ny"]).astype("f8") for k in ("sf", "zb", "cp", "cs", "sed")}


def build_field(dx, stations, nproc=4, tag="obs"):
    from multiprocessing import Pool
    box = union_box(stations, dx)
    fd = WORK / "fields" / f"dx{dx:g}_{tag}"
    fd.mkdir(parents=True, exist_ok=True)
    mm = {ph: np.lib.format.open_memmap(fd / f"field.{ph}.npy", mode="w+", dtype="<f4",
                                        shape=(box["nx"], box["ny"], box["nz"])) for ph in "PS"}
    colarr = {k: np.lib.format.open_memmap(fd / f"col_{k}.npy", mode="w+", dtype="f8", shape=(box["nx"], box["ny"]))
              for k in ("sf", "zb", "cp", "cs", "sed")}
    step = max(1, int(4.0 / dx))
    jobs = [(i, min(i + step, box["nx"]), box) for i in range(0, box["nx"], step)]
    t0 = time.time()
    with Pool(nproc) as pool:
        for n, (i0, i1, out, cols) in enumerate(pool.imap_unordered(_field_chunk, jobs)):
            for ph in "PS":
                mm[ph][i0:i1] = out[ph]
            for k in colarr:
                colarr[k][i0:i1] = cols[k]
            if n % 10 == 0:
                print(f"field dx {dx}: {n + 1}/{len(jobs)} chunks, {time.time() - t0:.0f} s", flush=True)
    for a in list(mm.values()) + list(colarr.values()):
        a.flush()
    (fd / "box.json").write_text(json.dumps(dict(box, stations=stations, r_strip=R_STRIP, sub=SUB, z_sub=Z_SUB,
                                                 fluid=FLUID, built=time.strftime("%Y-%m-%d %H:%M:%S %Z")), indent=1))
    print("field done", box, f"{time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- per-station computational grid
def comp_box(st, dx, mode):
    if mode == "lathom":
        x0 = np.floor(st.sx - LATHOM["west"])
        y0 = np.floor(st.sy - LATHOM["ns"])
        nx = int(round((np.ceil(st.sx + LATHOM["east"]) - x0) / dx)) + 1
        ny = int(round((np.ceil(st.sy + LATHOM["ns"]) - y0) / dx)) + 1
        nz = int(round((LATHOM["zmax"] - TILE_BOX["z0"]) / dx)) + 1
        return dict(x0=float(x0), y0=float(y0), z0=TILE_BOX["z0"], nx=nx, ny=ny, nz=nz, dx=dx)
    xs = [st.sx, TILE_BOX["x0"], TILE_BOX["x0"] + (TILE_BOX["nx"] - 1) * TILE_BOX["d"]]
    ys = [st.sy, TILE_BOX["y0"], TILE_BOX["y0"] + (TILE_BOX["ny"] - 1) * TILE_BOX["d"]]
    x0, x1 = np.floor(min(xs) - MARGIN), np.ceil(max(xs) + MARGIN)
    y0, y1 = np.floor(min(ys) - MARGIN), np.ceil(max(ys) + MARGIN)
    nz = int(round((ZMAX_REAL - TILE_BOX["z0"]) / dx)) + 1
    return dict(x0=float(x0), y0=float(y0), z0=TILE_BOX["z0"], nx=int(round((x1 - x0) / dx)) + 1,
                ny=int(round((y1 - y0) / dx)) + 1, nz=nz, dx=dx)


def station_field(st, box, mode):
    """SLOW_LEN fields {P, S} (nx, ny, nz) for the station's computational box, with the strip zone."""
    dx = box["dx"]
    xc = box["x0"] + dx * (np.arange(box["nx"]) + 0.5)
    yc = box["y0"] + dx * (np.arange(box["ny"]) + 0.5)
    r = np.hypot(xc[:, None] - st.sx, yc[None, :] - st.sy)
    strip = r <= R_STRIP
    zc, zs = cell_depths(box["z0"], box["nz"], dx)
    m = np.isfinite(zs)
    out = {}
    if mode == "lathom":
        prof = station_profiles(st, np.where(m, zs, 1.0).ravel())
        for n, ph in enumerate("PS"):
            vo = np.where(m.ravel(), prof["out"][n], np.nan).reshape(box["nz"], -1)
            vs_ = np.where(m.ravel(), prof["strip"][n], np.nan).reshape(box["nz"], -1)
            lo, ls = slow_len(vo, zc, dx), slow_len(vs_, zc, dx)
            out[ph] = np.where(strip[:, :, None], ls[None, None, :], lo[None, None, :]).astype("<f4")
        return out, dict(strip_columns=int(strip.sum()))
    for fd in sorted((WORK / "fields").glob(f"dx{dx:g}_*")):
        ub = json.loads((fd / "box.json").read_text())
        i0 = int(round((box["x0"] - ub["x0"]) / dx))
        j0 = int(round((box["y0"] - ub["y0"]) / dx))
        if i0 >= 0 and j0 >= 0 and i0 + box["nx"] <= ub["nx"] and j0 + box["ny"] <= ub["ny"]:
            break
    else:
        raise SystemExit(f"{st.name}: no union field at dx {dx} holds the box {box}")
    for ph in "PS":
        u = np.load(fd / f"field.{ph}.npy", mmap_mode="r")
        out[ph] = np.array(u[i0:i0 + box["nx"], j0:j0 + box["ny"], :box["nz"]])
    ii, jj = np.nonzero(strip)
    x, y = xc[ii], yc[jj]
    cols = real_columns(x, y, st.delta)
    mm = m.ravel()
    zz = zs.ravel()[mm]
    vp, vs = real_velocity(x, y, np.broadcast_to(zz, (x.size, zz.size)), cols, np.ones(x.size, bool))
    for ph, v in (("P", vp), ("S", vs)):
        full = np.full((x.size, mm.size), np.nan)
        full[:, mm] = v
        out[ph][ii, jj, :] = slow_len(full.reshape(x.size, box["nz"], -1), zc, dx)
    return out, dict(strip_columns=int(strip.sum()), union_field=str(fd), union_offset=[i0, j0])


def grid2time(wd, tag, box, field, ph, st):
    wd.mkdir(parents=True, exist_ok=True)
    root = wd / f"mod_{tag}.{ph}.mod"
    field.tofile(f"{root}.buf")
    Path(f"{root}.hdr").write_text(f"{box['nx']} {box['ny']} {box['nz']}  {box['x0']:f} {box['y0']:f} {box['z0']:f}  "
                                   f"{box['dx']:f} {box['dx']:f} {box['dx']:f} SLOW_LEN FLOAT\nTRANSFORM  NONE\n")
    ctl = wd / f"g2t_{tag}_{ph}.in"
    zf = float(N.flat(st.z_src))
    ctl.write_text(f"CONTROL 1 54321\nTRANS NONE\nGTFILES mod_{tag} t_{tag} {ph}\nGTMODE GRID3D ANGLES_NO\n"
                   f"GTSRCE {st.name} XYZ {st.sx:.6f} {st.sy:.6f} {zf:.6f} 0.0\nGT_PLFD 1.0e-3 0\n")
    t0 = time.time()
    with open(wd / f"g2t_{tag}_{ph}.log", "w") as f:
        subprocess.run(["nice", "-n", "15", str(NLL_BIN / "Grid2Time"), ctl.name], cwd=wd, stdout=f,
                       stderr=subprocess.STDOUT, check=True)
    base = wd / f"t_{tag}.{ph}.{st.name}.time"
    h = N.read_hdr(f"{base}.hdr")
    t = np.fromfile(f"{base}.buf", "<f4").reshape(h["nx"], h["ny"], h["nz"])
    os.remove(f"{root}.buf")
    return h, t, time.time() - t0


# ---------------------------------------------------------------- station-leg correction
def tau_table(st, ph, pmax=1.5, n=6001):
    zb, vp, vs, kind = C.station_column(st)
    v = vp if ph == "P" else vs
    p = np.linspace(0.0, pmax, n)
    t = C.tau(zb, v, st.z_sta, st.z_src, p) if st.z_src > st.z_sta else np.zeros(n)
    return p, t


def local_columns(st, mode, x, y, ph, z_top, z_bot, dz=0.01):
    """Local true column (u' flattened slowness) at columns (x, y) on true depths z_top..z_bot (step dz); returns z
    (m,), u' (n, m), seafloor and v0.5.2 base per column."""
    z = np.arange(z_top, z_bot + dz, dz)
    if mode == "lathom":
        zb, vp, vs, kind = C.station_column(st)
        v = vp if ph == "P" else vs
        k = np.clip(np.searchsorted(zb, z, side="right") - 1, 0, len(v) - 1)
        vv = np.where(z < st.z_sta, v[0], v[k])
        u = np.broadcast_to((RE - z) / (RE * vv), (x.size, z.size))
        return z, u, np.full(x.size, st.z_sta), np.full(x.size, st.z_bs)
    import hashlib as _h
    key = _h.md5(np.r_[x, y, z].astype("f8").tobytes()).hexdigest()[:16]
    cf = WORK / "fields" / f"localcols_{key}.npz"
    if cf.exists():
        d = np.load(cf)
        vp, vs, sf, zb = d["vp"], d["vs"], d["sf"], d["zb"]
    else:
        cols = real_columns(x, y)
        sf, zb = cols["sf"], cols["zb"]
        vp, vs = np.empty((x.size, z.size), "f4"), np.empty((x.size, z.size), "f4")
        for a in range(0, x.size, 2000):
            b = min(a + 2000, x.size)
            vp[a:b], vs[a:b] = C.model_v(x[a:b, None], y[a:b, None], z[None, :], sf=sf[a:b, None])  # top continued
        cf.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cf, vp=vp, vs=vs, sf=sf, zb=zb)
    vv = (vp if ph == "P" else vs).astype("f8")
    return z, (RE - z[None, :]) / (RE * vv), sf, zb


def correct(st, mode, h, T, ph, out_spec, near_mode="replace"):
    """Corrected times at the output nodes (out_spec: x0, y0, z0, nx, ny, nz, d) from the Grid2Time grid T (header
    h, source B at the station's (x, y) and z_src = z_bs + delta). Returns (grid, diagnostics).
    - nodes at or below k_b: T_B(N) + tau_sta(p_N); k_b = first computational node at/below z_lim, where z_lim is
      the local v0.5.2 sediment base outside the strip zone and the fill depth (base + delta) inside it;
    - nodes above k_b (in the sediment, or in the strip fill): T_B(k_b) + tau_sta(p_col)
      + int_{z_N}^{z(k_b)} sqrt(u_loc^2 - p_col^2) dz' (local column, its top value continued above the seafloor);
    - near zone (r <= R_DIR) between the local seafloor and z_src + Z_NEAR: exact first arrival in the station column
      in place of the above (near_mode 'replace', default) or as the minimum ('min'); there, rays need not pass below
      z_src under the station and the slant decomposition has its largest second-order error. Above the seafloor the
      column value is continued with the local top slowness."""
    dx = h["dx"]
    i_o = np.rint((out_spec["x0"] + out_spec["d"] * np.arange(out_spec["nx"]) - h["x0"]) / dx).astype(int)
    j_o = np.rint((out_spec["y0"] + out_spec["d"] * np.arange(out_spec["ny"]) - h["y0"]) / dx).astype(int)
    k_o = np.rint((out_spec["z0"] + out_spec["d"] * np.arange(out_spec["nz"]) - h["z0"]) / dx).astype(int)
    assert i_o.min() >= 1 and j_o.min() >= 1 and i_o.max() < h["nx"] - 1 and j_o.max() < h["ny"] - 1, "output box"
    assert k_o.max() < h["nz"]
    I, J = np.meshgrid(i_o, j_o, indexing="ij")
    Ir, Jr = I.ravel(), J.ravel()
    xo, yo = h["x0"] + dx * Ir, h["y0"] + dx * Jr
    zo_f = h["z0"] + dx * k_o                                             # flattened node depths
    zo = N.unflat(zo_f)
    ncol = xo.size
    cidx = np.arange(ncol)
    px = (T[Ir + 1, Jr, :] - T[Ir - 1, Jr, :]) / (2 * dx)
    py = (T[Ir, Jr + 1, :] - T[Ir, Jr - 1, :]) / (2 * dx)
    P = np.hypot(px, py)                                                  # (ncol, nz_comp)
    del px, py
    pt, tt = tau_table(st, ph)
    r = np.hypot(xo - st.sx, yo - st.sy)
    strip = r <= R_STRIP
    if mode == "lathom":
        zbase = np.full(ncol, st.z_bs)
    else:
        zbase = real_columns(xo, yo)["zb"]
    z_lim = np.where(strip, zbase + st.delta, zbase)
    kb = np.clip(np.ceil((N.flat(z_lim) - h["z0"]) / dx - 1e-9).astype(int), 0, h["nz"] - 2)
    kp = kb + 1
    p_col = P[cidx, kp]
    Tb = T[Ir, Jr, kb] + np.interp(p_col, pt, tt)
    out = np.empty((ncol, k_o.size))
    for n, k in enumerate(k_o):
        below = k >= kb
        if below.any():
            pn = P[cidx[below], np.maximum(k, kp[below])]
            out[below, n] = T[Ir[below], Jr[below], k] + np.interp(pn, pt, tt)
    # event side above k_b
    z_top = float(N.unflat(min(out_spec["z0"], h["z0"]))) - 0.02
    z_bot = max(8.0, float(N.unflat(h["z0"] + dx * kb.max())) + 0.05)     # fixed in real mode: shared column cache
    zl, ul, sf, _ = local_columns(st, mode, xo, yo, ph, z_top, z_bot)
    zf_l = N.flat(zl)
    eta = np.sqrt(np.clip(ul ** 2 - p_col[:, None] ** 2, 0.0, None))
    cum = np.concatenate([np.zeros((ncol, 1)), np.cumsum(0.5 * (eta[:, 1:] + eta[:, :-1]) * np.diff(zf_l)[None, :],
                                                         axis=1)], axis=1)
    del eta

    def cum_at(zf_q, cols=cidx):
        zf_q = np.broadcast_to(np.asarray(zf_q, float), cols.shape)
        i = np.clip(np.searchsorted(zf_l, zf_q), 1, zf_l.size - 1)
        w = (zf_q - zf_l[i - 1]) / (zf_l[i] - zf_l[i - 1])
        return cum[cols, i - 1] * (1 - w) + cum[cols, i] * w

    cum_kb = cum_at(h["z0"] + dx * kb)
    for n, k in enumerate(k_o):
        above = k < kb
        if above.any():
            c = cidx[above]
            out[c, n] = Tb[c] + cum_kb[c] - cum_at(zo_f[n], c)
    # near zone between the local seafloor and z_src
    near = r <= R_DIR
    zbS, vpS, vsS, _ = C.station_column(st)
    vS = vpS if ph == "P" else vsS
    n_near = n_lower = n_formula_early = 0
    worst_early = 0.0
    for n, k in enumerate(k_o):
        sel = near & (zo[n] >= sf) & (zo[n] < st.z_src + Z_NEAR)
        if not sel.any():
            continue
        te = C.exact(zbS, vS, max(float(zo[n]), st.z_sta + 1e-6), st.z_sta, r[sel])
        n_near += int(sel.sum())
        d = out[sel, n] - te
        n_lower += int((d > 0).sum())
        n_formula_early += int((d < -0.01).sum())
        worst_early = min(worst_early, float(d.min()))
        out[sel, n] = te if near_mode == "replace" else np.minimum(out[sel, n], te)
    # above the local seafloor (near zone): continue from the first node at/below the seafloor
    for c in np.nonzero(near)[0]:
        ks = np.nonzero(zo >= sf[c])[0]
        if ks.size == 0 or ks[0] == 0:
            continue
        k1 = ks[0]
        cz = cum_at(zo_f[:k1 + 1], np.full(k1 + 1, c))
        out[c, :k1] = out[c, k1] - (cz[k1] - cz[:k1])
    diag = dict(n_columns=int(ncol), near_mode=near_mode, n_near_nodes=n_near, n_near_exact_lower=n_lower,
                n_near_formula_early_gt_0p01=n_formula_early, near_formula_minus_exact_min=round(worst_early, 4),
                p_col_range=[float(p_col.min()), float(p_col.max())], tau_sta_vertical=float(tt[0]),
                kb_range=[int(kb.min()), int(kb.max())])
    return out.reshape(out_spec["nx"], out_spec["ny"], out_spec["nz"]).astype("<f4"), diag


def write_grid(path_root, g, spec, st):
    Path(f"{path_root}.buf").parent.mkdir(parents=True, exist_ok=True)
    g.astype("<f4").tofile(f"{path_root}.buf")
    Path(f"{path_root}.hdr").write_text(
        f"{spec['nx']} {spec['ny']} {spec['nz']} {spec['x0']:f} {spec['y0']:f} {spec['z0']:f} {spec['d']:f} "
        f"{spec['d']:f} {spec['d']:f} TIME FLOAT\n{st.name} {st.sx:f} {st.sy:f} {float(N.flat(st.z_sta)):f}\n"
        f"{TRANSFORM}\n")


def out_specs(st, box, mode):
    if mode == "real":
        t = TILE_BOX
        out = {}
        for d in (1.0, 0.5, 0.25):
            if d >= box["dx"]:
                m = int(round(1.0 / d))
                out[f"{d:g}km"] = dict(x0=t["x0"], y0=t["y0"], z0=t["z0"], nx=m * (t["nx"] - 1) + 1,
                                       ny=m * (t["ny"] - 1) + 1, nz=m * (t["nz"] - 1) + 1, d=d)
        return out
    specs = {}
    for d in sorted({1.0, 0.5, box["dx"]}, reverse=True):
        lab = f"{d:g}km"
        if d < box["dx"]:
            continue
        x0, y0 = box["x0"] + d, box["y0"] + d
        nx = int((box["x0"] + box["dx"] * (box["nx"] - 2) - x0) // d) + 1
        ny = int((box["y0"] + box["dx"] * (box["ny"] - 2) - y0) // d) + 1
        nz = int((box["z0"] + box["dx"] * (box["nz"] - 1) - box["z0"]) // d) + 1
        specs[lab] = dict(x0=x0, y0=y0, z0=box["z0"], nx=nx, ny=ny, nz=min(nz, int(40.0 / d) + 1), d=d)
    return specs


def run_station(name, dx, mode, phases, delta=None, near_mode="replace"):
    if delta is None:
        delta = 0.0 if C.station(name).land else DELTA_OBS
    st = C.station(name, delta)
    box = comp_box(st, dx, mode)
    wd = WORK / mode / f"dx{dx:g}_d{delta:g}" / name
    wd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fields, finfo = station_field(st, box, mode)
    info = dict(station=st.asdict(), mode=mode, dx=dx, box=box, field=finfo, r_strip=R_STRIP, r_dir=R_DIR, z_near=Z_NEAR,
                near_mode=near_mode, column=C.COLUMN,
                field_s=round(time.time() - t0, 1), phases={})
    for ph in phases:
        h, T, g2t_s = grid2time(wd, "g", box, fields[ph], ph, st)
        info["phases"][ph] = dict(grid2time_s=round(g2t_s, 1))
        for lab, spec in out_specs(st, box, mode).items():
            t1 = time.time()
            g, diag = correct(st, mode, h, T, ph, spec, near_mode)
            root = wd / "out" / lab / f"cascadia3d.{ph}.{name}.time"
            write_grid(root, g, spec, st)
            info["phases"][ph][lab] = dict(diag, spec=spec, md5=C.md5(f"{root}.buf"), correct_s=round(time.time() - t1, 1))
        print(name, mode, dx, ph, json.dumps(info["phases"][ph])[:300], flush=True)
    (wd / "info.json").write_text(json.dumps(info, indent=1, default=float))
    return info


def recorrect_station(name, dx, src_work, phases, delta=None, near_mode="replace"):
    """Real mode with another station-column definition (C.COLUMN): the Grid2Time field T_B does not depend on it
    (v0.5.2 as built below z_src, the strip fill, the source at z_src = z_bs + delta), so T_B is read from an earlier
    real run (src_work) and only the station leg, the event side and the near zone are recomputed."""
    if delta is None:
        delta = 0.0 if C.station(name).land else DELTA_OBS
    st = C.station(name, delta)
    src = Path(src_work) / "real" / f"dx{dx:g}_d{delta:g}" / name
    info0 = json.loads((src / "info.json").read_text())
    for k in ("sx", "sy", "z_src", "z_sta"):
        assert abs(info0["station"][k] - getattr(st, k)) < 1e-6, (k, info0["station"][k], getattr(st, k))
    assert info0["near_mode"] == near_mode and info0["r_strip"] == R_STRIP
    box = info0["box"]
    wd = WORK / "real" / f"dx{dx:g}_d{delta:g}" / name
    wd.mkdir(parents=True, exist_ok=True)
    info = dict(station=st.asdict(), mode="real", dx=dx, box=box, field=info0["field"], r_strip=R_STRIP, r_dir=R_DIR,
                z_near=Z_NEAR, near_mode=near_mode, column=C.COLUMN, t_b_from=str(src), phases={})
    for ph in phases:
        base = src / f"t_g.{ph}.{name}.time"
        h = N.read_hdr(f"{base}.hdr")
        T = np.fromfile(f"{base}.buf", "<f4").reshape(h["nx"], h["ny"], h["nz"])
        info["phases"][ph] = dict(t_b_md5=C.md5(f"{base}.buf"))
        for lab, spec in out_specs(st, box, "real").items():
            t1 = time.time()
            g, diag = correct(st, "real", h, T, ph, spec, near_mode)
            root = wd / "out" / lab / f"cascadia3d.{ph}.{name}.time"
            write_grid(root, g, spec, st)
            info["phases"][ph][lab] = dict(diag, spec=spec, md5=C.md5(f"{root}.buf"), correct_s=round(time.time() - t1, 1))
        print(name, "recorrect", C.COLUMN, ph, json.dumps(info["phases"][ph])[:200], flush=True)
    (wd / "info.json").write_text(json.dumps(info, indent=1, default=float))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["field", "station", "recorrect"])
    ap.add_argument("--from", dest="src", default=None, help="recorrect: WORK folder of the real run holding T_B")
    ap.add_argument("--dx", type=float, default=0.5)
    ap.add_argument("--sta", default="")
    ap.add_argument("--mode", default="real", choices=["real", "lathom"])
    ap.add_argument("--phases", default="P,S")
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--delta", type=float, default=None, help="default: DELTA_OBS at OBS, 0 at land stations")
    ap.add_argument("--near", default="replace", choices=["min", "replace"])
    ap.add_argument("--stations", default=",".join(C.TILE_OBS))
    ap.add_argument("--tag", default="obs")
    a = ap.parse_args()
    if a.cmd == "field":
        build_field(a.dx, a.stations.split(","), a.nproc, a.tag)
    elif a.cmd == "recorrect":
        for s in a.sta.split(","):
            recorrect_station(s, a.dx, a.src, a.phases.split(","), a.delta, a.near)
    else:
        for s in a.sta.split(","):
            run_station(s, a.dx, a.mode, a.phases.split(","), a.delta, a.near)


if __name__ == "__main__":
    main()
