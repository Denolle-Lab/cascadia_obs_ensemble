#!/usr/bin/env python
"""F2a stage 1, internal check of the near zone in 3D (sl_grid.correct treats r <= R_DIR, from the local seafloor down
to z_src + Z_NEAR, as the station's own 1D column; v0.5.2 varies laterally there, sl_lateral.py).

Check: Grid2Time (the production binary) with the source AT the station, on fine local grids (0.125 and 0.0625 km;
VW2-A found a plain 0.125 km grid converged for v0.5.2), in two models on the same box:
  'real'   : v0.5.2 in 3D, fluid above the seafloor, the seafloor raised or lowered to the station's inventory depth
             at the station and blended back to the merged surface by 1 km (sf + d max(0, 1 - r)); in every column
             the sediment is hung from that seafloor and the crust stays at v0.5.2's depth (crust-top value in any
             gap), i.e. the corrected grids' station column (sl_common.station_column) at the station; with the
             'hung' column definition (F2A_COLUMN) sediment and crust both follow the check seafloor;
  'lathom' : the station column (sl_common.station_column) copied laterally, fluid above the station depth.
In 'lathom' the exact layered time (vb_exact) is known: fine_lathom - exact is the fine grid's own error in the same
column. The near-zone error of the corrected 'real' grid is estimated as
  (corrected_real - fine_real) + (fine_lathom - exact)       [fine-grid error assumed equal in the two models],
at the corrected grid's 0.25 km nodes within R_CHECK km of the station, from the local seafloor down to
z_src + Z_NEAR + 2 km. Same code family (Podvin-Lecomte) as the corrected grids: internal evidence only.

Usage:
  python sl_nearcheck.py build   --sta J69C.7D [--dxs 0.125,0.0625]   # fine grids under WORK/nearcheck/<sta>
  python sl_nearcheck.py compare --sta J69C.7D --out <study>/F/F2a/checks/nearzone
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import sl_common as C
import sl_grid as G

N = C.N
R_CHECK = 12.0
HALF = 13.0
LAT = 0.25                    # corrected-grid output lattice (tile box at 0.25 km)
BLEND = 1.0                   # km, seafloor blend radius around the station


def fine_box(st, dxf):
    t = G.TILE_BOX
    x0 = t["x0"] + LAT * np.floor((st.sx - HALF - t["x0"]) / LAT)
    y0 = t["y0"] + LAT * np.floor((st.sy - HALF - t["y0"]) / LAT)
    z0 = -1.0 if not st.land else -2.0
    zmax = float(N.flat(st.z_src + G.Z_NEAR + 4.0))     # room for turning rays to r = R_CHECK
    n = int(round(2 * HALF / dxf)) + 1
    nz = int(np.ceil((zmax - z0) / dxf)) + 1
    return dict(x0=float(x0), y0=float(y0), z0=z0, nx=n, ny=n, nz=nz, dx=dxf)


def sf_check(st, x, y):
    import v052_model as V
    r = np.hypot(x - st.sx, y - st.sy)
    return -V.surface_km(x, y) + st.d * np.clip(1.0 - r / BLEND, 0.0, None)


def model_fields(st, box, kind):
    dx = box["dx"]
    xc = box["x0"] + dx * (np.arange(box["nx"]) + 0.5)
    yc = box["y0"] + dx * (np.arange(box["ny"]) + 0.5)
    zc, zs = G.cell_depths(box["z0"], box["nz"], dx)
    m = np.isfinite(zs).ravel()
    zz = zs.ravel()[m]
    out = {ph: np.empty((box["nx"], box["ny"], box["nz"]), "<f4") for ph in "PS"}
    if kind == "lathom":
        prof = G.station_profiles(st, zz)["out"]
        for n, ph in enumerate("PS"):
            full = np.full(m.size, np.nan)
            full[m] = prof[n]
            out[ph][:] = G.slow_len(full.reshape(box["nz"], -1), zc, dx)[None, None, :]
        return out
    for i in range(box["nx"]):
        x = np.full(box["ny"], xc[i])
        sfc = sf_check(st, x, yc)                       # seafloor of the check model (the station depth at r = 0)
        cols = G.real_columns(x, yc)                    # merged surface sf, v0.5.2 base zb, crust-top values
        sfm, sed = cols["sf"][:, None], cols["sed"][:, None]
        Z = np.broadcast_to(zz, (box["ny"], zz.size))
        # as sl_common.station_column, in every column: sediment hung from the check seafloor, v0.5.2 (merged
        # surface) below the hung base, its crust-top value in the gap above v0.5.2's own base
        vp, vs = C.model_v(x[:, None], yc[:, None], Z, sf=sfm)
        hp, hs = C.model_v(x[:, None], yc[:, None], Z, sf=sfc[:, None])
        hung = Z < sfc[:, None] + sed
        gap = (~hung) & (Z < sfm + sed)
        if C.COLUMN == "hung":                          # the whole rule column follows the check seafloor
            hung, gap = np.ones(Z.shape, bool), np.zeros(Z.shape, bool)
        above = Z < sfc[:, None]
        for ph, v, hv, cv in (("P", vp, hp, cols["cp"]), ("S", vs, hs, cols["cs"])):
            v = np.where(hung, hv, np.where(gap, cv[:, None], v))
            v = np.where(above, G.fluid_v(ph, Z), v)
            full = np.full((box["ny"], m.size), np.nan)
            full[:, m] = v
            out[ph][i] = G.slow_len(full.reshape(box["ny"], box["nz"], -1), zc, dx)
    return out


def build(name, dxs):
    st0 = C.station(name, 0.0 if C.station(name).land else G.DELTA_OBS)
    st_src = dataclasses.replace(st0, delta=-st0.sed)          # Grid2Time source at z_sta
    assert abs(st_src.z_src - st0.z_sta) < 1e-9
    wd = G.WORK / "nearcheck" / name
    info = dict(station=st0.asdict(), source_depth=st_src.z_src, blend_km=BLEND, half_km=HALF, runs={})
    for dxf in dxs:
        box = fine_box(st0, dxf)
        for kind in ("lathom", "real"):
            t0 = time.time()
            f = model_fields(st0, box, kind)
            tm = time.time() - t0
            for ph in "PS":
                h, T, s = G.grid2time(wd / f"{kind}_dx{dxf:g}", "f", box, f[ph], ph, st_src)
                info["runs"][f"{kind}_dx{dxf:g}_{ph}"] = dict(box=box, model_s=round(tm, 1), grid2time_s=round(s, 1))
                print(name, kind, dxf, ph, f"model {tm:.0f} s g2t {s:.0f} s", flush=True)
            del f
    (wd / "info.json").write_text(json.dumps(info, indent=1, default=float))


def read(root):
    h = N.read_hdr(f"{root}.hdr")
    return h, np.fromfile(f"{root}.buf", "<f4").reshape(h["nx"], h["ny"], h["nz"])


def at_nodes(h, T, x, y, zf):
    """Values of a time grid at points that are nodes of it (x, y, flattened zf), else NaN."""
    i = (x - h["x0"]) / h["dx"]
    j = (y - h["y0"]) / h["dx"]
    k = (zf - h["z0"]) / h["dx"]
    ii, jj, kk = np.rint(i).astype(int), np.rint(j).astype(int), np.rint(k).astype(int)
    ok = (np.abs(i - ii) < 1e-4) & (np.abs(j - jj) < 1e-4) & (np.abs(k - kk) < 1e-4) & (ii >= 0) & (jj >= 0) & \
         (kk >= 0) & (ii < h["nx"]) & (jj < h["ny"]) & (kk < h["nz"])
    v = np.full(x.shape, np.nan)
    v[ok] = T[ii[ok], jj[ok], kk[ok]]
    return v


def compare(name, out, dxs, corrected_dir):
    delta = 0.0 if C.station(name).land else G.DELTA_OBS
    st = C.station(name, delta)
    wd = G.WORK / "nearcheck" / name
    od = Path(out) / name
    od.mkdir(parents=True, exist_ok=True)
    # nodes of the 0.25 km lattice within R_CHECK, from 1 km above the shallowest local seafloor to z_src + Z_NEAR + 2
    t = G.TILE_BOX
    xs = t["x0"] + LAT * np.arange(np.ceil((st.sx - R_CHECK - t["x0"]) / LAT), np.floor((st.sx + R_CHECK - t["x0"]) / LAT) + 1)
    ys = t["y0"] + LAT * np.arange(np.ceil((st.sy - R_CHECK - t["y0"]) / LAT), np.floor((st.sy + R_CHECK - t["y0"]) / LAT) + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    r = np.hypot(X - st.sx, Y - st.sy)
    X, Y, r = X[r <= R_CHECK], Y[r <= R_CHECK], r[r <= R_CHECK]
    sf = sf_check(st, X, Y)
    cols = G.real_columns(X, Y)
    zf_nodes = t["z0"] + LAT * np.arange(int((N.flat(st.z_src + G.Z_NEAR + 2.0) - t["z0"]) / LAT) + 1)
    zf_nodes = zf_nodes[N.unflat(zf_nodes) >= min(sf.min(), st.z_sta) - 0.01]
    rows = []
    for ph in "PS":
        hc, Tc = read(Path(corrected_dir) / "out" / "0.25km" / f"cascadia3d.{ph}.{name}.time")
        zbS, vpS, vsS, _ = C.station_column(st)
        vS = vpS if ph == "P" else vsS
        for zf in zf_nodes:
            z = float(N.unflat(zf))
            sel = z >= sf                                   # in the solid in the 'real' check model
            if not sel.any():
                continue
            d = dict(station=name, phase=ph, x=X[sel], y=Y[sel], r=r[sel], z=z, h_bsf_local=z - sf[sel],
                     z_minus_zsrc=z - st.z_src, below_local_base=z >= cols["zb"][sel])
            d["t_corrected"] = at_nodes(hc, Tc, X[sel], Y[sel], np.full(sel.sum(), zf))
            # exact in the station column (the lathom truth) where the node is below the station depth
            zq = max(z, st.z_sta + 1e-6)
            rg = np.arange(0.0, R_CHECK + 0.02, 0.01)        # exact on a 10 m range grid, linear in between
            d["t_exact_station_column"] = np.interp(r[sel], rg, C.exact(zbS, vS, zq, st.z_sta, rg))
            for dxf in dxs:
                for kind in ("lathom", "real"):
                    hf, Tf = read(wd / f"{kind}_dx{dxf:g}" / f"t_f.{ph}.{name}.time")
                    d[f"t_{kind}_{dxf:g}"] = at_nodes(hf, Tf, X[sel], Y[sel], np.full(sel.sum(), zf))
                    del Tf
            rows.append(pd.DataFrame(d))
        del Tc
    df = pd.concat(rows, ignore_index=True)
    best = f"{min(dxs):g}"
    # fine-grid error in the station column; nodes above the station depth (water in 'lathom') take the value of the
    # shallowest node below it in the same column
    fe = (df[f"t_lathom_{best}"] - df.t_exact_station_column).where(df.z >= st.z_sta + 0.01)
    df["fine_err_lathom"] = fe
    df = df.sort_values(["phase", "x", "y", "z"])
    df["fine_err_lathom_filled"] = df.groupby(["phase", "x", "y"]).fine_err_lathom.transform(lambda a: a.bfill())
    df["corr_minus_fine_real"] = df.t_corrected - df[f"t_real_{best}"]
    df["err_est"] = df.corr_minus_fine_real + df.fine_err_lathom_filled
    if len(dxs) > 1:
        coarse = f"{max(dxs):g}"
        df["fine_conv_real"] = df[f"t_real_{coarse}"] - df[f"t_real_{best}"]
        df["fine_conv_lathom"] = df[f"t_lathom_{coarse}"] - df[f"t_lathom_{best}"]
    df.to_csv(od / "nearzone_nodes.csv", index=False, float_format="%.5f")
    df["zone"] = np.where((df.r <= G.R_DIR) & (df.z < st.z_src + G.Z_NEAR), "near_zone", "ring_or_below")
    df["rbin"] = pd.cut(df.r, [-0.1, 2, 4, 6, 8, 10, 12])
    df["hbin"] = pd.cut(df.h_bsf_local, [-0.01, 0.5, 1, 2, 4, 8])
    summ = []
    for keys, g in df[df.h_bsf_local >= 0.5].groupby(["phase", "zone"]):
        e = g.err_est.dropna()
        tol = C.G6[keys[0]]
        summ.append(dict(station=name, phase=keys[0], zone=keys[1], n=int(e.size), median=round(float(e.median()), 4),
                         p95abs=round(float(e.abs().quantile(0.95)), 4), maxabs=round(float(e.abs().max()), 4),
                         passes=bool(abs(e.median()) <= tol[0] and e.abs().quantile(0.95) <= tol[1]),
                         fine_err_lathom_median=round(float(g.fine_err_lathom.median()), 4),
                         fine_err_lathom_p95abs=round(float(g.fine_err_lathom.abs().quantile(0.95)), 4),
                         fine_conv_real_p95abs=round(float(g.fine_conv_real.abs().quantile(0.95)), 4)
                         if "fine_conv_real" in g else None))
    s = pd.DataFrame(summ)
    s.to_csv(od / "nearzone_summary.csv", index=False)
    bins = (df[df.h_bsf_local >= 0.5].groupby(["phase", "rbin", "hbin"], observed=True)
            .err_est.agg(["size", "median", lambda a: a.abs().quantile(0.95)]).reset_index())
    bins.columns = ["phase", "rbin", "hbin", "n", "median", "p95abs"]
    bins.to_csv(od / "nearzone_bins.csv", index=False, float_format="%.4f")
    print(s.to_string(), flush=True)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "compare"])
    ap.add_argument("--sta", required=True)
    ap.add_argument("--dxs", default="0.125,0.0625")
    ap.add_argument("--out")
    ap.add_argument("--corrected")
    a = ap.parse_args()
    dxs = [float(v) for v in a.dxs.split(",")]
    for name in a.sta.split(","):
        if a.cmd == "build":
            build(name, dxs)
        else:
            delta = 0.0 if C.station(name).land else G.DELTA_OBS
            cd = a.corrected or str(G.WORK / "real" / f"dx0.25_d{delta:g}" / name)
            compare(name, a.out, dxs, cd)


if __name__ == "__main__":
    main()
