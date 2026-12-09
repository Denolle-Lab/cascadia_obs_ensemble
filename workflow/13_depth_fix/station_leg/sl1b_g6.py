#!/usr/bin/env python
"""F2a stage 1b (draft/test run), step 3: forward check G6 of the D1D recipe at the tile's real geometry, 0-360 deg.

Rows: every tile pick of the station and phase (its epicentral distance r and its source's true depth, PRIVATE
table from sl1b_pickgeom.py) x 72 azimuths (0, 5, ..., 355 deg) around the station; picks whose source lies less
than 0.25 km below the station are excluded and counted.
Worlds (sl1b_worlds): 'ref' (the station column copied laterally; F2a's lathom world) and the test worlds; the
station's own column is kept above z_src + 1 km in every world.
Per world W and phase: Grid2Time (production binary, GT_PLFD 1e-3) from B on a square box around the station
(+-(r_max + margin), to the production depth z' = 82 km or the deepest source + 2.5 km if deeper), the recipe without near zone at the 8 lattice corners of
each row (sl1b_recipe.recipe_points), then trilinear as NLLoc reads:
  cand  = sum_c w_c [R_W(c) + E_sta(c) - R_ref(c)]      (D1D)
  plain = sum_c w_c R_W(c)                                (F2a's recipe, near zone off)
  truth = exact first arrival in W between the station and the row point (sl1b_exact)
Near-zone rows (r <= 8 km and source above z_src + 2 km) are flagged; the pass statistic excludes them.
Outputs (run folder, PRIVATE rows): checks/g6/rows_<sta>_<column>.csv.gz, checks/g6/info_<sta>_<column>.json.
Usage: python sl1b_g6.py --sta J68C.7D --column hung --worlds tile,otherOZB.CN,pert
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl1b_common as B  # noqa: E402
import sl1b_exact as E  # noqa: E402
import sl1b_halving as H  # noqa: E402
import sl1b_recipe as RC  # noqa: E402
import sl1b_worlds as W  # noqa: E402
import sl_grid as G  # noqa: E402

C, N = B.C, B.N
AZ = np.arange(0.0, 360.0, 5.0)
R_NEAR, Z_NEAR = 8.0, 2.0


def field_phase(st, box, col, ph):
    """SLOW_LEN of one phase of a laterally homogeneous world (as sl1b_worlds.field, one phase at a time)."""
    dx = box["dx"]
    xc = box["x0"] + dx * (np.arange(box["nx"]) + 0.5)
    yc = box["y0"] + dx * (np.arange(box["ny"]) + 0.5)
    strip = np.hypot(xc[:, None] - st.sx, yc[None, :] - st.sy) <= G.R_STRIP
    zc, zs = G.cell_depths(box["z0"], box["nz"], dx)
    m = np.isfinite(zs)
    prof = W.profiles(st, col, np.where(m, zs, 1.0).ravel())
    n = "PS".index(ph)
    vo = np.where(m.ravel(), prof["out"][n], np.nan).reshape(box["nz"], -1)
    vst = np.where(m.ravel(), prof["strip"][n], np.nan).reshape(box["nz"], -1)
    lo, ls = G.slow_len(vo, zc, dx), G.slow_len(vst, zc, dx)
    f = np.empty((box["nx"], box["ny"], box["nz"]), "<f4")
    f[:] = lo[None, None, :]
    f[strip] = ls[None, :]
    return f


def grid2time(wd, tag, box, f, ph, st, nll_bin):
    """Grid2Time as sl_grid.grid2time, but the time grid is returned as a read-only memmap (large boxes)."""
    wd.mkdir(parents=True, exist_ok=True)
    root = wd / f"mod_{tag}.{ph}.mod"
    f.tofile(f"{root}.buf")
    Path(f"{root}.hdr").write_text(f"{box['nx']} {box['ny']} {box['nz']}  {box['x0']:f} {box['y0']:f} {box['z0']:f}  "
                                   f"{box['dx']:f} {box['dx']:f} {box['dx']:f} SLOW_LEN FLOAT\nTRANSFORM  NONE\n")
    ctl = wd / f"g2t_{tag}_{ph}.in"
    zf = float(N.flat(st.z_src))
    ctl.write_text(f"CONTROL 1 54321\nTRANS NONE\nGTFILES mod_{tag} t_{tag} {ph}\nGTMODE GRID3D ANGLES_NO\n"
                   f"GTSRCE {st.name} XYZ {st.sx:.6f} {st.sy:.6f} {zf:.6f} 0.0\nGT_PLFD 1.0e-3 0\n")
    t0 = time.time()
    with open(wd / f"g2t_{tag}_{ph}.log", "w") as fo:
        subprocess.run(["nice", "-n", "15", str(Path(nll_bin) / "Grid2Time"), ctl.name], cwd=wd, stdout=fo,
                       stderr=subprocess.STDOUT, check=True)
    os.remove(f"{root}.buf")
    for extra in wd.glob(f"t_{tag}.{ph}.mod.*"):
        extra.unlink()
    base = wd / f"t_{tag}.{ph}.{st.name}.time"
    h = N.read_hdr(f"{base}.hdr")
    T = np.memmap(f"{base}.buf", dtype="<f4", mode="r", shape=(h["nx"], h["ny"], h["nz"]))
    return h, T, time.time() - t0, base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sta", required=True)
    ap.add_argument("--column", default="hung")
    ap.add_argument("--worlds", default="tile,otherOZB.CN")
    ap.add_argument("--dx", type=float, default=0.25)
    ap.add_argument("--margin", type=float, default=8.0)
    ap.add_argument("--phases", default="P,S")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    cf = B.cfg()
    B.set_column(a.column)
    RC.use_work_cache()
    st = C.station(a.sta, 0.0 if C.station(a.sta).land else 2.0)
    pk = pd.read_csv(cf["run"] / "tables" / "pick_rows_PRIVATE.csv")
    pk = pk[pk.station == a.sta]
    worlds = [w for w in a.worlds.split(",") if w]
    if a.sta == "OZB.CN":
        worlds = [("otherJ69C.7D" if w == "otherOZB.CN" else w) for w in worlds]
    cols = {"ref": W.column_world(st, "ref")}
    for w in worlds:
        cols[w] = W.column_world(st, w)
    half = float(pk.r.max()) + a.margin
    # depth of the box: the production depth (sl_grid.ZMAX_REAL, flattened), or deeper if a source needs it. A box cut
    # just below the deepest source truncates long-range first-arrival paths (first pass: J61C P -1.35 s), and the
    # production grids are built to ZMAX_REAL, so the check uses the same depth.
    zmax = max(float(G.ZMAX_REAL), float(N.flat(float(pk.z_true.max()) + 2.5)))
    box = H.box_square(st, a.dx, half, zmax)
    wd = cf["work"] / "g6" / a.column / a.sta
    out = cf["run"] / "checks" / "g6"
    out.mkdir(parents=True, exist_ok=True)
    info = dict(station=st.asdict(), column=a.column, box=box, worlds=["ref"] + worlds, azimuths=len(AZ),
                cells=int(box["nx"] * box["ny"] * box["nz"]), phases={}, utc_start=time.strftime("%FT%T%z"))
    rows_all = []
    for ph in a.phases.split(","):
        p = pk[pk.phase == ph]
        keep = p.z_true >= st.z_sta + 0.25
        pinfo = dict(picks=int(len(p)), excluded_above_station=int((~keep).sum()), g2t_s={})
        p = p[keep].reset_index(drop=True)
        if len(p) == 0:
            info["phases"][ph] = pinfo
            continue
        # rows
        th = np.radians(AZ)
        rr = np.repeat(p.r.values, AZ.size)
        zz = np.repeat(p.z_true.values, AZ.size)
        azr = np.tile(AZ, len(p))
        x = st.sx + rr * np.cos(np.tile(th, len(p)))
        y = st.sy + rr * np.sin(np.tile(th, len(p)))
        zf = N.flat(zz)
        Ts, hs, bases = {}, {}, []
        for w in ["ref"] + worlds:
            f = field_phase(st, box, cols[w], ph)
            hs[w], Ts[w], secs, base = grid2time(wd, w, box, f, ph, st, cf["nll_bin"])
            del f
            bases.append(base)
            pinfo["g2t_s"][w] = round(secs, 1)
        h = hs["ref"]
        I, J, K, Wt = RC.corners(h, x, y, zf)
        assert I.min() >= 1 and J.min() >= 1 and I.max() < h["nx"] - 1 and J.max() < h["ny"] - 1
        assert K.max() < h["nz"] - 1
        t0 = time.time()
        pinfo["recipe_vs_correct_maxabs"] = RC.check_against_correct(st, "lathom", h, Ts["ref"], ph, seed=7)
        R_ref = RC.recipe_points(st, "lathom", h, Ts["ref"], ph, I, J, K).reshape(I.shape)
        Es = RC.e_sta_nodes(st, ph, h, I.ravel(), J.ravel(), K.ravel()).reshape(I.shape)
        corr = Es - R_ref
        pinfo["eval_ref_s"] = round(time.time() - t0, 1)
        near = (rr <= R_NEAR) & (zz < st.z_src + Z_NEAR)
        for w in ["ref"] + worlds:
            t1 = time.time()
            Rw = R_ref if w == "ref" else RC.recipe_points(st, "lathom", h, Ts[w], ph, I, J, K).reshape(I.shape)
            zb, vp, vs = cols[w]
            v = vp if ph == "P" else vs
            tops, vf = C.flatten_layers(zb, v)
            truth_p = np.array([E.first_arrival(tops, vf, float(N.flat(z)), float(N.flat(st.z_sta)), np.array([r]))[0]
                                for r, z in zip(p.r.values, p.z_true.values)])
            truth = np.repeat(truth_p, AZ.size)
            cand = (Wt * (Rw + corr)).sum(1)
            plain = (Wt * Rw).sum(1)
            rows_all.append(pd.DataFrame(dict(
                sta=a.sta, column=a.column, phase=ph, world=w, pid=np.repeat(p.pid.values, AZ.size), r=rr, z_true=zz,
                h_bsf=np.repeat(p.h_bsf.values, AZ.size), below_sta=zz - st.z_sta, az=azr, off_axis=B.offaxis(azr),
                near=near, truth=truth, cand_dt=cand - truth, plain_dt=plain - truth)))
            pinfo.setdefault("eval_s", {})[w] = round(time.time() - t1, 1)
        if not a.keep:
            for base in bases:
                for ext in ("buf", "hdr"):
                    Path(f"{base}.{ext}").unlink(missing_ok=True)
        del Ts
        info["phases"][ph] = pinfo
        print(a.sta, a.column, ph, json.dumps(pinfo), flush=True)
    d = pd.concat(rows_all, ignore_index=True)
    d.to_csv(out / f"rows_{a.sta}_{a.column}.csv.gz", index=False, float_format="%.5f")
    summ = []
    for (ph, w), g in d.groupby(["phase", "world"]):
        far = g[~g.near]
        s = B.g6_stats(far.cand_dt, ph)
        s0 = B.g6_stats(far.plain_dt, ph)
        summ.append(dict(phase=ph, world=w, rows=int(len(g)), near_rows=int(g.near.sum()), cand=s, plain=s0))
    info["summary"] = summ
    info["utc_end"] = time.strftime("%FT%T%z")
    (out / f"info_{a.sta}_{a.column}.json").write_text(json.dumps(info, indent=1, default=float))
    for s in summ:
        print(s["phase"], s["world"], s["rows"], "cand", s["cand"]["median"], s["cand"]["p95abs"], s["cand"]["verdict"],
              "| plain", s["plain"]["median"], s["plain"]["p95abs"], flush=True)


if __name__ == "__main__":
    main()
