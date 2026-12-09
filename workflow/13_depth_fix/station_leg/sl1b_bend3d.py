#!/usr/bin/env python
"""F2a stage 1b (draft/test run): G6 of the D1D T_B term in the REAL 3-D v0.5.2 model against an independent code of a
different family (ray bending, sl1b_bend), at the real tile picks (PRIVATE rows; real azimuths and distances).

Per station and phase, rows = tile picks whose source lies 0.5 km or more below z_src (T_B level: the station leg is
the 1-D station column by construction and is checked in the swap worlds, sl1b_g6):
  d1d   = trilinear at the source of T_B,real + E_B - T_B,lat   (E_B: exact from B in the station column; T_B,real:
          F2a's real Grid2Time grid; T_B,lat: the stage 1b build's lathom grid on the same box)
  plain = trilinear T_B,real (F2a's T_B)
  bend  = bending time from B to the source in the continuous v0.5.2 model (1 km x 0.2 km point samples)
Self-check first (rule R2): bending in the station column copied laterally against exact times from B at the same rows;
the bending reference is used only if its error there is within a quarter of G6.
Outputs: checks/bend3d/rows_<column>_<station>_PRIVATE.csv, checks/bend3d/summary_<column>.csv.
Usage: python sl1b_bend3d.py --column hung --sta J69C.7D[,...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl1b_bend as BD  # noqa: E402
import sl1b_common as B  # noqa: E402
import sl1b_recipe as RC  # noqa: E402

C, N = B.C, B.N
QUARTER = {"P": (0.005, 0.0125), "S": (0.00875, 0.021875)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--column", default="hung")
    ap.add_argument("--sta", required=True)
    ap.add_argument("--dxy", type=float, default=1.0)
    a = ap.parse_args()
    cf = B.cfg()
    B.set_column(a.column)
    pk = pd.read_csv(cf["run"] / "tables" / "pick_rows_PRIVATE.csv")
    out = cf["run"] / "checks" / "bend3d"
    out.mkdir(parents=True, exist_ok=True)
    for sta in a.sta.split(","):
        land = C.station(sta).land
        st = C.station(sta, 0.0 if land else 2.0)
        delta = 0.0 if land else 2.0
        p = pk[(pk.station == sta) & (pk.z_true >= st.z_src + 0.5)].reset_index(drop=True)
        if p.empty:
            continue
        zfB = float(N.flat(st.z_src))
        zf_max = float(N.flat(p.z_true.max())) + 40.0
        x0, x1 = min(st.sx, p.x.min()) - 10, max(st.sx, p.x.max()) + 10
        y0, y1 = min(st.sy, p.y.min()) - 10, max(st.sy, p.y.max()) + 10
        greal, t_sample = None, 0.0
        rows = []
        for ph in "PS":
            q = p[p.phase == ph]
            if q.empty:
                continue
            A = np.tile([st.sx, st.sy, zfB], (len(q), 1))
            Z = np.c_[q.x.values, q.y.values, N.flat(q.z_true.values)]
            zb, vp, vs, _ = C.station_column(st, zmax=130.0)
            v = vp if ph == "P" else vs
            # exact from B in the station column, at the sources and at the grid corners
            tops, vf = C.flatten_layers(zb, v)
            exB = np.array([BD_exact(tops, vf, z, zfB, r) for z, r in zip(q.z_true.values, q.r.values)])
            gcol = BD.sample_column(zb, v, np.floor(x0), np.ceil(x1), np.floor(y0), np.ceil(y1), zf_max)
            t1 = time.time()
            Tcol, _ = BD.first_arrival(A, Z, gcol, zmin=zfB - 0.5)
            reuse = None
            other = out / f"rows_{'gap' if a.column == 'hung' else 'hung'}_{sta}_PRIVATE.csv"
            if other.exists():                     # bending in the real model does not depend on the column
                o = pd.read_csv(other)
                o = o[(o.sta == sta) & (o.phase == ph)].set_index("pid")
                if set(q.pid) <= set(o.index):
                    reuse = o.loc[q.pid.values]
            if reuse is not None:
                Treal, arg = reuse.bend_real.values, reuse.bend_start.values
            else:
                if greal is None:
                    t0 = time.time()
                    greal = BD.sample_real(np.floor(x0), np.ceil(x1), np.floor(y0), np.ceil(y1), zf_max, dxy=a.dxy)
                    t_sample = time.time() - t0
                Treal, arg = BD.first_arrival(A, Z, greal[ph], zmin=zfB - 0.5)
            t_bend = time.time() - t1
            # grids
            src = Path(cf["f2a_work"]) / "real" / f"dx0.25_d{delta:g}" / sta
            hr, Tr = B.read_grid(src / f"t_g.{ph}.{sta}.time")
            hl, Tl = B.read_grid(Path(cf["work"]) / "build" / a.column / sta / f"t_lat.{ph}.{sta}.time")
            I, J, K, Wt = RC.corners(hr, Z[:, 0], Z[:, 1], Z[:, 2])
            zt_n = N.unflat(hr["z0"] + hr["dx"] * K.ravel())
            r_n = np.hypot(hr["x0"] + hr["dx"] * I.ravel() - st.sx, hr["y0"] + hr["dx"] * J.ravel() - st.sy)
            EB = RC.exact_points(zb, v, st.z_src, zt_n, r_n).reshape(I.shape)
            tr = Tr[I, J, K].astype(float)
            tl = Tl[I, J, K].astype(float)
            d1d = (Wt * (tr + EB - tl)).sum(1)
            plain = (Wt * tr).sum(1)
            rows.append(pd.DataFrame(dict(sta=sta, column=a.column, phase=ph, pid=q.pid.values, r=q.r.values,
                                          z_true=q.z_true.values, h_bsf=q.h_bsf.values, az=q.az.values,
                                          exact_col=exB, bend_col=Tcol, bend_real=Treal, bend_start=arg,
                                          d1d=d1d, plain=plain, bend_s=round(t_bend, 1),
                                          sample_s=round(t_sample, 1))))
            print(sta, a.column, ph, len(q), "bend", round(t_bend, 1), "s", flush=True)
        d = pd.concat(rows, ignore_index=True)
        d.to_csv(out / f"rows_{a.column}_{sta}_PRIVATE.csv", index=False, float_format="%.5f")
    summarise(out, a.column)


def BD_exact(tops, vf, z_true, zfB, r):
    import sl1b_exact as E
    return E.first_arrival(tops, vf, float(N.flat(z_true)), zfB, np.array([r]))[0]


def summarise(out, column):
    d = pd.concat([pd.read_csv(f) for f in sorted(out.glob(f"rows_{column}_*_PRIVATE.csv"))], ignore_index=True)
    rows = []

    def st_(x):
        x = np.asarray(x, float)
        return dict(n=int(x.size), median=round(float(np.median(x)), 5),
                    p95abs=round(float(np.percentile(np.abs(x), 95)), 5), maxabs=round(float(np.abs(x).max()), 5))

    for (sta, ph), g in list(d.groupby(["sta", "phase"])) + [(("ALL", ph), g) for ph, g in d.groupby("phase")]:
        selfc = st_(g.bend_col - g.exact_col)
        valid = abs(selfc["median"]) <= QUARTER[ph][0] and selfc["p95abs"] <= QUARTER[ph][1]
        dd, pp = st_(g.d1d - g.bend_real), st_(g.plain - g.bend_real)
        tol = B.G6[ph]
        rows.append(dict(station=sta, column=column, phase=ph, n=selfc["n"], bend_selfcheck_median=selfc["median"],
                         bend_selfcheck_p95abs=selfc["p95abs"], bend_valid=valid,
                         d1d_minus_bend_median=dd["median"], d1d_minus_bend_p95abs=dd["p95abs"],
                         d1d_minus_bend_maxabs=dd["maxabs"],
                         plain_minus_bend_median=pp["median"], plain_minus_bend_p95abs=pp["p95abs"],
                         verdict=("no reference (bending self-check failed)" if not valid else
                                  "pass" if abs(dd["median"]) <= tol[0] and dd["p95abs"] <= tol[1] else "fail")))
    S = pd.DataFrame(rows)
    S.to_csv(out / f"summary_{column}.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
