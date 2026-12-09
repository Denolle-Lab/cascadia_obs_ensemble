#!/usr/bin/env python
"""F2a stage 1b, step 1(c) cheap test: does the reference-difference route remove the Podvin-Lecomte lateness?

Route 'D1D': T = E_ref + (PL_world - PL_ref): the exact layered time in the station's own column (E_ref) plus the
3-D perturbation computed as the difference of two Grid2Time runs on the SAME lattice, box, source position and strip
(PL_world in the model, PL_ref in the station column copied laterally), so that the lattice and start-up errors cancel
to the extent the two media agree near the source and along the paths.
Non-vacuous test: worlds that differ from the station column below z_src + 1 km (sl1b_worlds 'tile', 'pert',
'otherX'), truth = exact layered time in the world. Raw-solver level: source B, nodes >= 0.5 km below z_src and
>= 4 km from the station, all azimuths, annuli R. Also reports the plain PL error in each world.
Usage: python sl1b_delta_test.py --sta J68C.7D --worlds tile,pert --dx 0.25 --half 62 --zmax 32 --column hung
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
import sl1b_common as B  # noqa: E402
import sl1b_worlds as W  # noqa: E402
import sl1b_exact as E  # noqa: E402
import sl1b_halving as H  # noqa: E402
import sl_grid as G  # noqa: E402

C, N = B.C, B.N
RS = [5, 10, 20, 30, 40, 50, 60]
DZ = [0.5, 1, 3, 6, 10, 20]


def run_pl(st, box, col, ph, wd, tag):
    f = W.field(st, box, col)
    h, T, s = G.grid2time(wd, tag, box, f[ph], ph, st)
    return h, T, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sta", required=True)
    ap.add_argument("--worlds", default="tile,pert")
    ap.add_argument("--dx", type=float, default=0.25)
    ap.add_argument("--half", type=float, default=62.0)
    ap.add_argument("--zmax", type=float, default=32.0)
    ap.add_argument("--column", default="hung")
    ap.add_argument("--phases", default="P,S")
    a = ap.parse_args()
    cf = B.cfg()
    B.set_column(a.column)
    st = C.station(a.sta, 0.0 if C.station(a.sta).land else 2.0)
    box = H.box_square(st, a.dx, a.half, a.zmax)
    wd = cf["work"] / "delta_test" / a.column / f"dx{a.dx:g}" / a.sta
    wd.mkdir(parents=True, exist_ok=True)
    out = cf["run"] / "checks" / "delta_test"
    out.mkdir(parents=True, exist_ok=True)
    cols = {"ref": W.column_world(st, "ref")}
    for w in a.worlds.split(","):
        cols[w] = W.column_world(st, w)
    info = dict(station=st.asdict(), box=box, column=a.column, worlds=list(cols), phases={})
    xs = box["x0"] + box["dx"] * np.arange(box["nx"])
    ys = box["y0"] + box["dx"] * np.arange(box["ny"])
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    r = np.hypot(X - st.sx, Y - st.sy)
    az = np.degrees(np.arctan2(Y - st.sy, X - st.sx)) % 360
    zt = N.unflat(box["z0"] + box["dx"] * np.arange(box["nz"]))
    sel = []
    for dz in DZ:
        k = int(np.argmin(np.abs(zt - (st.z_src + dz))))
        if zt[k] < st.z_src + 0.45:
            k += 1
        for R in RS:
            ii, jj = np.nonzero(np.abs(r - R) <= box["dx"] * 0.51)
            sel.append((k, R, ii, jj))
    for ph in a.phases.split(","):
        T = {}
        for w, col in cols.items():
            t0 = time.time()
            h, T[w], s = run_pl(st, box, col, ph, wd, w)
            info["phases"].setdefault(ph, {})[w] = dict(grid2time_s=round(s, 1))
            for f in wd.glob(f"t_{w}.{ph}.*.time.buf"):
                f.unlink()
        rows = []
        for k, R, ii, jj in sel:
            rr = r[ii, jj]
            ex = {}
            for w, col in cols.items():
                zb, vp, vs = col
                v = vp if ph == "P" else vs
                tops, vf = C.flatten_layers(zb, v)
                ex[w] = E.first_arrival(tops, vf, float(N.flat(zt[k])), float(N.flat(st.z_src)), rr)
            for w in cols:
                if w == "ref":
                    continue
                pl_err = T[w][ii, jj, k] - ex[w]
                d1d = ex["ref"] + (T[w][ii, jj, k].astype(float) - T["ref"][ii, jj, k]) - ex[w]
                rows.append(pd.DataFrame(dict(sta=a.sta, column=a.column, phase=ph, world=w, R=R, r=rr,
                                              dz_src=zt[k] - st.z_src, az=az[ii, jj], off_axis=B.offaxis(az[ii, jj]),
                                              pl_err=pl_err, d1d_err=d1d, world_minus_ref_exact=ex[w] - ex["ref"])))
            rows.append(pd.DataFrame(dict(sta=a.sta, column=a.column, phase=ph, world="ref", R=R, r=rr,
                                          dz_src=zt[k] - st.z_src, az=az[ii, jj], off_axis=B.offaxis(az[ii, jj]),
                                          pl_err=T["ref"][ii, jj, k] - ex["ref"], d1d_err=0.0,
                                          world_minus_ref_exact=0.0)))
        d = pd.concat(rows, ignore_index=True)
        d.to_csv(out / f"d1d_raw_{a.sta}_{a.column}_{ph}_dx{a.dx:g}.csv", index=False, float_format="%.5f")
        print(a.sta, ph, json.dumps(info["phases"][ph]), flush=True)
    (out / f"info_{a.sta}_{a.column}_dx{a.dx:g}.json").write_text(json.dumps(info, indent=1, default=float))


if __name__ == "__main__":
    main()
