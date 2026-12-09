#!/usr/bin/env python
"""F2a stage 1b, step 0 (cheapest test): reproduce VF2a-B's direction-dependent lateness on F2a's shipped laterally
homogeneous check grids ('hung', 0.25 km output nodes), with my own reading.

Reading: grid values at output NODES (no interpolation), so the comparison holds no locator interpolation error.
For each station, nodes in annuli r = R +- 0.13 km (R = 10, 20, 50, 80, 100, 120, 140 km), at depths 2, 5, 10, 20 km
below the station (node nearest), every node of the annulus inside the box; reference = exact first arrival in the
station column (vb_exact through sl_common.exact) at the node's own (r, z). Output: one row per node.
Usage: python sl1b_step0.py --stations J68C.7D,J63B.7D --out <run>/checks/step0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl1b_common as B  # noqa: E402

C, N = B.C, B.N
RS = [10, 20, 50, 80, 100, 120, 140]
H_BSF = [2, 5, 10, 20]


def run(name, out, column="hung"):
    B.set_column(column)
    cf = B.cfg()
    st = C.station(name, 0.0 if C.station(name).land else 2.0)
    base = cf["f2a_work"] / ("hung" if column == "hung" else ".") / "lathom" / ("dx0.25_d0" if st.land else
                                                                                 "dx0.25_d2") / name / "out" / "0.25km"
    rows = []
    for ph in "PS":
        h, t = B.read_grid(base / f"cascadia3d.{ph}.{name}.time")
        zb, v = B.column(st, ph)
        xs = h["x0"] + h["dx"] * np.arange(h["nx"])
        ys = h["y0"] + h["dy"] * np.arange(h["ny"])
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        r = np.hypot(X - st.sx, Y - st.sy)
        az = np.degrees(np.arctan2(Y - st.sy, X - st.sx)) % 360
        zf = h["z0"] + h["dz"] * np.arange(h["nz"])
        zt = N.unflat(zf)
        for hb in H_BSF:
            k = int(np.argmin(np.abs(zt - (st.z_sta + hb))))
            for R in RS:
                m = np.abs(r - R) <= 0.13
                if not m.any():
                    continue
                ii, jj = np.nonzero(m)
                te = B.exact_from(zb, v, st.z_sta, np.full(ii.size, zt[k]), r[ii, jj])
                tg = t[ii, jj, k].astype(float)
                rows.append(pd.DataFrame(dict(sta=name, column=column, phase=ph, R=R, r=r[ii, jj], h_bsf=zt[k] - st.z_sta,
                                              az=az[ii, jj], off_axis=B.offaxis(az[ii, jj]), t_grid=tg, t_exact=te,
                                              dt=tg - te)))
    d = pd.concat(rows, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / f"step0_nodes_{name}_{column}.csv", index=False, float_format="%.5f")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations", default="J68C.7D,J63B.7D")
    ap.add_argument("--out", required=True)
    ap.add_argument("--column", default="hung")
    a = ap.parse_args()
    out = Path(a.out)
    allr = []
    for s in a.stations.split(","):
        allr.append(run(s, out, a.column))
    d = pd.concat(allr)
    d["axis"] = np.where(d.off_axis <= 2, "on (<=2 deg)", np.where(d.off_axis <= 10, "2-10 deg",
                                                                   np.where(d.off_axis <= 20, "10-20 deg", "20-45 deg")))
    d["dir"] = np.where((d.az <= 2) | (d.az >= 358), "east", np.where(np.abs(d.az - 180) <= 2, "west", "other"))
    s = (d.groupby(["sta", "phase", "R", "axis"]).dt.agg(["count", "median", lambda a: np.quantile(np.abs(a), 0.95)])
         .rename(columns={"<lambda_0>": "p95abs"}).reset_index())
    s.to_csv(out / f"step0_summary_{a.column}.csv", index=False, float_format="%.4f")
    e = d[d.dir != "other"].groupby(["sta", "phase", "R", "dir"]).dt.agg(["count", "median"]).reset_index()
    e.to_csv(out / f"step0_east_west_{a.column}.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(s.to_string())
    print(e.to_string())


if __name__ == "__main__":
    main()
