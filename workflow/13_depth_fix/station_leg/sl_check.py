#!/usr/bin/env python
"""F2a stage 1: forward check (rule G6) of the corrected station-leg grids in laterally homogeneous copies of each
station column, with the station at its production lateral offset and inventory depth (sl_grid.py --mode lathom).

Sources: azimuth 0 (east) at 0-150 km, azimuths 45, 90, 180 and 270 at 0-22 km; depths 0.5-27 km below the
station (the F1 set; 0.25 km reported apart as in-sediment sources). Candidates: the delivered grids read
trilinearly as NLLoc does (1 km and 0.5 km nodes). References: vb_exact (VW2-B) in the station column and
`seismo forward reference --flatten --interp step` on the same layers; `seismo forward compare` (G6 tolerances) on
both, with the compared rows counted here as well (a 0-row verdict is a failure).
Usage: python sl_check.py --dx 0.5 --out <study>/F/F2a/checks/forward/lathom [--stations ...]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl_common as C  # noqa: E402
import sl_grid as G  # noqa: E402

N = C.N
DIST = np.array([0, 0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12.5, 15, 17.5, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 110,
                 120, 130, 140, 150], float)
AZ = [(0.0, DIST), (45.0, DIST[DIST <= 22]), (90.0, DIST[(DIST <= 22) & (DIST > 0)]),
      (180.0, DIST[(DIST <= 22) & (DIST > 0)]), (270.0, DIST[(DIST <= 22) & (DIST > 0)])]
H_BSF = [0.25, 0.5, 1, 2, 4, 7, 10, 15, 20, 27]
H_OFF = 0.0013          # sources kept off layer interfaces (P-DF3: locate1d is too slow on an interface)
TOL = ["P:0.02:0.05", "S:0.035:0.0875"]


def read_grid(root):
    h = N.read_hdr(f"{root}.hdr")
    return h, np.fromfile(f"{root}.buf", "<f4").reshape(h["nx"], h["ny"], h["nz"])


def trilinear(h, t, x, y, zf):
    from scipy.ndimage import map_coordinates
    c = np.vstack([(x - h["x0"]) / h["dx"], (y - h["y0"]) / h["dy"], (zf - h["z0"]) / h["dz"]])
    ok = (c[0] >= 0) & (c[0] <= h["nx"] - 1) & (c[1] >= 0) & (c[1] <= h["ny"] - 1) & (c[2] >= 0) & (c[2] <= h["nz"] - 1)
    out = np.full(x.shape, np.nan)
    out[ok] = map_coordinates(t, c[:, ok], order=1, mode="nearest")
    return out


def seismo(*args):
    p = subprocess.run(["seismo", *args], capture_output=True, text=True)
    try:
        return p.returncode, json.loads(p.stdout)
    except json.JSONDecodeError:
        return p.returncode, {"stdout": p.stdout[-2000:], "stderr": p.stderr[-2000:]}


def stats(d):
    out = {}
    for ph, g in d.groupby("phase"):
        a = g.dt.dropna()
        tol = C.G6[ph]
        out[ph] = dict(n=int(a.size), median=round(float(a.median()), 4) if a.size else None,
                       p95abs=round(float(a.abs().quantile(0.95)), 4) if a.size else None,
                       maxabs=round(float(a.abs().max()), 4) if a.size else None,
                       passes=bool(a.size > 0 and abs(a.median()) <= tol[0] and a.abs().quantile(0.95) <= tol[1]))
    return out


def one(name, dx, out, delta=None):
    if delta is None:
        delta = 0.0 if C.station(name).land else G.DELTA_OBS
    st = C.station(name, delta)
    wd = G.WORK / "lathom" / f"dx{dx:g}_d{delta:g}" / name
    od = out / name
    od.mkdir(parents=True, exist_ok=True)
    rows = []
    n = 0
    for az, Xs in AZ:
        for X in Xs:
            for h in H_BSF:
                rows.append(dict(event_id=f"e{n:04d}", az=az, X=float(X), h_bsf=h,
                                 x=st.sx + X * np.cos(np.radians(az)), y=st.sy + X * np.sin(np.radians(az)),
                                 z=st.z_sta + h + H_OFF))
                n += 1
    src = pd.DataFrame(rows)
    zb, vp, vs, kind = C.station_column(st)
    res = dict(station=st.asdict(), dx=dx, n_sources=len(src))
    # exact (vb) per unique (phase, depth)
    ex = []
    for ph, v in (("P", vp), ("S", vs)):
        for h, g in src.groupby("h_bsf"):
            Xu = np.unique(g.X.values)
            t = C.exact(zb, v, st.z_sta + h + H_OFF, st.z_sta, Xu)
            ex.append(pd.DataFrame(dict(phase=ph, h_bsf=h, X=Xu, t_vb=t)))
    ex = pd.concat(ex)
    # seismo forward reference on the same layers (step)
    pd.DataFrame(dict(depth_km=np.round(zb[:-1], 6), vp=vp, vs=vs)).to_csv(od / "model_station_column.csv", index=False)
    geo = []
    for ph in ("P", "S"):
        geo.append(pd.DataFrame(dict(event_id=src.event_id, station=name, phase=ph,
                                     source_depth_km=np.round(src.z, 6), receiver_depth_km=round(st.z_sta, 6),
                                     distance_km=src.X)))
    geo = pd.concat(geo, ignore_index=True)
    geo.to_csv(od / "geometry.csv", index=False)
    rc, j = seismo("forward", "reference", "--model", str(od / "model_station_column.csv"), "--geometry",
                   str(od / "geometry.csv"), "--interp", "step", "--flatten", "--out", str(od / "reference_seismo.csv"))
    res["reference_seismo_rc"] = rc
    ref_s = pd.read_csv(od / "reference_seismo.csv")
    ref_v = geo.merge(src[["event_id", "h_bsf", "X"]], on="event_id").merge(ex, on=["phase", "h_bsf", "X"])
    ref_v = ref_v.rename(columns={"t_vb": "time_s"}).drop(columns=["h_bsf", "X"])
    ref_v.to_csv(od / "reference_vb.csv", index=False, float_format="%.6f")
    # candidates
    labs = [d.name for d in sorted((wd / "out").iterdir())]
    res["outputs"] = labs
    for lab in labs:
        cand = []
        for ph in ("P", "S"):
            hh, t = read_grid(wd / "out" / lab / f"cascadia3d.{ph}.{name}.time")
            tv = trilinear(hh, t, src.x.values, src.y.values, N.flat(src.z.values))
            cand.append(pd.DataFrame(dict(event_id=src.event_id, station=name, phase=ph,
                                          source_depth_km=np.round(src.z, 6), receiver_depth_km=round(st.z_sta, 6),
                                          distance_km=src.X, time_s=tv)))
        cand = pd.concat(cand, ignore_index=True)
        cand.to_csv(od / f"candidate_{lab}.csv", index=False, float_format="%.6f")
        res[lab] = {}
        for rlab, ref in (("vb", ref_v), ("seismo", ref_s)):
            keys = ["event_id", "station", "phase"]
            m = cand.merge(ref[keys + ["time_s"]], on=keys, suffixes=("", "_ref"))
            m = m.merge(src[["event_id", "az", "X", "h_bsf"]], on="event_id")
            m["dt"] = m.time_s - m.time_s_ref
            m.to_csv(od / f"dt_{lab}_vs_{rlab}.csv", index=False, float_format="%.6f")
            fin = m[np.isfinite(m.dt)]
            main = fin[fin.h_bsf >= 0.5]
            nearz = (main.X <= G.R_DIR) & (st.z_sta + main.h_bsf < st.z_src + G.Z_NEAR)
            r = dict(rows_merged=int(len(m)), rows_finite=int(len(fin)), rows_g6=int(len(main)),
                     g6=stats(main), sediment_sources=stats(fin[fin.h_bsf < 0.5]),
                     outside_near_zone=stats(main[~nearz]), near_zone_1d_by_construction=stats(main[nearz]),
                     in_sediment_ge0p5=stats(main[st.z_sta + main.h_bsf < st.z_bs]),
                     shallow_lt2=stats(main[main.h_bsf < 2]), deep_ge2=stats(main[main.h_bsf >= 2]))
            main = main.assign(dbin=pd.cut(main.X, [-0.1, 5, 15, 30, 60, 100, 151]))
            r["by_distance_median"] = {f"{ph}{b}": round(float(v), 4) for (ph, b), v in
                                       main.groupby(["phase", "dbin"], observed=True).dt.median().items()}
            r["by_depth_median"] = {f"{ph}{h:g}": round(float(v), 4) for (ph, h), v in
                                    main.groupby(["phase", "h_bsf"]).dt.median().items()}
            r["slope_dt_per_100km"] = {ph: round(float(np.polyfit(g.X, g.dt, 1)[0] * 100), 4)
                                       for ph, g in main.groupby("phase")}
            res[lab][rlab] = r
            rc, jj = seismo("forward", "compare", "--candidate", str(od / f"candidate_{lab}.csv"), "--reference",
                            str(od / ("reference_vb.csv" if rlab == "vb" else "reference_seismo.csv")),
                            *sum([["--tol", t] for t in TOL], []), "--out-dir", str(od / f"{lab}_vs_{rlab}"),
                            "--label", f"F2a corrected station leg ({lab} nodes, Grid2Time {dx:g} km) in the laterally "
                                       f"homogeneous {name} column vs exact 1D ({rlab})")
            meta = jj.get("meta") or jj.get("summary") or {}
            res[lab][rlab]["seismo_compare"] = dict(rc=rc, verdict=jj.get("verdict"),
                                                    n_compared=(jj.get("n_compared") or meta.get("n_compared")),
                                                    stats=jj.get("stats"),
                                                    checks={c.get("check_id"): c.get("status") for c in jj.get("checks", [])}
                                                    if isinstance(jj.get("checks"), list) else None)
    (od / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stations", default=",".join(C.TILE_OBS + [C.LAND_CONTROL]))
    ap.add_argument("--delta", type=float, default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    for s in a.stations.split(","):
        r = one(s, a.dx, Path(a.out) / f"dx{a.dx:g}{a.tag}", a.delta)
        for lab in r["outputs"]:
            g = r[lab]["vb"]["g6"]
            sc = r[lab]["vb"]["seismo_compare"]
            print(s, lab, " ".join(f"{p}: n {g[p]['n']} med {g[p]['median']:+.4f} p95 {g[p]['p95abs']:.4f} "
                                   f"max {g[p]['maxabs']:.3f} {'pass' if g[p]['passes'] else 'FAIL'}" for p in ("P", "S")),
                  "| seismo:", sc["verdict"], sc["n_compared"], "| vs seismo ref S med",
                  r[lab]["seismo"]["g6"]["S"]["median"], flush=True)


if __name__ == "__main__":
    main()
