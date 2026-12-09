#!/usr/bin/env python
"""F2a stage 1, step 1: the incidence-angle error of the station-leg decomposition, with no grid involved.

In each station column (sl_common.station_column) and in the F1 stress and wedge columns, for sources below the
sediment base at distances 0-150 km:
  exact     T(X, z)      first arrival, receiver at the station (vb_exact; VW2-B's tau-p code with head waves)
  base      Tb(X, z)     first arrival, receiver at the sediment base z_bs (the Grid2Time source of the recipe)
  slant     Tb + tau_sed(p),  p = dTb/dX (central difference), tau_sed = int sqrt(u^2 - p^2) dz over the sediment
  slant2    slant + X_s(p)^2 / (2 (dX_b/dp + dX_s/dp)), the second-order term of the stationary-phase expansion
            (dX_b/dp = 1 / (d2Tb/dX2); X_s = horizontal reach of the ray in the sediment)
  vertical  Tb + tau_sed(0)   (the F1 hybrid and the D-B160 seddelay form)
Writes rows and a summary to <out>/1d_incidence/. Usage: python sl_1d_test.py --out <study>/F/F2a/checks/forward
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl_common as C  # noqa: E402

DIST = np.array([0, 0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12.5, 15, 17.5, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 110,
                 120, 130, 140, 150], float)
H_BSF = [0.5, 1, 2, 4, 7, 10, 15, 20, 27]
H_WEDGE = [3.5, 4, 5, 7, 10, 15, 20, 27]
DX = 0.005


def f1_column(name, delta=0.0):
    """F1 synthetic columns (f1_1d.MODELS): seafloor d_sf, slow layer 'slow' km, depth-below-seafloor segments."""
    sys.path.insert(0, str(C.FM))
    import f1_1d as F1
    m = F1.MODELS[name]
    z0, zb_sed = m["d_sf"], m["d_sf"] + m["slow"]
    zb = C.boundaries(z0, z0 + 60.0, marks=[zb_sed] + [z0 + s[0] for s in m["segs"]])
    zm = 0.5 * (zb[:-1] + zb[1:])
    h = zm - z0
    vp, vs = np.empty(zm.shape), np.empty(zm.shape)
    for a, b, fp, fs in m["segs"]:
        s = (h >= a) & (h < b)
        vp[s], vs[s] = fp(h[s]), fs(h[s])
    zb = np.unique(np.r_[zb, zb_sed + delta])
    zm = 0.5 * (zb[:-1] + zb[1:])
    h = zm - z0
    vp, vs = np.empty(zm.shape), np.empty(zm.shape)
    for a, b, fp, fs in m["segs"]:
        s = (h >= a) & (h < b)
        vp[s], vs[s] = fp(h[s]), fs(h[s])
    return dict(name=name, z_sta=z0, z_bs=zb_sed + delta, zb=zb, vp=vp, vs=vs, sed=m["slow"])


def station_case(name, delta=0.0):
    st = C.station(name, delta)
    zb, vp, vs, kind = C.station_column(st)
    return dict(name=name, z_sta=st.z_sta, z_bs=st.z_src, zb=zb, vp=vp, vs=vs, sed=st.sed, st=st.asdict())


def run_case(c):
    rows = []
    hs = H_WEDGE if c["name"] == "wedge" else H_BSF
    hs = sorted(set(hs) | {round(c["z_bs"] - c["z_sta"] + x, 3) for x in (0.25, 0.5, 1.0)})
    for ph, v in (("P", c["vp"]), ("S", c["vs"])):
        for h in hs:
            zs = c["z_sta"] + h
            if zs <= c["z_bs"] + 0.01:
                continue
            T = C.exact(c["zb"], v, zs, c["z_sta"], DIST)
            Tb = C.exact(c["zb"], v, zs, c["z_bs"], DIST)
            Xp, Xm = DIST + DX, np.maximum(DIST - DX, 0.0)
            p = (C.exact(c["zb"], v, zs, c["z_bs"], Xp) - C.exact(c["zb"], v, zs, c["z_bs"], Xm)) / (Xp - Xm)
            p = np.where(DIST == 0, 0.0, p)
            ts = C.tau(c["zb"], v, c["z_sta"], c["z_bs"], p)
            # second-order term: X_s^2 / (2 (dX_b/dp + dX_s/dp)), dX_b/dp = 1 / (dp/dX) of the base field
            Xs, dXs = C.xsed(c["zb"], v, c["z_sta"], c["z_bs"], p)
            pp = (C.exact(c["zb"], v, zs, c["z_bs"], Xp + DX) - 2 * C.exact(c["zb"], v, zs, c["z_bs"], Xp)
                  + C.exact(c["zb"], v, zs, c["z_bs"], np.maximum(Xp - DX, 0.0))) / DX ** 2
            pp = np.where(DIST == 0, np.nan, pp)
            t2 = ts + np.where(np.isfinite(pp) & (pp > 0), Xs ** 2 / (2 * (1 / np.where(pp > 0, pp, 1.0) + dXs)), 0.0)
            t0 = float(C.tau(c["zb"], v, c["z_sta"], c["z_bs"], np.array([0.0]))[0])
            for i, X in enumerate(DIST):
                rows.append(dict(column=c["name"], phase=ph, h_bsf=h, distance_km=X, exact=T[i], base=Tb[i], p=p[i],
                                 tau_slant=ts[i], tau_vert=t0, dt_slant=Tb[i] + ts[i] - T[i], dt_slant2=Tb[i] + t2[i] - T[i],
                                 dt_vertical=Tb[i] + t0 - T[i]))
    return rows


def summarise(df):
    out = []
    for (col, ph), g in df.groupby(["column", "phase"], sort=False):
        tol = C.G6[ph]
        r = dict(column=col, phase=ph, n=len(g))
        for form in ("slant", "slant2", "vertical"):
            a = g[f"dt_{form}"]
            r[f"{form}_median"] = round(float(a.median()), 4)
            r[f"{form}_p95abs"] = round(float(a.abs().quantile(0.95)), 4)
            r[f"{form}_maxabs"] = round(float(a.abs().max()), 4)
            r[f"{form}_pass"] = bool(abs(a.median()) <= tol[0] and a.abs().quantile(0.95) <= tol[1])
        out.append(r)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--columns", default=",".join(C.TILE_OBS + [C.LAND_CONTROL, "stress", "wedge"]))
    ap.add_argument("--delta", type=float, default=0.0, help="the leg ends this far below the sediment base (km)")
    a = ap.parse_args()
    od = Path(a.out) / ("1d_incidence" if a.delta == 0 else f"1d_incidence_d{a.delta:g}")
    od.mkdir(parents=True, exist_ok=True)
    rows, meta = [], {}
    for name in a.columns.split(","):
        c = f1_column(name, a.delta) if name in ("stress", "wedge", "extreme") else station_case(name, a.delta)
        meta[name] = dict(z_sta=c["z_sta"], z_bs=c["z_bs"], sed=c["sed"], **({"station": c["st"]} if "st" in c else {}))
        r = run_case(c)
        rows += r
        print(name, len(r), "rows", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(od / "rows.csv", index=False, float_format="%.6f")
    s = summarise(df)
    s.to_csv(od / "summary.csv", index=False)
    df["dbin"] = pd.cut(df.distance_km, [-0.1, 5, 15, 30, 60, 100, 151])
    byd = df.groupby(["column", "phase", "dbin"], observed=True)[["dt_slant", "dt_slant2", "dt_vertical"]].agg(
        lambda x: float(np.abs(x).max()))
    byd.to_csv(od / "maxabs_by_distance.csv")
    (od / "meta.json").write_text(json.dumps(dict(vb_exact=str(C.VB_PATH), vb_exact_md5=C.md5(C.VB_PATH),
                                                  columns=meta, n_rows=len(df)), indent=1, default=float))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(s.to_string(index=False))


if __name__ == "__main__":
    main()
