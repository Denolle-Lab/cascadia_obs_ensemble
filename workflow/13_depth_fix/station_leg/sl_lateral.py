#!/usr/bin/env python
"""F2a stage 1: how laterally variable is v0.5.2 around each station, inside the near zone that the corrected grids
treat as the station's own 1D column (sl_grid.correct: r <= R_DIR, from the local seafloor down to z_src + Z_NEAR)?

Per station, on rings r = 0.25 .. R_DIR (0.25 km step, 10 degree azimuth step) and in radius classes (<= 1, <= 3,
<= R_DIR km): ranges of the merged seafloor sf minus the station depth, of the v0.5.2 sediment thickness, of the
sediment base minus the station's hung sediment base z_bs, and of the vertical one-way P and S times from the local
seafloor to the local analogue of z_src (base + delta) against the station's own (z_sta to z_src). Descriptive only:
the size of the 1D assumption, not an error estimate (sl_nearcheck.py measures the error).

Usage: python sl_lateral.py --out <study>/F/F2a/checks/lateral
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sl_common as C
import sl_grid as G


def vertical_time(x, y, sf, z_top, z_bot, dz=0.002):
    """One-way vertical P and S times from z_top to z_bot (per column, true depths; v0.5.2 with seafloor sf)."""
    tp = np.zeros(x.size)
    ts = np.zeros(x.size)
    for i in range(x.size):
        z = np.arange(z_top[i] + dz / 2, z_bot[i], dz)
        vp, vs = C.model_v(np.full(z.size, x[i]), np.full(z.size, y[i]), z, sf=np.full(z.size, sf[i]))
        tp[i], ts[i] = (dz / vp).sum(), (dz / vs).sum()
    return tp, ts


def one(name):
    import v052_model as V
    delta = 0.0 if C.station(name).land else G.DELTA_OBS
    st = C.station(name, delta)
    r = np.arange(0.25, G.R_DIR + 1e-9, 0.25)
    az = np.radians(np.arange(0, 360, 10))
    R, A = np.meshgrid(r, az, indexing="ij")
    R, A = R.ravel(), A.ravel()
    x, y = st.sx + R * np.cos(A), st.sy + R * np.sin(A)
    cols = G.real_columns(x, y, delta)
    sf, zb, sed = cols["sf"], cols["zb"], cols["sed"]
    tp, ts = vertical_time(x, y, sf, sf, zb + delta)
    zbS, vpS, vsS, _ = C.station_column(st)
    zm = 0.5 * (zbS[:-1] + zbS[1:])
    m = zm < st.z_src
    tp0, ts0 = float((np.diff(zbS)[m] / vpS[m]).sum()), float((np.diff(zbS)[m] / vsS[m]).sum())
    d = pd.DataFrame(dict(station=name, r=R, az=np.degrees(A), x=x, y=y, sf=sf, sed=sed, zb=zb,
                          sf_minus_zsta=sf - st.z_sta, sed_minus_station=sed - st.sed, zb_minus_zbs=zb - st.z_bs,
                          tvert_P=tp, tvert_S=ts, dtvert_P=tp - tp0, dtvert_S=ts - ts0))
    rows = []
    for lab, rmax in (("r<=1", 1.0), ("r<=3", 3.0), (f"r<={G.R_DIR:g}", G.R_DIR)):
        g = d[d.r <= rmax + 1e-9]
        row = dict(station=name, ring=lab, n=len(g), z_sta=st.z_sta, sed_station=st.sed,
                   tvert_P_station=round(tp0, 4), tvert_S_station=round(ts0, 4))
        for c in ("sf_minus_zsta", "sed_minus_station", "zb_minus_zbs", "dtvert_P", "dtvert_S"):
            row[f"{c}_min"] = round(float(g[c].min()), 4)
            row[f"{c}_max"] = round(float(g[c].max()), 4)
            row[f"{c}_p95abs"] = round(float(g[c].abs().quantile(0.95)), 4)
        rows.append(row)
    # local seafloor slope (degrees) from the merged surface on a 0.25 km stencil inside R_DIR
    e = 0.25
    gx = (-V.surface_km(x + e, y) + V.surface_km(x - e, y)) / (2 * e)
    gy = (-V.surface_km(x, y + e) + V.surface_km(x, y - e)) / (2 * e)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    for row in rows:
        rmax = float(row["ring"].split("<=")[1])
        row["slope_deg_max"] = round(float(slope[d.r <= rmax + 1e-9].max()), 2)
    return d, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stations", default=",".join(C.TILE_OBS + [C.LAND_CONTROL]))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    allp, allr = [], []
    for name in a.stations.split(","):
        d, rows = one(name)
        allp.append(d)
        allr += rows
        print(name, json.dumps(rows[-1]), flush=True)
    pd.concat(allp).to_csv(out / "lateral_points.csv", index=False, float_format="%.5f")
    pd.DataFrame(allr).to_csv(out / "lateral_summary.csv", index=False)


if __name__ == "__main__":
    main()
