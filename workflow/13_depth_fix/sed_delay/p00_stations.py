"""P1 sediment delays (track P, D-B174): station table for the OBS.

PRIVATE inputs (production v6.3 station terms rest on an unpublished association): outputs go to the private run
folder only, never git.

For every OBS (f03 class "shelf/slope OBS" or "deep OBS"), or the --stations subset:
- position and depth below sea level from the production NonLinLoc grid headers (run/time_v6_v0.5.2), the class of
  f03_terms_by_class.py (land z <= 0.1 km bsl, shelf/slope 0.1-2.0 km, deep >= 2.0 km);
- the production v6.3 static terms (run/v63/terms/station_terms.csv): P and S delay and pick counts;
- model v0.5.2 vertical P and S times from the station down to 2 and 5 km below it, integrated through the
  locator's own representation (wide grid run/wide_time_v6_v0.5.2/work/mod_1.{P,S}.mod.buf: SLOW_LEN on the 1 km
  Lambert lattice, origin (-513, -709, -5) km, cell-centred nodes, nearest column as in f03). The Earth-flattening
  of these grids cancels in a vertical time integral (s' dz' = s dz).
- inventory epochs, channels and sensors (station_inventory_v5_slim.xml) and pnwstore day counts are added by
  p00b_availability.py.

Usage: python p00_stations.py --out <dir> [--stations NC89.NV,M01C.7D,...]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

RUN = "/wd4/mdenolle_v63_v052/run/"
F03 = ("/wd1/mdenolle_data/paper_plan/cascade_driven/rebuild_mins1/gate/v6.3/followup_nootka_1208/"
       "f03_terms_by_class.csv")
NX, NY, NZ = 972, 1436, 128
X0, Y0, Z0 = -513.0, -709.0, -5.0


def column_time(buf, x, y, zs, depth_below, dz=0.005):
    """Vertical time (s) from depth zs (km bsl) to zs + depth_below through the cell-centred SLOW_LEN grid
    (1 km cells; a node at z_k covers z_k +- 0.5 km), nearest column."""
    i, j = int(round(x - X0)), int(round(y - Y0))
    if not (0 <= i < NX and 0 <= j < NY):
        return np.nan
    col = np.asarray(buf[i, j, :], dtype=np.float64)
    z = zs + dz * (np.arange(int(round(depth_below / dz))) + 0.5)
    k = np.rint(z - Z0).astype(int)
    if k.max() >= NZ:
        return np.nan
    s = col[k]
    if not np.all(np.isfinite(s)) or np.any(s <= 0):
        return np.nan
    return float(np.sum(s) * dz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stations", default="", help="comma list STA.NET (default: every OBS in f03)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    T = pd.read_csv(F03)
    st = T.drop_duplicates("sta")[["sta", "x", "y", "z", "lon", "lat", "cls", "vs_top"]].set_index("sta")
    terms = T.pivot_table(index="sta", columns="phase", values=["delay", "n", "mad"], aggfunc="first")
    terms.columns = [f"term_{p}_s" if v == "delay" else f"n_{p}" if v == "n" else f"mad_{p}_s"
                     for v, p in terms.columns]
    st = st.join(terms)
    if a.stations:
        want = a.stations.split(",")
        missing = [s for s in want if s not in st.index]
        if missing:
            print(json.dumps({"error": "stations not in f03 table", "missing": missing}))
            sys.exit(1)
        st = st.loc[want]
    else:
        st = st[st.cls != "land"]

    bufP = np.memmap(RUN + "wide_time_v6_v0.5.2/work/mod_1.P.mod.buf", dtype="<f4", mode="r", shape=(NX, NY, NZ))
    bufS = np.memmap(RUN + "wide_time_v6_v0.5.2/work/mod_1.S.mod.buf", dtype="<f4", mode="r", shape=(NX, NY, NZ))
    for d in (2.0, 5.0):
        st[f"v052_tP_{d:.0f}km_s"] = [column_time(bufP, r.x, r.y, r.z, d) for r in st.itertuples()]
        st[f"v052_tS_{d:.0f}km_s"] = [column_time(bufS, r.x, r.y, r.z, d) for r in st.itertuples()]
    st["v052_tSmP_2km_s"] = st.v052_tS_2km_s - st.v052_tP_2km_s
    st["v052_tSmP_5km_s"] = st.v052_tS_5km_s - st.v052_tP_5km_s
    st = st.reset_index()
    st["station"] = st.sta.str.split(".").str[0]
    st["network"] = st.sta.str.split(".").str[1]
    st = st.rename(columns={"z": "depth_bsl_km"})
    out = os.path.join(a.out, "p00_stations.csv")
    st.to_csv(out, index=False, float_format="%.4f")
    print(json.dumps({"out": out, "n_stations": len(st),
                      "by_class": st.cls.value_counts().to_dict(),
                      "nan_v052": int(st.v052_tS_2km_s.isna().sum())}))


if __name__ == "__main__":
    main()
