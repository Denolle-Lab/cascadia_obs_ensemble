"""P1 sediment delays (track P, D-B174): station table for the OBS.

PRIVATE inputs (production v6.3 station terms rest on an unpublished association): outputs go to the private run
folder only, never git.

For every OBS (f03 class "shelf/slope OBS" or "deep OBS"), or the --stations subset:
- position and depth below sea level from the production NonLinLoc grid headers (run/time_v6_v0.5.2), the class of
  f03_terms_by_class.py (land z <= 0.1 km bsl, shelf/slope 0.1-2.0 km, deep >= 2.0 km);
- the production v6.3 static terms (run/v63/terms/station_terms.csv): P and S delay and pick counts;
- model v0.5.2 vertical P and S times from the station down to 2 and 5 km below it, integrated through the 1 km
  NonLinLoc field the locator's time grids are built from (run/work_time_v6_v0.5.2/field_1.{P,S}.buf: cell-centred,
  Earth-flattened SLOW_LEN on the D-B005 lattice 971 x 1434 x 86, origin (-513, -709, -5) km, header
  reloc_v5/model_vpvs176/cascadia3d.P.mod.hdr): the station's cell column, overlap of the flattened depth interval
  with each cell (s' dz' = s dz). Columns that cross a fluid cell (S slowness of the 0.4 or 0.3 km/s fluid velocity,
  P of 1.5 or 0.3) are counted in v052_fluid_cells. The earlier version read the wide grid
  run/wide_time_v6_v0.5.2/work/mod_1.{P,S}.mod.buf (nearest node); both are kept for comparison (v052w_*).
- grid_t{P,S}_{0,2,5}km_s: the station's own NonLinLoc time grid (run/time_v6_v0.5.2), trilinear, at the station
  position and 2 and 5 km below it: the time NLLoc predicts for a source right below the station.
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


RE = 6371.0
FIELD = RUN + "work_time_v6_v0.5.2/field_1.{}.buf"
FNX, FNY, FNZ = 971, 1434, 86
FLUID_V = {"P": (1.5, 0.3), "S": (0.4, 0.3)}


def zflat(z):
    return RE * np.log(RE / (RE - np.asarray(z, float)))


def field_column_time(buf, x, y, zs, depth_below, ph):
    """Vertical time (s) from depth zs (km bsl) to zs + depth_below through the cell-centred, flattened SLOW_LEN
    field_1 (cell k spans flattened depth Z0 + k .. Z0 + k + 1 km), the station's cell column. Returns (time, number of
    fluid cells crossed)."""
    i, j = int(np.floor(x - X0)), int(np.floor(y - Y0))
    if not (0 <= i < FNX and 0 <= j < FNY):
        return np.nan, 0
    a, b = float(zflat(zs)), float(zflat(zs + depth_below))
    k0, k1 = int(np.floor(a - Z0)), int(np.floor(b - Z0))
    if k0 < 0 or k1 >= FNZ:
        return np.nan, 0
    col = np.asarray(buf[i, j, k0:k1 + 1], dtype=np.float64)
    edges = Z0 + np.arange(k0, k1 + 2)
    ov = np.clip(np.minimum(edges[1:], b) - np.maximum(edges[:-1], a), 0, None)
    if not np.all(np.isfinite(col)) or np.any(col <= 0):
        return np.nan, 0
    nfl = int(sum(np.any(np.isclose(1.0 / c, FLUID_V[ph], rtol=1e-3)) for c, o in zip(col, ov) if o > 0))
    return float(np.sum(col * ov)), nfl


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
    fP = np.memmap(FIELD.format("P"), dtype="<f4", mode="r", shape=(FNX, FNY, FNZ))
    fS = np.memmap(FIELD.format("S"), dtype="<f4", mode="r", shape=(FNX, FNY, FNZ))
    nfl = np.zeros(len(st), int)
    for d in (2.0, 5.0):
        st[f"v052w_tP_{d:.0f}km_s"] = [column_time(bufP, r.x, r.y, r.z, d) for r in st.itertuples()]
        st[f"v052w_tS_{d:.0f}km_s"] = [column_time(bufS, r.x, r.y, r.z, d) for r in st.itertuples()]
        for ph, f in (("P", fP), ("S", fS)):
            res = [field_column_time(f, r.x, r.y, r.z, d, ph) for r in st.itertuples()]
            st[f"v052_t{ph}_{d:.0f}km_s"] = [t for t, _ in res]
            nfl += np.array([n for _, n in res])
    st["v052_fluid_cells"] = nfl
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import sed_common as sc
    for ph in ("P", "S"):
        for d in (0.0, 2.0, 5.0):
            vals = []
            for r in st.itertuples():
                try:
                    g = sc.TimeGrid(r.Index, ph)
                    vals.append(float(g(np.array([r.lat]), np.array([r.lon]), np.array([r.z + d]))[0]))
                except (OSError, FileNotFoundError):
                    vals.append(np.nan)
            st[f"grid_t{ph}_{d:.0f}km_s"] = vals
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
