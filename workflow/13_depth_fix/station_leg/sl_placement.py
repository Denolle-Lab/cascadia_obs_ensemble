#!/usr/bin/env python
"""F2a: stations whose production time-grid source depth differs from their metadata depth (coordinator, after EL-140).

For every station with a production v0.5.2 time grid (fine 1 km grids first, the wide 2 km grids otherwise; P header):
the grid source depth (header station line, flattened, unflattened here), the metadata depth from the station table
(-elev_m / 1000; every distinct elevation over the epochs is kept, the table uses the one nearest the grid), the
merged v0.5.2 surface under the station, the table's seafloor flag and the v0.5.2 domain (ocean / land). Nothing is
fixed outside the tile; this only lists. A cross-check against VW2-A's independent table (c2_station_depths.csv) is
written alongside when that table is present.

Usage: python sl_placement.py --out <study>/F/F2a
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import sl_common as C

N = C.N
VW2A = C.STUDY / "W/W2/verify_A/tables/c2_station_depths.csv"
THRESH = 0.05


def headers():
    rows = {}
    for kind, d in (("wide", N.WIDE), ("fine", N.FINE)):          # fine overwrites wide
        for f in sorted(d.glob("cascadia3d.P.*.time.hdr")):
            h = N.read_hdr(f)
            rows[h["sta"]] = dict(sta=h["sta"], grid=kind, sx=h["sx"], sy=h["sy"], z_grid_flat=h["sz"],
                                  z_grid=float(N.unflat(h["sz"])))
    return pd.DataFrame(rows.values())


def main():
    import v052_model as V
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    g = headers()
    inv = C.inventory()
    meta = []
    for s, r in g.set_index("sta").iterrows():
        e = inv.loc[inv.sta == s]
        if e.empty:
            meta.append(dict(sta=s, n_epochs=0))
            continue
        z = -e.elev_m.astype(float).unique() / 1e3
        k = int(np.argmin(np.abs(z - r.z_grid)))
        meta.append(dict(sta=s, n_epochs=len(e), n_elev=len(z), z_meta=float(z[k]), z_meta_min=float(z.min()),
                         z_meta_max=float(z.max()), seafloor_flag=bool(e.seafloor.astype(str).str.lower()
                                                                          .isin(["true", "1"]).any()),
                         lon=float(e.lon.iloc[0]), lat=float(e.lat.iloc[0])))
    d = g.merge(pd.DataFrame(meta), on="sta", how="left")
    x, y = d.sx.values, d.sy.values
    d["merged_surface"] = -V.surface_km(x, y)
    rule, _, _, _ = V.load()
    col = rule.columns(x, y)
    d["v052_domain_ocean"] = np.asarray(col.get("domain", np.ones(len(d))), float) > 0
    d["z_grid_minus_meta"] = d.z_grid - d.z_meta
    d["z_grid_minus_surface"] = d.z_grid - d.merged_surface
    d["meta_minus_surface"] = d.z_meta - d.merged_surface
    d["kind"] = np.where(d.seafloor_flag.fillna(False), "seafloor",
                         np.where(d.merged_surface > 0, "land_or_coastal_over_water_cell", "land"))
    d["tile_t10_45_obs"] = d.sta.isin(C.TILE_OBS)
    d["exceeds_0p05"] = d.z_grid_minus_meta.abs() > THRESH
    out = Path(a.out)
    cols = ["sta", "kind", "seafloor_flag", "v052_domain_ocean", "tile_t10_45_obs", "grid", "lon", "lat", "sx", "sy",
            "z_grid", "z_meta", "z_meta_min", "z_meta_max", "n_epochs", "n_elev", "merged_surface",
            "z_grid_minus_meta", "z_grid_minus_surface", "meta_minus_surface", "exceeds_0p05"]
    d = d[cols].sort_values("z_grid_minus_meta", key=np.abs, ascending=False)
    d.to_csv(out / "station_placement_all.csv", index=False, float_format="%.4f")
    big = d[d.exceeds_0p05]
    big.to_csv(out / "station_placement_gt0p05km.csv", index=False, float_format="%.4f")
    print(f"{len(d)} stations with grids; {int(d.n_epochs.fillna(0).eq(0).sum())} not in the station table; "
          f"{len(big)} with |grid - metadata| > {THRESH} km:", big.groupby("kind").size().to_dict())
    if VW2A.exists():
        v = pd.read_csv(VW2A)[["sta", "z_grid_km", "z_meta_km", "z_grid_minus_meta_km"]]
        m = d.merge(v, on="sta", how="outer", indicator=True)
        m["dz_grid"] = m.z_grid - m.z_grid_km
        m["dz_meta"] = m.z_meta - m.z_meta_km
        m.to_csv(out / "station_placement_vs_vw2a.csv", index=False, float_format="%.4f")
        both = m[m._merge == "both"]
        print("cross-check vs VW2-A:", m._merge.value_counts().to_dict(),
              "max |dz_grid|", round(float(both.dz_grid.abs().max()), 4), "max |dz_meta|",
              round(float(both.dz_meta.abs().max()), 4),
              "flag disagreements", int(((both.z_grid_minus_meta.abs() > THRESH) !=
                                         (both.z_grid_minus_meta_km.abs() > THRESH)).sum()))


if __name__ == "__main__":
    main()
