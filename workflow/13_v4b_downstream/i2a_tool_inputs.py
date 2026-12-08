#!/usr/bin/env python3
"""v4B ingest step 2a: canonical-format inputs for the `seismo` depth and region tools, one per depth-datum reading.

Rule B7: the v4B datum is not documented (assumed below sea level, not confirmed by McBrearty), so both readings are
carried:
  R1 "sea_level": depth_km as given is below sea level;
  R2 "surface":   depth_km as given is below the local solid surface; the same event is then depth_km - surface_km
                  below sea level (surface_km positive up).
Nothing is moved: these are two readings of the same numbers, written to two tool-input files.
Also writes the plate age (Seton et al. 2020 grid of the region config, bilinear) at each epicentre.

Output: work/tool_input_R1.csv, work/tool_input_R2.csv (canonical columns event_id, time, lat, lon, depth_km,
depth_datum, plus surface and age columns).
"""
from __future__ import annotations

import sys

import pandas as pd

import ingest_common as C

sys.path.insert(0, "/home/mdenolle/wt_agents_v1/plugins/seismo-agents/lib")
from seismo_agents.depth import load_grid2d, sample_bilinear  # noqa: E402

AGE = "/wd1/mdenolle_data/external_geo/agegrid_seton2020/age.2020.1.GTS2012.1m.nc"


def main():
    b = pd.read_parquet(C.WORK / "v4B_base.parquet")
    g = load_grid2d(AGE, "z", units="km", bbox=(b.lat.min(), b.lat.max(), b.lon.min(), b.lon.max()))  # 'km' = no scaling
    age = sample_bilinear(g, b.lat.values, b.lon.values)
    base = pd.DataFrame({"event_id": b.event_id.astype(str), "time": b.time_as_received, "lat": b.lat, "lon": b.lon,
                         "surface_km_er01m": b.surface_km_er01m, "surface_km_merged": b.surface_km_merged,
                         "water_depth_km_merged": (-b.surface_km_merged).clip(lower=0),
                         "age_myr": age, "dist_min_km": b.dist_min_km, "dist_min_S_km": b.dist_min_S_km,
                         "depth_as_given_km": b.depth_km})
    r1 = base.assign(depth_km=b.depth_km, depth_datum="sea_level")
    r2 = base.assign(depth_km=b.depth_km - b.surface_km_merged, depth_datum="sea_level",
                     depth_reading="R2: depth as given is below the local surface (merged D-B068 surface)")
    r1.to_csv(C.WORK / "tool_input_R1.csv", index=False)
    r2.to_csv(C.WORK / "tool_input_R2.csv", index=False)
    print("rows", len(r1), "age NaN", int(pd.isna(age).sum()), "age range", float(pd.Series(age).min()),
          float(pd.Series(age).max()))


if __name__ == "__main__":
    main()
