#!/usr/bin/env python3
"""One file of mapped faults for the maps of the paper draft.
active: USGS Quaternary faults (Qfaults, file of 2026-02-23) and the USGS offshore Cascadia set (Watt et al. 2026, 10.5066/P14HJMM9)
bedrock: BC Geology Faults (Cui et al. 2017; any age, no names), lines of 15 km or more after joining end to end
Left out: the Cascadia megathrust trace of Qfaults (the trench is drawn from PB2002)."""
import geopandas as gp, pandas as pd
from shapely.ops import linemerge, unary_union
import numpy as np
O = "/wd1/mdenolle_data/paper_plan/known_faults_1219/"
FC, GC = "#2b2b2b", "#8a8a8a"            # Quaternary faults; faults of uncertain age (USGS class B, BC bedrock faults)


def faults(ax, bb, lw=1.0, z=3.5, alpha=1.0, color=FC):
    """Draw the mapped faults inside bb (lon0, lon1, lat0, lat1) and return them."""
    from matplotlib.collections import LineCollection
    f = gp.read_file(O + "known_faults.gpkg", bbox=(bb[0], bb[2], bb[1], bb[3])).explode(index_parts=False).reset_index(drop=True)
    f["sure"] = (f.kind == "active") & (f.klass != "B")
    for k, c, w in ((False, GC, .8 * lw), (True, color, lw)):
        ax.add_collection(LineCollection([np.asarray(g.coords)[:, :2] for g in f.geometry[f.sure == k]], colors=c, linewidths=w, zorder=z, capstyle="round", alpha=alpha), autolim=False)
    return f


def build():
    q = gp.read_file(O + "src/SHP/Qfaults_US_Database.shp", bbox=(-131.6, 39.0, -120.0, 51.2))
    q = q[q.fault_name != "Cascadia megathrust"]
    q = gp.GeoDataFrame(dict(name=q.fault_name, source="USGS Qfaults", kind="active", klass=q["class"], offshore=q.Location.eq("WA Offshore") | q.fault_name.str.contains("offshore|Cascadia fold|Blanco|Nehalem Bank|Ninitat", case=False, na=False)), geometry=q.geometry, crs=4326)
    w = gp.read_file(O + "src/watt2026/cascadia_offshore_qfaults.shp")
    w = gp.GeoDataFrame(dict(name=w.FAULT_ZONE.replace("unspecified", ""), source="Watt et al. 2026", kind="active", klass="", offshore=True), geometry=w.geometry, crs=4326)
    b = gp.read_file(O + "src/bc_faults.json").to_crs(32610)
    m = linemerge(unary_union(b.geometry.values)); m = gp.GeoSeries(list(m.geoms), crs=32610); L = m.length / 1000
    k = gp.GeoDataFrame(geometry=m[L >= 15].values, crs=32610).to_crs(4326).assign(name="", source="BC Geology Faults", kind="bedrock", klass="", offshore=False)
    f = pd.concat([q, w, k], ignore_index=True); f["km"] = f.to_crs(32610).length / 1000
    f.to_file(O + "known_faults.gpkg", driver="GPKG")
    print(f.groupby("source").km.agg(["size", "sum", "max"]).round(0)); print("BC joined", len(m), "kept", len(k))


if __name__ == "__main__":
    build()
