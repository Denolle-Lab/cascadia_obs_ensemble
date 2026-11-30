#!/usr/bin/env python3
"""Part 4: V4 longitude-to-s conversion check (np.interp needs monotonic xp) and one-level bootstrap."""
import numpy as np
import pandas as pd
from pyproj import Proj
P0, P1 = (-126.60, 43.00), (-130.45, 44.52)
prj = Proj(proj="aeqd", lat_0=(P0[1] + P1[1]) / 2, lon_0=(P0[0] + P1[0]) / 2, ellps="WGS84")
x0, y0 = np.array(prj(*P0)) / 1e3
x1, y1 = np.array(prj(*P1)) / 1e3
tv = np.array([x1 - x0, y1 - y0]); tv /= np.hypot(*tv)
ax = pd.read_csv("/home/mdenolle/wt_blanco/data/paper_plan/plate_boundaries_v2/plate_axes_v2_adopted.csv")
t = ax[ax.section.str.match(r"^BL\d$")].copy()
x, y = prj(t.lon.values, t.lat.values)
t["s"] = (np.asarray(x) / 1e3 - x0) * tv[0] + (np.asarray(y) / 1e3 - y0) * tv[1]
t = t.sort_values("s")
d = np.diff(t.lon.values)
print("lon increases with s at", int((d > 0).sum()), "of", len(d), "steps; max increase", d.max())
bad = t.iloc[np.where(d > 0)[0]][["section", "lon", "lat", "s"]]
print(bad.to_string())
for lon in (-126.6, -127.2, -128.5, -129.2):
    # all crossings of the longitude along each section
    out = []
    for sec, g in t.groupby("section"):
        g = g.sort_values("s")
        lo, s = g.lon.values, g.s.values
        for i in range(len(lo) - 1):
            if (lo[i] - lon) * (lo[i + 1] - lon) <= 0 and lo[i] != lo[i + 1]:
                out.append((sec, s[i] + (lon - lo[i]) / (lo[i + 1] - lo[i]) * (s[i + 1] - s[i])))
    print(lon, "crossings:", [(a, round(b, 2)) for a, b in out], " interp:", round(float(np.interp(-lon, -t.lon.values, t.s.values)), 2))
