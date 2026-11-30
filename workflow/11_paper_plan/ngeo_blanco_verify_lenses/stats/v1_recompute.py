"""Verifier (statistics lens): independent recomputation of the Blanco bends primary table.

Own frame (pyproj aeqd at the BL p0-p1 midpoint), own trace distance (planar, polyline segments), own filters and
merges. Does not import ngeo_blanco_common. Writes only to this folder.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Proj

HERE = Path(__file__).resolve().parent
WT = Path("/home/mdenolle/wt_blanco")
WD1 = Path("/wd1/mdenolle_data")
CLU = WD1 / "catalog_v6/v6.1_analysis/clusters"
L = 351.64

p0, p1 = (-126.60, 43.00), (-130.45, 44.52)
proj = Proj(proj="aeqd", lat_0=(p0[1] + p1[1]) / 2, lon_0=(p0[0] + p1[0]) / 2, ellps="WGS84")
x0, y0 = proj(*p0)
x1, y1 = proj(*p1)
t = np.array([x1 - x0, y1 - y0]) / 1000.0
t /= np.hypot(*t)
nrm = np.array([-t[1], t[0]])
if nrm[1] < 0:
    nrm = -nrm


def su(lon, lat):
    x, y = proj(np.asarray(lon, float), np.asarray(lat, float))
    d = np.stack([np.asarray(x) / 1000 - x0 / 1000, np.asarray(y) / 1000 - y0 / 1000], -1)
    return d @ t, d @ nrm


def seg_dist(px, py, ax, ay):
    """min distance of points to a polyline (all km, planar aeqd)."""
    best = np.full(len(px), np.inf)
    for i in range(len(ax) - 1):
        vx, vy = ax[i + 1] - ax[i], ay[i + 1] - ay[i]
        l2 = vx * vx + vy * vy
        if l2 == 0:
            continue
        tt = np.clip(((px - ax[i]) * vx + (py - ay[i]) * vy) / l2, 0, 1)
        dx, dy = px - (ax[i] + tt * vx), py - (ay[i] + tt * vy)
        best = np.minimum(best, np.hypot(dx, dy))
    return best


ax = pd.read_csv(WT / "data/paper_plan/plate_boundaries_v2/plate_axes_v2_adopted.csv")
bl = ax[ax.section.str.startswith("BL")]

cols = ["ID", "time", "lat", "lon", "loc_source", "tier", "event_flag", "review_problems", "M", "h_max", "depth",
        "surface_km", "depth_quality", "floor_limited", "far_only", "deep_pass"]
c = pd.read_csv(WD1 / "catalog_v6/v6.1/cascadia_catalog_v6.1.csv", usecols=lambda x: x in cols, low_memory=False)
c = c[c.loc_source.ne("none")]
c = c[(c.lon > -131.5) & (c.lon < -125.8) & (c.lat > 42.2) & (c.lat < 45.2)].copy()
c["s"], c["u"] = su(c.lon.values, c.lat.values)
px, py = proj(c.lon.values, c.lat.values)
px, py = px / 1000, py / 1000
dmin = np.full(len(c), np.inf)
for _, g in bl.groupby("section", sort=False):
    gx, gy = proj(g.lon.values, g.lat.values)
    dmin = np.minimum(dmin, seg_dist(px, py, gx / 1000, gy / 1000))
c["d_bl"] = dmin
c["t"] = pd.to_datetime(c.time, utc=True, format="ISO8601")

z = pd.read_csv(CLU / "events_zbz_v61.csv.gz", usecols=["event_id", "in_analysis", "family_id", "family_type", "cls",
                                                         "linked", "M", "region"], low_memory=False)
z = z.rename(columns={"event_id": "ID", "M": "M_zbz", "region": "zreg"})
z["in_analysis"] = z.in_analysis.astype(str).str.lower().eq("true")
e = c.merge(z, on="ID", how="left", validate="1:1")
e["in_analysis"] = e.in_analysis.fillna(False)
evset = e.event_flag.isna() & e.tier.isin(["A", "B", "C"]) & ~e.review_problems.fillna("").str.contains("P1") & e.in_analysis
e["E0"] = evset & (e.d_bl <= 15.0) & (e.s >= 0) & (e.s <= L)
e["primary"] = e.E0 & (e.t >= pd.Timestamp("2012-09-01", tz="UTC")) & (e.t < pd.Timestamp("2015-10-01", tz="UTC"))
edges = np.r_[np.arange(0, 350, 5.0), L]
e["bin"] = np.clip(np.searchsorted(edges, e.s.values, side="right") - 1, 0, 69)
e["family_id"] = e.family_id.fillna(-1).astype(int)
e["cls"] = e.cls.fillna("background")
print("E0", int(e.E0.sum()), "primary", int(e.primary.sum()))

P = e[e.primary].copy()
n = np.bincount(P.bin, minlength=70).astype(float)
k = np.bincount(P.bin, weights=(P.cls == "swarm").astype(float), minlength=70)
m1 = 100 * k / np.where(n > 0, n, np.nan)
B = pd.read_csv(WT / "data/paper_plan/ngeo_gates/blanco_bends/bins_primary.csv")
print("max |n diff|", np.abs(B.n.values - n).max(), " max |k diff|", np.abs(B.n_swarm.values - k).max(),
      " max |M1 diff|", np.nanmax(np.abs(B.M1.values - m1)))
lab = B.cls.values.astype(object)
elig = n >= 30
r, nn = elig & (lab == "R"), elig & (lab == "N")
D = m1[r].mean() - m1[nn].mean()
print(f"own Delta {D:.4f} pp, R mean {m1[r].mean():.4f} ({r.sum()} bins), N mean {m1[nn].mean():.4f} ({nn.sum()} bins)")

# circular shifts of labels and reversal
cfg = [np.roll(lab, j) for j in range(70)] + [np.roll(lab[::-1], j) for j in range(70)]
ds = []
for cf in cfg:
    rr, qq = elig & (cf == "R"), elig & (cf == "N")
    ds.append((m1[rr].mean() - m1[qq].mean() if rr.sum() and qq.sum() else np.nan, rr.sum(), qq.sum()))
ds = pd.DataFrame(ds, columns=["delta", "nR", "nN"])
v = ds[(ds.nR >= 7) & (ds.nN >= 20)]
print("valid", len(v), " p_one", (v.delta >= D - 1e-12).mean(), " p_lower", (v.delta <= D + 1e-12).mean(),
      " null p95", np.percentile(v.delta, 95), " null sd", v.delta.std())

# cls cross-check against the Q1 event table (same events)
q = pd.read_parquet(WD1 / "paper_plan/q1_slip_style/tables/events_q1_v61.parquet", columns=["ID", "cls", "event_set"])
m = P[["ID", "cls"]].merge(q, on="ID", how="left", suffixes=("", "_q1"))
print("Q1 table: missing", int(m.cls_q1.isna().sum()), " event_set False", int((~m.event_set.fillna(False)).sum()),
      " cls mismatches", int((m.cls != m.cls_q1).sum()))

e.to_parquet(HERE / "v1_events_window.parquet", index=False)
pd.DataFrame(dict(bin=np.arange(70), lab=lab, n=n, k=k, m1=m1, elig=elig)).to_csv(HERE / "v1_bins.csv", index=False)
v.to_csv(HERE / "v1_shift_null.csv", index=False)
