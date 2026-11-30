#!/usr/bin/env python3
"""Blanco bends gate (D-B118), pre-registration stage: INVENTORY ONLY (counts, coverage, time spans, Mc, ComCat tensors).

Reads no swarm, family or class column of any clustering table (only event_id, region, in_analysis of
events_zbz_v61.csv.gz). Steps run in order: (1) event-set counts in the Blanco window per 5 and 10 km bin and per
period; (2) station coverage (station_coverage_review_2026-09-30.csv); (3) Mc maps along the trace; (4) ComCat moment
tensors within 25 km of the trace, Frohlich (1992) class; (5) counts per geometry class of ngeo_blanco_prereg_geom.py.
Run after ngeo_blanco_prereg_geom.py. Outputs: /wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/prereg/ and
copies of the small tables in data/paper_plan/ngeo_gates/blanco_bends/prereg_geometry/.
"""

# ---------------------------------------------------------------- step: inv
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/home/mdenolle/wt_blanco/workflow/11_paper_plan")
import pbv2_common as C
import pb_common as P
OUTD = "/wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/prereg/"
B = C.SECTIONS["BL"]
cols = ["ID", "time", "lat", "lon", "depth", "loc_source", "tier", "region", "h_max", "sig_z", "depth_quality", "event_flag",
        "floor_limited", "far_only", "deep_pass", "surface_km", "M", "magnitude_source", "review_problems", "dist_min", "n_sta", "gap"]
c = pd.read_csv("/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv", usecols=cols, low_memory=False)
print("catalog rows", len(c), "located", int(c.loc_source.ne("none").sum()))
c = c[c.loc_source.ne("none")].copy()
c["t"] = pd.to_datetime(c.time, utc=True, format="ISO8601")
print("time span all located", c.t.min(), c.t.max())
for f in ("floor_limited", "far_only", "deep_pass"):
    c[f] = c[f].astype(str).str.lower().eq("true")
z = pd.read_csv("/wd1/mdenolle_data/catalog_v6/v6.1_analysis/clusters/events_zbz_v61.csv.gz", usecols=["event_id", "region", "in_analysis"])
z["in_analysis"] = z.in_analysis.astype(str).str.lower().eq("true")
c = c.merge(z.rename(columns={"event_id": "ID", "region": "zbz_region"}), on="ID", how="left")
c["in_analysis"] = c.in_analysis.fillna(False).astype(bool)
c["is_eq"] = c.event_flag.isna()
c["abc"] = c.tier.isin(["A", "B", "C"])
c["review_P1"] = c.review_problems.fillna("").str.contains("P1")
c["event_set"] = c.is_eq & c.abc & ~c.review_P1 & c.in_analysis
c["depth_good"] = c.abc & c.depth_quality.eq("ok") & ~c.floor_limited & ~c.far_only & ~c.deep_pass
c["s"], c["u"] = B.su(c.lon.values, c.lat.values)
ax = pd.read_csv("/home/mdenolle/wt_blanco/data/paper_plan/plate_boundaries_v2/plate_axes_v2_adopted.csv")
bl = ax[ax.section.str.startswith("BL")]
tr = np.vstack([P._densify(g[["lon", "lat"]].values) for _, g in bl.groupby("section", sort=False)])
near = (c.lon > -131.5) & (c.lon < -125.8) & (c.lat > 42.2) & (c.lat < 45.2)
c = c[near].copy()
c["d_bl"] = P.dist_to_trace(c.lon.values, c.lat.values, tr)
L = 351.64
c["inside"] = (c.s >= 0) & (c.s <= L)
print("\n== catalog region Blanco (Q1 seg BL) vs geometric window")
blr = c.region.eq("Blanco")
for lab, m in [("region Blanco (all located)", blr), ("region Blanco, event set", blr & c.event_set),
               ("d_bl<=15 & 0<=s<=L (all)", (c.d_bl <= 15) & c.inside),
               ("d_bl<=15 & 0<=s<=L, event set", (c.d_bl <= 15) & c.inside & c.event_set),
               ("region Blanco & event set & d_bl<=15 & inside", blr & c.event_set & (c.d_bl <= 15) & c.inside),
               ("event set, d_bl<=15, inside, NOT region Blanco", ~blr & c.event_set & (c.d_bl <= 15) & c.inside),
               ("region Blanco & event set & d_bl>15", blr & c.event_set & (c.d_bl > 15)),
               ("region Blanco & event set & outside s", blr & c.event_set & ~c.inside & (c.d_bl <= 15))]:
    print(f"  {lab}: {int(m.sum())}")
E = c[c.event_set & (c.d_bl <= 15) & c.inside].copy()
print("event set (geometric, d<=15 km) zbz regions:", E.zbz_region.value_counts().to_dict(), "catalog regions:", E.region.value_counts().to_dict())
print("event set time span", E.t.min(), E.t.max())
print("tiers", E.tier.value_counts().to_dict(), " depth_quality", E.depth_quality.value_counts().to_dict(), " depth_good", int(E.depth_good.sum()))
print("M>=2.15:", int((E.M >= 2.15 - 1e-9).sum()), " M range", E.M.min(), E.M.max(), " magnitude_source", E.magnitude_source.value_counts().to_dict())
print("h_max median by tier", E.groupby("tier").h_max.median().round(2).to_dict())
E["year"] = E.t.dt.year
obs = (E.t >= pd.Timestamp("2012-09-01", tz="UTC")) & (E.t < pd.Timestamp("2013-11-01", tz="UTC"))
E["obs_window"] = obs
print("by year", E.groupby("year").size().to_dict())
print("in Blanco OBS window 2012-09-01..2013-10-31:", int(obs.sum()), " depth_good in window:", int((obs & E.depth_good).sum()), " depth_good outside:", int((~obs & E.depth_good).sum()))
for w in (5, 10):
    e = np.arange(0, L + w, w)
    E[f"b{w}"] = np.floor(E.s / w).astype(int)
    t = E.groupby(f"b{w}").agg(n=("ID", "size"), n_Mu=("M", lambda m: int((m >= 2.15 - 1e-9).sum())),
                               n_obs=("obs_window", "sum"), n_dgood=("depth_good", "sum"),
                               n_dgood_obs=("depth_good", lambda d: int((d & E.loc[d.index, "obs_window"]).sum())))
    t = t.reindex(range(int(np.ceil(L / w))), fill_value=0)
    t.index = [f"{i*w:.0f}-{(i+1)*w:.0f}" for i in t.index]
    t.to_csv(OUTD + f"inventory_counts_bins{w}km.csv")
    print(f"\n== {w} km bins (event set, d<=15 km): n bins {len(t)}; >=30: {(t.n>=30).sum()}, >=50: {(t.n>=50).sum()}, >=100: {(t.n>=100).sum()}; M>=2.15 >=30: {(t.n_Mu>=30).sum()}; OBS window >=30: {(t.n_obs>=30).sum()}")
    print(t.T.to_string())
E[["ID", "t", "lon", "lat", "depth", "tier", "M", "s", "u", "d_bl", "depth_good", "obs_window", "zbz_region", "region"]].to_parquet(OUTD + "inventory_event_set_geom.parquet", index=False)
# distance distribution
print("\nd_bl quantiles (event set within 30 km, inside s):", c[c.event_set & c.inside & (c.d_bl <= 30)].d_bl.quantile([.5, .8, .9, .95, .99]).round(2).to_dict())

# ---------------------------------------------------------------- step: sta
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/home/mdenolle/wt_blanco/workflow/11_paper_plan")
import pbv2_common as C, pb_common as P
OUTD = "/wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/prereg/"
B = C.SECTIONS["BL"]
st = pd.read_csv("/home/mdenolle/wt_blanco/data/station_coverage_review_2026-09-30.csv")
ax = pd.read_csv("/home/mdenolle/wt_blanco/data/paper_plan/plate_boundaries_v2/plate_axes_v2_adopted.csv")
bl = ax[ax.section.str.startswith("BL")]
tr = np.vstack([P._densify(g[["lon", "lat"]].values) for _, g in bl.groupby("section", sort=False)])
st["d_bl"] = P.dist_to_trace(st.lon.values, st.lat.values, tr)
st["s"], st["u"] = B.su(st.lon.values, st.lat.values)
st["start"] = pd.to_datetime(st.start, errors="coerce"); st["end"] = pd.to_datetime(st.end, errors="coerce")
n = st[(st.d_bl <= 75)].copy()
print("stations within 75 km of the BL trace:", len(n), "networks:", n.network.value_counts().to_dict())
print(n.groupby("network").agg(n=("station", "size"), start=("start", "min"), end=("end", "max"), dmin=("d_bl", "min"), ver3=("ver3_picks", "sum")).to_string())
rows = []
for y0 in pd.date_range("2010-01-01", "2016-12-01", freq="3MS"):
    y1 = y0 + pd.DateOffset(months=3)
    a = n[(n.start < y1) & (n.end > y0)]
    rows.append(dict(quarter=str(y0.date()), n25=int((a.d_bl <= 25).sum()), n50=int((a.d_bl <= 50).sum()), n75=len(a),
                     nets=",".join(sorted(a[a.d_bl <= 50].network.unique()))))
Q = pd.DataFrame(rows); print(Q.to_string()); Q.to_csv(OUTD + "station_coverage_quarterly.csv", index=False)
n.to_csv(OUTD + "stations_within75km.csv", index=False)

# ---------------------------------------------------------------- step: sta2
import numpy as np, pandas as pd
OUTD = "/wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/prereg/"
n = pd.read_csv(OUTD + "stations_within75km.csv", parse_dates=["start", "end"])
for net, g in n.groupby("network"):
    print(net, "s positions of stations within 30 km of trace:", np.sort(g[g.d_bl <= 30].s.round(0).values).tolist())
per = {"P0 pre-OBS 2010-01..2012-08": ("2010-01-01", "2012-09-01"), "P1 X9 2012-09..2013-10": ("2012-09-01", "2013-11-01"),
       "P2 Z5 2013-11..2015-09": ("2013-11-01", "2015-10-01"), "P3 post 2015-10..2016-12": ("2015-10-01", "2017-01-01")}
cent = np.arange(5, 355, 10.0)
rows = []
for k, (a, b) in per.items():
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    act = n[(n.start < b) & (n.end > a)]
    for c in cent:
        d = np.hypot(act.s - c, act.u)   # frame distance (approx.)
        rows.append(dict(period=k, s_centre=c, n_sta_25km=int((d <= 25).sum()), n_sta_50km=int((d <= 50).sum())))
R = pd.DataFrame(rows)
print(R.pivot(index="period", columns="s_centre", values="n_sta_25km").to_string())
R.to_csv(OUTD + "station_coverage_bins10km_periods.csv", index=False)

# ---------------------------------------------------------------- step: mc
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/home/mdenolle/wt_blanco/workflow/11_paper_plan")
import pbv2_common as C
OUTD = "/wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/prereg/"
B = C.SECTIONS["BL"]
_ax = pd.read_csv("/home/mdenolle/wt_blanco/data/paper_plan/plate_boundaries_v2/plate_axes_v2_adopted.csv")
_tr = _ax[_ax.section.str.startswith("BL") & ~_ax.section.str.contains("step")].copy()
_tr["s"], _tr["u"] = B.su(_tr.lon.values, _tr.lat.values)
_tr = _tr.sort_values("s")
cent = np.arange(5, 355, 10.0)
lon, lat = (np.asarray(v) for v in B.lonlat(cent, np.interp(cent, _tr.s, _tr.u)))   # point on the v2 trace
out = {"s_centre": cent, "lon": lon.round(3), "lat": lat.round(3)}
for tag in ("", "_2011-2012", "_2013-2015", "_2016", "_2010"):
    g = pd.read_csv(f"/wd1/mdenolle_data/magnitude_converged/mc_maps_v61/mc_grid{tag}.csv")
    g = g[np.isfinite(g.mc_best)]
    key = lambda lo, la: np.round(np.asarray(lo) * 10).astype(int) * 100000 + np.round(np.asarray(la) * 10).astype(int)
    s = pd.Series(g.mc_best.values, index=key(g.lon.values, g.lat.values)); s = s[~s.index.duplicated()]
    out["mc" + (tag or "_all")] = pd.Series(key(lon, lat)).map(s).values
T = pd.DataFrame(out); print(T.T.to_string()); T.to_csv(OUTD + "mc_along_trace_bins10km.csv", index=False)

# ---------------------------------------------------------------- step: mt
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/home/mdenolle/wt_blanco/workflow/11_paper_plan")
import pbv2_common as C, pb_common as P
OUTD = "/wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/prereg/"
B = C.SECTIONS["BL"]
m = pd.read_csv("/home/mdenolle/wt_figs2/data/focal/comcat_mt.csv")
print("comcat_mt rows", len(m), "time", m.time.min(), m.time.max(), "mt_source", m.mt_source.value_counts().to_dict())
ax = pd.read_csv("/home/mdenolle/wt_blanco/data/paper_plan/plate_boundaries_v2/plate_axes_v2_adopted.csv")
bl = ax[ax.section.str.startswith("BL")]
tr = np.vstack([P._densify(g[["lon", "lat"]].values) for _, g in bl.groupby("section", sort=False)])
m["d_bl"] = P.dist_to_trace(m.lon.values, m.lat.values, tr)
m["s"], m["u"] = B.su(m.lon.values, m.lat.values)
b = m[(m.d_bl <= 25) & (m.s >= -5) & (m.s <= 357)].copy()
# Frohlich (1992) class from the moment tensor (r,t,p = up, south, east)
def axes(r):
    M = np.array([[r.mrr, r.mrt, r.mrp], [r.mrt, r.mtt, r.mtp], [r.mrp, r.mtp, r.mpp]], float)
    w, v = np.linalg.eigh(M)
    pl = lambda vec: np.degrees(np.arcsin(abs(vec[0]) / np.linalg.norm(vec)))   # plunge from the r (up) component
    return pl(v[:, 0]), pl(v[:, 1]), pl(v[:, 2])     # P (min), B, T (max)
pp = np.array([axes(r) for r in b.itertuples()])
b["plP"], b["plB"], b["plT"] = pp[:, 0], pp[:, 1], pp[:, 2]
b["frohlich"] = np.where(b.plP >= 60, "normal", np.where(b.plT >= 50, "thrust", np.where(b.plB >= 60, "strike-slip", "oblique")))
b["year"] = pd.to_datetime(b.time, utc=True, format="ISO8601").dt.year
print("tensors within 25 km of the BL trace:", len(b), "years", b.year.min(), b.year.max(), "mag", b.mag.min(), b.mag.max())
print("d_bl quantiles", b.d_bl.quantile([.5, .9]).round(1).to_dict())
print(b.frohlich.value_counts().to_dict())
print("pre-2010:", int((b.year < 2010).sum()), " 2010-2016:", int(b.year.between(2010, 2016).sum()), " after 2016:", int((b.year > 2016).sum()))
b[["id", "time", "lat", "lon", "depth", "mag", "magtype", "mt_source", "mt_type", "mt_depth", "s", "u", "d_bl", "plP", "plB", "plT", "frohlich", "year"]].to_csv(OUTD + "comcat_mt_blanco.csv", index=False)

# ---------------------------------------------------------------- step: classcounts
import numpy as np, pandas as pd
OUTD = "/wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/prereg/"
b = pd.read_csv("/home/mdenolle/wt_blanco/data/paper_plan/ngeo_gates/blanco_bends/prereg_geometry/bins5km_classes.csv")
E = pd.read_parquet(OUTD + "inventory_event_set_geom.parquet")
edges = np.r_[b.bin_lo.values, b.bin_hi.values[-1]]
E["bin"] = np.clip(np.searchsorted(edges, E.s.values, side="right") - 1, 0, len(b) - 1)
E["cls"] = b.cls.values[E.bin.values]
t = E.t
per = np.select([t < pd.Timestamp("2012-09-01", tz="UTC"), t < pd.Timestamp("2013-11-01", tz="UTC"), t < pd.Timestamp("2015-10-01", tz="UTC")], ["P0", "P1", "P2"], "P3")
E["period"] = per
n = E.groupby("bin").size().reindex(range(len(b)), fill_value=0)
b["n"] = n.values
print("bins with n>=30 by class:", b[b.n >= 30].cls.value_counts().to_dict(), " all bins:", b.cls.value_counts().to_dict())
print("bins n<30:", b[b.n < 30][["bin_lo", "bin_hi", "cls", "n"]].to_dict("records"))
print("events by class:", E.cls.value_counts().to_dict())
print(pd.crosstab(E.cls, E.period))
print("M>=2.15 by class:", E[E.M >= 2.15 - 1e-9].cls.value_counts().to_dict())
print("depth_good by class:", E[E.depth_good].cls.value_counts().to_dict())
b.to_csv(OUTD + "bins5km_classes_primary_counts.csv", index=False)
# ComCat MT (geometry cue / manipulation check): Frohlich class by zone of the ComCat epicentre's s
m = pd.read_csv(OUTD + "comcat_mt_blanco.csv")
m = m[(m.s >= 0) & (m.s <= 351.64)].copy()
m["bin"] = np.clip(np.searchsorted(edges, m.s.values, side="right") - 1, 0, len(b) - 1)
m["cls"] = b.cls.values[m.bin.values]
print("ComCat MT within 25 km, 0<=s<=L:", len(m)); print(pd.crosstab(m.cls, m.frohlich, margins=True))
print("pre-2010 only:"); print(pd.crosstab(m[m.year < 2010].cls, m[m.year < 2010].frohlich, margins=True))
print("|u| quantiles", m.u.abs().quantile([.5, .9]).round(1).to_dict())

# ---------------------------------------------------------------- copy small tables to the repository folder
import shutil  # noqa: E402
_G = "/home/mdenolle/wt_blanco/data/paper_plan/ngeo_gates/blanco_bends/prereg_geometry/"
for _f in ("inventory_counts_bins5km.csv", "inventory_counts_bins10km.csv", "station_coverage_quarterly.csv",
           "station_coverage_bins10km_periods.csv", "mc_along_trace_bins10km.csv", "comcat_mt_blanco.csv",
           "bins5km_classes_primary_counts.csv"):
    shutil.copy(OUTD + _f, _G + _f)
