#!/usr/bin/env python3
"""Part 3: zone diagnostics (location quality, clustered fraction, capable fraction bound), depth datum check (S7)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("/wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/verify_data")
L = 351.64
e = pd.read_parquet(OUT / "verify_events_blanco.parquet")
fam = pd.read_csv("/wd1/mdenolle_data/catalog_v6/v6.1_analysis/clusters/families_zbz_v61.csv", usecols=["family_id", "n", "type"])
e = e.merge(fam.rename(columns={"n": "fam_n"}), on="family_id", how="left")
bx = pd.read_csv("/home/mdenolle/wt_blanco/data/paper_plan/ngeo_gates/blanco_bends/prereg_geometry/basin_extents.csv").set_index("basin")
edges = np.r_[np.arange(0, 350, 5.0), L]
cen = (edges[:-1] + edges[1:]) / 2
zone = np.array(["N"] * 70, dtype=object)
for k in ("GD", "CAS", "SUR", "EBD"):
    zone[(cen >= bx.loc[k, "s_lo"] - 2.5) & (cen <= bx.loc[k, "s_hi"] + 2.5)] = k
P = e[e.prim].copy()
P["zone"] = zone[P.bin.values]
P["clustered"] = P.cls != "background"
P["infam"] = P.family_id > 0
P["capable"] = P.infam & (P.fam_n >= 5)
P["sw"] = P.cls == "swarm"
g = P.groupby("zone").agg(events=("ID", "size"), h_max_med=("h_max", "median"), tierC=("tier", lambda t: (t == "C").mean()),
                          M_med=("M", "median"), M_ge215=("M", lambda m: (m >= 2.15).mean()),
                          clustered=("clustered", "mean"), in_family=("infam", "mean"), capable=("capable", "mean"),
                          swarm=("sw", "mean"), u_abs_med=("u", lambda u: np.median(np.abs(u))))
print(g.round(3).to_string())
print(P.groupby("zone").cls.value_counts(normalize=True).unstack().round(3).to_string())
# bound: M1_b <= capable_b for every bin
n = np.bincount(P.bin, minlength=70).astype(float)
cap = np.bincount(P.bin, weights=P.capable.astype(float), minlength=70) / np.maximum(n, 1)
sw = np.bincount(P.bin, weights=P.sw.astype(float), minlength=70) / np.maximum(n, 1)
el = n >= 30
lab = np.where(zone == "N", "N", np.where(zone == "EBD", "X", "R"))
print("bound holds in every bin:", bool(np.all(sw <= cap + 1e-12)))
print("R mean capable frac (eligible):", cap[el & (lab == "R")].mean(), " N:", cap[el & (lab == "N")].mean())
print("R mean M1:", 100 * sw[el & (lab == "R")].mean(), " N mean M1:", 100 * sw[el & (lab == "N")].mean())
print("N mean M1 needed for Delta>=10 even with every R capable family a swarm:", 100 * cap[el & (lab == "R")].mean() - 10)
# shift-null 95th percentile of Delta
st = pd.read_csv("/home/mdenolle/wt_blanco/data/paper_plan/ngeo_gates/blanco_bends/shift_null_primary.csv")
v = st[st.valid & st.delta.notna()]
print("circular-shift null Delta percentiles 5/50/95/max:", np.percentile(v.delta, [5, 50, 95]).round(2), round(float(v.delta.max()), 2))
# depth datum (S7): depth + surface_km for depth_good X9 events
x9 = e.E0 & (e.t >= pd.Timestamp("2012-09-01", tz="UTC")) & (e.t < pd.Timestamp("2013-11-01", tz="UTC"))
dg = e.tier.isin(["A", "B", "C"]) & e.depth_quality.eq("ok") & ~e.floor_limited.astype(str).str.lower().eq("true") & \
    ~e.far_only.astype(str).str.lower().eq("true") & ~e.deep_pass.astype(str).str.lower().eq("true")
bsf = e.depth + e.surface_km
m = x9 & dg
print("X9 depth_good events:", int(m.sum()), " bsf<0:", int((bsf[m] < 0).sum()), " bsf quantiles:", bsf[m].quantile([0, .05, .5, .95]).round(2).to_dict())
print("surface_km range (X9 depth_good):", e.surface_km[m].min(), e.surface_km[m].max())
# events per zone per window with h_max
for w, (a, b) in {"X9": ("2012-09-01", "2013-11-01"), "Z5": ("2013-11-01", "2015-10-01")}.items():
    mm = (P.t >= pd.Timestamp(a, tz="UTC")) & (P.t < pd.Timestamp(b, tz="UTC"))
    print(w, P[mm].groupby("zone").agg(n=("ID", "size"), hmax=("h_max", "median"), clustered=("clustered", "mean"),
                                       swarm=("sw", "mean")).round(3).to_dict("index"))
