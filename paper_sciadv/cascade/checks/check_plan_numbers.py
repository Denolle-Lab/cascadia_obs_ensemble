"""Recount the catalog-v6.1 numbers that the bullet manuscript quotes from PLAN.md section 1 (D-B121).

Counts only; no test statistic. Run with the project's pixi python:
    E=.pixi/envs/default; LD_LIBRARY_PATH=$E/lib $E/bin/python paper_sciadv/cascade/checks/check_plan_numbers.py
Writes paper_sciadv/cascade/checks/check_plan_numbers.txt.
"""
from pathlib import Path
import numpy as np
import pandas as pd

CAT = "/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv"          # md5 1cd909b59cb8493bc823ad60a07fbcde
FAM = "/wd1/mdenolle_data/catalog_v6/v6.1_analysis/clusters/families_zbz_v61.csv"
SEG = "/wd1/mdenolle_data/paper_plan/q1_slip_style/tables/events_q1_v61.parquet"  # Q1 segment join, boundaries v2
OUT = Path(__file__).with_suffix(".txt")

lines = []
c = pd.read_csv(CAT, usecols=["ID", "loc_source", "tier", "dist_over_depth", "event_flag", "M", "M_type",
                              "review_problems", "depth_quality"], low_memory=False)
lines.append(f"catalog rows {len(c)}; located (loc_source != none) {int((c.loc_source != 'none').sum())}")
for t in (2.5, 3.0, 3.5, 4.0):
    lines.append(f"M >= {t}: {int((c.M >= t).sum())}")
mw = c.M_type.isin(["Mw", "Mw_cal"])
lines.append(f"events with M_type Mw or Mw_cal: {int(mw.sum())} (Mw {int((c.M_type == 'Mw').sum())}, "
             f"Mw_cal {int((c.M_type == 'Mw_cal').sum())}); of them M >= 4.5: {int((mw & (c.M >= 4.5)).sum())}")

f = pd.read_csv(FAM, low_memory=False)
lines.append("families by type: " + str(f.type.value_counts().to_dict()))
lines.append("families with n_all >= 20: " + str(f[f.n_all >= 20].type.value_counts().to_dict()))
lines.append("families with n_all >= 50: " + str(f[f.n_all >= 50].type.value_counts().to_dict()))
res = f[f.mig_resolvable == True]
sw = res[res.type == "swarm"]
mig = sw[sw.mig_migrating == True]
lines.append(f"migration resolvable: {len(res)} families ({res.type.value_counts().to_dict()}); "
             f"resolvable swarms {len(sw)}, migrating {len(mig)}")
for _, r in mig.iterrows():
    lines.append(f"  migrating swarm {r.family_id}: region {r.region}, n_all {r.n_all}, start {str(r.start)[:10]}, "
                 f"radial speed {r.mig_v_radial_km_day:.2f} km/day, D90 {r.D90_m2s:.1f} m2/s, style '{r.mig_style}'")

# share of earthquakes with a picked station closer than the focal depth, per segment (tier A-C, no event flag)
s = pd.read_parquet(SEG)[["ID", "seg"]]
e = c[(c.loc_source != "none") & c.tier.isin(["A", "B", "C"]) & c.event_flag.isna()].merge(s, on="ID", how="inner")
g = e.groupby("seg").agg(n=("ID", "size"), near=("dist_over_depth", lambda x: float(np.mean(x < 1))))
lines.append("share with dist_over_depth < 1 (nearest picked station closer than focal depth), tier A-C, unflagged:")
for seg, r in g.sort_values("near", ascending=False).iterrows():
    lines.append(f"  {seg:5s} n {int(r.n):6d}  share {r.near:.2f}")
OUT.write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# depth-free station geometry: median epicentral distance to the nearest picked station, per segment (tier A-C, unflagged)
c2 = pd.read_csv(CAT, usecols=["ID", "loc_source", "tier", "event_flag", "dist_min"], low_memory=False)
e2 = c2[(c2.loc_source != "none") & c2.tier.isin(["A", "B", "C"]) & c2.event_flag.isna()].merge(s, on="ID", how="inner")
g2 = e2.groupby("seg").dist_min.agg(["size", "median"])
extra = ["median epicentral distance to the nearest picked station (km), tier A-C, unflagged:"]
for seg, r in g2.sort_values("median").iterrows():
    extra.append(f"  {seg:5s} n {int(r['size']):6d}  median {r['median']:.1f} km")

# share of each segment's Q1 event-set events (above the regional Mc) in its largest family
q = pd.read_parquet(SEG)
q = q[q.event_set == True] if q.event_set.dtype == bool else q[q.event_set.astype(str).str.lower().isin(["true", "1"])]
extra.append("Q1 event set (v6.1, above regional Mc): events per segment, largest family size and share (family_id -1 = background, excluded):")
for seg, d in q.groupby("seg"):
    fam = d.family_id[d.family_id >= 0]          # -1 = background (no family)
    big = int(fam.value_counts().iloc[0]) if len(fam) else 0
    extra.append(f"  {seg:5s} n {len(d):6d}  largest family {big:5d}  share {big / len(d):.2f}  without it {len(d) - big:6d}")
with OUT.open("a") as fh:
    fh.write("\n".join(extra) + "\n")
print("\n".join(extra))
