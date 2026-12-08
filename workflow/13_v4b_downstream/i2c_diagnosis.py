#!/usr/bin/env python3
"""v4B ingest step 2c: diagnosis of the impossible values (rule A2, two-sided; rule B7, both datum readings).

Counts v4B events above the solid surface and beyond the deep bound of their tectonic unit, and tests whether the
above-surface events carry the signature of the cause traced in v4 (EXP-035, D-B055; round-1 root-cause report
/wd1/mdenolle_data/tomo_v1/above_surface/round1_2026-11-24/results.json): no free surface in the GENIE locator or in
GraphDD, so (1) event density runs smoothly across the surface with no pile-up, (2) offshore above-surface events sit
above sea level as often as in the water column, (3) they are the shallow tail of a large vertical error on poorly
constrained events (large spatial sigma, few picks, far stations, seafloor-only networks), (4) at Axial a mirror
ambiguity through the flat station plane. A surface constraint (GENIE use_topography, a bound at sea level, a floor)
would instead leave a pile-up at the bound, no event above sea level offshore, and above-surface events only where the
assumed surface differs from the true one.

Readings: R1 = depth as given is below sea level (assumed, not confirmed by McBrearty); R2 = depth as given is below the
local surface. Surface: D-B068 merged surface (as v6.x) at the v4B epicentre; earth_relief 01m counts are in the
`seismo depth above-surface` outputs (checks/tools). Deep bounds: the region's bounds table (jdf_ridge 6 / 8 km below
the seafloor, P-PHYS-02) and, for oceanic_plate units of age >= 1 Myr, the 800 C isotherm of the local age (plate
cooling HSC and GDH1, the plugin's interpret_tools.temperature; an event is beyond when both models put it above
800 C). Other units have no bound in the region's table: "no_bound" (unvalidated on the deep side, not passed).

Nothing is moved, clamped or dropped. Outputs: RUN/impossible_values_counts.csv, RUN/checks/diag_*.csv,
RUN/work/v4B_diag.parquet (per-event flags for the canonical table).
"""
from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pandas as pd

import ingest_common as C

sys.path.insert(0, str(C.WT / "workflow/10_tomography"))
sys.path.insert(0, str(C.WT / "workflow/08_relocation"))
_spec = importlib.util.spec_from_file_location(
    "interpret_tools", "/home/mdenolle/wt_agents_v1/plugins/seismo-agents/skills/catalog-interpret/scripts/interpret_tools.py")
IT = importlib.util.module_from_spec(_spec)
sys.path.insert(0, "/home/mdenolle/wt_agents_v1/plugins/seismo-agents/lib")
_spec.loader.exec_module(IT)

T_HARD = 800.0
OFF_REG = ["Axial", "Endeavour", "JdF ridge/plate", "Explorer", "Blanco", "Gorda", "Mendocino", "Offshore forearc"]
REGIONS = [("Axial", 45.7, 46.2, -130.3, -129.7), ("Endeavour", 47.7, 48.3, -129.5, -128.7),
           ("Explorer", 48.3, 51.5, -131.5, -127.5), ("Blanco", 42.8, 44.7, -130.8, -126.4),
           ("Gorda", 40.5, 42.8, -128.0, -124.9), ("Mendocino", 39.5, 40.5, -128.5, -123.5),
           ("JdF ridge/plate", 44.7, 48.3, -131.5, -127.3), ("Offshore forearc", 40.5, 51.5, -127.3, -124.0),
           ("Puget/Georgia", 46.8, 49.5, -123.5, -121.8), ("Cascades", 40.5, 49.5, -122.4, -120.5)]


def region_label(lat, lon):
    """Box rules of workflow/08_relocation/a2_parse_hyp.py REGIONS (first match wins), vectorized; checked against
    a2_parse_hyp.region on every row below."""
    out = np.full(len(lat), "Other onshore", dtype=object)
    done = np.zeros(len(lat), bool)
    for name, a, b, c, d in REGIONS:
        m = ~done & (lat >= a) & (lat < b) & (lon >= c) & (lon < d)
        out[m] = name
        done |= m
    return out


def share_table(df, by, flag, name):
    g = df.groupby(by, observed=True)[flag].agg(["size", "sum"]).rename(columns={"size": "n", "sum": "n_above"})
    g["pct_above"] = 100 * g.n_above / g.n
    g.insert(0, "factor", name)
    g.index.name = "level"
    return g.reset_index()


def main():
    b = pd.read_parquet(C.WORK / "v4B_base.parquet")
    n = len(b)
    import a2_parse_hyp as PH
    b["region_v4B"] = region_label(b.lat.values, b.lon.values)
    chk = np.array([PH.region(la, lo) for la, lo in zip(b.lat.values, b.lon.values)], dtype=object)
    assert (chk == b.region_v4B.values).all(), "vectorized region rule differs from a2_parse_hyp.region"
    e = b.surface_km_merged.values
    z = b.depth_km.values
    b["offshore"] = e < 0
    b["z_bsf_R1"] = z + e                       # R1: depth below sea level -> below the solid surface
    b["z_bsf_R2"] = z                           # R2: depth below the local surface
    b["above_surface_R1"] = b.z_bsf_R1 < 0
    b["above_surface_R2"] = b.z_bsf_R2 < 0
    b["height_above_R1_km"] = np.where(b.above_surface_R1, -b.z_bsf_R1, 0.0)
    b["height_above_R2_km"] = np.where(b.above_surface_R2, -b.z_bsf_R2, 0.0)
    b["above_sea_level_R1"] = z < 0
    b["in_water_column_R1"] = b.offshore & (z >= 0) & b.above_surface_R1
    b["above_surface_R1_er01m"] = (z + b.surface_km_er01m.values) < 0

    # cross-check against the plugin tool outputs (same surface column, tol 0)
    for R in ("R1", "R2"):
        ids = set(pd.read_csv(C.CHECKS / f"tools/above_{R}_merged_tol0.csv", dtype={"event_id": str}).event_id)
        mine = set(b.event_id.astype(str)[b[f"above_surface_{R}"]])
        assert ids == mine, (R, len(ids), len(mine), len(ids ^ mine))

    # ------------------------------------------------------------------ units and deep bounds
    for R in ("R1", "R2"):
        u = pd.read_csv(C.CHECKS / f"tools/units_{R}.csv", usecols=["event_id", "unit", "unit_type", "age_myr"])
        assert (u.event_id.values == b.event_id.values).all()
        b[f"unit_{R}"], b[f"unit_type_{R}"] = u.unit.values, u.unit_type.values
    b["age_myr"] = u.age_myr.values
    bnd = pd.read_csv("/home/mdenolle/wt_agents_v1/plugins/seismo-agents/knowledge/literature-priors/cascadia_bounds.csv")
    bmap = {r.unit: (r.d90_bsf_pass_km, r.d90_bsf_hard_km) for r in bnd.itertuples() if pd.notna(r.d90_bsf_hard_km)}
    for R in ("R1", "R2"):
        zb = b[f"z_bsf_{R}"].values
        ut, un = b[f"unit_type_{R}"].values, b[f"unit_{R}"].values
        flag = np.full(n, "no_bound", dtype=object)
        T_h = np.full(n, np.nan)
        T_g = np.full(n, np.nan)
        oc = (ut == "oceanic_plate")
        ok = oc & np.isfinite(b.age_myr.values) & (b.age_myr.values >= 1.0)
        flag[oc] = "not_applicable"                 # oceanic plate with age < 1 Myr or no age: near-axis cooling
        if ok.any():
            T_h[ok] = IT.temperature(np.clip(zb[ok], 0, None), b.age_myr.values[ok], "hsc")
            T_g[ok] = IT.temperature(np.clip(zb[ok], 0, None), b.age_myr.values[ok], "gdh1")
            beyond = np.fmin(T_h[ok], T_g[ok]) > T_HARD
            flag[np.flatnonzero(ok)] = np.where(beyond, "beyond", "within")
        for unit, (lo, hi) in bmap.items():
            m = un == unit
            flag[m] = np.where(zb[m] > hi, "beyond", "within")
        b[f"deep_bound_{R}"] = flag
        b[f"T_hsc_C_{R}"], b[f"T_gdh1_C_{R}"] = T_h, T_g

    # ------------------------------------------------------------------ counts table (impossible_values_counts.csv)
    rows = []
    for R, lab in (("R1", "depth below sea level (assumed)"), ("R2", "depth below the local surface")):
        a = b[f"above_surface_{R}"]
        rows.append(dict(side="above surface", reading=R, reading_label=lab, group="all", n=n, n_flagged=int(a.sum()),
                         pct=100 * a.mean(), median_height_km=float(b.loc[a, f"height_above_{R}_km"].median()),
                         note="D-B068 merged surface, any height (tol 0)"))
        for reg, g in b.groupby("region_v4B"):
            aa = g[f"above_surface_{R}"]
            rows.append(dict(side="above surface", reading=R, reading_label=lab, group=f"region {reg}", n=len(g),
                             n_flagged=int(aa.sum()), pct=100 * aa.mean(),
                             median_height_km=float(g.loc[aa, f"height_above_{R}_km"].median()) if aa.any() else np.nan))
        f = b[f"deep_bound_{R}"]
        for unit, g in b.groupby(f"unit_{R}"):
            ff = f[g.index]
            rows.append(dict(side="deep bound", reading=R, reading_label=lab, group=f"unit {unit}", n=len(g),
                             n_flagged=int((ff == "beyond").sum()),
                             pct=100 * (ff == "beyond").sum() / max(1, ((ff == "beyond") | (ff == "within")).sum()),
                             n_within=int((ff == "within").sum()), n_no_bound=int((ff == "no_bound").sum()),
                             n_not_applicable=int((ff == "not_applicable").sum()),
                             note=("800 C isotherm (HSC and GDH1), age >= 1 Myr" if g[f"unit_type_{R}"].iloc[0] ==
                                   "oceanic_plate" else (f"bounds table hard {bmap[unit][1]} km bsf" if unit in bmap
                                                          else "no bound in the region's table: unvalidated"))))
        rows.append(dict(side="deep bound", reading=R, reading_label=lab, group="all", n=n,
                         n_flagged=int((f == "beyond").sum()), n_within=int((f == "within").sum()),
                         n_no_bound=int((f == "no_bound").sum()), n_not_applicable=int((f == "not_applicable").sum()),
                         pct=100 * (f == "beyond").sum() / max(1, ((f == "beyond") | (f == "within")).sum()),
                         note="pct of the events that have a bound"))
    cnt = pd.DataFrame(rows)
    cnt.insert(0, "label", C.LABEL)
    cnt.to_csv(C.RUN / "impossible_values_counts.csv", index=False)

    # ------------------------------------------------------------------ signature tests (R1 primary; R2 alongside)
    sig = []
    # (1) overlap with v4 above-surface events by raw_ID (v4 under the same reading and surface at its own epicentre)
    import b4_surface as BS
    v4 = C.read_genie(C.V4_EVENTS)
    v4 = v4[v4.raw_ID.notna()].copy()
    v4["e"] = BS.surface_m(v4.longitude.values, v4.latitude.values) / 1000.0
    v4["above_R1_v4"] = (v4["depth(km)"] + v4.e) < 0
    v4["above_R2_v4"] = v4["depth(km)"] < 0
    v4["raw_ID"] = v4.raw_ID.astype(np.int64)
    j = b.merge(v4[["raw_ID", "above_R1_v4", "above_R2_v4", "depth(km)", "e"]].rename(
        columns={"depth(km)": "depth_v4", "e": "surface_v4"}), on="raw_ID", how="left")
    shared = j.above_R1_v4.notna()
    for R in ("R1", "R2"):
        x = pd.crosstab(j.loc[shared, f"above_surface_{R}"], j.loc[shared, f"above_{R}_v4"].astype(bool))
        for a4 in (False, True):
            for ab in (False, True):
                sig.append(dict(test="1 overlap with v4 above-surface (shared raw_ID)", reading=R,
                                level=f"v4 above={a4}, v4B above={ab}", n=int(x.loc[ab, a4]) if ab in x.index and
                                a4 in x.columns else 0))
        nb = int(j.loc[~shared, f"above_surface_{R}"].sum())
        sig.append(dict(test="1 overlap with v4 above-surface (shared raw_ID)", reading=R,
                        level="v4B new events (no v4 row): above", n=nb, n_total=int((~shared).sum())))
    sig.append(dict(test="1 v4 above-surface share (all v4 rows with raw_ID)", reading="R1",
                    level="v4", n=int(v4.above_R1_v4.sum()), n_total=len(v4)))
    sig.append(dict(test="1 v4 above-surface share (all v4 rows with raw_ID)", reading="R2",
                    level="v4", n=int(v4.above_R2_v4.sum()), n_total=len(v4)))
    # (2) offshore above-surface events: water column vs above sea level (R1); v4 for comparison
    off = b.offshore & b.above_surface_R1
    sig.append(dict(test="2 offshore above-surface (R1): in the water column", reading="R1", level="v4B",
                    n=int((off & ~b.above_sea_level_R1).sum()), n_total=int(off.sum())))
    sig.append(dict(test="2 offshore above-surface (R1): above sea level", reading="R1", level="v4B",
                    n=int((off & b.above_sea_level_R1).sum()), n_total=int(off.sum())))
    off4 = (v4.e < 0) & v4.above_R1_v4
    sig.append(dict(test="2 offshore above-surface (R1): in the water column", reading="R1", level="v4",
                    n=int((off4 & (v4["depth(km)"] >= 0)).sum()), n_total=int(off4.sum())))
    sig.append(dict(test="2 offshore above-surface (R1): above sea level", reading="R1", level="v4",
                    n=int((off4 & (v4["depth(km)"] < 0)).sum()), n_total=int(off4.sum())))
    onl = ~b.offshore
    sig.append(dict(test="2 onshore above-surface (R1)", reading="R1", level="v4B", n=int((onl & b.above_surface_R1).sum()),
                    n_total=int(onl.sum())))
    sig = pd.DataFrame(sig)

    # (3) shares by factor (R1 and R2)
    b["elev_class"] = pd.cut(b.surface_km_merged, [-10, -3, -2, -1, -0.2, 0, 0.5, 1, 2, 5],
                             labels=["< -3 km", "-3 to -2", "-2 to -1", "-1 to -0.2", "-0.2 to 0 (shelf)", "0-0.5",
                                     "0.5-1", "1-2", "> 2 km"])
    b["dist_class"] = pd.cut(b.dist_min_km, [0, 5, 15, 30, 80, 2000], labels=["<5", "5-15", "15-30", "30-80", ">80"],
                             include_lowest=True)
    b["distS_class"] = pd.cut(b.dist_min_S_km, [0, 5, 15, 30, 80, 2000], labels=["<5", "5-15", "15-30", "30-80", ">80"],
                              include_lowest=True).cat.add_categories("no S pick")
    b.loc[b.dist_min_S_km.isna(), "distS_class"] = "no S pick"
    b["sigma_quintile"] = pd.qcut(b.sigma_m, 5, labels=["Q1 (smallest)", "Q2", "Q3", "Q4", "Q5 (largest)"])
    b["npick_class"] = pd.cut(b.n_picks, [0, 6, 10, 25, 10000], labels=["<=6", "7-10", "11-25", ">25"])
    b["nS_class"] = pd.cut(b.n_S, [-1, 0, 2, 5, 10000], labels=["0", "1-2", "3-5", ">5"])
    b["seafloor_only"] = np.where(b.share_seafloor_sta == 1, "seafloor stations only",
                                  np.where(b.share_seafloor_sta > 0, "mixed", "land stations only"))
    b["neg_tt"] = np.where(b.n_neg_tt > 0, "has a negative travel time", "no negative travel time") \
        if "n_neg_tt" in b else "n/a"
    fac = []
    for R in ("R1", "R2"):
        for col, name in (("region_v4B", "region (v4B epicentre)"), ("elev_class", "surface elevation (km)"),
                          ("dist_class", "nearest picked station (km)"), ("distS_class", "nearest S-picked station (km)"),
                          ("sigma_quintile", "spatial_sigma quintile"), ("npick_class", "number of picks"),
                          ("nS_class", "number of S picks"), ("seafloor_only", "station types")):
            t = share_table(b, col, f"above_surface_{R}", name)
            t.insert(0, "reading", R)
            fac.append(t)
    fac = pd.concat(fac, ignore_index=True)
    fac.to_csv(C.CHECKS / "diag_above_by_factor.csv", index=False)

    # (4) density continuity across the surface and across sea level (250 m bins), R1, by region
    dc = []
    for reg, g in b.groupby("region_v4B"):
        zb = g.z_bsf_R1
        n_above, n_below = int(((zb >= -0.25) & (zb < 0)).sum()), int(((zb >= 0) & (zb < 0.25)).sum())
        zs = g.depth_km[g.offshore]
        dc.append(dict(region=reg, n=len(g), n_0_250m_above_surface=n_above, n_0_250m_below_surface=n_below,
                       ratio_above_below=n_above / n_below if n_below else np.nan,
                       n_0_250m_above_sea_level_offshore=int(((zs >= -0.25) & (zs < 0)).sum()),
                       n_0_250m_below_sea_level_offshore=int(((zs >= 0) & (zs < 0.25)).sum())))
    dc = pd.DataFrame(dc)
    dc["ratio_across_sea_level"] = dc.n_0_250m_above_sea_level_offshore / dc.n_0_250m_below_sea_level_offshore
    dc.to_csv(C.CHECKS / "diag_density_across_surface.csv", index=False)

    # (5) pinning: repeated depth values and 10 m bins far above their running median
    vc = b.depth_km.round(4).value_counts()
    h, edges = np.histogram(b.depth_km, bins=np.arange(-5, 81, 0.01))
    hs = pd.Series(h)
    med = hs.rolling(101, center=True, min_periods=20).median()
    sd = np.sqrt(med.clip(lower=1))
    spikes = pd.DataFrame({"bin_top_km": edges[:-1], "n": h, "running_median": med.values,
                           "z": ((hs - med) / sd).values})
    spikes = spikes[spikes.z > 5].sort_values("z", ascending=False)
    pin = {"min_depth_km": float(b.depth_km.min()), "max_depth_km": float(b.depth_km.max()),
           "n_at_min": int((b.depth_km == b.depth_km.min()).sum()), "n_at_max": int((b.depth_km == b.depth_km.max()).sum()),
           "most_repeated_values": vc.head(5).to_dict(), "n_10m_bins_over_5sigma": int(len(spikes)),
           "top_spikes": spikes.head(10).round(3).to_dict("records"),
           "n_depth_exactly_0": int((b.depth_km == 0).sum())}

    # (6) vertical-error tail: depth change from v4 for above vs other events (shared raw_ID, R1)
    j["dz_v4b_minus_v4"] = j.depth_km - j.depth_v4
    tail = j[shared].groupby("above_surface_R1").dz_v4b_minus_v4.describe(percentiles=[.1, .5, .9])
    tail.index = [f"v4B above (R1)={i}" for i in tail.index]
    v61 = pd.read_csv(C.V61, usecols=["raw_ID", "depth", "surface_km", "loc_source", "tier"], low_memory=False)
    v61 = v61[v61.raw_ID.notna() & v61.loc_source.eq("nll3d")].assign(raw_ID=lambda d: d.raw_ID.astype(np.int64))
    j2 = b.merge(v61, on="raw_ID", how="inner")
    j2["dz_v4b_minus_v61"] = j2.depth_km - j2.depth
    tail2 = j2.groupby(["offshore", "above_surface_R1"]).dz_v4b_minus_v61.describe(percentiles=[.1, .5, .9])
    tail2.index = [f"offshore={a}, v4B above (R1)={c}" for a, c in tail2.index]
    tails = pd.concat([tail.assign(reference="v4 (GENIE/GraphDD, same detections)"),
                       tail2.assign(reference="v6.1 (NLL-SSST, surface floor; offshore biased deep, EL-010..013)")])
    tails.to_csv(C.CHECKS / "diag_depth_change_above_vs_other.csv")

    # (7) Axial: the OO cabled-array mirror signature of v4 (share above at Axial), R1
    ax = b.region_v4B == "Axial"
    axial = {"n": int(ax.sum()), "above_R1": int(b.above_surface_R1[ax].sum()),
             "above_sea_level": int(b.above_sea_level_R1[ax].sum()),
             "z_bsf_R1_median": float(b.z_bsf_R1[ax].median()), "z_bsf_R1_p10": float(b.z_bsf_R1[ax].quantile(.1)),
             "v4_axial_above_R1_shared": int(j.loc[shared & (j.region_v4B == "Axial"), "above_R1_v4"].sum()),
             "v4_axial_shared": int((shared & (j.region_v4B == "Axial")).sum())}

    sig.to_csv(C.CHECKS / "diag_signature.csv", index=False)
    C.write_json(C.CHECKS / "diag_pinning_axial.json", {"pinning": pin, "axial": axial})
    keep = ["event_id", "region_v4B", "offshore", "z_bsf_R1", "z_bsf_R2", "above_surface_R1", "above_surface_R2",
            "height_above_R1_km", "height_above_R2_km", "above_sea_level_R1", "in_water_column_R1",
            "above_surface_R1_er01m", "unit_R1", "unit_type_R1", "unit_R2", "unit_type_R2", "age_myr",
            "deep_bound_R1", "deep_bound_R2", "T_hsc_C_R1", "T_gdh1_C_R1", "T_hsc_C_R2", "T_gdh1_C_R2"]
    b[keep].to_parquet(C.WORK / "v4B_diag.parquet")
    pd.set_option("display.width", 220)
    print(cnt[cnt.group == "all"].to_string())
    print(cnt[(cnt.side == "deep bound")].to_string())
    print(sig.to_string())
    print(dc.to_string())
    print(pin)
    print(axial)
    print(tails.round(2).to_string())


if __name__ == "__main__":
    main()
