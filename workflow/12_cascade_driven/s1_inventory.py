#!/usr/bin/env python3
"""S1 (D-B123) step 1: counts-only inventory for the catalog-test rules.

Allowed here (brief_rules.md, step 1): event counts per segment and year above candidate completeness levels,
completeness (Mc) estimates, location-error and magnitude-type summaries, candidate mainshock counts for T2, family
sizes by type. NOT computed here (and not read from any table): foreshock counts, background rates or their changes,
Bath differences, timing of the largest event, moment sums, cluster extents, branching ratios, migration. The family
table columns dM, M2, frac_before_largest, t_largest_days, extent_km, S1/S2/S3, mig_*, D*_m2s are not loaded.

Event set E0 (the Q1 event set without the clustering's regional-Mc cut): located (loc_source != none), event_flag
empty (removes explosions, quarry blasts, the Mount St Helens analog test signal), tiers A-C, not in the waveform-review
set P1. Segments: events_segments_<tag>.parquet (D-B117 plate boundaries v2, pb_common rule).

Run: python s1_inventory.py [--tag v61]
Outputs: data/paper_plan/cascade_driven/s1/inventory/*.csv (git), meta json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WD1 = Path("/wd1/mdenolle_data")
OUT = ROOT / "data/paper_plan/cascade_driven/s1/inventory"
CATS = {"v61": dict(csv=WD1 / "catalog_v6/v6.1/cascadia_catalog_v6.1.csv",
                    seg=WD1 / "paper_plan/v6.1/events_segments_v61.parquet",
                    clu=WD1 / "catalog_v6/v6.1_analysis/clusters")}
HOT = ["AX", "JR", "EN", "EXR", "GR", "BL", "SOV", "MSH"]
COLD = ["GP", "MFZ", "MTJ", "GS"]
SEED = 2026120501
MS_THR = [3.0, 3.5, 4.0, 4.5]


def md5(p, n=1 << 20):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()


# Code fix CF4 (RULES 17): one Mc estimator for the planning inventory and the runner, with exact integer-tenth bins
# (s1_common.mc_maxc; a magnitude on a tenth goes in the upper bin).
from s1_common import mc_maxc  # noqa: E402


def mc_boot(m, nb=200, rng=None):
    m = m[np.isfinite(m)]
    if len(m) < 50:
        return np.nan, np.nan
    v = np.array([mc_maxc(rng.choice(m, len(m))) for _ in range(nb)])
    return float(np.nanpercentile(v, 84)), float(np.nanpercentile(v, 97.5))


# registered fitting windows (RULES section 3.3); chosen from monthly counts and station operation only
W_OFF = ("2012-01-01", "2015-09-01")           # OBS years, whole months, end exclusive
W_AX = ("2014-11-01", "2017-01-01")            # Axial cabled array (OOI) events start 2014-11
N1_MIN = 200


def window_of(sg):
    return W_AX if sg == "AX" else W_OFF


def window_counts(E, rng):
    """Counts inside the registered windows: Mc_s (max of calendar-year MAXC+0.2 inside the window, years with
    >= 50 events), events >= Mc_s, the common Mc of the testable segments, events >= Mc_C, isolated candidate
    mainshocks M >= Mc + 1.5 (no E0 event of larger-or-equal M within 20 km in the 30 days before)."""
    rows = []
    for sg in HOT + COLD:
        w0, w1 = (pd.Timestamp(x, tz="UTC") for x in window_of(sg))
        g = E[(E.seg == sg) & (E.t >= w0) & (E.t < w1)]
        yr = g.groupby(g.t.dt.year).M.apply(lambda x: mc_maxc(x.values.astype(float)))
        mcs = float(np.nanmax(yr.values)) if np.isfinite(yr.values).any() else np.nan
        rows.append(dict(seg=sg, group=group(sg), w0=window_of(sg)[0], w1=window_of(sg)[1], n_E0=len(g),
                         Mc_s=mcs, n_ge_Mcs=int((g.M >= mcs - 1e-9).sum()) if np.isfinite(mcs) else 0))
    W = pd.DataFrame(rows)
    W["testable_T1_at_Mcs"] = W.n_ge_Mcs >= N1_MIN
    mcc = float(W.loc[W.testable_T1_at_Mcs, "Mc_s"].max())
    W["Mc_C"] = mcc
    tt = E.t.values.astype("datetime64[s]").astype(np.int64) / 86400.0
    mm = E.M.values.astype(float)
    la, lo = E.lat.values, E.lon.values

    def isolated(i):
        dt = tt[i] - tt
        w = (dt > 0) & (dt <= 30) & (mm >= mm[i] - 1e-9)
        if not w.any():
            return True
        d = 111.195 * np.hypot(la[w] - la[i], (lo[w] - lo[i]) * np.cos(np.radians(la[i])))
        return not (d <= 20).any()

    for k, r in W.iterrows():
        w0, w1 = (pd.Timestamp(x, tz="UTC") for x in window_of(r.seg))
        inw = ((E.seg == r.seg) & (E.t >= w0) & (E.t < w1)).values
        W.loc[k, "n_ge_McC"] = int((inw & (mm >= mcc - 1e-9)).sum())
        for lab, thr in (("Mcs", r.Mc_s + 1.5), ("McC", mcc + 1.5)):
            idx = np.where(inw & (mm >= thr - 1e-9))[0]
            W.loc[k, f"M_ms_{lab}"] = thr
            W.loc[k, f"n_ms_{lab}"] = len(idx)
            W.loc[k, f"n_ms_iso_{lab}"] = int(sum(isolated(i) for i in idx))
    W.round(3).to_csv(OUT / "window_counts.csv", index=False)
    print(W.round(2).to_string())


def group(s):
    return "hot" if s in HOT else ("cold" if s in COLD else "neither")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v61")
    a = ap.parse_args()
    t0 = time.time()
    C = CATS[a.tag]
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    s = pd.read_parquet(C["seg"], columns=["ID", "t", "lat", "lon", "tier", "h_min", "h_max", "sig_z", "surface_km",
                                           "event_flag", "review_P1", "is_eq", "abc", "M", "M_type", "seg",
                                           "loc_source"])
    c = pd.read_csv(C["csv"], usecols=["ID", "dist_min", "ML_method", "Mw_mt", "magnitude_source", "event_flag"],
                    low_memory=False).rename(columns={"event_flag": "flag_cat"})
    e = s.merge(c, on="ID", how="left", validate="1:1")
    e["t"] = pd.to_datetime(e.t, utc=True, format="ISO8601") if e.t.dtype == object else e.t
    e["year"] = e.t.dt.year
    e["E0"] = e.loc_source.ne("none") & e.is_eq & e.abc & ~e.review_P1.astype(bool)
    e["group"] = e.seg.map(group)
    E = e[e.E0].copy()

    # ---- per segment: counts, Mc, location error, magnitude types
    rows = []
    for sg, g in e.groupby("seg"):
        gE = g[g.E0]
        m = gE.M.values.astype(float)
        mc = mc_maxc(m)
        mc84, mc975 = mc_boot(m, rng=rng)
        yr = gE.groupby("year").M.apply(lambda x: mc_maxc(x.values.astype(float)))
        mc_year_max = float(np.nanmax(yr.values)) if np.isfinite(yr.values).any() else np.nan
        rows.append(dict(
            seg=sg, group=group(sg), n_located=int(g.loc_source.ne("none").sum()),
            n_flag_analog=int(g.flag_cat.fillna("").str.contains("analog_test_signal").sum()),
            n_flag_other=int((g.flag_cat.notna() & ~g.flag_cat.fillna("").str.contains("analog_test_signal")).sum()),
            n_P1=int(g.review_P1.astype(bool).sum()), n_tierD=int(g.tier.eq("D").sum()),
            n_E0=len(gE), n_E0_withM=int(np.isfinite(m).sum()),
            n_Mw=int(gE.M_type.isin(["Mw", "Mw_cal"]).sum()), n_ML_mapped=int(gE.ML_method.eq("mapped").sum()),
            first=str(gE.t.min())[:10] if len(gE) else "", last=str(gE.t.max())[:10] if len(gE) else "",
            Mc_maxc=mc, Mc_boot84=mc84, Mc_boot975=mc975, Mc_year_max=mc_year_max,
            n_years_Mc=int(np.isfinite(yr.values).sum()),
            n_ge_Mc=int((m >= mc - 1e-9).sum()) if np.isfinite(mc) else 0,
            n_ge_Mc84=int((m >= mc84 - 1e-9).sum()) if np.isfinite(mc84) else 0,
            n_ge_2p15=int((m >= 2.15 - 1e-9).sum()),
            Mmax=float(np.nanmax(m)) if np.isfinite(m).any() else np.nan,
            h_max_med_km=float(gE.h_max.median()), h_min_med_km=float(gE.h_min.median()),
            sig_z_med_km=float(gE.sig_z.median()), dist_min_med_km=float(gE.dist_min.median()),
            frac_offshore=float((gE.surface_km < 0).mean()) if len(gE) else np.nan))
    seg = pd.DataFrame(rows)
    # group-uniform Mc candidates: max over the group's segments of each segment estimate
    for gname, segs in (("hot", HOT), ("cold", COLD)):
        q = seg[seg.seg.isin(segs)]
        for col in ["Mc_maxc", "Mc_boot84", "Mc_year_max"]:
            seg.loc[seg.group == gname, f"Mcg_{col}"] = float(q[col].max())
    for col in ["Mc_maxc", "Mc_boot84", "Mc_year_max"]:
        mcg = seg[f"Mcg_{col}"]
        seg[f"n_ge_Mcg_{col}"] = [int((E[E.seg == sg].M >= v - 1e-9).sum()) if np.isfinite(v) else 0
                                  for sg, v in zip(seg.seg, mcg)]
    order = {k: i for i, k in enumerate(HOT + COLD)}
    seg["o"] = seg.seg.map(order).fillna(99)
    seg = seg.sort_values(["o", "seg"]).drop(columns="o")
    seg.round(3).to_csv(OUT / "segments.csv", index=False)

    # ---- per segment and year: counts and Mc
    sy = E.groupby(["seg", "year"]).agg(n_E0=("ID", "size"), n_withM=("M", lambda x: int(np.isfinite(x).sum())),
                                        Mc_maxc=("M", lambda x: mc_maxc(x.values.astype(float)))).reset_index()
    for thr in (1.5, 2.15, 2.5):
        sy[f"n_ge_{thr}"] = E.assign(k=E.M >= thr).groupby(["seg", "year"]).k.sum().values
    sy["group"] = sy.seg.map(group)
    sy.round(3).to_csv(OUT / "segment_year.csv", index=False)

    # ---- T2 candidate mainshocks: counts only (no foreshock or aftershock count)
    # isolation used for counting: no E0 event of larger-or-equal M within 20 km in the 30 days before it
    ms_rows = []
    xyz = np.c_[E.lat.values, E.lon.values]
    tt = E.t.values.astype("datetime64[s]").astype(np.int64) / 86400.0
    mm = E.M.values.astype(float)
    for thr in MS_THR:
        idx = np.where(mm >= thr - 1e-9)[0]
        iso = []
        for i in idx:
            dt = tt[i] - tt
            w = (dt > 0) & (dt <= 30) & (mm >= mm[i] - 1e-9)
            if w.any():
                d = 111.195 * np.hypot(xyz[w, 0] - xyz[i, 0], (xyz[w, 1] - xyz[i, 1]) * np.cos(np.radians(xyz[i, 0])))
                iso.append(not (d <= 20).any())
            else:
                iso.append(True)
        iso = np.array(iso, bool)
        segs = E.seg.values[idx]
        for sg in pd.unique(E.seg):
            k = segs == sg
            ms_rows.append(dict(seg=sg, group=group(sg), M_thr=thr, n_ge=int(k.sum()), n_isolated=int((k & iso).sum())))
    ms = pd.DataFrame(ms_rows).sort_values(["M_thr", "seg"])
    ms.to_csv(OUT / "t2_mainshock_counts.csv", index=False)
    msg = ms.groupby(["group", "M_thr"])[["n_ge", "n_isolated"]].sum().reset_index()
    msg.to_csv(OUT / "t2_mainshock_counts_group.csv", index=False)

    # ---- largest events (M >= 5.0), time and segment only
    big = E[E.M >= 5.0][["ID", "t", "lat", "lon", "M", "M_type", "Mw_mt", "seg"]].sort_values("t")
    big.to_csv(OUT / "events_M5.csv", index=False)

    # ---- family sizes by type and segment (n and type only)
    z = pd.read_csv(C["clu"] / f"events_zbz_{a.tag}.csv.gz", usecols=["event_id", "family_id", "in_analysis"],
                    low_memory=False).rename(columns={"event_id": "ID"})
    f = pd.read_csv(C["clu"] / f"families_zbz_{a.tag}.csv", usecols=["family_id", "n", "n_all", "type", "Mmax",
                                                                       "start"])
    ez = E.merge(z, on="ID", how="left")
    fam_seg = ez[ez.family_id > 0].groupby("family_id").seg.agg(lambda x: x.value_counts().index[0])
    f["seg"] = f.family_id.map(fam_seg)
    f["group"] = f.seg.map(lambda x: group(x) if isinstance(x, str) else "none")
    rows = []
    for (sg, ty), g in f.dropna(subset=["seg"]).groupby(["seg", "type"]):
        rows.append(dict(seg=sg, group=group(sg), type=ty, n_fam=len(g), n_ge5=int((g.n >= 5).sum()),
                         n_ge10=int((g.n >= 10).sum()), n_ge20=int((g.n >= 20).sum()), n_ge50=int((g.n >= 50).sum()),
                         n_max=int(g.n.max())))
    fs = pd.DataFrame(rows)
    fs.to_csv(OUT / "family_sizes.csv", index=False)
    fs.groupby(["group", "type"])[["n_fam", "n_ge5", "n_ge10", "n_ge20", "n_ge50"]].sum().reset_index() \
        .to_csv(OUT / "family_sizes_group.csv", index=False)
    # the three largest families per segment (size, type, start, Mmax): needed to name the big-sequence controls
    top = f.dropna(subset=["seg"]).sort_values("n", ascending=False).groupby("seg").head(3) \
        .sort_values(["seg", "n"], ascending=[True, False])
    top[["seg", "group", "family_id", "type", "n", "n_all", "Mmax", "start"]].to_csv(OUT / "largest_families.csv",
                                                                                     index=False)
    window_counts(E, rng)
    meta = dict(tag=a.tag, catalog=str(C["csv"]), catalog_md5=md5(C["csv"]), segments=str(C["seg"]),
                segments_md5=md5(C["seg"]), families_md5=md5(C["clu"] / f"families_zbz_{a.tag}.csv"),
                seed=SEED, n_E0=int(len(E)), run_s=round(time.time() - t0, 1),
                written=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                not_read=["dM", "M2", "frac_before_largest", "t_largest_days", "extent_km", "S1_no_dominant",
                          "S2_late_peak", "S3_chain", "mig_*", "D90_m2s", "D50_m2s", "parent_id", "log_eta"])
    (OUT / "inventory_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
