"""Interpretation stage (catalog-interpret E9): the depth-free claims of the v4B characterization rerun on the earlier
catalog versions that have clustering outputs: v4 (McBrearty v1 hypocentres, v4.1 converged magnitudes), v5.1, v6.0
and v6.1 (reproduction check against the characterization tables). v4B rows are read from characterize/compare.

Study 20261207-v4b-downstream, plan EL-036. Label: exploratory (v4B), not gated. Outputs to interpret/ on /wd1
(PRIVATE: the v4B rows and the v4 rows rest on McBrearty's catalogs). No v4B-derived number in this file.

Per version and S1 segment (BL GR GP MFZ MTJ GS AX JR EXP MSH):
  swarm share (% of the event set in swarm families; event set = earthquake, quality, not P1, in the clustering
  analysis set), Mc by the clustering rule (MAXC + 0.2 per year with >= 200 events, largest yearly value), Aki-Utsu
  b at that Mc (v4_clusters_zbz.b_aki), migrating swarm families, rank-1 family by events above Mc.
Per version and region box: the rule-1 bimodality verdict of the characterization (C2.bimodal on the real catalog,
the null table and the shuffle table), GMM convergence not checked on these versions.
Segments: own locations through pb_common.assign_segments (axes v2) where the catalog has a region column (v5.1,
v6.0, v6.1); the v6.1 segment of the same detection (raw_ID join) for v4 (tagged "borrowed"). Filters a version lacks
are borrowed from v6.1 by raw_ID and named in the output (column filters).
Writes interpret/tables/versions_segments.csv, versions_boxes.csv, versions_rank1.csv.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("PB_AXES", "v2")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "11_paper_plan"))
import c2_characterize as C2  # noqa: E402
import pb_common as PB  # noqa: E402

V4 = C2.V4
OUT = C2.STUDY / "interpret/tables"
WT = HERE.parents[1]
SEGS = C2.SEGS
V61CAT = Path("/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv")
VERS = {
    "v6.1": dict(cat=V61CAT, dir=Path("/wd1/mdenolle_data/catalog_v6/v6.1_analysis/clusters"), tag="v61"),
    "v6.0": dict(cat=Path("/wd1/mdenolle_data/catalog_v6/v6.0/cascadia_catalog_v6.0.csv"),
                 dir=Path("/wd1/mdenolle_data/catalog_v6/v6.0_analysis/clusters"), tag="v60"),
    "v5.1": dict(cat=Path("/wd1/mdenolle_data/catalog_v5/v5.1/cascadia_catalog_v5.1.csv"),
                 dir=WT / "data/catalog_v5/v5.1_analysis/clusters", tag="v51"),
    "v4 (v4.1 M)": dict(cat=Path("/home/mdenolle/cascadia_obs_ensemble/data/catalog_v4/Cascadia_relocated_catalog_v4.csv"),
                        dir=WT / "data/catalog_v4/clusters_zbz", tag=""),
}


def tobool(s):
    return s.astype(str).str.strip().str.lower().eq("true")


def load_v61_ref():
    v = pd.read_csv(V61CAT, usecols=["ID", "raw_ID", "event_flag", "review_problems", "tier"], low_memory=False)
    sg = pd.read_csv(C2.C / "inputs/v61_segments.csv")
    v = v.merge(sg[["ID", "seg"]], on="ID", how="left")
    v["P1"] = v.review_problems.fillna("").str.contains("P1")
    v["is_eq"] = v.event_flag.isna()
    return v.dropna(subset=["raw_ID"]).drop_duplicates("raw_ID").set_index("raw_ID"), v.set_index("ID")


def load_version(name, refs):
    """refs: (v6.1 rows by raw_ID, v6.1 rows by ID). v4 joins on raw_ID (v4 and v6.1 agree on it); v5.1 and v6.0 join
    on ID, because the v5.1 raw_ID column does not name the same detection as the v6.1 raw_ID for about 43 % of rows
    (found in this stage: epicentre shift 90th percentile about 618 km by raw_ID, 2.7 km by ID)."""
    ref_raw, ref_id = refs
    R = VERS[name]
    ztag = f"_{R['tag']}" if R["tag"] else ""
    z = pd.read_csv(R["dir"] / f"events_zbz{ztag}.csv.gz", low_memory=False)
    fam = pd.read_csv(R["dir"] / f"families_zbz{ztag}.csv", low_memory=False)
    filters = []
    if name == "v4 (v4.1 M)":
        c = pd.read_csv(R["cat"], skipinitialspace=True)
        c = c.rename(columns={"datetime": "time"})
        c["n_ph"] = c.Num_p_picks + c.Num_s_picks
        e = z.merge(c[["ID", "raw_ID", "n_ph"]], left_on="event_id", right_on="ID", how="left")
        e["seg"] = e.raw_ID.map(ref_raw.seg)
        e["is_eq"] = e.raw_ID.map(ref_raw.is_eq).astype("boolean").fillna(True).astype(bool)
        e["P1"] = e.raw_ID.map(ref_raw.P1).astype("boolean").fillna(False).astype(bool)
        e["quality"] = e.n_ph >= 6
        typ = fam.set_index("family_id").type
        e["cls"] = np.where(e.family_id > 0, e.family_id.map(typ), "background")
        filters.append("segment, event_flag and P1 borrowed from v6.1 by raw_ID; quality n_P + n_S >= 6 (no tier); "
                       "migration test of the v4 code (no permutation p)")
        e["t"] = pd.to_datetime(e.time, utc=True, format="ISO8601")
    else:
        cols = ["ID", "raw_ID", "time", "lat", "lon", "depth", "loc_source", "tier", "region", "event_flag"]
        if name != "v5.1":
            cols.append("review_problems")
        c = pd.read_csv(R["cat"], usecols=cols, low_memory=False)
        c = c[c.loc_source.ne("none")].copy()
        sg = PB.assign_segments(c[["lon", "lat", "depth", "region"]].reset_index(drop=True))
        c["seg"] = sg.seg.values
        c["seg_borrowed"] = c.ID.map(ref_id.seg)
        c["is_eq"] = c.event_flag.isna()
        if "review_problems" in c:
            c["P1"] = c.review_problems.fillna("").str.contains("P1")
        else:
            c["P1"] = c.ID.map(ref_id.P1).astype("boolean").fillna(False).astype(bool)
            filters.append("P1 borrowed from v6.1 by ID")
        c["quality"] = c.tier.isin(["A", "B", "C"])
        zz = z.drop(columns=[x for x in ("time", "lat", "lon", "depth", "tier") if x in z.columns])
        e = c.merge(zz, left_on="ID", right_on="event_id", how="left")
        e["t"] = pd.to_datetime(e.time, utc=True, format="ISO8601")
        filters.append("segment from own epicentres (pb_common, axes v2; depth used for GS/OC and PU/IS/SIF/FA)")
    e["in_analysis"] = tobool(e.in_analysis)
    if "excluded" in e:
        e["in_analysis"] &= ~e.excluded.fillna("").astype(str).str.len().gt(0)
    e["event_set"] = e.is_eq & e.quality & ~e.P1 & e.in_analysis
    e["year"] = e.t.dt.year
    fam["seg"] = fam.mainshock_id.map(e.drop_duplicates("event_id").set_index("event_id").seg)
    fam["t0"] = pd.to_datetime(fam.start, utc=True, format="ISO8601")
    return e, fam, "; ".join(filters)


def seg_rows(name, e, fam, filters):
    rows, r1 = [], []
    for s in SEGS:
        g = e[e.event_set & (e.seg == s)]
        sw = float(100 * (g.cls == "swarm").mean()) if len(g) else np.nan
        E = e[e.is_eq & e.M.notna() & (e.seg == s)]
        mc, ny = C2.mc_rule(E.M.values, E.year.values) if len(E) >= 50 else (np.nan, 0)
        b, db, nb = V4.b_aki(E.M.values, mc - 1e-9) if np.isfinite(mc) else (np.nan, np.nan, 0)
        fs = fam[(fam.seg == s) & (fam.type == "swarm")]
        migcol = "mig_migrating" if "mig_migrating" in fam else "migrating"
        nmig = int(tobool(fs[migcol]).sum()) if migcol in fs else np.nan
        row = dict(version=name, seg=s, n_event_set=len(g), swarm_share_pct=round(sw, 2),
                   n_swarm_families=len(fs), n_swarm_migrating=nmig, migration_test=migcol,
                   Mc_rule=round(mc, 2) if np.isfinite(mc) else np.nan, b_at_Mc=round(b, 3) if np.isfinite(b) else np.nan,
                   b_err=round(db, 3) if np.isfinite(db) else np.nan, n_above_Mc=nb, filters=filters)
        if "seg_borrowed" in e:
            k = e.event_set & ((e.seg == s) | (e.seg_borrowed == s))
            row["share_of_segment_events_whose_v61_segment_differs"] = round(
                float((e[k].seg != e[k].seg_borrowed).mean()), 4) if k.any() else np.nan
        rows.append(row)
        fa = fam[fam.seg == s].sort_values("n", ascending=False)
        if len(fa):
            x = fa.iloc[0]
            r1.append(dict(version=name, seg=s, rank=1, start=str(x.start)[:19], type=x.type, n_above_Mc=int(x.n),
                           n_all=int(x.n_all), Mmax=round(float(x.Mmax), 2), duration_days=round(float(x.duration_days), 2),
                           duration90_days=round(float(x.duration90_days), 2) if "duration90_days" in x else np.nan))
    return rows, r1


def box_rows(name):
    R = VERS[name]
    d = R["dir"]
    th = pd.read_csv(d / "thresholds_zbz.csv").set_index("region")
    nt = pd.read_csv(d / "null_test.csv") if (d / "null_test.csv").exists() else None
    sh = pd.read_csv(d / "shuffle_test.csv") if (d / "shuffle_test.csv").exists() else None
    rows = []
    for r in th.index:
        real_v = abs(th.log_eta0_kde[r] - th.mu1[r]) > 1e-6 and abs(th.log_eta0_kde[r] - th.mu2[r]) > 1e-6
        Breal = C2.bimodal(th.ashman_D[r], real_v)
        bn = []
        if nt is not None:
            x = nt[(nt.region == r) & (nt.null != "real")]
            bn = [C2.bimodal(D, str(v).lower() == "true") for D, v in zip(x.ashman_D, x.kde_valley)]
        bs = [bool(D >= 2.0) for D in sh[sh.region == r].ashman_D] if sh is not None else []
        nb = int(sum(bn) + sum(bs))
        v = ("no split" if not Breal else "split counts (shuffles fail the test)" if nb == 0 else
             "split not distinguishable from shuffles")
        if nt is None:
            v += " [shuffle step only, no null table]"
        rows.append(dict(version=name, region=r, n_analysis=int(th.n_analysis[r]), ashman_D=round(th.ashman_D[r], 3),
                         real_bimodal=Breal, n_shuffled=len(bn) + len(bs), n_shuffled_bimodal=nb,
                         verdict_rule1_ignoring_convergence=v, gmm_convergence="not checked on this version"))
    return rows


def main():
    ref = load_v61_ref()
    S, R1, B = [], [], []
    for name in VERS:
        e, fam, filters = load_version(name, ref)
        s, r1 = seg_rows(name, e, fam, filters)
        S += s
        R1 += r1
        B += box_rows(name)
        print(name, "events", len(e), "event set", int(e.event_set.sum()), flush=True)
    # v4B runs through the characterization loader (same event-set rule as EL-035); boxes come from its tables
    for key in ("main", "ctl_nonew", "ctl_noimp"):
        e, fam = C2.load_run(key)
        s, r1 = seg_rows(f"v4B {key}", e, fam, "characterization event set (unflagged, not P1, n_P + n_S >= 6, "
                         "in analysis); segment from v4B epicentres (depth R1 for GS/OC)")
        S += s
        R1 += r1
        print("v4B", key, "event set", int(e.event_set.sum()), flush=True)
    S, R1, B = pd.DataFrame(S), pd.DataFrame(R1), pd.DataFrame(B)
    lab = "exploratory (v4B), not gated; v4 rows rest on McBrearty's v1 catalog (private)"
    for d in (S, R1, B):
        d.insert(0, "label", lab)
    S.to_csv(OUT / "versions_segments.csv", index=False)
    R1.to_csv(OUT / "versions_rank1.csv", index=False)
    B.to_csv(OUT / "versions_boxes.csv", index=False)
    # reproduction check: v6.1 recomputed here against the characterization tables
    sf = pd.read_csv(C2.CMP / "seg_families_v4B_vs_v61.csv")
    sf = sf[sf.run == "v61"].set_index("seg")
    mb = pd.read_csv(C2.CMP / "seg_mc_b_v4B_vs_v61.csv")
    mb = mb[mb.run == "v61"].set_index("seg")
    s61 = S[S.version == "v6.1"].set_index("seg")
    chk = pd.DataFrame({"swarm_share_here": s61.swarm_share_pct, "swarm_share_characterize": sf.swarm_share_pct.round(2),
                        "n_here": s61.n_event_set, "n_characterize": sf.n_event_set,
                        "b_here": s61.b_at_Mc, "b_characterize": mb.b_at_Mc.round(3),
                        "Mc_here": s61.Mc_rule, "Mc_characterize": mb.Mc_rule})
    chk["swarm_ok"] = (chk.swarm_share_here - chk.swarm_share_characterize).abs() <= 0.1
    chk["b_ok"] = (chk.b_here - chk.b_characterize).abs() <= 0.002
    chk.to_csv(OUT / "versions_v61_reproduction_check.csv")
    print(chk.to_string())


if __name__ == "__main__":
    main()
