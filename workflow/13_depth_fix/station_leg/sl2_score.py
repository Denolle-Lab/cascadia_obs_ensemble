"""F2a stage 2 (plan EL-149), phase 2a scoring: the registered statistics S1-S9 of F/F2a/stage2/RULES.md (md5
9f0907897d744afab71d3a88b59b26e7, commit 5df4d7d2) on the phase 2a arms. DRAFT/TEST RUN (region config not signed off).

  python sl2_score.py

Arms read (all PRIVATE, under SCR or the production run, read only):
  C0 / C0_T          arms/C0 it0 / it2      production grids, all picks, tile-only term chain
  C1 / C1_T          arms/C1 it0 / it2      production grids, picks of the 11 corrected stations only
  C0_Thalo_T         arms/C0_Thalo it2      C0 + production halo hyps in Loc2ssst (reproduction control, S9)
  C0_jack            arms/C0_jack it0       C0 it0 without each event's nearest station (depth reliability only)
  v63_it0 / v63_it2  production it0 / it2 of tile t10_45 (comparison columns, never references)
  v63_final          catalog_b4_v6.3.csv row (comparison column)
  N1D                tables/n1d_baseline.csv (sl2_n1d.py; seismo locate1d, PNSN J1, station-surface datum)
Phase 2b arms (H1, H2, G2 and their _T) are listed in the tables as NOT RUN.

Outputs (OUT = study folder F/F2a/stage2): tables/per_event_depths.csv, tables/depth_change_pairs.csv (S1),
tables/terms_by_station.csv (S2), tables/term_change_g7.csv (S3, old terms only), tables/reference_scores.csv (S4),
tables/physical_bounds.csv (S5), checks/rows_accounted.csv + checks/rows_accounted_events.csv (S6), tables/pileup.csv +
tables/pileup_hist.csv (S7), tables/flags.csv (S8), tables/decisions.json, checks/stage_counts.csv,
checks/chain_scorecard.csv.

Every interval is an event-level bootstrap (sl2_decide.med_ci, 2000 resamples, seed 1): the tile is one 25 km block, so
the interval is optimistic.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import sl2_decide as D
from sl2_common import CAT63, CHK, CORRECTED, F2A_OUT, OUT, PROD_ROOT, SCR, TAB, TILE, json_dump, log, md5
from n1a_common import floor_height_km, parse_event_hyp, surface_km, unflatten

ARMS = {"C0": (SCR / "arms" / "C0", 0), "C0_T": (SCR / "arms" / "C0", 2),
        "C1": (SCR / "arms" / "C1", 0), "C1_T": (SCR / "arms" / "C1", 2),
        "C0_Thalo_T": (SCR / "arms" / "C0_Thalo", 2), "C0_jack": (SCR / "arms" / "C0_jack", 0),
        "v63_it0": (PROD_ROOT, 0), "v63_it2": (PROD_ROOT, 2)}
TERM_ARMS = {"C0_T": SCR / "arms" / "C0", "C1_T": SCR / "arms" / "C1", "C0_Thalo_T": SCR / "arms" / "C0_Thalo",
             "v63_it2": PROD_ROOT}
SCORED = ["C0", "C0_T", "C1", "C1_T", "C0_Thalo_T", "v63_it0", "v63_it2", "N1D"]
PHASE2B = ["H1", "H1_T", "H2", "H2_T", "G2", "G2_T"]
CP_NE2_KM, CP_PASS, CP_HARD = 22.0, 0.10, 0.20
DEEP_Z = 78.0
J69C = "J69C.7D"
INTERVAL_NOTE = "event-level bootstrap 95 %; one 25 km tile = one block, interval optimistic"
R5_NOTE = "below the production-grid readability level (R5): changes under about 1 km are not readable on 1 km grids"
DRAFT = "draft/test run (region config not signed off)"
HELD = ("NOT RUN: phase 2b held, recipe under revision (F2a stage 1b); study lead 2026-12-09 03:0x PST after VF2a-B "
        "(EL-154) refuted the stage-1 grids as depth-ready")
C1_LABEL = ("C1 is a pick-set control that cannot be read for depth (VF2a-B, EL-154, verdict line L4: the "
            "corrected-station-only pick set is too sparse for depth)")


def ids_of_tile():
    from n1a_common import read_blocks
    return [int(b.split("\n", 1)[0].split()[1].split("_")[1]) for b in read_blocks(PROD_ROOT / "plan" / "obs" / f"{TILE}.obs")]


def stations():
    return pd.read_csv("/wd4/mdenolle_depthfix/N/stations.csv").set_index("sta")


# ------------------------------------------------------------------------------------------------ reading the arms
def read_dir(d):
    evs, arrs = [], []
    for f in sorted(Path(d).glob("loc.*_v4_*.grid0.loc.hyp")):
        e, a = parse_event_hyp(f)
        if "ID" not in e:
            continue
        b = re.search(r"grid boundary (\d+)", e.get("comment", ""))
        e["boundary"] = int(b.group(1)) if b else None
        evs.append(e)
        for x in a:
            x["ID"] = e["ID"]
        arrs += a
    return pd.DataFrame(evs), pd.DataFrame(arrs)


def pickset(root):
    """given picks per event (arm plan) or, for production, the production tile obs."""
    f = root / "plan" / "pickset.csv"
    if f.exists() and root != PROD_ROOT:
        return pd.read_csv(f).set_index("ID")
    from n1a_common import read_blocks
    rows = []
    for b in read_blocks(PROD_ROOT / "plan" / "obs" / f"{TILE}.obs"):
        ls = [l for l in b.split("\n") if l.strip()]
        rows.append(dict(ID=int(ls[0].split()[1].split("_")[1]), n_given_all=len(ls) - 1, n_given=len(ls) - 1))
    return pd.DataFrame(rows).set_index("ID")


def read_arm(name, ids, st):
    root, k = ARMS[name]
    ev, ar = read_dir(root / f"it{k}" / TILE)
    ps = pickset(root)
    rows = []
    ev = ev.set_index("ID") if len(ev) else ev
    jx, jy = st.loc[J69C, ["x", "y"]]
    for i in ids:
        r = dict(arm=name, ID=i, n_given=int(ps.n_given.get(i, 0)))
        if len(ev) and i in ev.index:
            e = ev.loc[i]
            a = ar[ar.ID == i]
            r.update(status=e.status, boundary=e.boundary, x=e.x, y=e.y, zflat=e.zflat, lat=e.lat, lon=e.lon,
                     time=e.time, rms=e.rms, nphs=e.nphs, gap=e.gap, dist_min=e.dist_min, sig_z=e.sig_z,
                     ns_z=e.get("ns_z", np.nan), n_arr=len(a), n_arr_w=int((a.w > 0).sum()),
                     n_corr_picks=int(a.sta.isin(CORRECTED).sum()), has_J69C=bool((a.sta == J69C).any()),
                     dist_J69C_km=float(np.hypot(e.x - jx, e.y - jy)))
        else:
            n = r["n_given"]
            r.update(status="NO_ROW", no_row_reason=("no pick at the 11 corrected stations (not given to NLLoc)" if n == 0
                                                     else ("fewer than 5 picks (NLLoc minimum 5 phases): no row" if n < 5
                                                           else "UNEXPLAINED: >= 5 picks given but no row")))
        rows.append(r)
    t = pd.DataFrame(rows)
    has = t.zflat.notna() if "zflat" in t else pd.Series(False, index=t.index)
    if has.any():
        t.loc[has, "depth"] = unflatten(t.loc[has, "zflat"])
        t.loc[has, "surface_km"] = surface_km(t.loc[has, "lat"].values, t.loc[has, "lon"].values)
        t.loc[has, "bsf"] = t.loc[has, "depth"] + t.loc[has, "surface_km"]
        t.loc[has, "h_floor"] = floor_height_km(t.loc[has, "lat"].values, t.loc[has, "lon"].values, t.loc[has, "zflat"].values)
    return t, ar


def read_n1d(ids):
    n = pd.read_csv(TAB / "n1d_baseline.csv")
    n = n[n.arm == "N1D"].set_index("ID")
    rows = []
    for i in ids:
        if i in n.index:
            e = n.loc[i]
            rows.append(dict(arm="N1D", ID=i, status="LOCATED", lat=e.lat, lon=e.lon, depth=e.depth, bsf=e.depth_bsf,
                             surface_km=e.surface_km, n_given=int(e.n_picks), n1d_at_edge=bool(e.at_edge),
                             n1d_box_edge=bool(e.box_edge), n1d_model_controlled=bool(e.model_controlled),
                             n1d_width_km=e.width_km, rms=e.rms_s))
        else:
            rows.append(dict(arm="N1D", ID=i, status="NO_ROW", no_row_reason="not in n1d_baseline.csv"))
    return pd.DataFrame(rows)


def read_final(ids):
    c = pd.read_csv(CAT63, usecols=["ID", "lat", "lon", "depth", "surface_km"])
    c = c[c.ID.isin(ids)].set_index("ID")
    rows = []
    for i in ids:
        if i in c.index:
            e = c.loc[i]
            rows.append(dict(arm="v63_final", ID=i, status="LOCATED", lat=e.lat, lon=e.lon, depth=e.depth,
                             surface_km=e.surface_km, bsf=e.depth + e.surface_km))
        else:
            rows.append(dict(arm="v63_final", ID=i, status="NO_ROW", no_row_reason="not in catalog_b4_v6.3.csv"))
    return pd.DataFrame(rows)


def hav(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


# ------------------------------------------------------------------------------------------------ S1
def pair_row(pe, a, b, label=None):
    A = pe[(pe.arm == a) & (pe.status == "LOCATED")].set_index("ID")
    B = pe[(pe.arm == b) & (pe.status == "LOCATED")].set_index("ID")
    both = A.index.intersection(B.index)
    dz = (A.depth.reindex(both) - B.depth.reindex(both)).values
    dbsf = (A.bsf.reindex(both) - B.bsf.reindex(both)).values
    dh = hav(A.lat.reindex(both).values, A.lon.reindex(both).values, B.lat.reindex(both).values, B.lon.reindex(both).values)
    v = D.operator_verdict(dz)
    s = dict(pair=label or f"{a} - {b}", A=a, B=b, phase="2a", n_shared=len(both), median_dz_km=v["median"],
             lo=v["lo"], hi=v["hi"], q25=v["q25"], q75=v["q75"],
             share_deeper=float(np.mean(dz > 0)) if len(dz) else np.nan,
             median_abs_dz_km=float(np.median(np.abs(dz))) if len(dz) else np.nan,
             p90_abs_dz_km=float(np.quantile(np.abs(dz), .9)) if len(dz) else np.nan,
             n_abs_dz_gt_10km=int(np.sum(np.abs(dz) > 10)),
             share_abs_dz_lt_1km=float(np.mean(np.abs(dz) < 1)) if len(dz) else np.nan,
             median_dbsf_km=float(np.median(dbsf)) if len(dz) else np.nan,
             median_dh_km=float(np.median(dh)) if len(dz) else np.nan,
             size_class=v["verdict"], size_class_resolved=v["resolved"],
             readability=(R5_NOTE if "N1D" not in (a, b) else R5_NOTE + " (for the NLLoc arm; N1D uses a 0.25 km depth grid)"),
             interval=INTERVAL_NOTE)
    if "N1D" in (a, b):
        n = pe[(pe.arm == "N1D")].set_index("ID").reindex(both)
        s["n1d_at_surface_or_box_edge"] = int((n.n1d_at_edge.astype("boolean").fillna(False) |
                                                n.n1d_box_edge.astype("boolean").fillna(False)).sum())
    return s


def s1(pe):
    pairs = [("C1", "C0"), ("C1_T", "C0_T"), ("C0_T", "C0"), ("C1_T", "C1"), ("C0_Thalo_T", "C0"),
             ("C0_T", "C0_Thalo_T"), ("C0_jack", "C0")]
    for x in ("C0", "C0_T", "C1", "C1_T", "C0_Thalo_T"):
        pairs += [(x, "v63_it0"), (x, "v63_it2"), (x, "N1D")]
    rows = [pair_row(pe, a, b) for a, b in pairs]
    for r in rows:
        if r["pair"] == "C1 - C0" or r["pair"] == "C1_T - C0_T":
            r["role"] = "pick-set effect (R2 numerator); " + C1_LABEL
        elif "C1" in (r["A"], r["B"]) or "C1_T" in (r["A"], r["B"]):
            r["role"] = ("term effect (tile-only chain); " if r["pair"] == "C1_T - C1" else "") + C1_LABEL
        elif r["pair"] in ("C0_T - C0",):
            r["role"] = "term effect (tile-only chain)"
        elif r["pair"] == "C0_T - C0_Thalo_T":
            r["role"] = "tile-only chain against the production halo chain"
        elif r["pair"] == "C0_jack - C0":
            r["role"] = "depth reliability: nearest-station jackknife"
        else:
            r["role"] = "comparison"
    for a, b in [("H1", "C0"), ("H2", "C1"), ("G2", "H2"), ("H2", "H1"), ("H1_T", "C0_T"), ("H2_T", "C1_T"),
                 ("G2_T", "H2_T"), ("H2_T", "H1_T"), ("H1_T", "H1"), ("H2_T", "H2"), ("G2_T", "G2")]:
        rows.append(dict(pair=f"{a} - {b}", A=a, B=b, phase="2b", size_class=HELD,
                         role=("operator effect (R1)" if (a, b) in (("H2", "C1"), ("H2_T", "C1_T")) else
                               "mixed operators" if a.startswith("H1") and b.startswith("C0") else "phase 2b")))
    t = pd.DataFrame(rows)
    t["run"] = DRAFT
    t.to_csv(TAB / "depth_change_pairs.csv", index=False)
    return t


# ------------------------------------------------------------------------------------------------ S2 / S3
def s2(ars):
    from n1a_ssst import grid_at
    rows = []
    for arm, root in TERM_ARMS.items():
        ev, ar = ars[arm]
        loc = ev[ev.status == "LOCATED"].set_index("ID")
        a = ar[ar.ID.isin(loc.index)].copy()
        a["ph"] = a.phase.str[0].str.upper()
        a = a.join(loc[["x", "y", "z"]], on="ID")
        a["term"] = np.nan
        for (ph, sta), g in a.groupby(["ph", "sta"]):
            key = f"{ph}.{sta}"
            fb = root / "base" / TILE / f"cascadia3d.{key}.time.buf"
            fg = root / "g1" / TILE / f"cascadia3d.{key}.time.buf"
            if not (fb.exists() and fg.exists()):
                continue
            a.loc[g.index, "term"] = (grid_at(root / "g1" / TILE / "cascadia3d", key, g.x, g.y, g.z)
                                      - grid_at(root / "base" / TILE / "cascadia3d", key, g.x, g.y, g.z))
        ev0, ar0 = ars.get(arm.replace("_T", "") if arm != "v63_it2" else "v63_it0", (None, None))
        if arm == "C0_Thalo_T":
            ev0, ar0 = ars["C0"]
        l0 = ev0[ev0.status == "LOCATED"].ID
        a0 = ar0[ar0.ID.isin(l0)].copy()
        a0["ph"] = a0.phase.str[0].str.upper()
        r0 = a0[a0.w > 0].groupby(["ph", "sta"]).res.agg(["median", "size"])
        for (ph, sta), g in a.groupby(["ph", "sta"]):
            gw = g[g.w > 0]
            rows.append(dict(arm=arm, station=sta, phase=ph, corrected_station=sta in CORRECTED, n_arr=len(g),
                             n_arr_weighted=len(gw), mean_term_s=float(g.term.mean()) if g.term.notna().any() else np.nan,
                             median_term_s=float(g.term.median()) if g.term.notna().any() else np.nan,
                             sd_term_s=float(g.term.std()) if g.term.notna().sum() > 1 else np.nan,
                             median_res_it2_s=float(gw.res.median()) if len(gw) else np.nan,
                             median_res_it0_s=float(r0.loc[(ph, sta), "median"]) if (ph, sta) in r0.index else np.nan,
                             n_res_it0=int(r0.loc[(ph, sta), "size"]) if (ph, sta) in r0.index else 0,
                             rule="term = T_g1(x) - T_base(x), production trilinear rule, at the it2 hypocentres of "
                                  "LOCATED events (S2); static-term rule = median it0 residual"))
    t = pd.DataFrame(rows).sort_values(["arm", "corrected_station", "station", "phase"], ascending=[True, False, True, True])
    t["run"] = DRAFT
    t.to_csv(TAB / "terms_by_station.csv", index=False)
    return t


def s3(terms):
    rows = []
    for col, f in (("hung", F2A_OUT / "old_minus_new_hung.csv"), ("gap", F2A_OUT / "old_minus_new_gap.csv")):
        d = pd.read_csv(f)
        d = d[(d.iteration == "it2") & (d.new_nodes == "0.25km")].set_index(["station", "phase"])
        pairs = [("C0_T", "H1_T"), ("C1_T", "H2_T")] if col == "hung" else [("C1_T", "G2_T")]
        for old, new in pairs:
            o = terms[terms.arm == old].set_index(["station", "phase"])
            for sta in CORRECTED:
                for ph in ("P", "S"):
                    has = (sta, ph) in o.index
                    rows.append(dict(column=col, station=sta, phase=ph, old_arm=old,
                                     old_term_s=o.loc[(sta, ph), "mean_term_s"] if has else np.nan,
                                     n_old=int(o.loc[(sta, ph), "n_arr"]) if has else 0,
                                     new_arm=new, new_term_s=np.nan, n_new=np.nan, dterm_s=np.nan,
                                     d_f2a_s=d.loc[(sta, ph), "median_picked"] if (sta, ph) in d.index else np.nan,
                                     n_picked_f2a=d.loc[(sta, ph), "n_picked"] if (sta, ph) in d.index else np.nan,
                                     dterm_minus_d_s=np.nan,
                                     verdict=HELD,
                                     old_term_ge10=bool(has and o.loc[(sta, ph), "n_arr"] >= D.TERM_NMIN),
                                     d_source=f"{f.name} md5 {md5(f)} (it2, 0.25km, median_picked)"))
    t = pd.DataFrame(rows)
    t["run"] = DRAFT
    t.to_csv(TAB / "term_change_g7.csv", index=False)
    return t


# ------------------------------------------------------------------------------------------------ S4
def s4(pe):
    rp = pd.read_csv(SCR / "ref_pairs.csv")
    subsets = {"Hutchinson_all": rp[rp.src == "Hutchinson"], "Hutchinson_seaward": rp[(rp.src == "Hutchinson") & rp.hutch_seaward.astype(bool)],
               "ComCat": rp[rp.src == "ComCat"], "ComCat_MT_centroid": rp[rp.src == "ComCatMT"],
               "Morton_as_given": rp[rp.src == "Morton"], "Morton_bsl_estimate": rp[rp.src == "Morton"]}
    for k in list(subsets):
        sp = subsets[k][subsets[k].spike.astype(bool)] if "spike" in subsets[k] else subsets[k].iloc[:0]
        if len(sp):
            subsets[k + "_no_spikes"] = subsets[k][~subsets[k].spike.astype(bool)]
    groups = {"own": None, "all_picks": ["C0", "C0_T", "C0_Thalo_T", "v63_it0", "v63_it2", "N1D"],
              "pick_set": ["C0", "C1", "C0_T", "C1_T"]}
    dep = {a: pe[(pe.arm == a) & (pe.status == "LOCATED")].set_index("ID").depth for a in SCORED}
    rows = []
    for name, r in subsets.items():
        if len(r) == 0:
            rows.append(dict(kind="offset", reference=name, group="all", arm="", n=0,
                             verdict="NOT COMPUTABLE (0 pairs in the tile)"))
            continue
        zc = "ref_z" if name == "Morton_as_given" else "ref_z_bsl"
        ref = r.set_index("ID")[zc]
        for g, arms in groups.items():
            for a in (arms or SCORED):
                ids = ref.index.intersection(dep[a].index)
                if arms:
                    for b in arms:
                        ids = ids.intersection(dep[b].index)
                off = (dep[a].reindex(ids) - ref.reindex(ids)).values
                s = D.med_ci(off)
                rows.append(dict(kind="offset", reference=name, group=g, arm=a, n=s["n"], median_offset_km=s["median"],
                                 lo=s["lo"], hi=s["hi"], q25=s["q25"], q75=s["q75"],
                                 median_abs_offset_km=float(np.median(np.abs(off))) if len(off) else np.nan,
                                 verdict=("listed per pair (fewer than 5 pairs)" if s["n"] < D.NMIN_REF else "described"),
                                 note=("centroid, not hypocentre" if "MT" in name else "")))
        steps = [("v63_it0", "C0", "all_picks"), ("C0", "C0_T", "all_picks"), ("v63_it2", "C0_T", "all_picks"),
                 ("C0_Thalo_T", "C0_T", "all_picks"), ("N1D", "C0", "all_picks"), ("N1D", "C0_T", "all_picks"),
                 ("N1D", "v63_it2", "all_picks"), ("C0", "C1", "pick_set"), ("C0_T", "C1_T", "pick_set"),
                 ("C1", "C1_T", "pick_set")]
        for old, new, g in steps:
            ids = ref.index.intersection(dep[old].index).intersection(dep[new].index)
            v = D.ref_verdict((dep[old].reindex(ids) - ref.reindex(ids)).values, (dep[new].reindex(ids) - ref.reindex(ids)).values)
            rows.append(dict(kind="R4_step", reference=name, group=g, arm=f"{old} -> {new}", n=v["n"],
                             median_offset_km=v["median"], lo=v["lo"], hi=v["hi"], q25=v["q25"], q75=v["q75"],
                             verdict=v["verdict"],
                             note=("R7 (network 1D, advisory): AWAY = the NLLoc arm is worse than N1D"
                                   if old == "N1D" else "median of |new offset| - |old offset| per pair")))
        if 0 < len(r) < D.NMIN_REF or name.startswith("ComCat"):
            for p in r.itertuples():
                row = dict(kind="pair", reference=name, group="pair", arm="", n=1, ID=p.ID, ref_depth_km=getattr(p, zc),
                           ref_time=p.ref_time, dt_s=p.dt_s, dx_km=p.dx_km, verdict="listed (no verdict)")
                for a in SCORED:
                    row[f"depth_{a}"] = dep[a].get(p.ID, np.nan)
                rows.append(row)
    t = pd.DataFrame(rows)
    t["interval"] = INTERVAL_NOTE
    t["run"] = DRAFT
    t.to_csv(TAB / "reference_scores.csv", index=False)
    return t


# ------------------------------------------------------------------------------------------------ S5 / S6 / S7 / S8
def s5(pe):
    rows = []
    for a in pe.arm.unique():
        t = pe[pe.arm == a]
        L = t[t.status == "LOCATED"]
        nl = len(L)
        deep = int((L.depth > CP_NE2_KM).sum())
        r = dict(arm=a, events=len(t), located=nl, rejected=int((t.status == "REJECTED").sum()),
                 rejected_bottom=int(((t.status == "REJECTED") & (t.boundary == 31)).sum()) if "boundary" in t else 0,
                 rejected_lateral=int(((t.status == "REJECTED") & t.boundary.isin([10, 11, 20, 21])).sum()) if "boundary" in t else 0,
                 no_row=int((t.status == "NO_ROW").sum()),
                 at_or_above_seafloor=int((L.bsf <= 0).sum()),
                 above_floor=int((L.h_floor < 0).sum()) if "h_floor" in L and L.h_floor.notna().any() else None,
                 floor_pinned=int((L.h_floor < 1.5 * L.ns_z).sum()) if "ns_z" in L and L.ns_z.notna().any() else None,
                 deeper_than_22km_bsl=deep, share_deeper_22km=deep / nl if nl else np.nan,
                 cp_ne_2=("PASS" if nl and deep / nl <= CP_PASS else ("SOFT FAIL" if nl and deep / nl <= CP_HARD else "HARD FAIL")) if nl else "n/a",
                 located_zflat_ge_78=int((L.zflat >= DEEP_Z).sum()) if "zflat" in L and L.zflat.notna().any() else None,
                 min_bsf_km=float(L.bsf.min()) if nl else np.nan, median_depth_km=float(L.depth.median()) if nl else np.nan,
                 max_depth_km=float(L.depth.max()) if nl else np.nan)
        rows.append(r)
    t = pd.DataFrame(rows)
    c0 = t.set_index("arm").loc["C0"]
    def r6(x):
        if x.arm == "N1D":
            return ("not applicable (R6 is for NLLoc arms): N1D depth grid starts at the model surface, so its "
                    f"{x.at_or_above_seafloor} events with bsf <= 0 sit exactly at the top edge (bsf = 0, min "
                    f"{x.min_bsf_km:.2f}); edge-pinned, counted, never moved")
        if x.arm == "v63_final":
            return "comparison column (catalog row)"
        new = ((x.at_or_above_seafloor or 0) > (c0.at_or_above_seafloor or 0) or (x.above_floor or 0) > (c0.above_floor or 0))
        return "STOP: new event at/above the seafloor or floor" if new else "ok"
    t["R6"] = [r6(x) for x in t.itertuples()]
    t["run"] = DRAFT
    t.to_csv(TAB / "physical_bounds.csv", index=False)
    return t


def s6(pe):
    rows, evrows = [], []
    for a, (root, k) in ARMS.items():
        f = root / f"it{k}" / "arrivals_used.csv"
        au = pd.read_csv(f)
        ids = set(pe[pe.arm == a].ID)
        au = au[au.ID.isin(ids)]
        t = pe[pe.arm == a]
        ps = pickset(root)
        rows.append(dict(arm=a, pass_=f"it{k}", events_in=len(t), events_given=int((ps.n_given > 0).sum()),
                         located=int((t.status == "LOCATED").sum()), rejected=int((t.status == "REJECTED").sum()),
                         no_row=int((t.status == "NO_ROW").sum()),
                         no_row_no_pick=int(t.no_row_reason.fillna("").str.startswith("no pick").sum()) if "no_row_reason" in t else 0,
                         no_row_lt5=int(t.no_row_reason.fillna("").str.startswith("fewer than 5").sum()) if "no_row_reason" in t else 0,
                         no_row_unexplained=int(t.no_row_reason.fillna("").str.startswith("UNEXPLAINED").sum()) if "no_row_reason" in t else 0,
                         events_lt5_picks_given=int(((ps.n_given > 0) & (ps.n_given < 5)).sum()),
                         arrivals_given_plan=int(ps.n_given.sum()), arrivals_in_obs=int(au.n_obs.sum()),
                         arrivals_used=int(au.n_used.sum()), arrivals_fine=int(au.n_fine.sum()), arrivals_wide=int(au.n_wide.sum()),
                         events_with_dropped_arrivals=int((au.n_used < au.n_obs).sum()), source=str(f)))
        e = t[["ID", "status"]].merge(au[["ID", "n_obs", "n_used"]], on="ID", how="left")
        e["arm"] = a
        evrows.append(e)
    t = pd.DataFrame(rows)
    t["run"] = DRAFT
    t.to_csv(CHK / "rows_accounted.csv", index=False)
    pd.concat(evrows).to_csv(CHK / "rows_accounted_events.csv", index=False)
    return t


def s7(pe):
    rows, hist = [], []
    for a in pe.arm.unique():
        L = pe[(pe.arm == a) & (pe.status == "LOCATED")]
        if "zflat" not in L or L.zflat.isna().all():
            z = L.depth.values      # N1D / v63_final: depth (N1D depth grid is 0.25 km below its own surface)
            src = "depth (no flattened z' available)"
        else:
            z = L.zflat.values
            src = "flattened z' (km, run frame)"
        if not len(z):
            continue
        f1 = np.abs(z - np.round(z)) <= 0.1
        f25 = np.abs(z / 0.25 - np.round(z / 0.25)) * 0.25 <= 0.025
        rows.append(dict(arm=a, n=len(z), variable=src, share_within_0p1_of_whole_km=float(f1.mean()), even_spread_1km=0.20,
                         share_within_0p025_of_0p25km=float(f25.mean()), even_spread_0p25km=0.20,
                         note=("N1D depths are on a 0.25 km grid below its own surface by construction" if a == "N1D" else
                               "production 1 km grids (whole-km nodes)")))
        lo, hi = np.floor(z.min() / 0.25) * 0.25, np.ceil(z.max() / 0.25) * 0.25 + 0.25
        h, e = np.histogram(z, bins=np.arange(lo, hi + 1e-9, 0.25))
        for c, b0 in zip(h, e[:-1]):
            if c:
                hist.append(dict(arm=a, bin_lo_km=round(b0, 2), bin_hi_km=round(b0 + 0.25, 2), n=int(c)))
    t = pd.DataFrame(rows)
    t["run"] = DRAFT
    t.to_csv(TAB / "pileup.csv", index=False)
    pd.DataFrame(hist).to_csv(TAB / "pileup_hist.csv", index=False)
    return t


def s8(pe):
    pe["F_shallow"] = (pe.get("n_corr_picks", 0).fillna(0) > 0) & (pe.bsf < 0.5) & (pe.status == "LOCATED")
    pe["F_J69C"] = pe.get("has_J69C", False).fillna(False).astype(bool) & (pe.dist_J69C_km <= 12) & (pe.bsf < 2) & \
        (pe.status == "LOCATED")
    rows = []
    for a in pe.arm.unique():
        t = pe[(pe.arm == a) & (pe.status == "LOCATED")]
        rows.append(dict(arm=a, located=len(t), F_shallow=int(t.F_shallow.sum()), F_J69C=int(t.F_J69C.sum()),
                         unflagged=int((~t.F_shallow & ~t.F_J69C).sum()),
                         note=("flags computed from the arm's own picks and hypocentre (NLLoc arms); N1D and v63_final have "
                               "no per-arrival table here" if a in ("N1D", "v63_final") else "")))
    t = pd.DataFrame(rows)
    t["run"] = DRAFT
    t.to_csv(TAB / "flags.csv", index=False)
    return t


# ------------------------------------------------------------------------------------------------ main
def main():
    ids = ids_of_tile()
    assert len(ids) == 163, len(ids)
    st = stations()
    parts, ars = [], {}
    for a in ARMS:
        t, ar = read_arm(a, ids, st)
        ev, _ = read_dir(ARMS[a][0] / f"it{ARMS[a][1]}" / TILE)
        ars[a] = (ev, ar)
        parts.append(t)
        log(f"{a}: {t.status.value_counts().to_dict()}")
    parts += [read_n1d(ids), read_final(ids)]
    pe = pd.concat(parts, ignore_index=True)
    # flags need the per-arrival columns; N1D / v63_final have none
    s8t = s8(pe)
    pe["run"] = DRAFT
    pe.to_csv(TAB / "per_event_depths.csv", index=False)
    s1t = s1(pe)
    s2t = s2(ars)
    s3t = s3(s2t)
    s4t = s4(pe)
    s5t = s5(pe)
    s6t = s6(pe)
    s7t = s7(pe)
    # stage counts and chain scorecard (catalog-build A8): one row per chain step on the fixed Hutchinson scorecard
    sc = s6t[["arm", "pass_", "events_in", "located", "rejected", "no_row", "arrivals_in_obs", "arrivals_used"]]
    sc.to_csv(CHK / "stage_counts.csv", index=False)
    chain = s4t[(s4t.kind == "R4_step") & s4t.reference.isin(["Hutchinson_all", "Hutchinson_seaward"])]
    chain.to_csv(CHK / "chain_scorecard.csv", index=False)
    # decisions
    g0 = json.loads((CHK / "c0_gate.json").read_text())
    th = json.loads((CHK / "c0_thalo.json").read_text())
    ct = json.loads((CHK / "C0_T_vs_v63_it2.json").read_text())
    P = s1t.set_index("pair")

    def pr(k):
        r = P.loc[k]
        return {c: (None if pd.isna(r[c]) else r[c]) for c in ("n_shared", "median_dz_km", "lo", "hi", "q25", "q75",
                                                                "median_abs_dz_km", "p90_abs_dz_km", "share_abs_dz_lt_1km",
                                                                "size_class", "size_class_resolved")}
    r4 = s4t[s4t.kind == "R4_step"][["reference", "arm", "n", "median_offset_km", "lo", "hi", "verdict"]]
    dec = dict(run=DRAFT, rules="F/F2a/stage2/RULES.md md5 9f0907897d744afab71d3a88b59b26e7 (commit 5df4d7d2)",
               R0=dict(verdict="PASS" if g0["pass"] else "FAIL", status_same=g0["status_same"], n=g0["n"],
                       max_abs_dz_km=g0["max_abs_dz_km"], max_dh_km=g0["max_dh_km"]),
               R1=dict(verdict="NOT COMPUTED. " + HELD),
               R2=dict(verdict="NOT COMPUTED (operator part). " + HELD, c1_label=C1_LABEL,
                       pickset_it0=pr("C1 - C0"), pickset_T=pr("C1_T - C0_T"),
                       reading="in phase 2b the exclusion arm H2 is readable as an operator effect only if "
                               "|median(H2 - C1)| >= |median(C1 - C0)| at the same term state"),
               R3=dict(verdict="NOT COMPUTED (new terms). " + HELD,
                       old_terms_ready=int(s3t.old_term_ge10.sum()), old_terms_rows=len(s3t)),
               R4=r4.to_dict("records"),
               R5=R5_NOTE + "; every phase 2a arm reads the production 1 km grids",
               R6={r.arm: r.R6 for r in s5t.itertuples()},
               R7=dict(note="advisory; N1D edge counts and swap test in checks/n1d_summary.json",
                       n1d_summary=json.loads((CHK / "n1d_summary.json").read_text()),
                       steps=r4[r4.arm.str.startswith("N1D")].to_dict("records")),
               S9=dict(C0_Thalo_vs_v63=dict(it1_pass=th["it1"]["pass"], it2_pass=th["it2"]["pass"],
                                            it2_max_abs_dz_km=th["it2"]["max_abs_dz_km"]),
                       C0_T_tile_only_vs_v63_it2={k: ct["it2"][k] for k in ("located_both", "median_dz_km", "median_abs_dz_km",
                                                                           "p90_abs_dz_km", "max_abs_dz_km", "median_dh_km",
                                                                           "p90_dh_km", "n_abs_dz_gt_1km")}))
    json_dump(dec, TAB / "decisions.json")
    log("scored")


if __name__ == "__main__":
    main()
