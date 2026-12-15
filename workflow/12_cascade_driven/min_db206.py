#!/usr/bin/env python3
"""D-B206 (RULES_minimal 10): read the per-segment-threshold and 10 km link-cut labels of min_labels.py beside the
stage A labels (pooled threshold, no cut) on the four arms, and write the known answers, the Kuna et al. (2019)
recall, cluster extents, type changes and the share table. Computes no new label; positions come from the same
loader and projection as min_labels.prep. Descriptive (D-B187): intervals and counts, no test. Outputs are private
(v4B is McBrearty's, v6.3 unpublished): never into git.

  python min_db206.py --minimal DIR [--arms ...] [--variants ...] [--only-known]

Variants: before = stageA/<arm> (pooled threshold, no cut); pool_cut10 and seg_cut10 = DB206/<arm>/<variant>.
Definitions (also in the README):
  extents      clusters with >= 10 labelled (L_s) events; members = every member (L_s and history parents), and
               L_s members only beside it; r90 = 90th percentile of member distance from the cluster's median
               epicentre (median x, median y of the segment projection of min_labels.prep), km; span = largest
               member-to-member epicentral distance, km; rmax = largest member distance from the median epicentre,
               km (this radius reproduces the main-session count of 26 of 73 BL swarm clusters "spanning" > 30 km on
               v4B_v4BM before; the member-to-member span gives 35 of 73).
  Axial        the AX L_s events of 2015-04-24 UTC.
  Gorda        mainshock = the largest GP L_s event of 2014-03-10 UTC; aftershock zone = L_s events of any segment
               within 30 days after it and within 50 km of its epicentre (great circle).
  Kuna         the table gives first-event times to the minute, durations T_hr and no places. Window "pm1h" (primary;
               the RULES 7k window): BL L_s events within 1 h of the first event; it reproduces the main-session
               count of 14 kept on v4B-v61M before. Window "T_hr": first event to first event + T_hr (+ 1 min).
               A swarm is kept when its window holds >= 3 events; typed swarm when at least half of them are
               swarm-labelled ("any": at least one). n_7k = listed swarms with any swarm-labelled event in the window,
               without the >= 3 condition (the stage B 7k count; 5 on v4B-v61M before, the main-session 5).
  type changes before -> seg_cut10 on one arm: each before cluster with >= 5 members is matched to the seg_cut10
               cluster holding most of its events (shared IDs; the event sets are the same).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist

import min_labels as L
import s1_common as C

HERE = Path(__file__).resolve().parent
STUDY = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream")
V4B_INV = STUDY / "s1_v4b/run_v4B_s1_input/inventory"
ARMS = {"v4B_v4BM": (STUDY / "s1_v4b/input_v4BM/v4B_s1_input.csv", V4B_INV, "stageB_labels_v4BM"),
        "v4B": (STUDY / "s1_v4b/input/v4B_s1_input.csv", V4B_INV, "stageB_labels"),
        "v6.3": (Path("/wd1/mdenolle_data/catalog_v6/v6.3_staging/catalog_b4_v6.3.csv"), "stageA/v6.3/inventory",
                 "stageB_labels"),
        "v6.1": (Path("/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv"), "stageA/v6.1/inventory",
                 "stageB_labels")}
VARIANTS = ["before", "pool_cut10", "seg_cut10"]
KUNA = STUDY / "literature/derived/kuna2019_si_table2.csv"
SWARMS = "/wd1/mdenolle_data/paper_plan/swarm_reloc_plan_1211/swarms.csv"
SEGS = ["BL", "GR", "JR", "EXR", "SOV", "GP", "MFZ", "MTJ", "GS", "AX", "MSH", "EXP", "JP"]
LABELS = ["background", "multiplet", "swarm", "mainshock-aftershock"]
KUNA_WINDOWS = ("pm1h", "T_hr")
R_EARTH = 6371.0


def vdir(root, arm, v):
    return root / "stageA" / arm if v == "before" else root / "DB206" / arm / v


def positions(root, arm):
    csv, inv, _ = ARMS[arm]
    inv = Path(inv) if str(inv).startswith("/") else root / inv
    ep, gp = pd.read_csv(inv / "epochs.csv"), pd.read_csv(inv / "gaps.csv")
    E = C.load_events(csv)
    out = []
    for s in C.SEG_ORDER:
        g, _ = L.prep(E, s, ep, gp)
        if len(g):
            out.append(pd.DataFrame(dict(ID=g.ID.values, seg=s, x=g.x.values, y=g.y.values, lon=g.lon.values,
                                         lat=g.lat.values)))
    return pd.concat(out, ignore_index=True), ep, gp


def type2_of(cl):
    return np.where(cl.n_members >= 5, np.where(cl.mean_leaf_depth >= 5.0, "swarm", "mainshock-aftershock"),
                    "multiplet")


def load(root, arm, v):
    """events (with rule 1 and rule 2 labels) and clusters (type1, type2) of one arm and variant."""
    d = vdir(root, arm, v)
    e = pd.read_parquet(d / "events_labels.parquet")
    cl = pd.read_csv(d / "clusters.csv")
    cl["type1"] = cl["type"]
    cl["type2"] = cl["type_r2"] if "type_r2" in cl else type2_of(cl)
    t2 = cl.set_index("cluster_id").type2
    if "label_r2" not in e:
        e["label_r2"] = np.where(e.set.eq("L"), np.where(e.cluster_id.notna(), e.cluster_id.map(t2), "background"),
                                 None)
    return e, cl.set_index("cluster_id")


def extent(x, y, with_rmax=False):
    if len(x) < 2:
        return (0.0, 0.0, 0.0) if with_rmax else (0.0, 0.0)
    r = np.hypot(x - np.median(x), y - np.median(y))
    r90 = float(np.quantile(r, 0.9))
    P = np.column_stack([x, y])
    try:
        P = P[ConvexHull(P).vertices] if len(P) > 3 else P
    except Exception:                       # collinear or repeated points: all pairs
        pass
    span = float(pdist(P).max())
    return (r90, span, float(r.max())) if with_rmax else (r90, span)


def extents(e, cl, pos):
    m = e.dropna(subset=["cluster_id"]).merge(pos[["ID", "x", "y"]], on="ID", how="left")
    if m.x.isna().any():
        raise SystemExit(f"{int(m.x.isna().sum())} labelled events have no position (join error)")
    rows = []
    for cid, g in m.groupby("cluster_id"):
        nL = int(g.set.eq("L").sum())
        if nL < 10:
            continue
        r90a, spa, rma = extent(g.x.values, g.y.values, with_rmax=True)
        gl = g[g.set.eq("L")]
        r90l, spl, rml = extent(gl.x.values, gl.y.values, with_rmax=True)
        c = cl.loc[cid]
        rows.append(dict(cluster_id=cid, seg=c.seg, n_members=int(c.n_members), n_L=nL, type1=c.type1, type2=c.type2,
                         r90_km=r90a, span_km=spa, rmax_km=rma, r90_L_km=r90l, span_L_km=spl, rmax_L_km=rml,
                         duration_days=c.duration_days,
                         t_first_utc=c.t_first_utc))
    return pd.DataFrame(rows)


def hav(lon0, lat0, lon, lat):
    p0, p = np.radians(lat0), np.radians(lat)
    a = np.sin((p - p0) / 2) ** 2 + np.cos(p0) * np.cos(p) * np.sin(np.radians(lon - lon0) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))


def day(td):
    return L.utc(td).str.slice(0, 10).to_numpy()


def cdesc(c, pos_e):
    """One cluster's description (type both rules, size, duration, magnitudes, extent)."""
    r90, span = extent(pos_e.x.values, pos_e.y.values)
    return dict(cluster_id=c.name, n_members=int(c.n_members), n_L=int(c.n_L), t_first_utc=str(c.t_first_utc)[:19],
                duration_days=float(c.duration_days), Mmax=float(c.Mmax), dM=float(c.dM),
                frac_before=float(c.get("frac_before", np.nan)), mean_leaf_depth=float(c.get("mean_leaf_depth", np.nan)),
                type1=c.type1, type2=c.type2, r90_km=r90, span_km=span)


def known(arm, v, e, cl, pos):
    rows = []
    ep = e.merge(pos[["ID", "x", "y", "lon", "lat"]], on="ID", how="left")
    Lset = ep[ep.set.eq("L")]
    # Axial 2015-04-24
    a = Lset[Lset.seg.eq("AX") & (day(Lset.tday.values) == "2015-04-24")]
    cc = a.cluster_id.dropna()
    r = dict(arm=arm, variant=v, case="AX 2015-04-24 UTC", n_L_day=len(a),
             **{f"n_{k}_rule1": int(a.label.eq(k).sum()) for k in LABELS},
             **{f"n_{k}_rule2": int(a.label_r2.eq(k).sum()) for k in LABELS},
             n_clusters_holding_day=int(cc.nunique()), n_singles_day=int(a.cluster_id.isna().sum()))
    if len(cc):
        big = cl.loc[cc.unique()].n_members.idxmax()
        r.update(largest_cluster_n_L_day=int(cc.eq(big).sum()),
                 **{f"largest_{k}": val for k, val in cdesc(cl.loc[big], ep[ep.cluster_id.eq(big)]).items()})
    rows.append(r)
    # Gorda 2014-03-10
    g = Lset[Lset.seg.eq("GP") & (day(Lset.tday.values) == "2014-03-10")]
    i = g.M.idxmax()
    ms = ep.loc[i]
    z = Lset[(Lset.tday > ms.tday) & (Lset.tday <= ms.tday + 30.0)
             & (hav(ms.lon, ms.lat, Lset.lon.values, Lset.lat.values) <= 50.0)]
    keys = np.where(z.cluster_id.notna(), z.cluster_id, "single-" + z.ID.astype(str))
    r = dict(arm=arm, variant=v, case="GP 2014-03-10 mainshock and 30 d / 50 km zone", mainshock_M=float(ms.M),
             mainshock_ID=ms.ID, n_zone_L=len(z), zone_segments=";".join(f"{s}:{n}" for s, n in
                                                                       z.seg.value_counts().items()),
             n_zone_groups=int(pd.Series(keys).nunique()), n_zone_clusters=int(z.cluster_id.dropna().nunique()),
             n_zone_singles=int(z.cluster_id.isna().sum()),
             share_zone_in_mainshock_cluster=float((z.cluster_id == ms.cluster_id).mean()) if len(z) else np.nan,
             n_zone_largest_group=int(pd.Series(keys).value_counts().iloc[0]) if len(z) else 0)
    if pd.notna(ms.cluster_id):
        r.update({f"ms_cluster_{k}": val for k, val in cdesc(cl.loc[ms.cluster_id],
                                                              ep[ep.cluster_id.eq(ms.cluster_id)]).items()})
    else:
        r.update(ms_cluster_type1="background (single)", ms_cluster_type2="background (single)")
    rows.append(r)
    return rows


def kuna(arm, v, e, ep, gp):
    K = pd.read_csv(KUNA)
    b = e[e.seg.eq("BL") & e.set.eq("L")]
    ex, _ = C.epochs_and_gaps("BL", ep, gp)
    T0, T1 = C.window("BL")
    per, rec = [], []
    for win in KUNA_WINDOWS:
        for r in K.itertuples():
            t0 = C.day(" ".join(str(r.first_event_utc).replace("/", "-").split()))
            if win == "pm1h":
                m = (b.tday >= t0 - 1.0 / 24) & (b.tday <= t0 + 1.0 / 24)
            else:
                m = (b.tday >= t0) & (b.tday <= t0 + r.T_hr / 24 + 1.0 / 1440)
            x = b[m]
            per.append(dict(arm=arm, variant=v, window=win, kuna_id=r.id, first_event_utc=r.first_event_utc,
                            T_hr=r.T_hr, n_events_kuna=r.n_events, in_gap=any(a <= t0 < c for a, c in ex),
                            in_window=T0 <= t0 < T1, n_L=len(x), n_swarm_rule1=int(x.label.eq("swarm").sum()),
                            n_swarm_rule2=int(x.label_r2.eq("swarm").sum()),
                            n_clusters=int(x.cluster_id.dropna().nunique())))
        p = pd.DataFrame([q for q in per if q["window"] == win])
        k3 = p.n_L >= 3
        rec.append(dict(arm=arm, variant=v, window=win, n_listed=len(p), n_in_gap=int(p.in_gap.sum()),
                        n_open=int((p.in_window & ~p.in_gap).sum()), n_keep_ge3=int(k3.sum()),
                        **{f"n_7k_rule{q}": int((p[f"n_swarm_rule{q}"] > 0).sum()) for q in (1, 2)},
                        **{f"n_typed_swarm_half_rule{q}": int((k3 & (2 * p[f"n_swarm_rule{q}"] >= p.n_L)).sum())
                           for q in (1, 2)},
                        **{f"n_typed_swarm_any_rule{q}": int((k3 & (p[f"n_swarm_rule{q}"] > 0)).sum())
                           for q in (1, 2)}))
    return rec, per


def shares_rows(root, arm, v):
    if v == "before":
        A = pd.read_csv(root / "stageA" / arm / "shares.csv")
        meta = json.loads((root / "stageA" / arm / "run_meta.json").read_text())
        B = pd.read_csv(root / ARMS[arm][2] / "checks.csv")
        B = B[B.check.eq("7e second typing rule") & B.catalog.eq(arm)].set_index("seg")
    else:
        A = pd.read_csv(vdir(root, arm, v) / "shares.csv")
    out = []
    for t in A.to_dict("records"):
        base = dict(arm=arm, variant=v, seg=t["seg"], role=t["role"], n_L=t["n_L"], Mc_s=t["Mc_s"],
                    flag_unstable=bool(t["n_L"] < 100),
                    threshold=t.get("threshold_used", meta["threshold_log10_eta"] if v == "before" else np.nan),
                    threshold_mode=t.get("threshold_mode", "pooled"), rmax_km=t.get("rmax_km", np.nan),
                    thr_segment=t["thr_segment"], n_links_cut=t.get("n_links_cut", np.nan),
                    max_kept_link_km=t.get("max_kept_link_km", np.nan))
        for rule in (1, 2):
            d = dict(base, rule=rule)
            if rule == 1:
                src, suf = t, ""
            elif v == "before":
                src, suf = (B.loc[t["seg"]].to_dict() if t["seg"] in B.index else {}), ""
            else:
                src, suf = t, "_r2"
            for k in LABELS:
                for q in ("", "_lo", "_hi"):
                    d[f"{k}{q}"] = src.get(f"share_{k}{q}{suf}", np.nan)
            for q in ("median", "lo", "hi"):
                d[f"shuf_swarm_{q}"] = (t.get(f"shuf_swarm_{q}", np.nan) if rule == 1 else
                                        t.get(f"shuf_swarm_r2_{q}", np.nan))
                d[f"shuf_clustered_{q}"] = (t.get(f"shuf_clustered_{q}", np.nan) if rule == 1 else
                                            t.get(f"shuf_clustered_r2_{q}", np.nan))
            d["n_swarm_clusters"] = t.get("n_swarm_clusters" if rule == 1 else "n_swarm_clusters_r2", np.nan)
            out.append(d)
    return out


def type_changes(arm, e0, cl0, e1, cl1, pos):
    m = e0[["ID", "cluster_id"]].merge(e1[["ID", "cluster_id"]], on="ID", suffixes=("_0", "_1"))
    if len(m) != len(e0) or len(m) != len(e1):
        raise SystemExit(f"{arm}: before and seg_cut10 hold different event sets")
    m = m.dropna(subset=["cluster_id_0"])
    m["k1"] = np.where(m.cluster_id_1.notna(), m.cluster_id_1, "single")
    rows = []
    big0 = set(cl0.index[cl0.n_members >= 5])
    for cid, g in m[m.cluster_id_0.isin(big0)].groupby("cluster_id_0"):
        vc = g[g.k1.ne("single")].k1.value_counts()
        c0 = cl0.loc[cid]
        r = dict(arm=arm, seg=c0.seg, cluster_before=cid, n_before=int(c0.n_members),
                 t_first_utc=str(c0.t_first_utc)[:19], duration_before=float(c0.duration_days),
                 Mmax_before=float(c0.Mmax), dM_before=float(c0.dM), type1_before=c0.type1, type2_before=c0.type2,
                 n_pieces_after=int(len(vc)), n_singles_after=int(g.k1.eq("single").sum()))
        if len(vc):
            c1 = cl1.loc[vc.index[0]]
            r.update(cluster_after=vc.index[0], n_shared=int(vc.iloc[0]), n_after=int(c1.n_members),
                     duration_after=float(c1.duration_days), Mmax_after=float(c1.Mmax), dM_after=float(c1.dM),
                     frac_before_after=float(c1.get("frac_before", np.nan)),
                     mean_leaf_depth_after=float(c1.get("mean_leaf_depth", np.nan)), type1_after=c1.type1,
                     type2_after=c1.type2)
        else:
            r.update(cluster_after=None, n_shared=0, type1_after="background (all singles)",
                     type2_after="background (all singles)")
        rows.append(r)
    T = pd.DataFrame(rows)
    T["type1_changes"] = T.type1_before.ne(T.type1_after)
    T["type2_changes"] = T.type2_before.ne(T.type2_after)
    return T


def named(root, arm, e0, cl0):
    """BL 2015-06-01 (cluster of the day's largest BL L_s event; BL-694 on v4B_v4BM) and the 2012-10 BL swarm
    (dominant cluster of the D-B183 interval BL-2012-10; BL-23 on v4B_v4BM), before state."""
    sw = pd.read_csv(SWARMS).set_index("swarm_id")
    b = e0[e0.seg.eq("BL") & e0.set.eq("L")]
    d = b[day(b.tday.values) == "2015-06-01"]
    out = {"BL 2015-06-01": d.loc[d.M.idxmax(), "cluster_id"] if len(d) else None}
    w = b[(b.tday >= C.day(sw.loc["BL-2012-10", "start_utc"])) & (b.tday <= C.day(sw.loc["BL-2012-10", "end_utc"]))]
    out["BL 2012-10 swarm"] = w.cluster_id.dropna().value_counts().index[0] if w.cluster_id.notna().any() else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minimal", default=str(STUDY / "minimal"))
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--only-known", action="store_true", help="known answers only (the cheapest test)")
    ap.add_argument("--out", default=None, help="default: <minimal>/DB206")
    a = ap.parse_args()
    w0, root = time.time(), Path(a.minimal)
    out = Path(a.out) if a.out else root / "DB206"
    ka, kr, kp, ext, sh, tc, thr_check, nm = [], [], [], [], [], [], [], []
    for arm in a.arms:
        pos, ep, gp = positions(root, arm)
        if not pos.ID.is_unique:
            raise SystemExit(f"{arm}: an event ID appears in two segments")
        st0 = pd.read_csv(root / "stageA" / arm / "shares.csv").set_index("seg")
        pooled = json.loads((root / "stageA" / arm / "run_meta.json").read_text())["threshold_log10_eta"]
        loaded = {}
        for v in a.variants:
            if not (vdir(root, arm, v) / "events_labels.parquet").exists():
                continue
            e, cl = load(root, arm, v)
            loaded[v] = (e, cl)
            ka += known(arm, v, e, cl, pos)
            if a.only_known:
                continue
            rec, per = kuna(arm, v, e, ep, gp)
            kr += rec
            kp += per
            x = extents(e, cl, pos)
            x.insert(0, "variant", v)
            x.insert(0, "arm", arm)
            ext.append(x)
            sh += shares_rows(root, arm, v)
            if v != "before":
                s1 = pd.read_csv(vdir(root, arm, v) / "shares.csv").set_index("seg")
                for s in s1.index:
                    want = st0.thr_segment[s] if v == "seg_cut10" else pooled
                    thr_check.append(dict(arm=arm, variant=v, seg=s, n_L=int(s1.n_L[s]),
                                          threshold_used=s1.threshold_used[s], expected=want,
                                          equal=bool(s1.threshold_used[s] == want),
                                          flag_unstable=bool(s1.n_L[s] < 100)))
        if a.only_known:
            continue
        if "before" in loaded and "seg_cut10" in loaded:
            e0, cl0 = loaded["before"]
            T = type_changes(arm, e0, cl0, *loaded["seg_cut10"], pos)
            names = named(root, arm, e0, cl0)
            T["named"] = T.cluster_before.map({v: k for k, v in names.items() if v is not None})
            tc.append(T)
            for name, cid in names.items():
                for v in ("pool_cut10", "seg_cut10"):
                    if cid is None or v not in loaded:
                        continue
                    e1, cl1 = loaded[v]
                    mem = e0[e0.cluster_id.eq(cid)][["ID"]].merge(e1[["ID", "cluster_id"]], on="ID")
                    vc = mem.cluster_id.value_counts()
                    ep1 = e1.merge(pos[["ID", "x", "y"]], on="ID")
                    epb = e0.merge(pos[["ID", "x", "y"]], on="ID")
                    r = dict(arm=arm, name=name, variant=v,
                             **{f"before_{k}": val for k, val in cdesc(cl0.loc[cid], epb[epb.cluster_id.eq(cid)]
                                                                       ).items()},
                             n_pieces=int(len(vc)), n_singles=int(mem.cluster_id.isna().sum()),
                             share_in_largest_piece=float(vc.iloc[0] / len(mem)) if len(vc) else 0.0)
                    if len(vc):
                        r.update({f"after_{k}": val for k, val in cdesc(cl1.loc[vc.index[0]],
                                                                        ep1[ep1.cluster_id.eq(vc.index[0])]).items()})
                    nm.append(r)
    out.mkdir(parents=True, exist_ok=True)
    tag = "_known_only" if a.only_known else ""
    pd.DataFrame(ka).to_csv(out / f"known_answers{tag}.csv", index=False)
    if a.only_known:
        print(json.dumps(dict(wall_s=time.time() - w0)))
        return
    pd.DataFrame(kr).to_csv(out / "kuna.csv", index=False)
    pd.DataFrame(kp).to_csv(out / "kuna_per_swarm.csv", index=False)
    X = pd.concat(ext, ignore_index=True)
    X.to_csv(out / "extents_clusters.csv", index=False)
    rows = []
    for (arm, v, s), g in X.groupby(["arm", "variant", "seg"]):
        for subset, gg in (("all", g), ("swarm rule 1", g[g.type1.eq("swarm")]), ("swarm rule 2", g[g.type2.eq("swarm")])):
            rows.append(dict(arm=arm, variant=v, seg=s, clusters=subset, n_clusters=len(gg),
                             median_r90_km=float(gg.r90_km.median()) if len(gg) else np.nan,
                             n_span_gt30km=int((gg.span_km > 30).sum()), n_rmax_gt30km=int((gg.rmax_km > 30).sum()),
                             median_r90_L_km=float(gg.r90_L_km.median()) if len(gg) else np.nan,
                             n_span_L_gt30km=int((gg.span_L_km > 30).sum()),
                             max_span_km=float(gg.span_km.max()) if len(gg) else np.nan))
    pd.DataFrame(rows).to_csv(out / "extents.csv", index=False)
    pd.DataFrame(sh).to_csv(out / "shares_DB206.csv", index=False)
    pd.DataFrame(thr_check).to_csv(out / "threshold_check.csv", index=False)
    if tc:
        pd.concat(tc, ignore_index=True).to_csv(out / "type_changes.csv", index=False)
    pd.DataFrame(nm).to_csv(out / "named_clusters.csv", index=False)
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--", Path(__file__).name],
                                capture_output=True, text=True).stdout.strip())
    meta = dict(code_commit=sha, script_dirty=dirty, script_md5=C.md5(__file__), arms=a.arms, variants=a.variants,
                kuna=str(KUNA), kuna_md5=C.md5(KUNA), kuna_windows=KUNA_WINDOWS,
                inputs={arm: dict(path=str(ARMS[arm][0]), md5=C.md5(ARMS[arm][0])) for arm in a.arms},
                threshold_check_all_equal=bool(pd.DataFrame(thr_check).equal.all()) if thr_check else None,
                wall_s=time.time() - w0, written=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    (out / "db206_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps(dict(threshold_check_all_equal=meta["threshold_check_all_equal"], wall_s=meta["wall_s"])))


if __name__ == "__main__":
    main()
