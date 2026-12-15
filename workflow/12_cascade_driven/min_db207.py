#!/usr/bin/env python3
"""D-B207 (RULES_minimal 10): read the rupture-length-cut labels of min_labels.py (--rmax-km 10 --rmax-rupture:
a link is kept up to max(10 km, L(M_parent)), L = 10**(-2.44 + 0.59 M) km, Wells and Coppersmith 1994, subsurface
rupture length, all mechanisms, doi:10.1785/BSSA0840040974) beside the D-B206 flat-10-km labels and the stage A
labels on the four arms. Computes no new label. Descriptive (D-B187): intervals and counts, no test. Outputs are
private (v4B is McBrearty's, v6.3 unpublished): never into git.

  python min_db207.py [--minimal DIR] [--arms ...] [--variants ...] [--only-known] [--out DIR]

States: before = stageA/<arm> (pooled threshold, no cut); pool_cut10, seg_cut10 = DB206/<arm>/<v> (flat 10 km);
pool_rup, seg_rup = DB207/<arm>/<v> (max(10 km, L(M_parent))). Q-P is open (D-B207): pool_* and seg_* are shown side
by side and neither is the answer.
Definitions as in min_db206.py (extents, Axial, Gorda zone, Kuna windows), plus:
  sequences    every event (L_s or history) whose L(M) exceeds 10 km on the arm (rup_parents.csv of the seg_rup run;
               the set depends on M only), the Gorda 2014-03-10 mainshock (largest GP L_s event that day) and the
               MTJ 2015-01 mainshock (largest MTJ L_s event of January 2015 UTC). Zone = L_s events of any segment
               within 30 days after the mainshock and 50 km of its epicentre (the D-B206 Gorda zone). Per state: the
               mainshock's cluster (type by both rules, size, r90, span, rmax) against L, the number of zone events
               in it, and the number of groups the zone falls into.
  type changes D-B206 -> D-B207 with the same threshold (pool_cut10 -> pool_rup, seg_cut10 -> seg_rup): each D-B206
               cluster with >= 5 members is matched to the D-B207 cluster holding most of its events.
  named        BL 2015-06-01 (BL-694 on v4B_v4BM), the BL 2012-10 swarm (D-B183 interval) and the Gorda 2014
               mainshock cluster, identified in stage A as in min_db206.named and the Gorda zone rule; per state the
               piece holding most of the stage A cluster, and the cluster holding the anchor event (the day's largest
               BL event; the Gorda mainshock).
  cut check    re-derived from events_labels.parquet: M_parent equals the M of parent_ID, every kept link is within
               max(10, L(M_parent)), and an event shares its parent's cluster exactly when its link is kept.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

import min_db206 as D6
import min_labels as L
import s1_common as C

HERE = Path(__file__).resolve().parent
STATES = ["before", "pool_cut10", "seg_cut10", "pool_rup", "seg_rup"]
PAIRS = [("pool_cut10", "pool_rup"), ("seg_cut10", "seg_rup")]
RMAX = 10.0


def vdir(root, arm, v):
    if v == "before":
        return root / "stageA" / arm
    return root / ("DB206" if v.endswith("_cut10") else "DB207") / arm / v


D6.vdir = vdir          # min_db206.load and shares_rows read their folders through this name


def desc(c, pe):
    d = D6.cdesc(c, pe)
    d["rmax_km"] = D6.extent(pe.x.values, pe.y.values, with_rmax=True)[2]
    return d


def sequence(arm, v, ep, Lset, cl, ms, case):
    z = Lset[(Lset.tday > ms.tday) & (Lset.tday <= ms.tday + 30.0)
             & (D6.hav(ms.lon, ms.lat, Lset.lon.values, Lset.lat.values) <= 50.0)]
    keys = np.where(z.cluster_id.notna(), z.cluster_id, "single-" + z.ID.astype(str))
    Lkm = float(L.rup_km(ms.M))
    inms = (z.cluster_id == ms.cluster_id) if pd.notna(ms.cluster_id) else np.zeros(len(z), bool)
    r = dict(arm=arm, variant=v, case=case, ID=ms.ID, seg=ms.seg, set=ms.set, utc=str(L.utc([ms.tday])[0])[:19],
             M=float(ms.M), L_km=Lkm, cut_km=max(RMAX, Lkm), n_zone_L=len(z),
             n_zone_groups=int(pd.Series(keys).nunique()), n_zone_clusters=int(z.cluster_id.dropna().nunique()),
             n_zone_singles=int(z.cluster_id.isna().sum()), n_zone_in_ms_cluster=int(np.sum(inms)),
             share_zone_in_ms_cluster=float(np.mean(inms)) if len(z) else np.nan,
             n_zone_largest_group=int(pd.Series(keys).value_counts().iloc[0]) if len(z) else 0)
    if pd.notna(ms.cluster_id):
        d = desc(cl.loc[ms.cluster_id], ep[ep.cluster_id.eq(ms.cluster_id)])
        r.update({f"ms_cluster_{k}": val for k, val in d.items()},
                 ms_cluster_span_over_L=d["span_km"] / Lkm, ms_cluster_r90_over_L=d["r90_km"] / Lkm,
                 ms_cluster_rmax_over_cut=d["rmax_km"] / max(RMAX, Lkm))
    else:
        r.update(ms_cluster_type1="background (single)", ms_cluster_type2="background (single)")
    return r


def sequences(arm, v, e, cl, pos, parents):
    ep = e.merge(pos[["ID", "x", "y", "lon", "lat"]], on="ID", how="left")
    Lset = ep[ep.set.eq("L")]
    rows = []
    g = Lset[Lset.seg.eq("GP") & (D6.day(Lset.tday.values) == "2014-03-10")]
    rows.append(sequence(arm, v, ep, Lset, cl, ep.loc[g.M.idxmax()], "Gorda 2014-03-10 (GP)"))
    m = Lset[Lset.seg.eq("MTJ") & (pd.Series(D6.day(Lset.tday.values), index=Lset.index).str.slice(0, 7) == "2015-01")]
    rows.append(sequence(arm, v, ep, Lset, cl, ep.loc[m.M.idxmax()], "MTJ 2015-01 largest"))
    for pid in parents:
        rows.append(sequence(arm, v, ep, Lset, cl, ep[ep.ID.eq(pid)].iloc[0], "parent with L > 10 km"))
    return rows


def cut_check(root, arm, v, e):
    """Re-derive the D-B207 cut from the event table (independent of the run's own counters)."""
    if "M_parent" not in e:
        return None
    m = e[["ID", "seg", "M", "cluster_id"]].rename(columns=dict(ID="parent_ID", M="M_par_tab", cluster_id="cid_par",
                                                                seg="seg_par"))
    x = e.merge(m, on="parent_ID", how="left")
    has = x.parent_ID.notna()
    cut = np.maximum(RMAX, L.rup_km(x.M_parent.values))
    kept = x.link_kept.astype(bool).values
    same = has.values & x.cluster_id.notna().values & (x.cluster_id.values == x.cid_par.values)
    meta = json.loads((vdir(root, arm, v) / "run_meta.json").read_text())
    return dict(arm=arm, variant=v, sanity_ok=meta["sanity"]["ok"], errors=len(meta["variant"]["errors"]),
                n_links=int(has.sum()), n_kept=int(kept.sum()),
                n_M_parent_mismatch=int((has & ~np.isclose(x.M_parent, x.M_par_tab, equal_nan=False)).sum()),
                n_parent_other_segment=int((has & x.seg_par.ne(x.seg)).sum()),
                n_cut_mismatch=int((has & ~np.isclose(cut, x.cut_km.values)).sum()),
                n_kept_over_cut=int((kept & (x.link_km.values > cut + 1e-9)).sum()),
                max_ratio_kept_to_cut=float(np.max(x.link_km.values[kept] / cut[kept])),
                n_kept_over_10km=int((kept & (x.link_km.values > RMAX)).sum()),
                max_kept_link_km=float(np.max(x.link_km.values[kept])),
                n_same_cluster_not_kept=int((same & ~kept).sum()), n_kept_not_same_cluster=int((kept & ~same).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minimal", default=str(D6.STUDY / "minimal"))
    ap.add_argument("--arms", nargs="+", default=list(D6.ARMS))
    ap.add_argument("--variants", nargs="+", default=STATES)
    ap.add_argument("--only-known", action="store_true", help="known answers only (the cheapest test)")
    ap.add_argument("--out", default=None, help="default: <minimal>/DB207")
    a = ap.parse_args()
    w0, root = time.time(), Path(a.minimal)
    out = Path(a.out) if a.out else root / "DB207"
    ka, sq, kr, kp, ext, sh, tc, thr_check, nm, cc, lks, rps = [], [], [], [], [], [], [], [], [], [], [], []
    for arm in a.arms:
        pos, ep, gp = D6.positions(root, arm)
        if not pos.ID.is_unique:
            raise SystemExit(f"{arm}: an event ID appears in two segments")
        st0 = pd.read_csv(root / "stageA" / arm / "shares.csv").set_index("seg")
        pooled = json.loads((root / "stageA" / arm / "run_meta.json").read_text())["threshold_log10_eta"]
        rp = pd.read_csv(vdir(root, arm, "seg_rup") / "rup_parents.csv")
        parents = list(rp.sort_values("M", ascending=False).ID)
        loaded = {}
        for v in a.variants:
            if not (vdir(root, arm, v) / "events_labels.parquet").exists():
                continue
            e, cl = D6.load(root, arm, v)
            loaded[v] = (e, cl)
            ka += D6.known(arm, v, e, cl, pos)
            sq += sequences(arm, v, e, cl, pos, parents)
            if v.endswith("_rup"):
                x = pd.read_csv(vdir(root, arm, v) / "long_links.csv")
                x.insert(0, "variant", v)
                x.insert(0, "arm", arm)
                lks.append(x)
                x = pd.read_csv(vdir(root, arm, v) / "rup_parents.csv")
                x.insert(0, "variant", v)
                x.insert(0, "arm", arm)
                rps.append(x)
                cc.append(cut_check(root, arm, v, e))
            if a.only_known:
                continue
            rec, per = D6.kuna(arm, v, e, ep, gp)
            kr += rec
            kp += per
            x = D6.extents(e, cl, pos)
            x.insert(0, "variant", v)
            x.insert(0, "arm", arm)
            ext.append(x)
            sh += D6.shares_rows(root, arm, v)
            if v != "before":
                s1 = pd.read_csv(vdir(root, arm, v) / "shares.csv").set_index("seg")
                for s in s1.index:
                    want = st0.thr_segment[s] if v.startswith("seg") else pooled
                    thr_check.append(dict(arm=arm, variant=v, seg=s, n_L=int(s1.n_L[s]),
                                          threshold_used=s1.threshold_used[s], expected=want,
                                          equal=bool(s1.threshold_used[s] == want),
                                          flag_unstable=bool(s1.n_L[s] < 100)))
        if a.only_known:
            continue
        for v0, v1 in PAIRS:
            if v0 in loaded and v1 in loaded:
                T = D6.type_changes(arm, *loaded[v0], *loaded[v1], pos)
                T.insert(1, "variant_from", v0)
                T.insert(2, "variant_to", v1)
                tc.append(T)
        if "before" in loaded:
            e0, cl0 = loaded["before"]
            names = D6.named(root, arm, e0, cl0)
            Lb = e0[e0.set.eq("L")]
            bl = Lb[Lb.seg.eq("BL") & (D6.day(Lb.tday.values) == "2015-06-01")]
            gd = Lb[Lb.seg.eq("GP") & (D6.day(Lb.tday.values) == "2014-03-10")]
            anchors = {"BL 2015-06-01": bl.loc[bl.M.idxmax(), "ID"] if len(bl) else None,
                       "BL 2012-10 swarm": None, "Gorda 2014-03-10": gd.loc[gd.M.idxmax(), "ID"]}
            names["Gorda 2014-03-10"] = e0.loc[gd.M.idxmax(), "cluster_id"]
            for name, cid in names.items():
                if cid is None:
                    continue
                mem0 = e0[e0.cluster_id.eq(cid)][["ID"]]
                for v, (e1, cl1) in loaded.items():
                    mem = mem0.merge(e1[["ID", "cluster_id"]], on="ID")
                    vc = mem.cluster_id.value_counts()
                    ep1 = e1.merge(pos[["ID", "x", "y"]], on="ID")
                    r = dict(arm=arm, name=name, variant=v, stageA_cluster=cid, n_stageA=len(mem0),
                             n_pieces=int(len(vc)), n_singles=int(mem.cluster_id.isna().sum()),
                             share_in_largest_piece=float(vc.iloc[0] / len(mem)) if len(vc) else 0.0)
                    if len(vc):
                        r.update({f"piece_{k}": val for k, val in desc(cl1.loc[vc.index[0]],
                                                                       ep1[ep1.cluster_id.eq(vc.index[0])]).items()})
                    an = anchors[name]
                    if an is not None:
                        ea = e1[e1.ID.eq(an)].iloc[0]
                        r.update(anchor_ID=an, anchor_M=float(ea.M), anchor_L_km=float(L.rup_km(ea.M)),
                                 anchor_cluster=ea.cluster_id,
                                 anchor_in_largest_piece=bool(len(vc) and ea.cluster_id == vc.index[0]))
                        if pd.notna(ea.cluster_id) and ea.cluster_id != (vc.index[0] if len(vc) else None):
                            r.update({f"anchor_{k}": val for k, val in desc(
                                cl1.loc[ea.cluster_id], ep1[ep1.cluster_id.eq(ea.cluster_id)]).items()})
                    nm.append(r)
    out.mkdir(parents=True, exist_ok=True)
    tag = "_known_only" if a.only_known else ""
    pd.DataFrame(ka).to_csv(out / f"known_answers{tag}.csv", index=False)
    pd.DataFrame(sq).to_csv(out / f"sequences{tag}.csv", index=False)
    if lks:
        pd.concat(lks, ignore_index=True).to_csv(out / f"long_links_all{tag}.csv", index=False)
        pd.concat(rps, ignore_index=True).to_csv(out / f"rup_parents_all{tag}.csv", index=False)
        pd.DataFrame(cc).to_csv(out / f"cut_check{tag}.csv", index=False)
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
    pd.DataFrame(sh).to_csv(out / "shares_DB207.csv", index=False)
    pd.DataFrame(thr_check).to_csv(out / "threshold_check.csv", index=False)
    if tc:
        pd.concat(tc, ignore_index=True).to_csv(out / "type_changes.csv", index=False)
    pd.DataFrame(nm).to_csv(out / "named_clusters.csv", index=False)
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--", Path(__file__).name],
                                capture_output=True, text=True).stdout.strip())
    meta = dict(code_commit=sha, script_dirty=dirty, script_md5=C.md5(__file__), arms=a.arms, variants=a.variants,
                kuna=str(D6.KUNA), kuna_md5=C.md5(D6.KUNA), kuna_windows=D6.KUNA_WINDOWS,
                rupture="L = 10**(-2.44 + 0.59 M) km, Wells and Coppersmith (1994), doi:10.1785/BSSA0840040974; "
                        "cut = max(10 km, L(M_parent))",
                inputs={arm: dict(path=str(D6.ARMS[arm][0]), md5=C.md5(D6.ARMS[arm][0])) for arm in a.arms},
                threshold_check_all_equal=bool(pd.DataFrame(thr_check).equal.all()) if thr_check else None,
                wall_s=time.time() - w0, written=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    (out / "db207_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps(dict(threshold_check_all_equal=meta["threshold_check_all_equal"], wall_s=meta["wall_s"])))


if __name__ == "__main__":
    main()
