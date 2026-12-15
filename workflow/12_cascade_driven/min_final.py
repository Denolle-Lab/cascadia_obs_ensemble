#!/usr/bin/env python3
"""D-B208 (RULES_minimal 10): final swarm-share table. No new clustering: the D-B207 seg_rup labels of min_labels.py
(per-plate-segment threshold, link cut max(10 km, L(M_parent))) on four arms are post-processed.

  python min_final.py [--minimal DIR] [--out DIR]

- Persistent source (D-B208 identification rule, written before any list): on each arm, the GS clusters with
  n_L >= 10, a median epicentre (median lon, median lat of all members) within 5 km of 40.59 N, 124.09 W and a first
  event (t_first_utc, all members) between 2014-02-01 and 2014-10-31 UTC. Their events are relabelled
  "persistent source" under both typing rules. The median of the labelled (L_s) members is reported beside.
- Shares per segment and arm, both rules, classes background, multiplet, swarm, mainshock-aftershock, persistent
  source; 1,000-draw cluster bootstrap with the seeds of min_labels.run (SEED0[arm] + 1000 * SEG_ORDER index; rule 2
  uses the rule 1 seed, as in min_labels). GS twice: with the persistent-source events as their own share (row "GS")
  and with them removed from L_s, shares and bootstrap recomputed (row "GS_noFortuna"). The time-shuffled level is
  carried from the D-B207 seg_rup run (shuffles.csv there); the shuffles do not relabel Fortuna.
- Sanity: with nothing relabelled, the recomputed shares and intervals equal the seg_rup shares.csv exactly.
- Listing rule (D-B208, written before the list): every seg_rup cluster with n_L >= 10 and duration >= 60 days, fewer
  than 25 % of its events within 2 days after any of its events with M >= Mmax - 0.5, and a cumulative-count distance
  to a constant rate of at most 0.2. Computed on all members of the cluster (the cluster as formed; duration as in
  clusters.csv); the same numbers on its L_s members only are given beside. "Within 2 days after": 0 < t - t_big <= 2 d
  for some member t_big with M >= Mmax - 0.5 (the big event itself is not counted unless it follows another big one);
  the fraction is over all members. Rate distance: D = max_i max(|i/n - u_i|, |(i-1)/n - u_i|), u_i = (t_i - t_first)
  / (t_last - t_first), a descriptive distance, not a test. Listed, not relabelled.
- Pooled-threshold result (pool_rup) to the supplement: the shares_DB207.csv pool_rup rows, unchanged.
- Known answers carried from EL-319 (DB207 seg_rup) and checked against the final labels.
Descriptive (D-B187): intervals and counts. Outputs private (v4B is McBrearty's, v6.3 unpublished): never into git.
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
ARMS = ["v4B_v4BM", "v4B", "v6.3", "v6.1"]            # primary first (D-B205, D-B208)
PS = "persistent source"
LABELS5 = L.LABELS + [PS]
COLNAME = {k: k.replace(" ", "-") for k in LABELS5}    # CSV column stems: "persistent-source"
FORT = (40.59, -124.09)
FORT_R_KM, FORT_T0, FORT_T1 = 5.0, "2014-02-01", "2014-11-01"     # first event in [2014-02-01, 2014-10-31] UTC
SEGS = ["BL", "GR", "JR", "EXR", "SOV", "GP", "MFZ", "MTJ", "GS", "GS_noFortuna", "AX", "MSH", "EXP", "JP"]


def shares5(ctype, inL):
    lab = ctype[inL]
    n = max(len(lab), 1)
    d = {f"share_{k}": float((lab == k).sum() / n) for k in LABELS5}
    d["share_clustered"] = 1.0 - d["share_background"]
    return d


def boot5(cid, ctype, inL, rng):
    """min_labels.boot with a fifth class; the draws depend only on the units, so the first four classes are
    computed exactly as there."""
    c, ty = cid[inL], ctype[inL]
    keys = np.where(c >= 0, c, -1 - np.arange(len(c)))
    u, inv = np.unique(keys, return_inverse=True)
    w = np.bincount(inv).astype(float)
    lab = np.array([LABELS5.index(x) for x in pd.Series(ty).groupby(inv).first().values])
    idx = rng.integers(0, len(u), size=(L.NBOOT, len(u)))
    tot = w[idx].sum(1)
    out = {}
    for k, name in enumerate(LABELS5):
        q = np.quantile((w * (lab == k))[idx].sum(1) / tot, [0.025, 0.975])
        out[f"share_{name}_lo"], out[f"share_{name}_hi"] = float(q[0]), float(q[1])
    q = np.quantile(1 - (w * (lab == 0))[idx].sum(1) / tot, [0.025, 0.975])
    out["share_clustered_lo"], out["share_clustered_hi"] = float(q[0]), float(q[1])
    return out


def positions(root, arm):
    """ID, lon, lat and catalog depth of every event the labels hold (same loader and segment sets as min_labels)."""
    csv, inv, _ = D6.ARMS[arm]
    inv = Path(inv) if str(inv).startswith("/") else root / inv
    ep, gp = pd.read_csv(inv / "epochs.csv"), pd.read_csv(inv / "gaps.csv")
    E = C.load_events(csv)
    out = []
    for s in C.SEG_ORDER:
        g, _ = L.prep(E, s, ep, gp)
        if len(g):
            out.append(pd.DataFrame(dict(ID=g.ID.values, lon=g.lon.values, lat=g.lat.values,
                                         depth_catalog_km=g.depth.values)))
    p = pd.concat(out, ignore_index=True)
    if not p.ID.is_unique:
        raise SystemExit(f"{arm}: an event ID appears in two segments")
    return p


def cid_int(e):
    return np.array([int(x.split("-")[-1]) if isinstance(x, str) else -1 for x in e.cluster_id.values])


def seg_shares(g, inL, ctype1, ctype2, seed):
    cid = cid_int(g)
    out = {}
    for rule, ct in ((1, ctype1), (2, ctype2)):
        out[rule] = dict(**shares5(ct, inL), **boot5(cid, ct, inL, np.random.default_rng(seed)))
    return out


def steady(t):
    t = np.sort(np.asarray(t, float))
    n = len(t)
    if n < 2 or t[-1] == t[0]:
        return np.nan
    u = (t - t[0]) / (t[-1] - t[0])
    i = np.arange(1, n + 1)
    return float(np.max(np.maximum(np.abs(i / n - u), np.abs((i - 1) / n - u))))


def frac_after_big(t, M):
    t, M = np.asarray(t, float), np.asarray(M, float)
    big = t[M >= np.nanmax(M) - 0.5]
    dt = t[:, None] - big[None, :]
    return float(((dt > 0) & (dt <= 2.0)).any(1).mean())


def listing(arm, e, cl, fort):
    rows = []
    for c in cl[cl.n_L >= 10].itertuples():
        m = e[e.cluster_id.eq(c.cluster_id)]
        ml = m[m.set.eq("L")]
        fa, D = frac_after_big(m.tday, m.M), steady(m.tday)
        faL, DL = frac_after_big(ml.tday, ml.M), steady(ml.tday)
        durL = float(ml.tday.max() - ml.tday.min())
        meets = bool(c.duration_days >= 60 and fa < 0.25 and D <= 0.2)
        meetsL = bool(durL >= 60 and faL < 0.25 and DL <= 0.2)
        rows.append(dict(arm=arm, cluster_id=c.cluster_id, seg=c.seg, n_members=int(c.n_members), n_L=int(c.n_L),
                         t_first_utc=str(c.t_first_utc)[:19], duration_days=float(c.duration_days), Mmax=float(c.Mmax),
                         frac_within_2d_after_big=fa, rate_distance=D, type1=c.type, type2=c.type_r2,
                         meets_rule=meets, fortuna=c.cluster_id in fort,
                         duration_L_days=durL, frac_within_2d_after_big_L=faL, rate_distance_L=DL, meets_rule_L=meetsL,
                         lon_median=float(m.lon.median()), lat_median=float(m.lat.median())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minimal", default=str(D6.STUDY / "minimal"))
    ap.add_argument("--out", default=None, help="default: <minimal>/FINAL_DB208")
    a = ap.parse_args()
    w0, c0, root = time.time(), time.process_time(), Path(a.minimal)
    out = Path(a.out) if a.out else root / "FINAL_DB208"
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o700)
    S207 = pd.read_csv(root / "DB207" / "shares_DB207.csv", float_precision="round_trip")
    seq = pd.read_csv(root / "DB207" / "sequences.csv")
    ka207 = pd.read_csv(root / "DB207" / "known_answers.csv")
    ku207 = pd.read_csv(root / "DB207" / "kuna.csv")
    final, sane, psrc, lst, kn = [], [], [], [], []
    for arm in ARMS:
        d = root / "DB207" / arm / "seg_rup"
        e = pd.read_parquet(d / "events_labels.parquet")
        cl = pd.read_csv(d / "clusters.csv")
        # round_trip: the default C parser can be 1 ulp off the written value (up to 1.8e-15 here), and the sanity
        # check is an exact equality
        sh = pd.read_csv(d / "shares.csv", float_precision="round_trip").set_index("seg")
        pos = positions(root, arm)
        e = e.merge(pos, on="ID", how="left", validate="one_to_one")
        if e.lon.isna().any():
            raise SystemExit(f"{arm}: {int(e.lon.isna().sum())} labelled events without a position (join error)")
        # Fortuna (D-B208 identification rule)
        cand = cl[cl.seg.eq("GS") & (cl.n_L >= 10)]
        fort = []
        for c in cand.itertuples():
            m = e[e.cluster_id.eq(c.cluster_id)]
            ml = m[m.set.eq("L")]
            dist = float(D6.hav(FORT[1], FORT[0], m.lon.median(), m.lat.median()))
            t0 = pd.Timestamp(str(c.t_first_utc)[:19], tz="UTC")
            ok = dist <= FORT_R_KM and pd.Timestamp(FORT_T0, tz="UTC") <= t0 < pd.Timestamp(FORT_T1, tz="UTC")
            if ok:
                fort.append(c.cluster_id)
                psrc.append(dict(arm=arm, cluster_id=c.cluster_id, n_members=int(c.n_members), n_L=int(c.n_L),
                                 t_first_utc=str(c.t_first_utc)[:19], t_last_utc=str(c.t_last_utc)[:19],
                                 duration_days=float(c.duration_days),
                                 lon_median=float(m.lon.median()), lat_median=float(m.lat.median()),
                                 dist_km=dist,
                                 lon_median_L=float(ml.lon.median()), lat_median_L=float(ml.lat.median()),
                                 dist_km_L=float(D6.hav(FORT[1], FORT[0], ml.lon.median(), ml.lat.median())),
                                 depth_catalog_median_km=float(m.depth_catalog_km.median()),
                                 Mmax=float(c.Mmax), type_rule1_before=c.type, type_rule2_before=c.type_r2))
        isF = e.cluster_id.isin(fort).values
        # final labels (pre-relabel values kept beside)
        for col in ("label", "label_r2", "role", "role_r2", "cluster_type", "cluster_type_r2"):
            e[f"{col}_db207"] = e[col]
        L_ = e.set.eq("L").values
        for col in ("label", "label_r2", "role", "role_r2"):
            e[col] = np.where(isF & L_, PS, e[col].values).astype(object)
            e.loc[~L_, col] = None
        for col in ("cluster_type", "cluster_type_r2"):
            e[col] = np.where(isF, PS, e[col].values).astype(object)
        e["persistent_source"] = isF
        cl["type_db207"], cl["type_r2_db207"] = cl["type"], cl["type_r2"]
        cl["persistent_source"] = cl.cluster_id.isin(fort)
        cl.loc[cl.persistent_source, ["type", "type_r2"]] = PS
        (out / arm).mkdir(exist_ok=True)
        (out / arm).chmod(0o700)
        e.to_parquet(out / arm / "events_labels.parquet", index=False)
        cl.to_csv(out / arm / "clusters.csv", index=False)
        # shares
        for s in sh.index:
            g = e[e.seg.eq(s)]
            inL = g.set.eq("L").values
            seed = L.SEED0[arm] + 1000 * C.SEG_ORDER.index(s)
            # sanity: D-B207 labels, nothing relabelled
            r0 = seg_shares(g, inL, g.cluster_type_db207.values, g.cluster_type_r2_db207.values, seed)
            for rule in (1, 2):
                suf = "" if rule == 1 else "_r2"
                for k in L.LABELS + ["clustered"]:
                    for q in ("", "_lo", "_hi"):
                        want = sh.loc[s, f"share_{k}{q}{suf}"]     # rule 2 columns: share_swarm_r2, share_swarm_lo_r2
                        got = r0[rule][f"share_{k}{q}"]
                        sane.append(dict(arm=arm, seg=s, rule=rule, quantity=f"share_{k}{q}", db207=want, recomputed=got,
                                         equal=bool(got == want)))
                if r0[rule][f"share_{PS}"] != 0.0:
                    raise SystemExit("persistent source share without a relabel (computation error)")
            variants = [(s, inL)]
            if s == "GS":
                variants.append(("GS_noFortuna", inL & ~isF[e.seg.eq(s).values]))
            for name, inLv in variants:
                r = seg_shares(g, inLv, g.cluster_type.values, g.cluster_type_r2.values, seed)
                for rule in (1, 2):
                    sfx = "" if rule == 1 else "_r2"
                    row = dict(arm=arm, seg=name, role=sh.loc[s, "role"], rule=rule, n_L=int(inLv.sum()),
                               Mc_s=float(sh.loc[s, "Mc_s"]), threshold=float(sh.loc[s, "threshold_used"]),
                               flag_unstable=bool(inLv.sum() < 100))
                    for k in ["swarm"]:
                        for q in ("", "_lo", "_hi"):
                            row[f"{COLNAME[k]}{q}"] = r[rule][f"share_{k}{q}"]
                    for q in ("median", "lo", "hi"):
                        row[f"shuf_swarm_{q}"] = float(sh.loc[s, f"shuf_swarm{sfx}_{q}"])
                    for k in ("mainshock-aftershock", "background", "multiplet", PS):
                        for q in ("", "_lo", "_hi"):
                            row[f"{COLNAME[k]}{q}"] = r[rule][f"share_{k}{q}"]
                    lab = (g.cluster_type if rule == 1 else g.cluster_type_r2).values
                    cidv = g.cluster_id.values
                    for k, nm in (("swarm", "n_swarm_clusters"), ("mainshock-aftershock", "n_ma_clusters"),
                                  (PS, "n_persistent_clusters")):
                        row[nm] = int(pd.Series(cidv[inLv & (lab == k)]).nunique())
                    row["n_L_persistent"] = int((inLv & (lab == PS)).sum())
                    row["shuffled_level_from"] = "DB207 seg_rup shuffles (20, Fortuna not relabelled)"
                    final.append(row)
        x = listing(arm, e, cl, set(fort))
        lst.append(x)
        # known answers carried from EL-319 (DB207 seg_rup), with the final labels checked
        ax = ka207[(ka207.arm == arm) & (ka207.variant == "seg_rup") & ka207.case.str.startswith("AX")].iloc[0]
        gd = seq[(seq.arm == arm) & (seq.variant == "seg_rup") & seq.case.str.startswith("Gorda")].iloc[0]
        ku = ku207[(ku207.arm == arm) & (ku207.variant == "seg_rup") & (ku207.window == "pm1h")].iloc[0]
        ems = e[e.ID.eq(gd.ID)].iloc[0]
        zone = e[e.set.eq("L") & (e.tday > ems.tday) & (e.tday <= ems.tday + 30.0)
                 & (D6.hav(ems.lon, ems.lat, e.lon.values, e.lat.values) <= 50.0)]
        axd = e[e.seg.eq("AX") & e.set.eq("L") & (D6.day(e.tday.values) == "2015-04-24")]
        kn.append(dict(arm=arm, axial_n_L_day=int(ax.n_L_day), axial_swarm_rule1=int(ax.n_swarm_rule1),
                       axial_swarm_rule2=int(ax.n_swarm_rule2),
                       axial_ma_rule1=int(ax["n_mainshock-aftershock_rule1"]),
                       axial_final_swarm_rule1=int(axd.label.eq("swarm").sum()),
                       axial_final_swarm_rule2=int(axd.label_r2.eq("swarm").sum()),
                       gorda_M=float(gd.M), gorda_L_km=float(gd.L_km), gorda_cluster=gd.ms_cluster_cluster_id,
                       gorda_type_rule1=gd.ms_cluster_type1, gorda_type_rule2=gd.ms_cluster_type2,
                       gorda_zone_n_L=int(gd.n_zone_L), gorda_zone_in_ms_cluster=int(gd.n_zone_in_ms_cluster),
                       gorda_zone_share=float(gd.share_zone_in_ms_cluster),
                       gorda_cluster_span_km=float(gd.ms_cluster_span_km), gorda_cluster_r90_km=float(gd.ms_cluster_r90_km),
                       gorda_final_type_rule1=ems.cluster_type, gorda_final_type_rule2=ems.cluster_type_r2,
                       gorda_zone_n_final=len(zone), gorda_zone_in_ms_final=int(zone.cluster_id.eq(ems.cluster_id).sum()),
                       n_fortuna_in_gorda_zone=int(zone.persistent_source.sum()),
                       kuna_listed=int(ku.n_listed), kuna_in_gap=int(ku.n_in_gap), kuna_open=int(ku.n_open),
                       kuna_7k_rule1=int(ku.n_7k_rule1), kuna_7k_rule2=int(ku.n_7k_rule2),
                       kuna_keep_ge3=int(ku.n_keep_ge3),
                       kuna_typed_swarm_half_rule1=int(ku.n_typed_swarm_half_rule1),
                       kuna_typed_swarm_any_rule1=int(ku.n_typed_swarm_any_rule1),
                       kuna_typed_swarm_half_rule2=int(ku.n_typed_swarm_half_rule2),
                       kuna_typed_swarm_any_rule2=int(ku.n_typed_swarm_any_rule2)))
    F = pd.DataFrame(final)
    F.to_csv(out / "final_shares.csv", index=False)
    SN = pd.DataFrame(sane)
    SN.to_csv(out / "sanity_check.csv", index=False)
    # beside it: shares_DB207.csv seg_rup, written by min_db207 from a default-parser read of shares.csv
    T = S207[S207.variant.eq("seg_rup")].set_index(["arm", "seg", "rule"])
    dmax = 0.0
    for r in SN.itertuples():
        k = r.quantity.replace("share_", "")
        if k.startswith("clustered"):
            continue
        dmax = max(dmax, abs(float(T.loc[(r.arm, r.seg, r.rule), k]) - r.recomputed))
    P = pd.DataFrame(psrc)
    P.to_csv(out / "persistent_sources.csv", index=False)
    X = pd.concat(lst, ignore_index=True)
    X.to_csv(out / "listing_metrics_all.csv", index=False)
    X[X.meets_rule | X.fortuna].to_csv(out / "same_kind_list.csv", index=False)
    pd.DataFrame(kn).to_csv(out / "known_answers.csv", index=False)
    S207[S207.variant.eq("pool_rup")].to_csv(out / "supplement_pooled.csv", index=False)
    # readable table
    lines = ["# Final swarm-share table (D-B208): seg_rup, both typing rules",
             "",
             "Shares in % of L_s; [2.5, 97.5] % of 1,000 cluster-bootstrap draws; sh = median [2.5, 97.5 %] of 20 time "
             "shuffles carried from the D-B207 seg_rup run (Fortuna not relabelled in the shuffles); PS = persistent "
             "source; (u) = n_L < 100. GS_noFortuna: GS with the persistent-source events removed from L_s (shuffled "
             "level of GS). Primary arm first: v4B_v4BM = v4B places + McBrearty M.", ""]

    def iv(r, k):
        return f"{100 * r[k]:.1f} [{100 * r[k + '_lo']:.1f}, {100 * r[k + '_hi']:.1f}]"
    for arm in ARMS:
        for rule in (1, 2):
            lines += [f"## {arm}, rule {rule}", "",
                      "| seg | n_L | swarm | sh | MA | background | multiplet | PS |", "|---|---|---|---|---|---|---|---|"]
            for s in SEGS:
                h = F[(F.arm == arm) & (F.seg == s) & (F.rule == rule)]
                if h.empty:
                    continue
                r = h.iloc[0]
                lines.append(f"| {s} | {r.n_L}{' (u)' if r.flag_unstable else ''} | {iv(r, 'swarm')} | "
                             f"{100 * r.shuf_swarm_median:.1f} [{100 * r.shuf_swarm_lo:.1f}, {100 * r.shuf_swarm_hi:.1f}] | "
                             f"{iv(r, 'mainshock-aftershock')} | {iv(r, 'background')} | {iv(r, 'multiplet')} | "
                             f"{iv(r, 'persistent-source')} |")
            lines.append("")
    (out / "final_table.md").write_text("\n".join(lines) + "\n")
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--", Path(__file__).name],
                                capture_output=True, text=True).stdout.strip())
    meta = dict(code_commit=sha, script_dirty=dirty, script_md5=C.md5(__file__),
                rules_md5=C.md5(HERE / "RULES_minimal.md"),
                inputs={arm: {f: C.md5(root / "DB207" / arm / "seg_rup" / f)
                              for f in ("events_labels.parquet", "clusters.csv", "shares.csv")} for arm in ARMS},
                shares_DB207_md5=C.md5(root / "DB207" / "shares_DB207.csv"),
                fortuna_rule=dict(point=FORT, radius_km=FORT_R_KM, first_event=[FORT_T0, "2014-10-31"], seg="GS",
                                  n_L_min=10, median="median lon, median lat of all members"),
                sanity_all_equal=bool(SN.equal.all()), n_sanity=len(SN),
                sanity_vs_shares_DB207_max_abs_diff=dmax,
                wall_s=time.time() - w0, cpu_s=time.process_time() - c0, written=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    (out / "final_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    for p in out.rglob("*"):
        p.chmod(0o700 if p.is_dir() else 0o600)
    print(json.dumps(dict(sanity_all_equal=meta["sanity_all_equal"], vs_shares_DB207=dmax, n_fortuna=P.groupby("arm").size().to_dict(),
                          wall_s=meta["wall_s"])))


if __name__ == "__main__":
    main()
