#!/usr/bin/env python3
"""D-B205: what the magnitude change moved, v4B places + v6.1 M (stage A name "v4B") against v4B places + v4B M
("v4B_v4BM", the primary arm of the swarm share), with v6.3 and v6.1 beside. Reads only the minimal-design outputs
(min_labels.py stage A, min_checks.py stage B) and the v4BM runner input; computes no new label. Descriptive tables
(D-B187: intervals only, no test). Outputs are private (v4B is McBrearty's, v6.3 unpublished): never into git.

  python min_compare_v4bm.py --minimal DIR --input-v4bm CSV --out DIR

Tables
  seg_mc_nL.csv          per segment: Mc_s and n_L on both v4B arms; L_s events of v4B_v4BM new in v4B
                         (v61_status "not evaluated"), without a v6.1 M though joined, and shared with the v61M L_s
  clusters_matched.csv   clusters with n >= 5 in either v4B arm, matched by shared event IDs (mutual best partner):
                         size, Mmax, dM, share before the largest, mean leaf depth, type under rule 1 (2-of-3) and
                         rule 2 (mean leaf depth >= 5) in each arm, and whether the type changes
  type_changes.csv       the mutual pairs whose type differs under rule 1 or rule 2 (both_ge5 false: one side is a
                         multiplet of 2-4 events)
  named_sequences.csv    D-B183 swarm list, the 2015-04-24 Axial eruption, the 2014-03-10 Gorda (GP) sequence and the
                         BL 2015-06-01 cluster on the four arms (EL-286 rule)
  shares_4arms.csv       per segment, arm and rule: shares of the four labels with the cluster-bootstrap interval, the
                         location-jitter x1 interval (rule 1 only), n_L, Mc_s, the pooled threshold and the
                         per-segment threshold thr_segment (reported, not used); never pooled
  swarm_4arms_wide.csv   the swarm share only, one row per segment and rule
  thresholds.csv         pooled GMM threshold per arm
  swarm_flag_patterns.csv  swarm clusters per segment and arm by the 2-of-3 flags that typed them (S1 dM < 0.5 needed
                         or not), with their L_s events
  checks_swarm_v4BM.csv  swarm share per check 7c-7j on v4B_v4BM (rule 1 unless the check is the second rule)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

import s1_common as C

HERE = Path(__file__).resolve().parent
ARMS = ["v4B_v4BM", "v4B", "v6.3", "v6.1"]
ARM_LABEL = {"v4B_v4BM": "v4B places + v4B M (primary, D-B205)", "v4B": "v4B places + v6.1 M (catalog-version check)",
             "v6.3": "v6.3 staging (catalog-version check)", "v6.1": "v6.1 (catalog-version check)"}
SEGS = ["BL", "GR", "JR", "EXR", "SOV", "EN", "GP", "MFZ", "MTJ", "GS", "AX", "MSH", "EXP", "JP"]
LABELS = ["background", "multiplet", "swarm", "mainshock-aftershock"]
SWARMS = "/wd1/mdenolle_data/paper_plan/swarm_reloc_plan_1211/swarms.csv"


def type2(cl: pd.DataFrame) -> pd.Series:
    """Second typing rule (min_labels.label rule 2): clusters of >= 5 are swarm when the mean leaf depth is >= 5."""
    t = np.where(cl.n_members >= 5, np.where(cl.mean_leaf_depth >= 5.0, "swarm", "mainshock-aftershock"), "multiplet")
    return pd.Series(t, index=cl.index)


def load_arm(root, arm):
    e = pd.read_parquet(root / "stageA" / arm / "events_labels.parquet")
    cl = pd.read_csv(root / "stageA" / arm / "clusters.csv")
    cl["type1"], cl["type2"] = cl["type"], type2(cl)
    return e, cl.set_index("cluster_id")


def utcday(td):
    return (C.EPOCH + pd.to_timedelta(np.asarray(td, float), unit="D")).astype(str).str.slice(0, 10)


CL_COLS = ["n_members", "n_L", "Mmax", "dM", "frac_before", "mean_leaf_depth", "main_offspring_frac", "t_first_utc",
           "duration_days", "type1", "type2"]


def seg_table(e61, e4m, inp, mc61, mc4m):
    st = inp.set_index("ID")
    rows = []
    for s in SEGS:
        a = e61[(e61.seg == s) & (e61.set == "L")]
        b = e4m[(e4m.seg == s) & (e4m.set == "L")]
        new = st.v61_status.reindex(b.ID).eq("not evaluated").to_numpy()
        rows.append(dict(seg=s, role=C.role(s), Mc_s_v61M=mc61.get(s, np.nan), Mc_s_v4BM=mc4m.get(s, np.nan),
                         dMc_s=mc4m.get(s, np.nan) - mc61.get(s, np.nan), n_L_v61M=len(a), n_L_v4BM=len(b),
                         n_L_v4BM_new_in_v4B=int(new.sum()),
                         n_L_v4BM_joined_without_v61M_M=int((~new & ~b.ID.isin(st.index[st.M_v61M.notna()])).sum()),
                         n_L_shared=int(b.ID.isin(a.ID).sum()), n_L_v61M_only=int((~a.ID.isin(b.ID)).sum())))
    return pd.DataFrame(rows)


def match(e61, cl61, e4m, cl4m, inp):
    """Mutual-best matching of clusters by shared event IDs (L and history members)."""
    a = e61.dropna(subset=["cluster_id"])[["ID", "cluster_id"]]
    b = e4m.dropna(subset=["cluster_id"])[["ID", "cluster_id"]]
    j = a.merge(b, on="ID", suffixes=("_61", "_4m"))
    ct = j.groupby(["cluster_id_61", "cluster_id_4m"]).size().rename("n_shared").reset_index()
    best4 = ct.sort_values(["cluster_id_4m", "n_shared"], ascending=[True, False]).groupby("cluster_id_4m").head(1)
    best6 = ct.sort_values(["cluster_id_61", "n_shared"], ascending=[True, False]).groupby("cluster_id_61").head(1)
    mutual = best4.merge(best6, on=["cluster_id_61", "cluster_id_4m", "n_shared"])
    big61 = set(cl61.index[cl61.n_members >= 5])
    big4m = set(cl4m.index[cl4m.n_members >= 5])
    new = set(inp.ID[inp.v61_status.eq("not evaluated")])
    rows = []
    used61, used4m = set(), set()
    for r in mutual.itertuples():
        if r.cluster_id_61 not in big61 and r.cluster_id_4m not in big4m:
            continue
        x, y = cl61.loc[r.cluster_id_61], cl4m.loc[r.cluster_id_4m]
        used61.add(r.cluster_id_61), used4m.add(r.cluster_id_4m)
        rows.append(dict(match="mutual best", seg=x.seg, cluster_v61M=r.cluster_id_61, cluster_v4BM=r.cluster_id_4m,
                         n_shared=r.n_shared, jaccard=r.n_shared / (x.n_members + y.n_members - r.n_shared),
                         **{f"{k}_v61M": x[k] for k in CL_COLS}, **{f"{k}_v4BM": y[k] for k in CL_COLS},
                         n_new_in_v4B_v4BM=int(e4m[e4m.cluster_id.eq(r.cluster_id_4m)].ID.isin(new).sum())))
    for cid in sorted(big61 - used61):
        x = cl61.loc[cid]
        p = best6[best6.cluster_id_61.eq(cid)]
        rows.append(dict(match="no mutual partner", seg=x.seg, cluster_v61M=cid,
                         best_partner_v4BM=p.cluster_id_4m.iloc[0] if len(p) else None,
                         n_shared=int(p.n_shared.iloc[0]) if len(p) else 0, **{f"{k}_v61M": x[k] for k in CL_COLS}))
    for cid in sorted(big4m - used4m):
        y = cl4m.loc[cid]
        p = best4[best4.cluster_id_4m.eq(cid)]
        rows.append(dict(match="no mutual partner", seg=y.seg, cluster_v4BM=cid,
                         best_partner_v61M=p.cluster_id_61.iloc[0] if len(p) else None,
                         n_shared=int(p.n_shared.iloc[0]) if len(p) else 0, **{f"{k}_v4BM": y[k] for k in CL_COLS},
                         n_new_in_v4B_v4BM=int(e4m[e4m.cluster_id.eq(cid)].ID.isin(new).sum())))
    M = pd.DataFrame(rows)
    both = M.match.eq("mutual best")
    M["type1_changes"] = both & M.type1_v61M.ne(M.type1_v4BM)
    M["type2_changes"] = both & M.type2_v61M.ne(M.type2_v4BM)
    return M


def dominant(e, cl, seg, mask):
    """The cluster holding most L_s events of the mask, with its rows; None when they are all background."""
    g = e[mask]
    c = g.cluster_id.dropna()
    if not len(c):
        return None, g
    return c.value_counts().index[0], g


def named(root, arms):
    sw = pd.read_csv(SWARMS)
    rows = []
    for arm in arms:
        e, cl = load_arm(root, arm)
        e = e[e.set.eq("L")]
        day = utcday(e.tday.values).to_numpy()
        cases = [(r.swarm_id, r.segment, (e.seg.eq(r.segment) & (e.tday >= C.day(r.start_utc))
                                          & (e.tday <= C.day(r.end_utc))).to_numpy(), "most L_s events in the interval")
                 for r in sw.itertuples()]
        cases.append(("AX eruption 2015-04-24", "AX", (e.seg.eq("AX") & (day == "2015-04-24")).to_numpy(),
                      "most L_s events of the UTC day"))
        for name, s, d in (("GP 2014-03-10 Mw 6.8", "GP", "2014-03-10"), ("BL 2015-06-01", "BL", "2015-06-01")):
            m = (e.seg.eq(s) & (day == d)).to_numpy()
            if m.any():
                i = np.where(m)[0][np.argmax(e.M.values[m])]
                m = np.zeros(len(e), bool)
                m[i] = True
            cases.append((name, s, m, "cluster of the largest L_s event of the UTC day"))
        for name, s, m, how in cases:
            cid, g = dominant(e, cl, s, m)
            r = dict(sequence=name, arm=arm, seg=s, how=how, n_L_window=int(m.sum()),
                     n_swarm_window_rule1=int(g.label.eq("swarm").sum()), cluster_id=cid)
            if cid is not None:
                x = cl.loc[cid]
                r.update(n_L_window_in_cluster=int(g.cluster_id.eq(cid).sum()), **{k: x[k] for k in CL_COLS},
                         S1_dM=x.get("S1"), S2_before=x.get("S2"), S3_tree=x.get("S3"))
            rows.append(r)
    return pd.DataFrame(rows)


def shares(root, arms):
    """Rule 1: stage A shares_all_4arms.csv; rule 2: the '7e second typing rule' rows of min_checks.py (same clusters,
    same threshold, same bootstrap seeds); jitter x1 (rule 1 only). Pooled threshold of each arm and the per-segment
    threshold thr_segment (stage A shares.csv, fitted on the segment's own L_s; reported, not used)."""
    A = pd.read_csv(root / "stageA" / "shares_all_4arms.csv")
    B = pd.concat([pd.read_csv(root / d / "checks.csv") for d in ("stageB_labels", "stageB_labels_v4BM")])
    J = pd.concat([pd.read_csv(root / d / "jitter.csv") for d in ("stageB_labels", "stageB_labels_v4BM")])
    r2 = B[B.check.eq("7e second typing rule")]
    out = []
    for arm in arms:
        thr = json.loads((root / "stageA" / arm / "run_meta.json").read_text())["threshold_log10_eta"]
        tseg = pd.read_csv(root / "stageA" / arm / "shares.csv").set_index("seg").thr_segment.to_dict()
        for rule, T in ((1, A[A.catalog.eq(arm)]), (2, r2[r2.catalog.eq(arm)])):
            for t in T.to_dict("records"):
                d = dict(seg=t["seg"], role=C.role(t["seg"]), arm=arm, arm_label=ARM_LABEL[arm], rule=rule,
                         n_L=t["n_L"], Mc_s=t["Mc_s"], threshold_pooled=thr, thr_segment=tseg.get(t["seg"], np.nan))
                for k in LABELS:
                    d[k], d[f"{k}_lo"], d[f"{k}_hi"] = t[f"share_{k}"], t[f"share_{k}_lo"], t[f"share_{k}_hi"]
                    j = J[J.catalog.eq(arm) & J.seg.eq(t["seg"]) & J.label.eq(k)] if rule == 1 else J.iloc[:0]
                    d[f"{k}_jit_x1_lo"] = float(j.x1_lo.iloc[0]) if len(j) else np.nan
                    d[f"{k}_jit_x1_hi"] = float(j.x1_hi.iloc[0]) if len(j) else np.nan
                out.append(d)
    S = pd.DataFrame(out)
    S["seg"] = pd.Categorical(S.seg, SEGS, ordered=True)
    S["arm"] = pd.Categorical(S.arm, arms, ordered=True)
    return S.sort_values(["rule", "seg", "arm"]).reset_index(drop=True)


def flag_patterns(root, arms):
    """Swarm clusters (n >= 5, rule 1) by the flags that made them swarm: S1 dM < 0.5, S2 >= 20 % before the largest,
    S3 tree (mean leaf depth >= 2 and < 50 % direct offspring). 'S1 alone' cannot be swarm under 2-of-3 (counted as a
    check); 'S1 needed' = S1 and exactly one of S2, S3."""
    rows = []
    for arm in arms:
        cl = pd.read_csv(root / "stageA" / arm / "clusters.csv")
        cl = cl[cl.n_members >= 5].copy()
        f = {k: cl[k].astype(str).str.lower().eq("true") for k in ("S1", "S2", "S3")}
        pat = {"S1 S2 S3": f["S1"] & f["S2"] & f["S3"], "S1 S2 (S1 needed)": f["S1"] & f["S2"] & ~f["S3"],
               "S1 S3 (S1 needed)": f["S1"] & ~f["S2"] & f["S3"], "S2 S3 (no S1)": ~f["S1"] & f["S2"] & f["S3"],
               "S1 alone": f["S1"] & ~f["S2"] & ~f["S3"]}
        for s in SEGS:
            m = cl.seg.eq(s)
            if not m.any():
                continue
            for name, x in pat.items():
                g = cl[m & x]
                rows.append(dict(arm=arm, seg=s, pattern=name, n_clusters=len(g), n_L=int(g.n_L.sum()),
                                 n_L_typed_swarm=int(g.n_L[g.type.eq("swarm")].sum()),
                                 n_clusters_typed_swarm=int(g.type.eq("swarm").sum())))
    return pd.DataFrame(rows)


def wide(S):
    def f(r):
        s = f"{100 * r.swarm:.1f} [{100 * r.swarm_lo:.1f}, {100 * r.swarm_hi:.1f}]"
        if r.rule == 1 and np.isfinite(r.swarm_jit_x1_lo):
            s += f" jit {100 * r.swarm_jit_x1_lo:.1f}-{100 * r.swarm_jit_x1_hi:.1f}"
        return f"{s}; n_L {int(r.n_L)}; Mc_s {r.Mc_s:.2f}"
    W = S.assign(cell=S.apply(f, axis=1)).pivot_table(index=["rule", "seg"], columns="arm", values="cell",
                                                      aggfunc="first", observed=True)
    return W.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minimal", required=True, help="the study's minimal/ folder")
    ap.add_argument("--input-v4bm", required=True)
    ap.add_argument("--input-v61m", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    w0, root, out = time.time(), Path(a.minimal), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    inp = pd.read_csv(a.input_v4bm, usecols=["ID", "v61_status", "M"], low_memory=False)
    i61 = pd.read_csv(a.input_v61m, usecols=["ID", "M"], low_memory=False).rename(columns={"M": "M_v61M"})
    if not inp.ID.equals(i61.ID):
        raise SystemExit("the two v4B inputs do not hold the same IDs in the same order")
    inp["M_v61M"] = i61.M_v61M.values
    e61, cl61 = load_arm(root, "v4B")
    e4m, cl4m = load_arm(root, "v4B_v4BM")
    sh = pd.read_csv(root / "stageA" / "shares_all_4arms.csv")
    mc = {arm: sh[sh.catalog.eq(arm)].set_index("seg").Mc_s.to_dict() for arm in ARMS}
    seg_table(e61, e4m, inp, mc["v4B"], mc["v4B_v4BM"]).to_csv(out / "seg_mc_nL.csv", index=False)
    M = match(e61, cl61, e4m, cl4m, inp)
    M.to_csv(out / "clusters_matched.csv", index=False)
    tc = M[M.type1_changes | M.type2_changes].copy()
    tc["both_ge5"] = (tc.n_members_v61M >= 5) & (tc.n_members_v4BM >= 5)
    tc.to_csv(out / "type_changes.csv", index=False)
    named(root, ARMS).to_csv(out / "named_sequences.csv", index=False)
    S = shares(root, ARMS)
    S.to_csv(out / "shares_4arms.csv", index=False)
    wide(S).to_csv(out / "swarm_4arms_wide.csv", index=False)
    flag_patterns(root, ARMS).to_csv(out / "swarm_flag_patterns.csv", index=False)
    pd.DataFrame([dict(arm=arm, arm_label=ARM_LABEL[arm],
                       **{k: json.loads((root / "stageA" / arm / "run_meta.json").read_text())[k]
                          for k in ("threshold_log10_eta", "n_pool", "n_E0", "catalog_md5")}) for arm in ARMS]
                 ).to_csv(out / "thresholds.csv", index=False)
    ck = pd.read_csv(root / "stageB_labels_v4BM" / "checks.csv")
    ck = ck.pivot_table(index="seg", columns="check", values="share_swarm", aggfunc="first")
    ck.reindex([s for s in SEGS if s in ck.index]).to_csv(out / "checks_swarm_v4BM.csv")
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--", Path(__file__).name],
                                capture_output=True, text=True).stdout.strip())
    meta = dict(minimal=str(root), input_v4bm=a.input_v4bm, input_v4bm_md5=C.md5(a.input_v4bm),
                input_v61m=a.input_v61m, input_v61m_md5=C.md5(a.input_v61m), code_commit=sha, script_dirty=dirty,
                script_md5=C.md5(__file__), n_clusters_ge5=dict(v61M=int((cl61.n_members >= 5).sum()),
                                                                 v4BM=int((cl4m.n_members >= 5).sum())),
                n_mutual_pairs=int(M.match.eq("mutual best").sum()),
                n_type1_changes=int(M.type1_changes.sum()), n_type2_changes=int(M.type2_changes.sum()),
                n_either_changes=int((M.type1_changes | M.type2_changes).sum()),
                n_either_changes_both_ge5=int(tc.both_ge5.sum()),
                n_type1_changes_both_ge5=int((tc.both_ge5 & tc.type1_changes).sum()),
                n_type2_changes_both_ge5=int((tc.both_ge5 & tc.type2_changes).sum()),
                n_no_mutual_partner=dict(v61M=int((M.match.ne("mutual best") & M.cluster_v61M.notna()).sum()),
                                         v4BM=int((M.match.ne("mutual best") & M.cluster_v4BM.notna()).sum())),
                wall_s=time.time() - w0, written=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps({k: meta[k] for k in ("n_clusters_ge5", "n_mutual_pairs", "n_type1_changes", "n_type2_changes",
                                           "n_either_changes", "n_either_changes_both_ge5", "n_no_mutual_partner",
                                           "wall_s")}))


if __name__ == "__main__":
    main()
