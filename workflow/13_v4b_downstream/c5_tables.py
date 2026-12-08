"""Characterization stage, step 5: every v6.1 clustering and Mc table beside its v4B counterparts (main and controls),
family stability by size (EXP-154) and the shared-detection family pairing (ctl_nonew against v61_shared).

Study 20261207-v4b-downstream (plan EL-030). Label: exploratory (v4B), not gated. v4B is PRIVATE; outputs go to
characterize/compare on /wd1. No v4B number in this file. Depth columns are descriptive and labelled 'not gated'.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "06_analysis"))
from c2_characterize import RUNS, LABEL  # noqa: E402
import v51_clusters_zbz as Z  # noqa: E402

C = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/characterize")
CMP = C / "compare"
MC = {"v61": Path("/wd1/mdenolle_data/magnitude_converged/mc_maps_v61"), "main": C / "mc_maps/main"}
TABLES = ["regions_zbz", "thresholds_zbz", "completeness_b_df", "completeness_by_year", "sensitivity_zbz",
          "null_test_summary", "null_test", "shuffle_test", "validation_sequences", "setting_stats",
          "depth_swarm_vs_ma_families", "volcano_local_zbz", "volcano_families", "tierD_by_region", "mc_edge_check",
          "review_sets_in_clusters", "review_P1_families"]
SIZE_BINS = [(2, 4), (5, 9), (10, 19), (20, 49), (50, 10 ** 9)]


def runs_present():
    return [k for k, R in RUNS.items() if (Path(R["dir"]) / f"families_zbz_{R['tag']}.csv").exists()]


def stack(name, keys):
    parts = []
    for k in keys:
        f = Path(RUNS[k]["dir"]) / f"{name}.csv"
        if f.exists():
            t = pd.read_csv(f, low_memory=False)
            t.insert(0, "run", k)
            t.insert(1, "magnitude_scale", RUNS[k]["scale"])
            parts.append(t)
    if not parts:
        return None
    t = pd.concat(parts, ignore_index=True)
    if "label" in t.columns:          # some code tables carry their own label column: keep it under another name
        t = t.rename(columns={"label": "label_in_source_table"})
    t.insert(0, "label", LABEL + ("; depth columns not gated (EL-001..EL-009), descriptive only"
                                  if "depth" in name else ""))
    return t


def stability(status: pd.DataFrame, ref: str, new: str) -> pd.DataFrame:
    rows = []
    for lo, hi in SIZE_BINS:
        for typ in ["all", "mainshock-aftershock", "swarm", "multiplet"]:
            g = status[(status.n4_all >= lo) & (status.n4_all <= hi)]
            if typ != "all":
                g = g[g.type == typ]
            vc = g.status.value_counts()
            n = len(g)
            rows.append(dict(reference=ref, new=new, size_n_all=f"{lo}-{hi if hi < 10 ** 9 else 'max'}", type=typ,
                             n_ref_families=n, **{f"n_{s}": int(vc.get(s, 0)) for s in
                                                  ["kept", "grown", "merged", "split", "changed", "dissolved"]},
                             pct_kept_or_grown=round(100 * (vc.get("kept", 0) + vc.get("grown", 0)) / n, 1) if n else np.nan,
                             same_type_pct=round(100 * (g[f"type_{new}_main"] == g.type).mean(), 1)
                             if n and f"type_{new}_main" in g else np.nan))
    t = pd.DataFrame(rows)
    t["stable_by_rule8"] = t.pct_kept_or_grown >= 80
    return t


def main():
    keys = runs_present()
    print("runs:", keys)
    for name in TABLES:
        t = stack(name, keys)
        if t is not None:
            t.to_csv(CMP / f"{name}_v4B_vs_v61.csv", index=False)
    # Mc maps (v6.1 map and v4B main map; each in its own magnitude scale)
    for name in ["mc_regional", "mc_nodes_by_region"]:
        parts = []
        for k, d in MC.items():
            t = pd.read_csv(d / f"{name}.csv")
            t.insert(0, "run", k)
            t.insert(1, "magnitude_scale", RUNS[k]["scale"])
            parts.append(t)
        t = pd.concat(parts, ignore_index=True)
        t.insert(0, "label", LABEL)
        t.to_csv(CMP / f"{name}_v4B_vs_v61.csv", index=False)
    # family stability by size: v6.1 families in each v4B run (status file written by step compare of the run)
    st = []
    for k in keys:
        f = Path(RUNS[k]["dir"]) / "v61_families_status.csv"
        if RUNS[k]["kind"] == "v4B" and f.exists():
            st.append(stability(pd.read_csv(f), "v61", "v4B").assign(run=k))
    # shared-detection pairing: ctl_nonew (v4B shared) against v61_shared (v6.1 shared)
    if {"ctl_nonew", "v61_shared"} <= set(keys):
        ea = pd.read_csv(Path(RUNS["v61_shared"]["dir"]) / "events_zbz_v61.csv.gz", usecols=["event_id", "family_id"])
        eb = pd.read_csv(Path(RUNS["ctl_nonew"]["dir"]) / "events_zbz_v4B.csv.gz", usecols=["event_id", "family_id"])
        fa = pd.read_csv(Path(RUNS["v61_shared"]["dir"]) / "families_zbz_v61.csv")
        fb = pd.read_csv(Path(RUNS["ctl_nonew"]["dir"]) / "families_zbz_v4B.csv")
        m4 = ea[ea.family_id > 0].rename(columns={"family_id": "f4"})
        m5 = eb[eb.family_id > 0].rename(columns={"family_id": "f5"})
        ov, r4, r5 = Z.match_families(m4, m5, fa, fb, ref="v61", new="v4B")
        r4 = r4.merge(fa[["family_id", "region", "type", "n", "Mmax", "start"]].rename(columns={"family_id": "f4"}),
                      on="f4", how="left")
        r4["type_v4B_main"] = r4.f5_main.map(fb.set_index("family_id").type)
        r4.insert(0, "label", LABEL)
        r4.to_csv(CMP / "families_status_shared_v61shared_vs_v4Bnonew.csv", index=False, float_format="%.3f")
        st.append(stability(r4, "v61_shared", "v4B").assign(run="ctl_nonew vs v61_shared"))
    if st:
        t = pd.concat(st, ignore_index=True)
        t.insert(0, "label", LABEL)
        t.to_csv(CMP / "family_stability_by_size_v4B_vs_v61.csv", index=False)
    # headline per region box, side by side
    R = pd.read_csv(CMP / "regions_zbz_v4B_vs_v61.csv")
    cols = ["n_analysis", "Mc", "b", "pct_background", "pct_MA", "pct_swarm", "pct_multiplet", "n_families", "n_MA",
            "n_multiplet", "n_swarm", "ashman_D"]
    W = R.pivot_table(index="region", columns="run", values=cols, aggfunc="first")
    W.columns = [f"{a}__{b}" for a, b in W.columns]
    W = W.reindex(Z.REG_ORDER).reset_index()
    W.insert(0, "label", LABEL + "; Mc and b in each run's own magnitude scale")
    W.to_csv(CMP / "regions_zbz_wide_v4B_vs_v61.csv", index=False)
    # family counts by type, all regions
    tot = R.groupby("run")[["n_families", "n_MA", "n_multiplet", "n_swarm", "n_analysis"]].sum().reset_index()
    tot.insert(0, "label", LABEL)
    tot.to_csv(CMP / "family_counts_total_v4B_vs_v61.csv", index=False)
    print(tot.to_string())


if __name__ == "__main__":
    main()
