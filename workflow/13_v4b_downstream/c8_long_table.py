"""Characterization v4B: one long per-segment table (seg, run, metric, value, lo, hi, units, scale, n, Mc).

Reads the compare/ tables written by c2, c3 and c6 and stacks them in one format that the
seismicity checks and the report can read. Writes no new statistic.
Exploratory (v4B), not gated. Outputs stay in characterize/compare/. No numbers in this file.
"""
from pathlib import Path

import numpy as np
import pandas as pd

C = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/characterize")
CMP = C / "compare"
LABEL = "exploratory (v4B), not gated"


def rows_from(t, run_col, metric, val, lo=None, hi=None, interval="", units="", n=None, mc=None, scale_col=None,
              scale=None):
    out = []
    for _, x in t.iterrows():
        out.append(dict(label=LABEL, seg=x.seg if "seg" in x else x.unit_id, run=x[run_col], metric=metric,
                        value=x[val], lo=x[lo] if lo else np.nan, hi=x[hi] if hi else np.nan, interval=interval,
                        units=units, magnitude_scale=x[scale_col] if scale_col else scale,
                        n=x[n] if n else np.nan, Mc=x[mc] if mc else np.nan))
    return out


def main():
    rows = []
    mb = pd.read_csv(CMP / "seg_mc_b_v4B_vs_v61.csv")
    mb["b_lo"], mb["b_hi"] = mb.b_at_Mc - 2 * mb.b_err_ShiBolt, mb.b_at_Mc + 2 * mb.b_err_ShiBolt
    mb["b3_lo"], mb["b3_hi"] = mb.b_at_Mc03 - 2 * mb.b_err_Mc03, mb.b_at_Mc03 + 2 * mb.b_err_Mc03
    mb["Mc03"] = mb.Mc_rule + 0.3
    S = "magnitude_scale"
    rows += rows_from(mb, "run", "n_event_set_with_M", "n_M", units="events", scale_col=S)
    rows += rows_from(mb, "run", "Mc_rule_MAXC+0.2_max_year", "Mc_rule", units="M (catalog's own scale)", n="n_M",
                      scale_col=S)
    for m in ["mc_maxc_binned", "mc_mbs_binned", "mc_gft90_binned", "mc_gft95_binned", "mc_best_binned"]:
        rows += rows_from(mb, "run", m, m, units="M (catalog's own scale)", n="n_M", scale_col=S)
    rows += rows_from(mb, "run", "b_AkiUtsu_at_Mc_rule", "b_at_Mc", "b_lo", "b_hi", "+-2 sigma Shi-Bolt",
                      "dimensionless", "n_above_Mc", "Mc_rule", S)
    rows += rows_from(mb, "run", "b_AkiUtsu_at_Mc_rule+0.3", "b_at_Mc03", "b3_lo", "b3_hi", "+-2 sigma Shi-Bolt",
                      "dimensionless", "n_above_Mc03", "Mc03", S)
    fa = pd.read_csv(CMP / "seg_families_v4B_vs_v61.csv")
    rows += rows_from(fa, "run", "swarm_share_Q1", "swarm_share_pct", "swarm_share_lo", "swarm_share_hi",
                      "95% family bootstrap", "% of event-set events", "n_event_set", scale_col=S)
    for m, u in [("ma_share_pct", "% of event-set events"), ("multiplet_share_pct", "% of event-set events"),
                 ("n_families", "families"), ("n_swarm", "families"), ("n_MA", "families"),
                 ("n_swarm_nall_ge20", "families"), ("n_swarm_resolvable", "families"),
                 ("n_swarm_migrating", "families")]:
        rows += rows_from(fa, "run", m, m, units=u, n="n_event_set", scale_col=S)
    if (CMP / "b_paired_bootstrap_v4B_vs_v61.csv").exists():
        bp = pd.read_csv(CMP / "b_paired_bootstrap_v4B_vs_v61.csv")
        bp = bp[bp.unit == "seg"].copy()
        bp["seg"] = bp.unit_id
        bp["run"] = "paired_common:" + bp.set.astype(str)
        bp["lo"] = bp[["dB_lo_ev", "dB_lo_blk"]].min(axis=1)
        bp["hi"] = bp[["dB_hi_ev", "dB_hi_blk"]].max(axis=1)
        bp["rlo"] = bp[["ratio_lo_ev", "ratio_lo_blk"]].min(axis=1)
        bp["rhi"] = bp[["ratio_hi_ev", "ratio_hi_blk"]].max(axis=1)
        rows += rows_from(bp, "run", "delta_b_v4B_minus_v61_common_events", "dB", "lo", "hi",
                          "95% wider of event and month-block bootstrap", "dimensionless (scales differ)",
                          "n_above_both", scale_col="scales")
        rows += rows_from(bp, "run", "b_ratio_v4B_over_v61_common_events", "ratio", "rlo", "rhi",
                          "95% wider of event and month-block bootstrap", "ratio (scales differ)", "n_above_both",
                          scale_col="scales")
        rows += rows_from(bp, "run", "b_ratio_explained_by_scale_slope", "b_ratio_scale_lo", "b_ratio_scale_lo",
                          "b_ratio_scale_hi", "forward and reverse slope of bin medians", "ratio", "n_common",
                          scale_col="scales")
    if (CMP / "swarm_share_paired_common_events_v4B_vs_v61.csv").exists():
        sp = pd.read_csv(CMP / "swarm_share_paired_common_events_v4B_vs_v61.csv")
        sp["run"] = "paired_common:" + sp.pair.astype(str)
        rows += rows_from(sp, "run", "d_swarm_share_v4B_minus_v61_common_events", "d_swarm_share", "d_lo", "d_hi",
                          "95% family bootstrap", "percentage points", "n_common",
                          scale="each catalog's own M for its own clustering")
    out = pd.DataFrame(rows)
    out.to_csv(CMP / "seg_long_table_v4B_vs_v61.csv", index=False, float_format="%.4f")
    print(len(out), "rows ->", CMP / "seg_long_table_v4B_vs_v61.csv")


if __name__ == "__main__":
    main()
