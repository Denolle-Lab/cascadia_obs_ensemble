"""Characterization stage, step 6: per-segment family numbers on the shared detections, paired on raw_ID.

Study 20261207-v4b-downstream (plan EL-030; controls of EL-028). Label: exploratory (v4B), not gated. v4B is PRIVATE;
outputs go to characterize/compare on /wd1. No v4B number in this file.

Pairs: (main, v61) and (ctl_nonew, v61_shared). Common events: the same detection (bundle ID = v6.1 ID) in the event
set of both runs (each run's own Mc, flags, P1 and quality rule; see c2_characterize.load_run) and in the same S1
segment in both catalogs. Per segment: swarm share and mainshock-aftershock share in each catalog on the common
events, the 2 x 2 table swarm / not swarm, and a family-level paired bootstrap of the share difference (units: v6.1
families, and singles; 2000 resamples).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from c2_characterize import RUNS, SEGS, LABEL, load_run  # noqa: E402

C = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/characterize")
NB = 2000


def main():
    rows = []
    for new, ref in [("main", "v61"), ("ctl_nonew", "v61_shared"), ("ctl_noimp", "v61"), ("ctl_noimp_union", "v61")]:
        if not all((Path(RUNS[k]["dir"]) / f"families_zbz_{RUNS[k]['tag']}.csv").exists() for k in (new, ref)):
            continue
        a, _ = load_run(new)
        b, _ = load_run(ref)
        a = a[a.event_set][["ID", "seg", "cls", "family_id"]]
        b = b[b.event_set][["ID", "seg", "cls", "family_id"]]
        j = a.merge(b, on="ID", suffixes=("_v4B", "_v61"))
        j = j[j.seg_v4B.eq(j.seg_v61)]
        rng = np.random.default_rng(20261207)
        for s in SEGS + ["all S1 segments"]:
            g = j[j.seg_v4B.isin(SEGS)] if s == "all S1 segments" else j[j.seg_v4B.eq(s)]
            r = dict(pair=f"{new} vs {ref}", seg=s, n_common=len(g),
                     n_event_set_v4B=int((a.seg == s).sum()) if s in SEGS else int(a.seg.isin(SEGS).sum()),
                     n_event_set_v61=int((b.seg == s).sum()) if s in SEGS else int(b.seg.isin(SEGS).sum()))
            if len(g):
                sa = g.cls_v4B.fillna("background").eq("swarm").values
                sb = g.cls_v61.fillna("background").eq("swarm").values
                r.update(swarm_share_v4B=100 * sa.mean(), swarm_share_v61=100 * sb.mean(),
                         ma_share_v4B=100 * g.cls_v4B.eq("mainshock-aftershock").mean(),
                         ma_share_v61=100 * g.cls_v61.eq("mainshock-aftershock").mean(),
                         n_swarm_both=int((sa & sb).sum()), n_swarm_v4B_only=int((sa & ~sb).sum()),
                         n_swarm_v61_only=int((~sa & sb).sum()), n_swarm_neither=int((~sa & ~sb).sum()))
                fid = g.family_id_v61.fillna(-1).values
                unit = np.where(fid > 0, fid, -1 - np.arange(len(g)))
                _, inv = np.unique(unit, return_inverse=True)
                nn = np.bincount(inv).astype(float)
                xa, xb = np.bincount(inv, sa.astype(float)), np.bincount(inv, sb.astype(float))
                k = rng.integers(0, len(nn), (NB, len(nn)))
                d = 100 * (xa[k].sum(1) - xb[k].sum(1)) / nn[k].sum(1)
                r.update(d_swarm_share=r["swarm_share_v4B"] - r["swarm_share_v61"],
                         d_lo=np.percentile(d, 2.5), d_hi=np.percentile(d, 97.5), n_units=len(nn))
            rows.append(r)
    T = pd.DataFrame(rows)
    T.insert(0, "label", LABEL)
    T.to_csv(C / "compare/swarm_share_paired_common_events_v4B_vs_v61.csv", index=False, float_format="%.3f")
    print(T.round(2).to_string())


if __name__ == "__main__":
    main()
