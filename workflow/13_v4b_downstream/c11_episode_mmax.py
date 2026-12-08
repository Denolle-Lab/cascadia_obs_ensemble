"""Characterization v4B: the largest event of the top-3 episodes per segment, in v4B M, v6.1 M and ComCat.

A family's time and space extent depends on its largest magnitude (eta = t r^df 10^(-b m)), so a
wrong Mmax can grow or merge an episode. For the largest event of each top-3 episode per segment
(main run and v6.1) this lists v4B M, v6.1 M, ComCat magnitude and class (c1 matching rule).
Exploratory (v4B), not gated. Outputs in characterize/compare/. No numbers in this file.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c1_magnitudes import comcat_matches  # noqa: E402

C = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/characterize")
LABEL = "exploratory (v4B), not gated"
V61Z = Path("/wd1/mdenolle_data/catalog_v6/v6.1_analysis/clusters/events_zbz_v61.csv.gz")


def main():
    ep = pd.read_csv(C / "compare/seg_largest_episodes_v4B_vs_v61.csv")
    ep = ep[ep.run.isin(["main", "v61"]) & (ep["rank"] <= 3)]
    b = pd.read_csv(C / "inputs/v4B_bundle_main.csv", usecols=["ID", "M", "M_v61", "source"], low_memory=False)
    cc = comcat_matches()
    ev = {"main": pd.read_csv(C / "zbz/main/events_zbz_v4B.csv.gz", usecols=["event_id", "family_id", "M", "time"]),
          "v61": pd.read_csv(V61Z, usecols=["event_id", "family_id", "M", "time"])}
    rows = []
    for _, x in ep.iterrows():
        e = ev[x.run]
        f = e[e.family_id == x.family_id]
        if not len(f):
            rows.append(dict(run=x.run, seg=x.seg, rank=x["rank"], family_id=x.family_id, note="error (no members)"))
            continue
        i = f.M.idxmax()
        eid = int(f.event_id[i])
        bb = b[b.ID == eid]
        c = cc[cc.ID == eid]
        rows.append(dict(label=LABEL, run=x.run, seg=x.seg, rank=int(x["rank"]), family_id=int(x.family_id),
                         type=x.type, n_all=int(x.n_all), duration_all_days=x.duration_all_days,
                         extent_km=x.extent_km, mmax_event_id=eid, mmax_time=str(f.time[i])[:19],
                         M_in_run=float(f.M[i]),
                         M_v4B=float(bb.M.iloc[0]) if len(bb) else np.nan,
                         M_v61=float(bb.M_v61.iloc[0]) if len(bb) else np.nan,
                         source=bb.source.iloc[0] if len(bb) else "v6.1 event without v4B row",
                         comcat_mag=";".join(f"{v:.2f}" for v in c.comcat_mag) if len(c) else "",
                         comcat_class=";".join(c.comcat_class) if len(c) else "no match"))
    out = pd.DataFrame(rows)
    out.to_csv(C / "compare/largest_episode_mmax_check_v4B_vs_v61.csv", index=False, float_format="%.3f")
    print(out.drop(columns=["label"]).to_string())
    # large events: v4B M >= 5.5 or v6.1 M >= 5.5, with ComCat where matched, and the v4B family they sit in
    e = ev["main"]
    big = b[(b.M >= 5.5) | (b.M_v61 >= 5.5)].merge(e[["event_id", "family_id", "time"]], left_on="ID",
                                                    right_on="event_id", how="left")
    cw = cc[cc.comcat_class.isin(["ComCat Mw", "ComCat tensor Mw"])].groupby("ID").comcat_mag.median()
    big["comcat_Mw_median"] = big.ID.map(cw)
    big["v4B_minus_comcat_Mw"] = big.M - big.comcat_Mw_median
    big["v61_minus_comcat_Mw"] = big.M_v61 - big.comcat_Mw_median
    big.insert(0, "label", LABEL)
    big.sort_values("time").to_csv(C / "checks/large_magnitudes_v4B_v61_comcat.csv", index=False, float_format="%.3f")
    print(big.drop(columns=["label"]).sort_values("time").to_string())


if __name__ == "__main__":
    main()
