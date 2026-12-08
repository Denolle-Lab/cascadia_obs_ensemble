"""Characterization stage, step 7: per-segment family numbers at Mc + 0.3 (clustering variant mc+0.3; EXP-155).

Study 20261207-v4b-downstream (plan EL-030). Label: exploratory (v4B), not gated. v4B is PRIVATE; output goes to
characterize/compare on /wd1. No v4B number in this file. Runs: v6.1 and v4B main (the only runs with variants).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from c2_characterize import RUNS, SEGS, LABEL, load_run, tobool  # noqa: E402

C = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/characterize")


def main():
    rows = []
    for key in ["v61", "main"]:
        e, _ = load_run(key)
        d = Path(RUNS[key]["dir"]) / "variants"
        for v in ["mc+0.3", "v61M" if key == "main" else "storedM"]:
            z = pd.read_csv(d / f"events_{v}.csv.gz", usecols=["event_id", "in_analysis", "family_id", "family_type",
                                                               "linked"])
            f = pd.read_csv(d / f"families_{v}.csv")
            z["in_analysis"] = tobool(z.in_analysis)
            z["cls"] = np.where(z.family_id > 0, z.family_type.fillna(""),
                                np.where(tobool(z.linked), "linked_to_single", "background"))
            x = e.drop(columns=["in_analysis", "family_id", "cls", "event_set"]).merge(
                z.rename(columns={"event_id": "ID"})[["ID", "in_analysis", "family_id", "cls"]], on="ID", how="left")
            x["in_analysis"] = x.in_analysis.fillna(False).astype(bool)
            x["event_set"] = x.is_eq & x.quality & ~x.P1 & x.in_analysis
            f["seg"] = f.mainshock_id.map(x.set_index("ID").seg)
            for s in SEGS:
                g = x[x.event_set & x.seg.eq(s)]
                ff = f[f.seg == s]
                rows.append(dict(run=key, variant=v, seg=s, n_event_set=len(g),
                                 swarm_share_pct=100 * float(g.cls.eq("swarm").mean()) if len(g) else np.nan,
                                 n_MA=int((ff.type == "mainshock-aftershock").sum()),
                                 n_multiplet=int((ff.type == "multiplet").sum()), n_swarm=int((ff.type == "swarm").sum()),
                                 magnitude_scale=("v6.1 M" if (key == "v61" or v == "v61M") else "v4B M")))
    T = pd.DataFrame(rows)
    T.insert(0, "label", LABEL)
    T.to_csv(C / "compare/seg_families_mc03_and_magnitude_swap_v4B_vs_v61.csv", index=False, float_format="%.3f")
    print(T.pivot_table(index="seg", columns=["run", "variant"], values="swarm_share_pct").round(1).to_string())


if __name__ == "__main__":
    main()
