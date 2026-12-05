#!/usr/bin/env python3
"""S1 (D-B123): planning table under the revised rules (counts only; RULES 3.4).

For each segment: station epochs, recording-gap days, open time, Mc_s over epochs, events at Mc_s and at the uniform
Mc_C (open time only), isolated mainshocks (T2 rule) at Mc + 1.5 in both runs, median location error sigma, median
magnitude error, and the K8 interval start (largest v6.1 family inside W_s, from the inventory table already seen).
No test statistic is computed: no foreshock count, no ETAS fit, no sequence quantity.

Run: python s1_planning.py [--catalog CSV] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import s1_common as C
import s1_tests as TS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default="/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv")
    ap.add_argument("--out", default=str(C.INV))
    a = ap.parse_args()
    out = Path(a.out)
    E = C.load_events(a.catalog)
    T = C.mc_table(E)
    mcC = float(T.Mc_C.iloc[0])
    fam = pd.read_csv(C.INV / "largest_families.csv")
    fam["start"] = pd.to_datetime(fam.start, utc=True)
    rows = []
    for _, r in T.iterrows():
        s = r.seg
        ex, edges = C.epochs_and_gaps(s)
        T0, T1 = C.window(s)
        gap_days = sum(b - a for a, b in ex)
        row = dict(seg=s, role=r.role, n_epochs=len(edges) - 1, gap_days=round(gap_days, 1),
                   open_days=round(T1 - T0 - gap_days, 1), Mc_s=r.Mc_s, n_ge_Mcs=r.n_ge_Mcs,
                   testable_Mcs=r.testable_Mcs, Mc_C=mcC, n_ge_McC=r.n_ge_McC, testable_McC=r.testable_McC)
        for lab, mc in (("Mcs", r.Mc_s), ("McC", mcC)):
            if np.isfinite(mc):
                sg = C.make_seg(E, s, mc)
                row[f"n_ms_iso_{lab}"] = len(TS.mainshocks(sg))
                row[f"sigma_loc_med_{lab}"] = round(float(np.median(sg.herr[sg.is_target])), 2) if sg.n_target else np.nan
                row[f"sigma_m_{lab}"] = round(sg.sigma_m, 3)
        g = fam[(fam.seg == s) & (fam.start >= C.EPOCH + pd.Timedelta(days=T0)) &
                (fam.start < C.EPOCH + pd.Timedelta(days=T1))].sort_values("n", ascending=False)
        row["k8_start"] = str(g.start.iloc[0].date()) if len(g) else ""
        row["k8_family_n"] = int(g.n.iloc[0]) if len(g) else 0
        rows.append(row)
    P = pd.DataFrame(rows)
    P.to_csv(out / "planning_table.csv", index=False)
    (out / "planning_meta.json").write_text(json.dumps(dict(catalog=a.catalog, md5=C.md5(a.catalog), Mc_C=mcC,
                                                            note="counts only; RULES 3.4"), indent=1))
    pd.set_option("display.width", 250)
    print(P.to_string(index=False))


if __name__ == "__main__":
    main()
