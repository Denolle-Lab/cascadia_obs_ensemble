#!/usr/bin/env python3
"""Blanco bends gate (D-B118): POST-HOC exploratory table, written after the real run (RULES.md section 17).

Why: the X9-only check (N1) gave Delta > 0 and the Z5-only control (C3) Delta < 0, and Z5 has no station within 25 km
of the GD and EBD bins. This table splits each zone's swarm share by OBS window. It does not change the verdict.
Writes data/paper_plan/ngeo_gates/blanco_bends/posthoc_zone_windows.csv and posthoc_ebd_x9_swarm_families.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ngeo_blanco_common as G  # noqa: E402


def main():
    e = G.event_window("v61", labels=True)
    lab = G.class_vector("primary")
    zone = G.zone_of_bin("primary")
    e["cls_bin"] = lab[e.bin.values]
    e["zone"] = np.where(lab[e.bin.values] == "N", "N (all)", zone[e.bin.values])
    rows = []
    for wn, w in (("X9 2012-09..2013-10", G.T_X9), ("Z5 2013-11..2015-09", G.T_Z5), ("both (primary)", G.T_OBS)):
        m = e.E0 & G.in_window(e, w)
        for z, g in e[m].groupby("zone"):
            rows.append(dict(window=wn, zone=z, events=len(g), swarm_events=int((g.cls == "swarm").sum()),
                             pooled_M1=100 * float((g.cls == "swarm").mean()),
                             swarm_families=int(g.loc[g.cls == "swarm", "family_id"].nunique())))
    T = pd.DataFrame(rows)
    T.to_csv(G.OUT / "posthoc_zone_windows.csv", index=False, float_format="%.2f")
    print(T.to_string())
    # swarm families of the EBD zone in the X9 year (start time, size, s range)
    m = e.E0 & G.in_window(e, G.T_X9) & (e.zone == "EBD") & (e.cls == "swarm")
    F = e[m].groupby("family_id").agg(events=("ID", "size"), start=("t", "min"), end=("t", "max"),
                                      s_min=("s", "min"), s_max=("s", "max")).reset_index()
    F.to_csv(G.OUT / "posthoc_ebd_x9_swarm_families.csv", index=False, float_format="%.2f")
    print(F.to_string())


if __name__ == "__main__":
    main()
