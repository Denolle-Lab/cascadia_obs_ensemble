"""Interpretation stage (E8, post hoc): MSH swarm share without the quarry-candidate families of the day-level screen
(EL-035, compare/quarry_screen_families_v4B_vs_v61.csv, column posthoc_excess_BH05_days), for v6.1 and the v4B runs,
in the run's own magnitudes and, for v4B main, with v6.1 magnitudes (variant v61M is not recomputed here: the share
is taken on the main clustering with the flagged families' members removed from the event set).

Study 20261207-v4b-downstream, plan EL-036; exploratory (v4B), not gated; PRIVATE outputs. No v4B-derived number in
this file. Writes interpret/tables/msh_share_without_quarry_candidates.csv.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_characterize as C2  # noqa: E402


def main():
    q = pd.read_csv(C2.CMP / "quarry_screen_families_v4B_vs_v61.csv", low_memory=False)
    q = q[q.posthoc_excess_BH05_days.astype(str).str.lower().eq("true")]
    rows = []
    for run in ("v61", "main", "ctl_noimp", "ctl_nonew"):
        e, _ = C2.load_run(run)
        drop = set(q[q.run == run].family_id)
        g = e[e.event_set & (e.seg == "MSH")]
        k = g[~g.family_id.isin(drop)]
        rows.append(dict(label=C2.LABEL + "; post hoc", run=run, flagged_families=";".join(str(int(x)) for x in
                                                                                         sorted(drop)) or "none",
                         n_event_set=len(g), swarm_share_pct=round(100 * float((g.cls == "swarm").mean()), 2),
                         n_without_flagged=len(k),
                         swarm_share_without_flagged_pct=round(100 * float((k.cls == "swarm").mean()), 2)))
    out = pd.DataFrame(rows)
    out.to_csv(C2.STUDY / "interpret/tables/msh_share_without_quarry_candidates.csv", index=False)
    print(out.drop(columns="label").to_string(index=False))


if __name__ == "__main__":
    main()
