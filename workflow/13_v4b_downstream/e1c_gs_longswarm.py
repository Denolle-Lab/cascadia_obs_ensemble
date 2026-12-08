"""Interpretation stage (E1, post hoc): does the clustering keep the months-long Morton et al. (2023) swarm off Cape
Mendocino (P-SEQ-68: no defining mainshock, 2014-07-11 to beyond 2015-10-07) as one family?

Selection as CK-SEQ-GS-b (declared_rules.md section 3): earthquakes within 10 km of 40.60 N, 124.05 W,
2014-07-11 to 2015-09-01 UTC, any segment, all magnitudes. Reports the share of these events that are background
(no family), the number of families they fall in, the longest family duration and the type of the families that
hold most events. Labelled post hoc (decided after the CK-SEQ-GS-b numbers were seen).

Study 20261207-v4b-downstream, plan EL-036; exploratory (v4B), not gated; PRIVATE outputs. No v4B-derived number in
this file. Writes interpret/tables/gs_morton_swarm_families.csv.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_characterize as C2  # noqa: E402

LAT, LON, R_KM = 40.60, -124.05, 10.0
T0, T1 = pd.Timestamp("2014-07-11", tz="UTC"), pd.Timestamp("2015-09-01", tz="UTC")


def hav(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def main():
    rows = []
    for run in ("v61", "main", "ctl_noimp", "ctl_nonew"):
        e, fam = C2.load_run(run)
        s = e[e.is_eq & (e.t >= T0) & (e.t < T1) & (hav(e.lat.values, e.lon.values, LAT, LON) <= R_KM)]
        fid = s.family_id.where(s.family_id > 0)
        fams = fam[fam.family_id.isin(fid.dropna().unique())].copy()
        cnt = fid.value_counts()
        fams["n_in_selection"] = fams.family_id.map(cnt)
        top = fams.sort_values("n_in_selection", ascending=False).head(3)
        rows.append(dict(label=C2.LABEL + "; post hoc", run=run, n_events=len(s),
                         share_background=round(float(fid.isna().mean()), 3) if len(s) else np.nan,
                         n_families=len(fams),
                         longest_family_days=round(float(fams.duration_days.max()), 1) if len(fams) else np.nan,
                         families_longer_than_90_days=int((fams.duration_days > 90).sum()),
                         top3_families="; ".join(f"{r.type} start {str(r.start)[:10]} {f'{r.duration_days:.1f}'} d "
                                                 f"({int(r.n_in_selection)} of the selection)"
                                                 for r in top.itertuples())))
    out = pd.DataFrame(rows)
    out.to_csv(C2.STUDY / "interpret/tables/gs_morton_swarm_families.csv", index=False)
    print(out.drop(columns="label").to_string(index=False))


if __name__ == "__main__":
    main()
