"""Counts for the power section of the draft rules (D-B119 study 2): events per catalog, segment and window above
candidate magnitude thresholds, and the ML-Mw overlap available for calibration at Axial (2015). Counts only.
Run with python -I."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import ridge_common as R
import ridge_external as X

T = R.OUT / "tables"
W1 = (pd.Timestamp("2016-07-01"), pd.Timestamp("2022-01-01"))
W1a = (pd.Timestamp("2016-07-01"), pd.Timestamp("2019-04-01"))
W1b = (pd.Timestamp("2019-04-01"), pd.Timestamp("2022-01-01"))
W2 = (pd.Timestamp("2014-11-01"), pd.Timestamp("2015-10-01"))
rows = []


def add(name, seg, d, win, wlab):
    g = d[(d.t >= win[0]) & (d.t < win[1])]
    r = dict(catalog=name, segment=seg, window=wlab, n=len(g))
    for m in (0.0, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.15):
        r[f"n_M_ge_{m}"] = int((g.mag >= m).sum())
    rows.append(r)


for name in ("axial_mldd", "krauss2023_v2", "krauss2025_kemf"):
    d = X.READERS[name]()
    if name == "krauss2025_kemf":
        seg = "ENDV(single station)"
        for wl, w in (("W1", W1), ("W1a", W1a), ("W1b", W1b), ("W2", W2)):
            add(name, seg, d, w, wl)
        continue
    dd, _ = R.dist_to_axis(d.lon.values, d.lat.values)
    d["aseg"] = R.along_segment(d.lon.values, d.lat.values, dd)
    for seg in ("AXIAL", "ENDV"):
        g = d[d.aseg == seg]
        if len(g):
            for wl, w in (("W1", W1), ("W1a", W1a), ("W1b", W1b), ("W2", W2)):
                add(name, seg, g, w, wl)
c = pd.read_parquet(R.WORK / "coverage" / "v61_aseg.parquet")
c = c[c.event_flag.isna() & c.review_P1.ne(True)].rename(columns={"M": "mag"})
for seg in R.SEG_CODES:
    g = c[c.aseg == seg]
    for wl, w in (("W2", W2), ("CI 2012-08..2015-09", (pd.Timestamp("2012-08-01"), pd.Timestamp("2015-10-01")))):
        add("v6.1", seg, g, w, wl)
P = pd.DataFrame(rows)
P.to_csv(T / "power_counts.csv", index=False)
print(P.to_string())
# ML (LDEO MLDD) vs Mw (Wilcock 2016) overlap in 2015: matching by time only (+-2 s), counts of candidate pairs
a = X.axial_mldd()
w = X.wilcock2016_dd8()
a = a[(a.t >= "2015-01-22") & (a.t < "2015-12-01")].sort_values("t")
w = w.sort_values("t")
ta = a.t.values.astype("datetime64[ms]").astype(np.int64) / 1e3
tw = w.t.values.astype("datetime64[ms]").astype(np.int64) / 1e3
j = np.searchsorted(tw, ta)
j0 = np.clip(j - 1, 0, len(tw) - 1)
j1 = np.clip(j, 0, len(tw) - 1)
dt = np.minimum(np.abs(tw[j0] - ta), np.abs(tw[j1] - ta))
n2 = int((dt <= 2.0).sum())
pd.DataFrame([dict(mldd_2015=len(a), wilcock_dd8=len(w), mldd_with_wilcock_within_2s=n2)]).to_csv(
    T / "power_calibration_overlap.csv", index=False)
print("calibration overlap (time-only, 2 s):", n2)
