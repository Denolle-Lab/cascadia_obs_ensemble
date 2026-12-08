"""Interpretation stage (E4, plausibility of magnitudes): match the public ComCat events within 100 km of Axial in
April-May 2015 (interpret/plausibility/axial_2015_comcat.csv, written by e1_lit_checks.py) to the v4B and v6.1 rows
of the same detection (origin time within 10 s, epicentre within 50 km), and list the largest AX-segment magnitudes
of 2015-04-24 in v4B with their v6.1 value and whether ComCat has an event within 10 s.

Study 20261207-v4b-downstream, plan EL-036; exploratory (v4B), not gated; PRIVATE outputs (interpret/ on /wd1).
No v4B-derived number in this file. Writes interpret/plausibility/axial_2015_matches.csv and
interpret/plausibility/axial_2015_largest_v4B.csv.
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

P = C2.STUDY / "interpret/plausibility"
DT_S, DX_KM, N_TOP = 10.0, 50.0, 15


def hav(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def main():
    cc = pd.read_csv(P / "axial_2015_comcat.csv")
    cc["t"] = pd.to_datetime(cc.time, utc=True)
    b = pd.read_csv(C2.RUNS["main"]["cat"], usecols=["ID", "time", "lat", "lon", "seg", "M", "M_v61", "source"],
                    low_memory=False)
    b["t"] = pd.to_datetime(b.time, utc=True, format="ISO8601")
    w = b[(b.t >= "2015-04-01") & (b.t < "2015-06-01")]
    rows = []
    for _, r in cc.iterrows():
        dt = (w.t - r.t).dt.total_seconds().abs()
        d = hav(w.lat.values, w.lon.values, r.latitude, r.longitude)
        m = w[(dt <= DT_S).values & (d <= DX_KM)]
        if len(m):
            x = m.loc[(m.t - r.t).dt.total_seconds().abs().idxmin()]
            rows.append(dict(comcat_time=r.time, comcat_mag=r.mag, comcat_magType=r.magType, ID=x.ID, seg=x.seg,
                             dt_s=round((x.t - r.t).total_seconds(), 2), M_v4B=round(x.M, 2),
                             M_v61=round(x.M_v61, 2) if pd.notna(x.M_v61) else np.nan,
                             v4B_minus_comcat=round(x.M - r.mag, 2),
                             v61_minus_comcat=round(x.M_v61 - r.mag, 2) if pd.notna(x.M_v61) else np.nan))
        else:
            rows.append(dict(comcat_time=r.time, comcat_mag=r.mag, comcat_magType=r.magType, ID=np.nan))
    out = pd.DataFrame(rows)
    out.insert(0, "label", C2.LABEL)
    out.to_csv(P / "axial_2015_matches.csv", index=False)
    print(out.drop(columns="label").to_string(index=False))
    day = w[(w.seg == "AX") & (w.t >= "2015-04-24") & (w.t < "2015-04-25") & w.M.notna()]
    top = day.sort_values("M", ascending=False).head(N_TOP).copy()
    top["comcat_within_10s"] = [bool(((cc.t - t).dt.total_seconds().abs() <= DT_S).any()) for t in top.t]
    top = top[["ID", "time", "M", "M_v61", "source", "comcat_within_10s"]].round(2)
    top.insert(0, "label", C2.LABEL)
    top.to_csv(P / "axial_2015_largest_v4B.csv", index=False)
    print(top.drop(columns="label").to_string(index=False))
    print("AX events on 2015-04-24 with v4B M >= 5.0:", int((day.M >= 5.0).sum()),
          "; with ComCat within 10 s:", int(top[top.M >= 5.0].comcat_within_10s.sum()))


if __name__ == "__main__":
    main()
