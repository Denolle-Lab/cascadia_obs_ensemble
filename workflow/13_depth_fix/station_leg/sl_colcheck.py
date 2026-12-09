#!/usr/bin/env python
"""F2a stage 1: check the station-column copy (v052_model point values, used by sl_common) against VW2-A's validated
column route (va_fwd.ref_column: the production rock rule built by b4_time_grids.build_field at 0.0025 km, 112 of 112
production cells reproduced; imported read-only from the study folder at run time).

For each station: the column from the merged seafloor down (no hanging, sf = merged surface in both), flattened;
vertical times and tau(p) at p = 0.15 and 0.25 s/km from the seafloor to 0.5, 1, 2, 5, 10 and 30 km below it, and
exact first arrivals (vb_exact on both layerings) from sources 1, 5 and 15 km below the seafloor to a receiver on the
seafloor at 0, 10, 50 and 120 km. Writes <out>/colcheck.csv.
Usage: python sl_colcheck.py --out <study>/F/F2a/checks/columns [--stations ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl_common as C  # noqa: E402

N = C.N
VA = C.STUDY / "W/W2/verify_A/scripts"


def mine(st, zmax=60.0):
    zb = C.boundaries(st.sf_m, zmax, marks=[st.z_bm])
    zm = 0.5 * (zb[:-1] + zb[1:])
    vp, vs = C.model_v(np.full(zm.shape, st.sx), np.full(zm.shape, st.sy), zm, sf=st.sf_m)
    return {"P": C.flatten_layers(zb, vp), "S": C.flatten_layers(zb, vs)}


def theirs(st, od):
    """VW2-A's column in a separate interpreter (its production imports differ from v052_model's)."""
    import subprocess
    f = od / f"va_column_{st.name}.npz"
    code = (f"import sys, numpy as np; sys.path.insert(0, {str(VA)!r}); import va_fwd as F; "
            f"cols, surf = F.ref_column('0.5.2', dict(sx={st.sx!r}, sy={st.sy!r}), 0.0025); "
            "out = {}\nfor ph in 'PS':\n    t, v = F.exact_layers(cols[ph], surf); out[ph + '_tops'] = t; out[ph + '_v'] = v\n"
            f"np.savez({str(f)!r}, surf=surf, **out)")
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)
    d = np.load(f)
    return {ph: (d[ph + "_tops"], d[ph + "_v"]) for ph in "PS"}, -float(d["surf"])


def vtimes(tops, v, zf0, zf1, p):
    bot = np.r_[tops[1:], np.inf]
    h = np.clip(np.minimum(bot, zf1) - np.maximum(tops, zf0), 0, None)
    return float((h * np.sqrt(np.clip(1 / v ** 2 - p ** 2, 0, None))).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stations", default=",".join(C.TILE_OBS + ["OZB.CN"]))
    a = ap.parse_args()
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    vb = C.vb()
    rows = []
    for name in a.stations.split(","):
        st = C.station(name)
        m = mine(st)
        t, sf_va = theirs(st, od)
        zf_sf = float(N.flat(st.sf_m))
        for ph in "PS":
            for hb in (0.5, 1, 2, 5, 10, 30):
                zf1 = float(N.flat(st.sf_m + hb))
                for p in (0.0, 0.15, 0.25):
                    a1, a2 = vtimes(*m[ph], zf_sf, zf1, p), vtimes(*t[ph], zf_sf, zf1, p)
                    rows.append(dict(station=name, phase=ph, kind=f"tau_p{p:g}", h_bsf=hb, X=np.nan, mine=a1, va=a2,
                                     diff=a1 - a2))
            X = np.array([0.0, 10.0, 50.0, 120.0])
            for hb in (1.0, 5.0, 15.0):
                zs = float(N.flat(st.sf_m + hb + 0.0013))
                e1 = vb.first_arrival(*m[ph], zs, zf_sf, X)
                e2 = vb.first_arrival(t[ph][0], t[ph][1], zs, float(t[ph][0][0]), X)
                for i in range(X.size):
                    rows.append(dict(station=name, phase=ph, kind="first_arrival", h_bsf=hb, X=X[i], mine=e1[i],
                                     va=e2[i], diff=e1[i] - e2[i]))
        rows.append(dict(station=name, phase="-", kind="seafloor_km", h_bsf=np.nan, X=np.nan, mine=st.sf_m, va=sf_va,
                         diff=st.sf_m - sf_va))
        print(name, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(od / "colcheck.csv", index=False, float_format="%.6f")
    s = df[df.kind != "seafloor_km"].groupby(["station", "phase", "kind"])["diff"].agg(lambda x: float(np.abs(x).max()))
    print(s.unstack().round(4).to_string())
    print(df[df.kind == "seafloor_km"].to_string(index=False))


if __name__ == "__main__":
    main()
