#!/usr/bin/env python3
"""S1 (D-B123): a fake catalog file in the v6.1 column layout, for a dry run of s1_run.py without real data.

Times, magnitudes and along-strike positions come from s1_synth.generate (scenario S0 in cold and out-group
segments, S1 bursts in hot and known segments). Each synthetic event takes the epicentre of the real event of the same
segment at the same rank along the segment's principal axis, so that segment assignment and station distances behave
and synthetic clustering is kept; nothing else of the real catalog is used (no time, magnitude or clustering). The
output is not a catalog of anything: it only exercises the runner.
Run: python s1_fake_catalog.py --out FILE.csv [--hot-forced 0.2] [--seed 7]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import s1_common as C
import s1_synth as SY

# events expected at or above the synthetic Mc per segment (the fake Mc is about 2.3 after the Mc estimator)
SIZES = {"AX": 900, "GR": 700, "BL": 2000, "JR": 300, "MSH": 500, "GP": 700, "MFZ": 600, "MTJ": 800, "GS": 600,
         "EXP": 500}
MC_FAKE = 2.2


def anchors(real, seg):
    """Real epicentres of the segment sorted along its principal axis (positions, depths and region labels only)."""
    g = real[real.seg == seg]
    lon0, lat0 = float(g.lon.median()), float(g.lat.median())
    x, y = C.project(g.lon.values, g.lat.values, lon0, lat0)
    w, v = np.linalg.eigh(np.cov(np.c_[x, y].T))
    o = np.argsort(np.c_[x, y] @ v[:, np.argmax(w)])
    return g.lat.values[o], g.lon.values[o], g.depth.values[o], g.region.values[o]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hot-forced", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    real = pd.read_csv("/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv",
                       usecols=["lat", "lon", "depth", "region", "loc_source"], low_memory=False)
    real = real[real.loc_source.ne("none")].reset_index(drop=True)
    real = C.PB.assign_segments(real)
    pool = SY.gr_pool(np.random.default_rng(a.seed + 1), mc=SY.MC - 0.5)
    rows = []
    eid = 0
    for seg, n in SIZES.items():
        T0, T1 = C.window(seg)
        forced = a.hot_forced if C.role(seg) in ("hot", "known") else 0.0
        cfg = dict(scen="S1" if forced > 0 else "S0", N=n, n_br=0.45, f=forced, h=1.0, variant="base")
        s, info = SY.generate(cfg, rng, pool)
        alat, alon, adep, areg = anchors(real, seg)
        # synthetic along-strike position -> the real epicentre at the same rank along the segment, plus the
        # synthetic across-strike offset scaled down to 1/5 (stays inside the segment's band)
        k = np.clip(np.round(s.x / SY.L_SEG * (len(alat) - 1)), 0, len(alat) - 1).astype(int)
        lat = alat[k] + 0.2 * s.y / C.PB.KM
        lon = alon[k] + 0.2 * rng.standard_normal(len(k)) / (C.PB.KM * np.cos(np.radians(alat[k])))
        dep, reg = adep[k], areg[k]
        scale = (T1 - T0) / SY.T_WIN
        tday = np.where(s.t >= 0, T0 + s.t * scale, T0 + s.t)
        M = s.M - SY.MC + MC_FAKE
        for k in range(len(s.t)):
            rows.append(dict(ID=f"fake{eid:07d}",
                             time=(C.EPOCH + pd.Timedelta(days=float(tday[k]))).strftime("%Y-%m-%dT%H:%M:%S.%f"),
                             lat=lat[k], lon=lon[k], depth=dep[k], loc_source="nll3d", tier="B", region=reg[k],
                             h_max=1.6, h_min=1.2, event_flag=np.nan, review_problems=np.nan, M=M[k], M_unc=0.18,
                             M_type="ML", ML=M[k]))
            eid += 1
        print(seg, cfg["scen"], len(s.t), "events", info["true_forced"], flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(a.out, len(rows))


if __name__ == "__main__":
    main()
