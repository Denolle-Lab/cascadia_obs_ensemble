#!/usr/bin/env python3
"""S1 (D-B123): a fake catalog file in the v6.1 column layout, for a dry run of s1_run.py without real data.

Times, magnitudes and along-strike positions come from s1_synth.generate (scenario S0 in cold and out-group
segments, S1 bursts in hot and known segments). Each synthetic event takes the epicentre of the real event of the same
segment at the same rank along the segment's principal axis, so that segment assignment and station distances behave
and synthetic clustering is kept; nothing else of the real catalog is used (no time, magnitude or clustering). The
output is not a catalog of anything: it only exercises the runner.
Run: python s1_fake_catalog.py --out FILE.csv [--hot-forced 0.2] [--seed 7] [--layout v4b|v61m]
--layout v4b writes the runner-input layout of amendment A3 (s1_v4b_input.py) instead, with small random shares of
the A3 cases (no v6.1 tier, P1, flags, above the surface, pick counts below the A3.2 floor) so that every branch of the
v4B loader is exercised.
--layout v61m (amendment A4, review R7) writes the A4 runner-input layout (s1_v4b_input.py --magnitude v61M): the v4b
layout with mag_source "v61M", a v6.1 ID on joined rows, no magnitude on the new rows and on a fifth of the joined rows,
tensor-typed rows (M_type Mw, ML 1.0 below M) at M >= 3.8, and the A4.7 depth-label columns, so that the A4 code path
of the runner (label, control plan, seed repeats, AX readings, notes) runs in a dry run.
Every fake file carries the column C.FAKE_COL on every row and a sidecar <file>.fake.json (fake: true, its md5):
s1_run.py --dry-run refuses a file without them (A3.7).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import s1_common as C
import s1_synth as SY

# events expected at or above the synthetic Mc per segment (the fake Mc is about 2.3 after the Mc estimator)
SIZES = {"AX": 900, "GR": 700, "BL": 2000, "JR": 300, "MSH": 500, "GP": 700, "MFZ": 600, "MTJ": 800, "GS": 600,
         "EXP": 500}
MC_FAKE = 2.2


def to_v4b_layout(df: pd.DataFrame, rng) -> pd.DataFrame:
    """The v6.1-layout fake catalog in the A3 runner-input layout (fake values only; nothing is read from v4B)."""
    n = len(df)
    d = df.copy()
    new = rng.random(n) < 0.015                      # events with no v6.1 row ("not evaluated")
    d["loc_source"] = "v4B"
    d["tier"] = np.where(new, None, rng.choice(["A", "B", "C", "D"], n, p=[0.3, 0.4, 0.2, 0.1]))
    d["review_problems"] = np.where(~new & (rng.random(n) < 0.005), "P1", None)
    d["event_flag"] = np.where(rng.random(n) < 0.003, "explosion", None)
    d["review_not_earthquake"] = np.where(new, None, np.where(rng.random(n) < 0.002, "True", "False"))
    d["h_max"] = np.nan
    d["h_min"] = np.nan
    d["M_type"] = "Mw"
    d["ML"] = d["M"]
    d["M_unc"] = np.nan
    d["above_surface"] = rng.random(n) < 0.02
    d["v61_status"] = np.where(new, "not evaluated", "joined")
    d["n_p_picks"] = rng.integers(2, 30, n)                 # fake counts; about 5 % of rows below the A3.2 floor
    d["n_s_picks"] = np.where(rng.random(n) < 0.05, 0, rng.integers(2, 20, n))
    d.loc[rng.random(n) < 0.04, "n_p_picks"] = 3
    d["catalog_version"] = C.V4B_KIND
    d["ID"] = np.arange(1, n + 1)
    d["raw_ID"] = np.arange(1, n + 1) + 50_000_000
    return d


def to_v61m_layout(d: pd.DataFrame, rng) -> pd.DataFrame:
    """The v4b-layout fake in the A4 runner-input layout (fake values only; nothing is read from v4B or v6.1 M)."""
    d = d.copy()
    n = len(d)
    joined = d.v61_status.eq("joined").to_numpy()
    nomag = ~joined | (rng.random(n) < 0.2)               # the new rows and a fifth of the joined rows: no v6.1 M
    M = np.where(nomag, np.nan, d.M.to_numpy(float))
    tensor = ~nomag & (M >= 3.8)
    d["M"] = M
    d["M_type"] = np.where(nomag, None, np.where(tensor, "Mw", "ML"))
    d["ML"] = np.where(tensor, M - 1.0, M)
    d["mag_source"] = C.MAG_V61M
    d["v61_ID"] = pd.array(np.where(joined, 900000 + np.arange(n), 0), dtype="Int64")
    d.loc[~joined, "v61_ID"] = pd.NA
    seg = C.PB.assign_segments(d[["lat", "lon", "depth", "region"]].copy()).seg.to_numpy().astype(object)
    d["seg_depth_R2"] = np.where(rng.random(n) < 0.02, "OC", seg)
    d["seg_depth_v61"] = np.where(~joined, "none", np.where(rng.random(n) < 0.02, "OC", seg))
    return d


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
    ap.add_argument("--layout", default="v61", choices=["v61", "v4b", "v61m"])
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
    out = pd.DataFrame(rows)
    if a.layout in ("v4b", "v61m"):
        out = to_v4b_layout(out, np.random.default_rng(a.seed + 2))
    if a.layout == "v61m":
        out = to_v61m_layout(out, np.random.default_rng(a.seed + 3))
    out[C.FAKE_COL] = C.FAKE_VALUE
    out.to_csv(a.out, index=False)
    C.fake_sidecar(a.out).write_text(json.dumps(dict(
        fake=True, md5=C.md5(a.out), file=str(Path(a.out).resolve()), layout=a.layout, seed=a.seed,
        hot_forced=a.hot_forced, script="s1_fake_catalog.py", script_md5=C.md5(__file__),
        created=time.strftime("%Y-%m-%d %H:%M:%S %Z")), indent=1))
    print(a.out, len(rows))


if __name__ == "__main__":
    main()
