#!/usr/bin/env python
"""F2a stage 1b (draft/test run), step 2: steps in the corrected grids at the old splice (r = 8 km), the strip edge
(r = 3 km) and the bottom of the old near zone (z_src + 2 km), around J69C.7D (the tile OBS inside the tile box).

Metric (VF2a-B line 6, own code): jump J at a node pair (i, i+1) along an axis = difference of the two one-sided
linear extrapolations to the midpoint, (T[i+1] + (T[i+1] - T[i+2]) / 2) - (T[i] + (T[i] - T[i-1]) / 2); a smooth field
gives |J| ~ dx^2 T''. Pairs straddling a boundary are compared with pairs of the same band that do not straddle it:
  r = 8 km: band 6-10 km; r = 3 km: band 1.5-4.5 km; both at depths from the station + 0.25 km to 12 km, split at
  z_src + 2 km; z_src + 2 km (vertical pairs): inside r <= 8 km against r 8-12 km.
Rule (stage1b_notes R3, pre-declared): no step if straddle p95 |J| <= 1.5 x the non-straddling p95, P and S.
Grids: the D1D candidate (stage 1b build, both columns) and, as the baseline, F2a's shipped 0.25 km real grids.
Usage: python sl1b_splice.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl1b_common as B  # noqa: E402

C, N = B.C, B.N
STA = "J69C.7D"


def jumps_axis(T, axis):
    Tm = np.moveaxis(T, axis, 0)
    return (Tm[2:-1] + 0.5 * (Tm[2:-1] - Tm[3:])) - (Tm[1:-2] + 0.5 * (Tm[1:-2] - Tm[:-3]))


def analyse(T, h, st, gname, ph):
    rows = []
    x = h["x0"] + h["dx"] * np.arange(h["nx"])
    y = h["y0"] + h["dy"] * np.arange(h["ny"])
    zt = N.unflat(h["z0"] + h["dz"] * np.arange(h["nz"]))
    R = np.hypot(x[:, None] - st.sx, y[None, :] - st.sy)
    kk = np.nonzero((zt >= st.z_sta + 0.25) & (zt <= 12.0))[0]
    for axis in (0, 1):
        J = jumps_axis(T, axis)
        Rm = np.moveaxis(R, axis, 0)
        r1, r2 = Rm[1:-2], Rm[2:-1]
        lo, hi = np.minimum(r1, r2), np.maximum(r1, r2)
        for bound, band in ((8.0, (6.0, 10.0)), (3.0, (1.5, 4.5))):
            straddle = (lo <= bound) & (hi > bound)
            other = (lo > band[0]) & (hi < band[1]) & ~straddle
            for k in kk:
                Jk = J[..., k]
                for lab, m in ((f"straddle_r{bound:g}", straddle), (f"band_{band[0]:g}_{band[1]:g}", other)):
                    if m.any():
                        a = np.abs(Jk[m])
                        rows.append(dict(grid=gname, phase=ph, boundary=f"r{bound:g}", axis="xy"[axis],
                                         z_true=round(float(zt[k]), 3), in_near_depth=bool(zt[k] < st.z_src + 2.0),
                                         pairs=lab, straddle=lab.startswith("straddle"), n=int(m.sum()),
                                         p95=float(np.percentile(a, 95)), max=float(a.max()), med=float(np.median(a))))
    kz = int(np.searchsorted(zt, st.z_src + 2.0))
    for kp in (kz - 1, kz):
        Jz = (T[:, :, kp + 1] + 0.5 * (T[:, :, kp + 1] - T[:, :, kp + 2])) - (T[:, :, kp] + 0.5 * (T[:, :, kp] - T[:, :, kp - 1]))
        for lab, m, sd in (("vertical_r<=8", R <= 8.0, True), ("vertical_r8_12", (R > 8) & (R < 12), False)):
            a = np.abs(Jz[m])
            rows.append(dict(grid=gname, phase=ph, boundary="z_src+2", axis="z", z_true=round(float(zt[kp]), 3),
                             in_near_depth=True, pairs=lab, straddle=sd, n=int(m.sum()), p95=float(np.percentile(a, 95)),
                             max=float(a.max()), med=float(np.median(a))))
    return rows


def main():
    cf = B.cfg()
    st = C.station(STA, 2.0)
    grids = {f"D1D_{c}": Path(cf["work"]) / "build" / c / STA / "out" / "0.25km" for c in ("hung", "gap")}
    grids["F2a_hung"] = Path(cf["f2a_work"]) / "hung" / "real" / "dx0.25_d2" / STA / "out" / "0.25km"
    grids["F2a_gap"] = Path(cf["f2a_work"]) / "real" / "dx0.25_d2" / STA / "out" / "0.25km"
    rows = []
    for gname, d in grids.items():
        for ph in "PS":
            root = d / f"cascadia3d.{ph}.{STA}.time"
            if not Path(f"{root}.buf").exists():
                print("missing", root)
                continue
            h, T = B.read_grid(root)
            rows += analyse(T.astype(float), h, st, gname, ph)
    df = pd.DataFrame(rows)
    out = cf["run"] / "checks" / "splice"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "splice_jumps.csv", index=False, float_format="%.6f")
    # verdict table: per grid, phase, boundary, depth part: straddle p95 (max over depths) against the band p95
    v = []
    for (g, ph, bd, nd), d in df.groupby(["grid", "phase", "boundary", "in_near_depth"]):
        s, o = d[d.straddle], d[~d.straddle]
        if s.empty or o.empty:
            continue
        sp, op = float(s.p95.max()), float(o.p95.max())
        v.append(dict(grid=g, phase=ph, boundary=bd, near_depth=nd, straddle_p95=round(sp, 5),
                      band_p95=round(op, 5), ratio=round(sp / op, 2) if op > 0 else np.inf,
                      straddle_max=round(float(s["max"].max()), 5), n_pairs=int(s.n.sum()),
                      verdict="no step" if sp <= 1.5 * op else "step"))
    vt = pd.DataFrame(v)
    vt.to_csv(out / "splice_verdicts.csv", index=False)
    pd.set_option("display.width", 200)
    print(vt.to_string(index=False))


if __name__ == "__main__":
    main()
