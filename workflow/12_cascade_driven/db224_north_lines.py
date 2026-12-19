#!/usr/bin/env python3
"""D-B224: straight lines through the northern boundary picks (v4B, p80), with step-overs perpendicular to them.

BIC segment fit with sigma_loc = 2 km as for the Blanco lines of D-B212 (1). Bins in the Axial box are left out of the fit (the picks
there follow the caldera). A line is drawn only over bins with a pick; a break is drawn as a step-over when the picks on its two sides
are at most MAXGAP km apart, otherwise the boundary is left open ("gap"). Output private: plate_axes_north.csv, steps_north.csv."""
import sys
sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
from db224_north_boundaries import SEC, C, OUT
MAXGAP = 15.0


def build(code, cat="v4B p80"):
    sec = SEC[code]
    d = pd.read_csv(OUT + "picks_north.csv")
    d = d[(d.section == code) & (d.catalog == cat) & (d.bin_km == 5) & d.used & ~d.axial].sort_values("s_km")
    C.BIN = 5.0
    f, tab = C.bic_select(d.s_km.values, d.u_km.values, np.sqrt(d.sig_km.fillna(5).values ** 2 + 4.0), sec.length)
    if f is None:                                                # picks span too short for a line: shown as points only
        return sec, [], [], [], [], tab
    g = C.seg_geometry(f)
    L = []
    for q in g:                                                  # clip to the bins with picks; split where picks are far apart
        s = d.s_km.values[q["i0"]:q["i1"] + 1]
        cut = np.nonzero(np.diff(s) > MAXGAP)[0] + 1
        for part in np.split(s, cut):
            L.append(dict(s0=part[0] - 2.5, s1=part[-1] + 2.5, b=q["b"], c=q["a"] - q["b"] * q["sm"], n=len(part), k=q["k"]))
    ends = [[np.array([q["s0"], q["b"] * q["s0"] + q["c"]]), np.array([q["s1"], q["b"] * q["s1"] + q["c"]])] for q in L]
    steps = []
    for k in range(len(L) - 1):
        p, q = L[k], L[k + 1]
        gap = q["s0"] - p["s1"]
        if p["k"] == q["k"] or gap > MAXGAP:
            steps.append(None)
            continue
        sb = (p["s1"] + q["s0"]) / 2
        mid = np.array([sb, (p["b"] * sb + p["c"] + q["b"] * sb + q["c"]) / 2])
        th = (np.arctan(p["b"]) + np.arctan(q["b"])) / 2
        n = np.array([-np.sin(th), np.cos(th)])
        pt = [mid + (z["b"] * mid[0] + z["c"] - mid[1]) / (n[1] - z["b"] * n[0]) * n for z in (p, q)]
        ends[k][1], ends[k + 1][0] = pt
        dd = pt[1] - pt[0]
        lo, la = sec.lonlat(*mid)
        steps.append(dict(section=code, lon=float(lo), lat=float(la), length_km=float(np.hypot(*dd)), p0=pt[0], p1=pt[1],
                          side=("north" if sec.kind == "transform" else "east") if dd[1] > 0 else ("south" if sec.kind == "transform" else "west")))
    az = [float(np.degrees(np.arctan2(*(sec.t + q["b"] * sec.n))) % 360) for q in L]
    return sec, ends, steps, az, L, tab


if __name__ == "__main__":
    rows, st = [], []
    for code in ("JRS", "JRN", "EN", "SOV"):
        sec, ends, steps, az, L, tab = build(code)
        print(code, "BIC", tab.round(1).to_dict("records"))
        for k, (p, q) in enumerate(ends):
            lo, la = sec.lonlat(*np.array([p, q]).T)
            rows.append(dict(section=code, line=k, bins=L[k]["n"], azimuth=round(az[k], 1), length_km=round(float(np.hypot(*(q - p))), 1),
                             lon0=lo[0], lat0=la[0], lon1=lo[1], lat1=la[1]))
        st += [{a: b for a, b in x.items() if a not in ("p0", "p1")} for x in steps if x]
    T = pd.DataFrame(rows).round(3); T.to_csv(OUT + "plate_axes_north.csv", index=False)
    S = pd.DataFrame(st).round(3); S.to_csv(OUT + "steps_north.csv", index=False)
    print(T.to_string()); print(S.to_string())
