#!/usr/bin/env python3
"""D-B223: the v4B plate boundary at Blanco and the Gorda Ridge as strands joined by step-overs perpendicular to them.

Strands: the lines already fitted to the v4B picks in D-B212 (1) ("v4B p80 sig2km post hoc" of plate_axes_v4B.csv), not
refitted. New here: the connectors. At each break the step-over goes through the midpoint between the two strand lines,
perpendicular to their mean strike, and both strands end on it. Angles and lengths are measured in km in the section's
map projection. Epicentres only. Output private (/wd1): plate_axes_v4B_perpendicular.csv, stepovers_perpendicular.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_paper_plan"))
from pbv2_common import SECTIONS
PB = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/FINAL_DB212/plate_boundaries")
OUT = Path("/wd1/mdenolle_data/paper_plan/paper_draft_1218")
STEP_NAME = {("BL", 0): "Gorda Depression (tentative)", ("BL", 1): "Cascadia Depression", ("BL", 2): "western step-over"}


def build(code, sel="v4B p80 sig2km post hoc"):
    """-> strands [(s,u) end points], steps [dict], both in the km frame of the section."""
    sec = SECTIONS[code]
    a = pd.read_csv(PB / "plate_axes_v4B.csv")
    a = a[(a.selection == sel) & a.section.str.startswith(code)]
    L = []
    for nm, g in sorted(a.groupby("section"), key=lambda x: x[1].s0_km.iloc[0]):
        s, u = sec.su(g.lon.values, g.lat.values)
        b, c = np.polyfit(s, u, 1)
        L.append(dict(s0=float(g.s0_km.iloc[0]), s1=float(g.s1_km.iloc[0]), b=b, c=c))
    ends = [[np.array([q["s0"], q["b"] * q["s0"] + q["c"]]), np.array([q["s1"], q["b"] * q["s1"] + q["c"]])] for q in L]
    steps = []
    for k in range(len(L) - 1):
        p, q = L[k], L[k + 1]
        sb = p["s1"]
        mid = np.array([sb, (p["b"] * sb + p["c"] + q["b"] * sb + q["c"]) / 2])
        th = (np.arctan(p["b"]) + np.arctan(q["b"])) / 2
        n = np.array([-np.sin(th), np.cos(th)])                       # perpendicular to the mean strike
        pt = []
        for z in (p, q):                                             # line u = b s + c meets mid + t n
            t = (z["b"] * mid[0] + z["c"] - mid[1]) / (n[1] - z["b"] * n[0])
            pt.append(mid + t * n)
        ends[k][1], ends[k + 1][0] = pt[0], pt[1]
        d = pt[1] - pt[0]
        ang = [float(np.degrees(np.arccos(abs(d @ [np.cos(np.arctan(z["b"])), np.sin(np.arctan(z["b"]))]) / np.hypot(*d)))) for z in (p, q)]
        steps.append(dict(section=code, k=k, name=STEP_NAME.get((code, k), ""), s_break_km=sb, length_km=float(np.hypot(*d)),
                          side=("north" if sec.kind == "transform" else "east") if d[1] > 0 else ("south" if sec.kind == "transform" else "west"),
                          angle_to_first_strand=ang[0], angle_to_second_strand=ang[1], p0=pt[0], p1=pt[1]))
    az = [float(np.degrees(np.arctan2(*(sec.t + q["b"] * sec.n))) % 360) for q in L]
    return sec, ends, steps, az


if __name__ == "__main__":
    rows, st = [], []
    for code in ("BL", "GR"):
        sec, ends, steps, az = build(code)
        for k, (p, q) in enumerate(ends):
            f = np.linspace(0, 1, max(2, int(np.hypot(*(q - p)) / 2)))[:, None]
            lo, la = sec.lonlat(*(p + f * (q - p)).T)
            rows += [dict(lon=round(x, 5), lat=round(y, 5), section=f"{code}{k}", part="strand") for x, y in zip(lo, la)]
            if k < len(steps):
                lo, la = sec.lonlat(*np.array([steps[k]["p0"], steps[k]["p1"]]).T)
                rows += [dict(lon=round(x, 5), lat=round(y, 5), section=f"{code}_step{k}", part="step-over") for x, y in zip(lo, la)]
        print(code, "strand azimuths", np.round(az, 1), "lengths", [round(float(np.hypot(*(q - p))), 1) for p, q in ends])
        for x in steps:
            lo, la = sec.lonlat(*((x["p0"] + x["p1"]) / 2))
            x.update(lon=round(float(lo), 3), lat=round(float(la), 3)); x.pop("p0"); x.pop("p1"); st.append(x)
    pd.DataFrame(rows).to_csv(OUT / "plate_axes_v4B_perpendicular.csv", index=False)
    T = pd.DataFrame(st); T.to_csv(OUT / "stepovers_perpendicular.csv", index=False); print(T.round(2).to_string())
