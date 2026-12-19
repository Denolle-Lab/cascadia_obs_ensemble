#!/usr/bin/env python3
"""D-B225: the new plate boundary lines as one product of this work (v4B epicentres). Nothing is refitted: the lines of D-B212 (1), D-B223 (perpendicular
step-overs) and D-B224 (northern boundaries) are collected with their offsets and status. plate_axes_v2_adopted.csv is not touched."""
import json; from pathlib import Path
import numpy as np, pandas as pd
import db223_axes as AX, db224_north_boundaries as NB, db224_north_lines as NL, db223_paper_figs as F
OUT = Path("/wd1/mdenolle_data/paper_plan/plate_boundaries_v4B_1218"); OUT.mkdir(exist_ok=True)
NM = dict(BL="Blanco transform", GR="Gorda Ridge", MFZ="Mendocino transform", JRS="Juan de Fuca Ridge south of Axial", JRN="Juan de Fuca Ridge, Axial to 47.5 N", SOV="Sovanco transform, eastern 55 km")
rows, meta, CORNER = [], [], []
def km(lo, la): x = np.array(lo) * 111.19 * np.cos(np.radians(np.mean(la))); y = np.array(la) * 111.19; return float(np.hypot(np.diff(x), np.diff(y)).sum()), float(np.degrees(np.arctan2(x[-1] - x[0], y[-1] - y[0])) % 360)
def add(i, code, part, lo, la, status, note=""):
    L, az = km(lo, la); rows.extend(dict(line_id=i, boundary=NM[code], part=part, order=k, lon=round(float(a), 5), lat=round(float(b), 5)) for k, (a, b) in enumerate(zip(lo, la))); meta.append(dict(line_id=i, boundary=NM[code], part=part, length_km=round(L, 1), azimuth=round(az, 1), status=status, note=note))
for code in ("GR", "BL"):
    sec, ends, steps, az = AX.build(code)
    for k, (p, q) in enumerate(ends):
        lo, la = sec.lonlat(*(p + np.linspace(0, 1, max(2, int(np.hypot(*(q - p)) / 5)))[:, None] * (q - p)).T); lo, la = np.array(lo), np.array(la)
        if code == "GR" and k in (0, len(ends) - 1):                         # the ridge ends where its line meets the two transforms, as in Figure 2
            m, e = F.mfz_xy(), np.c_[AX.build("BL")[0].lonlat(*np.array(AX.build("BL")[1][0]).T)]; P = np.c_[lo, la]
            c = F.meet(P[0], P[-1], m[0], m[-1]) if k == 0 else F.meet(P[0], P[-1], e[0], e[1]); CORNER.append(c); A, Z = (c, P[-1]) if k == 0 else (P[0], c); lo, la = (A + np.linspace(0, 1, len(P))[:, None] * (Z - A)).T
        add(f"{code}_{k + 1}", code, "ridge segment" if code == "GR" else "strand", lo, la, "holds")
        if k < len(steps) and steps[k]["length_km"] > 1:
            lo, la = sec.lonlat(*np.array([steps[k]["p0"], steps[k]["p1"]]).T); t = "tentative" if (code, k) == ("BL", 0) else "holds" if code == "BL" else "drawn"; add(f"{code}_step{k + 1}", code, "offset" if code == "GR" else "step-over", lo, la, t, "perpendicular to the lines on either side" + (f"; {steps[k]['name']}" if steps[k]["name"] else ""))
m = F.mfz_xy(); m = np.vstack([CORNER[0], m[m[:, 0] > CORNER[0][0]][::5], m[-1]]); add("MFZ_1", "MFZ", "strand", *m.T, "holds (sign of the offset); size 3.8-10.2 km depends on the catalog")
d = pd.read_csv(NB.OUT + "picks_north.csv"); d = d[(d.catalog == "v4B p80") & (d.bin_km == 5) & d.used]
for code in ("JRS", "JRN", "SOV"):
    sec, ends, steps, az, L, _ = NL.build(code); u = d[(d.section == code) & ~d.axial & (d.sig_km <= 5)]; n = 0
    for k, (p, r) in enumerate(ends):
        if ((u.s_km > L[k]["s0"] - 3) & (u.s_km < L[k]["s1"] + 3)).sum() < 2 or (code == "JRN" and k == 0): continue
        n += 1; lo, la = sec.lonlat(*np.array([p, r]).T); add(f"{code}_{n}", code, "strand" if code == "SOV" else "ridge segment", lo, la, "sign holds, size suggestive" if code == "SOV" else "tentative" if code == "JRN" and n == 1 else "holds")
    for x in [x for x in steps if x]: lo, la = sec.lonlat(*np.array([x["p0"], x["p1"]]).T); add(f"{code}_step1", code, "offset", lo, la, "tentative", "rests on two 5 km bins")
V, M = pd.DataFrame(rows), pd.DataFrame(meta); V.to_csv(OUT / "plate_boundaries_v4B_vertices.csv", index=False); M.to_csv(OUT / "plate_boundaries_v4B_lines.csv", index=False)
json.dump(dict(type="FeatureCollection", name="plate_boundaries_v4B", features=[dict(type="Feature", properties=r, geometry=dict(type="LineString", coordinates=V[V.line_id == r["line_id"]][["lon", "lat"]].values.tolist())) for r in M.to_dict("records")]), open(OUT / "plate_boundaries_v4B.geojson", "w"), indent=1)
print("corners", np.round(CORNER, 3).tolist()); print(M[["line_id", "length_km", "azimuth", "status"]].to_string())
from datetime import datetime
(OUT / "README.md").write_text(f"""# Plate boundaries of the Juan de Fuca system, from the earthquakes of this work
Built {datetime.now():%Y-%m-%d %H:%M} PST by db225_boundary_product.py (D-B225). Private until the catalog is released.

- What: one line per ridge segment, transform strand, step-over or ridge offset, for the Mendocino, Gorda Ridge, Blanco, Juan de Fuca Ridge and Sovanco boundaries.
- From: epicentres of this catalog (version 2 of the GENIE and GraphDD catalog, 2010-2016), best-located 80 %, densest line across the boundary every 5 km, straight lines fitted to it. Map view only, no depth.
- Files
  - plate_boundaries_v4B.geojson: lines with attributes
  - plate_boundaries_v4B_lines.csv: one row per line (length, azimuth, status, note)
  - plate_boundaries_v4B_vertices.csv: points of each line, in order
- Coordinates: WGS84, longitude east, latitude north.
- status
  - holds: supported by two location methods or an independent map
  - tentative: rests on few events
  - drawn: ridge offset drawn between two fitted segments, not measured on its own
- Ends: the Gorda Ridge line stops where it meets the Mendocino and Blanco lines. Those two corners are drawn, not measured.
- Step-overs of Blanco are perpendicular to the strands.
- No line: Endeavour (too short a distance with enough events; it follows the mapped seafloor axis), Axial (its earthquakes follow the caldera), western Sovanco, Nootka fault zone, Explorer Ridge, Cascadia subduction zone.
- Distance from the global model PB2002 (Bird 2003), medians: Mendocino 5.9 km north, Blanco 5.8 km south, Juan de Fuca Ridge south of Axial 7 km east, Axial to 47.5 N 4 km east, eastern Sovanco 14 km south-southwest, Gorda Ridge 15 km east in the far south to 1.5 km in the north.
- Replaces, for this work, plate_axes_v2_adopted.csv (kept unchanged).
""")
