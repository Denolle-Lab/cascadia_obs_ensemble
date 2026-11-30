"""D-B119 (3) step 1: build and FREEZE the external geometry before any discriminating statistic.

Writes BIG/alvin_geometry_frozen.json (+ md5 in BIG/alvin_geometry_frozen.md5). Inputs: USGS Qfaults (fault 797 =
Alvin Canyon, 798 = Daisy Bank, 793 = Thompson Ridge, 795 = Heceta Bank structure), Watt et al. 2026 USGS offshore
faults (frontal thrust = mapped deformation front), PB2002 subduction trace (adopted boundaries v2 keep it), Slab2,
McCrory et al. 2012 (DS 633), anomaly positions digitised from the literature (Trehu et al. 2012 Figs. 1, 3B; Carbotte
et al. 2024; Trehu et al. 2023). No v6.1 event is read here.

Run: python -I alvin_geometry.py   (from workflow/11_paper_plan)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import pyogrio                          # noqa: E402

import alvin_common as A                # noqa: E402

FAULT_IDS = {"797": "Alvin Canyon fault", "798": "Daisy Bank fault", "793": "Thompson Ridge fault",
             "795": "Heceta Bank structure"}

# Anomalies and literature points. Positions read off published figures (digitised; uncertainty given).
ANOMALIES = [
    dict(key="M2", kind="subducted seamount (inferred, magnetic anomaly only)", lat=44.335, lon=-124.69, r_km=5.0,
         unc_km=4.0, primary=True,
         source="Trehu, Blakely & Williams 2012, Geology 40:103, Figs. 1 and 3B (digitised: 44 deg 20 min N, "
                "124 deg 40-44 min W; drawn 10-15 km west of the southern cluster). r_km = 5 from the drawn circle "
                "(about 7-10 km across). The text says the cluster is 'immediately west of M2'; the figures draw M2 "
                "west of the cluster. Text-figure conflict, unresolved."),
    dict(key="M1", kind="subducted seamount (magnetic + potential-field cone model)", lat=44.858, lon=-124.733,
         r_km=2.85, unc_km=4.0, primary=False,
         source="Trehu et al. 2012 Figs. 1, 4 (digitised); cone basal diameter 5.7 km, height 3.5 km"),
    dict(key="M3", kind="circular magnetic anomaly", lat=44.767, lon=-124.65, r_km=4.0, unc_km=4.0, primary=False,
         source="Trehu et al. 2012 Fig. 3B (digitised)"),
    dict(key="M4", kind="circular magnetic anomaly", lat=44.167, lon=-124.683, r_km=4.0, unc_km=4.0, primary=False,
         source="Trehu et al. 2012 Fig. 3B (digitised)"),
    dict(key="CB1", kind="possible buried seamount (CASIE21 reflection)", lat=44.45, lon=-124.93, r_km=3.25,
         unc_km=2.0, primary=False, source="Carbotte et al. 2024, Sci. Adv. 10:eadl3198 (centre given in text; "
                                           "5-8 km wide, 1-2.5 km high)"),
    dict(key="CB2", kind="possible buried seamount (CASIE21 reflection)", lat=44.44, lon=-124.77, r_km=3.25,
         unc_km=2.0, primary=False, source="Carbotte et al. 2024 (as CB1)"),
    dict(key="MOHO", kind="apex of the slab-Moho deflection (upper-plate load)", lat=44.35, lon=-124.60, r_km=0.0,
         unc_km=10.0, primary=False,
         source="Trehu et al. 2023, Earth Sci. Syst. Soc. 3:10085 (apex near 44.35 N 124.6 W; 50-120 km wide)"),
]
G2 = dict(key="G2", kind="gravity low (basin), northern cluster", lat=44.62, lon=-124.29, a_km=12.5, b_km=5.0,
          az_deg=0.0, source="Trehu et al. 2012 Figs. 1, 3A (digitised; 25 km long, 5 km wide per text)")


def lines_of(geom):
    if geom.geom_type == "LineString":
        return [np.asarray(geom.coords)[:, :2]]
    return [np.asarray(g.coords)[:, :2] for g in geom.geoms]


def azimuth(lon1, lat1, lon2, lat2):
    x, y = A.xy_km(lon2, lat2, lon1, lat1)
    return float(np.degrees(np.arctan2(x, y)) % 360)


def main():
    A.BIG.mkdir(parents=True, exist_ok=True)
    lon0, lon1, lat0, lat1 = A.BOX
    q = pyogrio.read_dataframe(f"/vsizip/{A.QFAULTS}/SHP/Qfaults_US_Database.shp", bbox=(lon0, lat0, lon1, lat1))
    q["fid"] = q.fault_id.astype(str)
    faults, other = {}, []
    for fid, g in q.groupby("fid"):
        segs = [ln for geom in g.geometry for ln in lines_of(geom)]
        r = g.iloc[0]
        rec = dict(fault_id=fid, name=r.fault_name, sense=r.slip_sense, strike=r.strike, length_km=float(r.fault_leng),
                   age=r.age, slip_rate=r.slip_rate, dip=r.dip_direct, location_class=sorted(set(g.linetype)),
                   url=f"https://earthquake.usgs.gov/static/lfs/nshm/qfaults/Reports/{fid}.pdf",
                   lines=[s.round(5).tolist() for s in segs])
        if fid in FAULT_IDS:
            faults[fid] = rec
        elif r.fault_name not in ("Cascadia megathrust",):
            other.append(rec)
    ac = np.vstack([np.array(s) for s in faults["797"]["lines"]])
    se, nw = ac[np.argmax(ac[:, 0])], ac[np.argmin(ac[:, 0])]
    x, y = A.xy_km(ac[:, 0], ac[:, 1], se[0], se[1])
    pc = np.linalg.svd(np.c_[x - x.mean(), y - y.mean()], full_matrices=False)[2][0]
    az_fit = float(np.degrees(np.arctan2(pc[0], pc[1])) % 180) + 180     # WNW direction (180-360)
    alvin = dict(se_tip=se.round(5).tolist(), nw_tip=nw.round(5).tolist(),
                 az_endpoints_deg=round(azimuth(se[0], se[1], nw[0], nw[1]), 1), az_vertexfit_deg=round(az_fit, 1),
                 reported_strike="N68W (292 deg)", length_endpoints_km=round(float(A.hav(se[1], se[0], nw[1], nw[0])), 1),
                 gap_between_segments="three mapped segments (Qfault 797); location reliability 'Poor', 1:500,000")
    # deformation front: Watt et al. 2026 frontal thrust traces; PB2002 subduction trace
    w = pyogrio.read_dataframe(f"/vsizip/{A.WATT}/cascadia_offshore_qfaults.shp").to_crs(4326)
    w = w.cx[lon0:lon1, lat0:lat1]
    ft = [ln.round(5).tolist() for geom in w[w.FAULT_ZONE == "Frontal thrust"].geometry for ln in lines_of(geom)]
    wo = [dict(sense=r.SLIP_SENSE, lines=[ln.round(5).tolist() for ln in lines_of(r.geometry)])
          for _, r in w[w.FAULT_ZONE != "Frontal thrust"].iterrows()]
    d = json.loads(A.PB2002.read_text())
    sub = [np.asarray(f["geometry"]["coordinates"], float) for f in d["features"]      # JF\NA only (not Kuril)
           if f["properties"]["STEPCLASS"] == "SUB" and f["properties"]["PLATEBOUND"] == "JF\\NA"
           and 40 < f["properties"]["STARTLAT"] < 50]
    sub = np.vstack(sub)
    sub = sub[np.argsort(sub[:, 1])]
    sub = sub[(sub[:, 1] > lat0 - 0.5) & (sub[:, 1] < lat1 + 0.5)]
    # interface depth at the zone centres and the tip (external geometry)
    s2, mc = A.slab2_fn(), A.mccrory_fn()
    pts = {k: (z["lon"], z["lat"]) for k, z in A.ZONES.items()}
    pts["AC_tip_SE"] = tuple(se)
    pts["M2"] = (ANOMALIES[0]["lon"], ANOMALIES[0]["lat"])
    iface = {k: dict(lon=float(v[0]), lat=float(v[1]), slab2_km=round(float(s2([v[0]], [v[1]])[0]), 2),
                     mccrory2012_km=round(float(mc([v[0]], [v[1]])[0]), 2)) for k, v in pts.items()}
    # Active-source plate boundary (Trehu et al. 2023 model V2: Moho from PmP inversion, plate boundary 6 km above
    # it), digitised from their Fig. 5A (Moho contours) and 5D (E-W section at 44.35 N, right axis = plate boundary).
    # Not released digitally (data statement lists only IRIS waveforms). +-1.5 km digitising; W is near the edge.
    t23 = {"S": (18.0, 1.5), "N": (20.5, 1.5), "W": (8.0, 3.0), "AC_tip_SE": (17.0, 1.5), "M2": (15.5, 1.5)}
    for k, (zv, zu) in t23.items():
        iface[k]["trehu2023_pb_km"] = zv
        iface[k]["trehu2023_pb_unc_km"] = zu
    # distances between the key features
    def dist(a, b):
        return round(float(A.hav(a[1], a[0], b[1], b[0])), 1)
    dists = {f"{a}-{b}": dist(pts[a], pts[b]) for a, b in
             [("AC_tip_SE", "S"), ("AC_tip_SE", "M2"), ("M2", "S"), ("AC_tip_SE", "N"), ("S", "N")]}
    # tip position along the trace relative to the front: distance of tips to the frontal thrust
    ftx = np.vstack([np.array(s) for s in ft]) if ft else np.zeros((0, 2))
    tipfront = {k: round(float(A.hav(v[1], v[0], ftx[:, 1], ftx[:, 0]).min()), 1) if len(ftx) else None
                for k, v in dict(se=se, nw=nw).items()}
    inputs = {str(p): A.md5(p) for p in [A.QFAULTS, A.WATT, A.PB2002, A.SLAB2, A.DS633]}
    out = dict(
        title="D-B119 (3) Alvin Canyon scoping: frozen external geometry",
        frozen_at=pd.Timestamp.now(tz="America/Los_Angeles").strftime("%Y-%m-%d %H:%M:%S %Z"),
        note="Fixed before any depth-relative-to-interface, mechanism or orientation statistic of the clusters.",
        inputs_md5=inputs, box=A.BOX, zones=A.ZONES, tip_radius_km=A.TIP_R_KM,
        faults=faults, faults_other_qfaults=other, alvin_canyon=alvin, tips_to_frontal_thrust_km=tipfront,
        deformation_front_watt2026=ft, watt2026_other=wo, pb2002_subduction=sub.round(4).tolist(),
        anomalies=ANOMALIES, g2=G2, interface_depth=iface, distances_km=dists,
        emag2v3_note="EMAG2v3 (2 arc-min, 4 km upward-continued) shows one broad high (about 190 nT) near 44.30 N "
                     "124.38 W and no discrete anomaly at M2; it cannot delineate M2. The M2 outline is digitised.",
    )
    A.GEOM.write_text(json.dumps(out, indent=1))
    (A.BIG / "alvin_geometry_frozen.md5").write_text(A.md5(A.GEOM) + "  " + A.GEOM.name + "\n")
    A.log("frozen", A.GEOM, A.md5(A.GEOM))
    print(json.dumps(dict(alvin=alvin, tipfront=tipfront, iface=iface, dists=dists,
                          faults={k: (v["name"], v["sense"], v["strike"], v["length_km"]) for k, v in faults.items()},
                          n_front=len(ft), n_watt_other=len(wo),
                          watt_other_senses=sorted(set(str(x["sense"]) for x in wo))), indent=1))


if __name__ == "__main__":
    main()
