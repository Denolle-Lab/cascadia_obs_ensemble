#!/usr/bin/env python3
"""Blanco bends gate (D-B118), pre-registration stage: GEOMETRY ONLY (reads no seismicity).

Builds the along-strike frame, the bathymetric profile, the basin extents (full width at half relief) and the
5 km bin classes of RULES_draft.md section 4. Inputs: BL frame of pbv2_common (plate boundaries v2), the adopted v2
trace (plate_axes_v2_adopted.csv), MAPRIDGES v2602 transform strands (Escartin et al. 2026), GMRT tile
/wd1/mdenolle_data/reloc_v5/topo/gmrt/gmrt_-130.6_-126.6_42.6_45.3_med.nc.
Outputs: /wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/prereg/ (grid, profile, figure) and the small tables in
data/paper_plan/ngeo_gates/blanco_bends/prereg_geometry/.
Run: LD_LIBRARY_PATH=<pixi>/lib <pixi>/bin/python -I workflow/11_paper_plan/ngeo_blanco_prereg_geom.py
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import pbv2_common as C  # noqa: E402

BIG = Path("/wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/prereg")
OUT = ROOT / "data/paper_plan/ngeo_gates/blanco_bends/prereg_geometry"
GMRT = Path("/wd1/mdenolle_data/reloc_v5/topo/gmrt/gmrt_-130.6_-126.6_42.6_45.3_med.nc")
TF = Path("/wd1/mdenolle_data/external_geo/pbv2_mapridges/MAPRIDGESv2602_TF.gpkg")
AXES = ROOT / "data/paper_plan/plate_boundaries_v2/plate_axes_v2_adopted.csv"
B = C.SECTIONS["BL"]
L = 351.64                     # km, s of the Blanco-JdF (Cleft) corner on the v2 trace
BIN, BUF, BAND, MED = 5.0, 2.5, 6.0, 7   # bin (km), zone buffer (km), across-strike band (km), running median (x 0.5 km)
STEPS = [(190.0, "BL1", "BL2"), (235.0, "BL2", "BL3")]   # v2 step-overs (s, km)
WIN = {"GD": (0, 84.18), "CAS": (174.62, 204.62), "SUR": (212.72, 242.72), "EBD": (264.90, 294.90), "WBD": (290, L)}
RELEASING = ["GD", "CAS", "SUR", "EBD"]                  # rule 4.2 (>= 2 of 4 sources)


def main():
    BIG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ax = pd.read_csv(AXES)
    bl = ax[ax.section.str.startswith("BL") & ~ax.section.str.contains("step")].copy()
    bl["s"], bl["u"] = B.su(bl.lon.values, bl.lat.values)
    seg = {k: g.sort_values("s") for k, g in bl.groupby("section")}
    con = sqlite3.connect(f"file:{TF}?mode=ro", uri=True)
    tf = pd.read_sql("select Name, End1_Lon, End1_Lat, End2_Lon, End2_Lat from mapridgev2_transformfaults "
                     "where Name like 'Blanco%'", con)
    for e in ("1", "2"):
        tf[f"s{e}"], tf[f"u{e}"] = B.su(tf[f"End{e}_Lon"].values, tf[f"End{e}_Lat"].values)
    tf["s_lo"], tf["s_hi"] = tf[["s1", "s2"]].min(1), tf[["s1", "s2"]].max(1)
    tf.sort_values("s_lo").to_csv(OUT / "mapridges_blanco_strands_su.csv", index=False, float_format="%.3f")
    # GMRT on an (s, u) grid, nearest node
    d = xr.open_dataset(GMRT)
    sg, ug = np.arange(-10, 362, 0.5), np.arange(-35, 25.01, 0.5)
    S_, U_ = np.meshgrid(sg, ug)
    lo, la = B.lonlat(S_.ravel(), U_.ravel())
    Z = d.altitude.interp(lon=xr.DataArray(np.asarray(lo)), lat=xr.DataArray(np.asarray(la)),
                          method="nearest").values.reshape(S_.shape)
    np.savez_compressed(BIG / "gmrt_su_grid.npz", s=sg, u=ug, z=Z)

    def utr(s):
        for g in seg.values():
            if g.s.min() - 1e-6 <= s <= g.s.max() + 1e-6:
                return np.interp(s, g.s, g.u)
        return np.nan
    zb = []
    for i, s in enumerate(sg):
        lo_, hi_ = utr(s) - BAND, utr(s) + BAND
        for ss, a, b in STEPS:
            if abs(s - ss) <= 15:
                ue, uw = np.interp(ss, seg[a].s, seg[a].u), np.interp(ss, seg[b].s, seg[b].u)
                lo_, hi_ = min(ue, uw) - BAND, max(ue, uw) + BAND
        k = (ug >= lo_) & (ug <= hi_)
        zb.append(np.nanmin(Z[k, i]) if k.any() and np.isfinite(lo_) else np.nan)
    zb = pd.Series(zb).rolling(MED, center=True, min_periods=1).median().values
    m0 = (sg >= 0) & (sg <= L)
    s, z = sg[m0], zb[m0]
    pd.DataFrame(dict(s=s, z_band_med3km=z)).to_csv(OUT / "gmrt_profile_band.csv", index=False, float_format="%.1f")
    rows = []
    for k, (a, b) in WIN.items():
        m = (s >= a) & (s <= b)
        i0 = np.where(m)[0][np.argmin(z[m])]
        sk, zk = s[i0], z[i0]
        zE, zW = z[(s >= sk - 25) & (s <= sk)].max(), z[(s >= sk) & (s <= sk + 25)].max()
        zh = zk + 0.5 * (min(zE, zW) - zk)
        l_ = i0
        while l_ > 0 and z[l_ - 1] <= zh:
            l_ -= 1
        r_ = i0
        while r_ < len(s) - 1 and z[r_ + 1] <= zh:
            r_ += 1
        lon, lat = B.lonlat(np.array([s[l_], sk, s[r_]]), np.array([utr(s[l_]), utr(sk), utr(s[r_])]))
        rows.append(dict(basin=k, releasing=k in RELEASING, s_deepest=sk, z_deepest_m=round(zk), z_sill_east_m=round(zE),
                         z_sill_west_m=round(zW), relief_m=round(min(zE, zW) - zk), s_lo=s[l_], s_hi=s[r_],
                         length_km=s[r_] - s[l_], lon_east=round(float(lon[0]), 3), lon_deepest=round(float(lon[1]), 3),
                         lon_west=round(float(lon[2]), 3)))
    E = pd.DataFrame(rows)
    E.to_csv(OUT / "basin_extents.csv", index=False)
    edges = np.r_[np.arange(0, 350, BIN), L]          # last bin 345-351.64 (the 1.64 km remainder merged)
    cent = (edges[:-1] + edges[1:]) / 2
    cls = np.array(["N"] * len(cent), dtype=object)
    zone = np.array([""] * len(cent), dtype=object)
    for _, r in E[E.releasing].iterrows():
        k = (cent >= r.s_lo - BUF) & (cent <= r.s_hi + BUF)
        cls[k], zone[k] = "R", r.basin
    pd.DataFrame(dict(bin=np.arange(len(cent)), bin_lo=edges[:-1], bin_hi=edges[1:], centre=cent, cls=cls,
                      zone=zone)).to_csv(OUT / "bins5km_classes.csv", index=False)
    print(E.to_string())
    print("R bins:", [f"{a:g}-{b:g}" for a, b, c in zip(edges[:-1], edges[1:], cls) if c == "R"])


if __name__ == "__main__":
    main()
