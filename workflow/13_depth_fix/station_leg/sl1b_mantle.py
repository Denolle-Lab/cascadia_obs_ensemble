#!/usr/bin/env python
"""F2a stage 1b (draft/test run), step 6: which variable failed MODEL_START_SANITY, and is there an oceanic mantle in
v0.5.2's own Vp (VF2a-B's 3,040 columns; the critic's 367 columns, EL-159).

Inputs (paths from the stage config, keys in brackets): the model audits run on a copy of the model file with the
variable Vp_start and with Vp (checks/model_audit_vp_start, checks/model_audit_vp; `seismo model audit`), VF2a-B's
battery model audit [vfab_model_audit_csv], the critic's table [critic_table], the v0.5.2 NetCDF [model_nc].
The continuous v0.5.2 field (sl_common.model_v, the code the NonLinLoc fields average) is read every 0.05 km to 45 km.
Mantle present: Vp >= 7.5 km/s is reached (moho75_cont) and the minimum Vp 0.5-10.5 km below that depth is >= 7.4 km/s.
The NetCDF variable moho_depth is NOT read as the Moho of the Vp field: in v0.5.2 it is the oceanic plate column's
Moho (the oceanic rule's moho_depth, written with no domain weight), so where the oceanic rule does not act it says
nothing about the Vp field. It is carried as 'v052_moho_depth_var' for comparison only; the Moho used here is the
first depth of Vp >= 7.5 km/s in the continuous field (moho75_cont).
Outputs: tables/mantle_crosswalk_vpstart_vs_vp.csv, tables/vp_audit_failing_oceanic_continuous.csv,
tables/mantle_3040_continuous.csv, tables/critic367_mantle_answer.csv (per unit: counts, ranges and medians),
tables/critic367_pacific_plate_split.csv (the 'pacific_plate' columns south and north of 39.7 N).
Usage: python sl1b_mantle.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "fmtomo"))
import sl1b_common as B  # noqa: E402

C, N = B.C, B.N


def vp_vs_columns(lon, lat, zmax=45.0, dz=0.05):
    x, y = N.to_xy(np.asarray(lon, float), np.asarray(lat, float))
    z = np.arange(0.0, zmax, dz)
    vp = np.empty((x.size, z.size))
    vs = np.empty((x.size, z.size))
    for a in range(0, x.size, 150):
        b = min(a + 150, x.size)
        vp[a:b], vs[a:b] = C.model_v(x[a:b, None], y[a:b, None], z[None, :])
    return z, vp, vs


def main():
    import xarray as xr
    cf = B.cfg()
    run = Path(cf["run"])
    tab = run / "tables"
    a = pd.read_csv(run / "checks" / "model_audit_vp" / "model_audit_failing_columns.csv")
    s = pd.read_csv(run / "checks" / "model_audit_vp_start" / "model_audit_failing_columns.csv")
    # 1. cross-walk: columns failing with Vp_start, and what the audit of Vp says there
    so = s[s.oceanic & (s.status == "fail")][["lat", "lon", "unit", "reason", "moho_model_km", "mantle_frac_in_band"]]
    ao = a[a.oceanic][["lat", "lon", "reason", "moho_model_km", "moho_expected_km", "moho_lo_km", "moho_hi_km",
                       "mantle_frac_in_band"]].rename(columns=lambda c: c + "_vp" if c not in ("lat", "lon") else c)
    m = so.merge(ao, on=["lat", "lon"], how="left")
    m["vp_fails"] = m.reason_vp.notna()
    m["vp_mantle_ok"] = ~m.reason_vp.fillna("").str.contains("mantle_vp_out_of_band")
    m["vp_moho_ok"] = ~m.reason_vp.fillna("").str.contains("moho_out_of_range")
    m.to_csv(tab / "mantle_crosswalk_vpstart_vs_vp.csv", index=False, float_format="%.3f")
    print("oceanic columns failing with Vp_start:", len(m), "| with Vp:", int(a[a.oceanic].status.eq("fail").sum()))
    # 2. columns failing with Vp, on the continuous field
    ao2 = a[a.oceanic & (a.status == "fail")].reset_index(drop=True)
    z, vp, _ = vp_vs_columns(ao2.lon, ao2.lat, 40.0)
    ok = np.isfinite(vp) & (vp >= 7.5)
    ao2["moho_continuous_km"] = np.where(ok.any(1), z[np.argmax(ok, 1)], np.nan)
    w = []
    for i in range(len(ao2)):
        mm = (z >= ao2.moho_expected_km[i] + 1) & (z <= ao2.moho_expected_km[i] + 11)
        w.append((np.nanmedian(vp[i, mm]), np.nanmin(vp[i, mm])))
    w = np.array(w)
    ao2["mantle_vp_median_win"], ao2["mantle_vp_min_win"] = w[:, 0], w[:, 1]
    ao2["moho_cont_in_range"] = (ao2.moho_continuous_km >= ao2.moho_lo_km) & (ao2.moho_continuous_km <= ao2.moho_hi_km)
    ao2["dmoho_cont_minus_node"] = ao2.moho_continuous_km - ao2.moho_model_km
    ao2.to_csv(tab / "vp_audit_failing_oceanic_continuous.csv", index=False, float_format="%.3f")
    print("failing with Vp:", len(ao2), "reach 7.5 within 40 km:", int(np.isfinite(ao2.moho_continuous_km).sum()),
          "above 15 km:", int((ao2.moho_continuous_km < 15).sum()))
    # 3. VF2a-B's 3,040 and the critic's flags
    vb = pd.read_csv(cf["vfab_model_audit_csv"])
    fl = vb[vb.oceanic & (vb.status == "fail")].copy()
    cr = pd.read_csv(cf["critic_table"])
    m = fl.merge(cr, on=["lat", "lon"], how="left", suffixes=("", "_cr"))
    m["critic_vp_ok"] = m.vp_first75 <= m.hi + 3
    m["critic_vps_ok"] = m.vpstart_first75 <= m.hi + 3
    z, vp, vs = vp_vs_columns(m.lon, m.lat, 45.0)
    ok = np.isfinite(vp) & (vp >= 7.5)
    m["moho75_cont"] = np.where(ok.any(1), z[np.argmax(ok, 1)], np.nan)
    st = []
    for i in range(len(m)):
        mo = m.moho75_cont.iloc[i]
        if not np.isfinite(mo):
            st.append((np.nan,) * 3)
            continue
        ww = (z >= mo + 0.5) & (z <= mo + 10.5)
        st.append((np.nanmedian(vp[i, ww]), np.nanmin(vp[i, ww]), np.nanmedian(vp[i, ww] / vs[i, ww])))
    st = np.array(st)
    m["mantle_vp_med"], m["mantle_vp_min"], m["mantle_vpvs_med"] = st[:, 0], st[:, 1], st[:, 2]
    m["mantle_present"] = np.isfinite(m.moho75_cont) & (m.mantle_vp_min >= 7.4)
    m["moho_minus_hi"] = m.moho75_cont - m.hi
    # v052_moho_depth is the oceanic rule's plate Moho (no domain weight), not the Moho of the Vp field (docstring)
    m["moho75_minus_v052_moho_depth_var"] = m.moho75_cont - m.v052_moho_depth
    d = xr.open_dataset(cf["model_nc"])
    sel = dict(latitude=xr.DataArray(m.lat.values), longitude=xr.DataArray(m.lon.values), method="nearest")
    m["ocean_domain"] = d.ocean_domain.sel(**sel).values
    m["surface_elev_model"] = d.surface_elevation.sel(**sel).values
    m.to_csv(tab / "mantle_3040_continuous.csv", index=False, float_format="%.3f")
    u = m[~m.critic_vp_ok].copy()

    def agg(x):
        return x.agg(n=("lat", "size"), lat_min=("lat", "min"), lat_max=("lat", "max"), lon_min=("lon", "min"),
                     lon_max=("lon", "max"), water_depth_min_km=("water_depth_km", "min"),
                     water_depth_median_km=("water_depth_km", "median"), water_depth_max_km=("water_depth_km", "max"),
                     n_water_deeper_1km=("water_depth_km", lambda w: int((w > 1.0).sum())),
                     moho75_min_km=("moho75_cont", "min"), moho75_median_km=("moho75_cont", "median"),
                     moho75_max_km=("moho75_cont", "max"), mantle_vp_min=("mantle_vp_med", "min"),
                     mantle_vp_median=("mantle_vp_med", "median"), mantle_vp_max=("mantle_vp_med", "max"),
                     v052_moho_depth_var_min_km=("v052_moho_depth", "min"),
                     v052_moho_depth_var_median_km=("v052_moho_depth", "median"),
                     v052_moho_depth_var_max_km=("v052_moho_depth", "max"),
                     mantle_present=("mantle_present", "sum"),
                     model_surface_below_sea_level=("surface_elev_model", lambda e: int((e < 0).sum())))
    g = agg(u.groupby("unit"))
    g["oceanic_mantle_at_oceanic_depth"] = g.moho75_median_km < 16.0
    g.reset_index().to_csv(tab / "critic367_mantle_answer.csv", index=False, float_format="%.3f")
    pp = u[u.unit == "pacific_plate"].copy()
    pp["band"] = np.where(pp.lat <= 39.7, "38.9-39.7N", "north_of_39.7N")
    agg(pp.groupby("band")).reset_index().to_csv(tab / "critic367_pacific_plate_split.csv", index=False,
                                                 float_format="%.3f")
    pd.set_option("display.width", 250)
    print("VF2a-B flagged:", len(m), "mantle present on the continuous field:", int(m.mantle_present.sum()))
    print("critic's columns:", len(u))
    print(g.round(2).to_string())


if __name__ == "__main__":
    main()
