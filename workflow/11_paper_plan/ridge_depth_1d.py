"""Sandbox depth diagnosis of the Gorda Ridge axis events (D-B119 study 2): relocation of the same picks in 1-D models.

Inputs (read only): phases and it0 hypocentres parsed from the v6.1 NonLinLoc run (ridge_depth_diag.py writes them),
station list. For each event: fixed-depth grid search over the epicentre (+-12 km, 0.5 then 0.1 km), origin time in
closed form, weighted RMS; OBS picks within RMAX km only. Models: the v0.4.2 column under the cluster (check that the
1-D approach reproduces the catalog depth), that column with a 7.9 km/s mantle, a generic oceanic profile with a
low-velocity upper crust, and variants. No catalog value is changed; outputs are diagnostic tables.
usage: ridge_depth_1d.py <phases.parquet> <events.parquet> <ids.txt> <out.parquet> [models,comma] [seafloor_km]
"""
from __future__ import annotations

import sys
import numpy as np
import pandas as pd
import xarray as xr

import ridge_common as R
import ridge_tt1d as T

RMAX = 200.0
XG = np.arange(0, 260.0, 0.25)


def column_v042(lat, lon):
    ds = xr.open_dataset(R.MODEL)
    col = ds.sel(latitude=lat, longitude=lon, method="nearest")
    z = col.depth.values
    vp, vs, med = col.Vp.values, col.Vs.values, col.medium.values
    sf = -float(col.surface_elevation)
    rock = (med == 0) & np.isfinite(vp)
    return sf, z[rock], vp[rock], vs[rock]


def models(lat, lon, zsf):
    """dict name -> (Vp model, Vs model)."""
    out = {}
    sf, z, vp, vs = column_v042(lat, lon)
    # v0.4.2 column: nodes below the seafloor; top at 2 km bsl continues the first rock node upward
    zt = 2.0
    zn = np.r_[zt, sf, z[z > sf]]
    vpn = np.r_[vp[0], vp[0], vp[z > sf]]
    vsn = np.r_[vp[0] / 2.1, vp[0] / 2.1, vs[z > sf]]
    # D-B073 shallow-crust rule: Vs = min(Vs, Vp/2.1) within 2.5 km below the seafloor
    rule = zn <= sf + 2.5
    vsn = np.where(rule, np.minimum(vsn, vpn / 2.1), vsn)
    out["v042col"] = (T.from_profile(zn, vpn, zt), T.from_profile(zn, vsn, zt))
    moho = sf + 6.5
    def with_mantle(zn_, v_, vm):
        a = zn_ < moho
        zz_ = np.r_[zn_[a], moho - 1e-3, moho, zn_[~a]]
        vv_ = np.r_[v_[a], np.interp(moho - 1e-3, zn_, v_), vm, np.maximum(v_[~a], vm)]
        return T.from_profile(zz_, vv_, zt)
    out["v042col_mantle79"] = (with_mantle(zn, vpn, 7.9), with_mantle(zn, vsn, 4.45))
    # generic oceanic profile, depth below the seafloor (km): low-velocity layer 2A, 6 km crust, 7.9 km/s mantle
    def ocean(top_vp=2.7, mantle=7.9, ratio_top=2.4, crust=6.0):
        zb = np.array([0.0, 0.3, 0.6, 1.2, 2.0, crust - 1e-3, crust, 30.0, 80.0])
        vp_ = np.array([top_vp, max(top_vp, 3.5), 4.8, 5.6, 6.4, 7.0, mantle, mantle + 0.2, mantle + 0.3])
        r = np.array([ratio_top, ratio_top, 1.9, 1.9, 1.8, 1.8, 1.78, 1.78, 1.78])
        zz = np.r_[zt, zsf + zb]
        return T.from_profile(zz, np.r_[vp_[0], vp_], zt), T.from_profile(zz, np.r_[vp_[0] / r[0], vp_ / r], zt)
    out["ocean"] = ocean()
    out["ocean_slowmantle"] = ocean(mantle=7.4)
    out["ocean_no2A"] = ocean(top_vp=4.8, ratio_top=1.9)
    return out


def tables(model_pair, st_depths):
    """per (station depth, phase) table on the source-depth grid ZS."""
    tab = {}
    for zr in st_depths:
        for k, pha in enumerate("PS"):
            tab[(zr, pha)] = model_pair[k].table(zr, ZS, XG)
    return tab


ZS = np.r_[np.arange(2.0, 10.0, 0.25), np.arange(10.0, 40.01, 0.5)]


def interp_tab(tab, zs_i, x):
    return np.interp(x, XG, tab[zs_i])


def locate(ev, ph, tab, zsf, half=12.0):
    lat0, lon0 = ev.lat, ev.lon
    c = np.cos(np.radians(lat0))
    w = 1.0 / np.maximum(ph.err.to_numpy(), 0.02) ** 2
    obs = ph.obs.to_numpy()
    keys = list(zip(ph.zr, ph.pha))
    out = []
    for i, zs in enumerate(ZS):
        if zs < zsf - 0.5:
            continue
        best = None
        for step, hw, cen in ((0.5, half, (0.0, 0.0)), (0.1, 0.6, None)):
            if cen is None:
                cen = best[1:3]
            dx = cen[0] + np.arange(-hw, hw + 1e-9, step)
            dy = cen[1] + np.arange(-hw, hw + 1e-9, step)
            DX, DY = np.meshgrid(dx, dy, indexing="ij")
            la = lat0 + DY.ravel() / R.KM
            lo = lon0 + DX.ravel() / (R.KM * c)
            Tm = np.stack([np.interp(R.haversine(la, lo, s_la, s_lo), XG, tab[k][i])
                           for k, s_la, s_lo in zip(keys, ph.slat, ph.slon)])
            Rr = obs[:, None] - Tm
            ot = (w[:, None] * Rr).sum(0) / w.sum()
            mis = np.sqrt((w[:, None] * (Rr - ot) ** 2).sum(0) / w.sum())
            j = np.nanargmin(mis)
            best = (mis[j], DX.ravel()[j], DY.ravel()[j], ot[j])
        out.append(dict(z=zs, mis=best[0], dx=best[1], dy=best[2], ot=best[3]))
    return pd.DataFrame(out)


def main():
    phf, evf, idf, outf = sys.argv[1:5]
    names = sys.argv[5].split(",") if len(sys.argv) > 5 else None
    ev = pd.read_parquet(evf).set_index("ID")
    ph = pd.read_parquet(phf)
    ph["obs"] = ph.ttpred + ph.res
    st = R.stations().drop_duplicates("sid").set_index("sid")
    ph = ph.join(st[["lat", "lon", "elev_m"]].rename(columns={"lat": "slat", "lon": "slon"}), on="sta")
    ph = ph[ph.elev_m < -1000]                      # OBS only
    ph["zr"] = np.round(-ph.elev_m / 1000.0, 1)
    ids = [int(x) for x in open(idf).read().split()]
    ev = ev.loc[[i for i in ids if i in ev.index]]
    ph = ph[ph.ID.isin(ev.index) & (ph.sdist <= RMAX)]
    zsf = float(sys.argv[6]) if len(sys.argv) > 6 else 3.3
    lat_c, lon_c = ev.lat.median(), ev.lon.median()
    M = models(lat_c, lon_c, zsf)
    rows = []
    for name, pair in M.items():
        if names and name not in names:
            continue
        tab = tables(pair, sorted(ph.zr.unique()))
        for eid, e in ev.iterrows():
            p = ph[ph.ID == eid]
            if len(p) < 4 or (p.pha == "P").sum() < 2:
                continue
            r = locate(e, p, tab, zsf)
            r["ID"] = eid
            r["model"] = name
            r["nph"] = len(p)
            rows.append(r)
        print(name, "done", flush=True)
    pd.concat(rows).to_parquet(outf)


if __name__ == "__main__":
    main()
