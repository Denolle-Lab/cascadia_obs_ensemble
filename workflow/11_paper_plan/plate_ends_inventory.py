"""Plate ends scoping (D-B119 study 1): inventory of what each catalog covers at the two plate ends.

COUNTS ONLY. For every unit (plate_ends_common.UNITS) this script reports event counts by tier, depth-quality class,
year and magnitude threshold; location-quality summaries (sig_z, h_max, gap, n_sta, nearest-station distance); station
geometry by deployment year; overlap with the external catalogs (matched counts, never paired depth differences);
thermal-model inputs (plate age and isotherm depths at the unit's epicentres; heat-flow sites); and power from counts.

It never computes a depth percentile, a D90, a depth-minus-isotherm value, a b-value or a rate contrast for any unit.
(The Gorda values of those statistics are already published in the Gorda gate and Q2 reports and are not recomputed.)

Usage: python -I plate_ends_inventory.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plate_ends_common as C      # noqa: E402
import ngeo_gorda_common as G      # noqa: E402  (matcher, nearest operating station, GK windows)
import q2_common as Q              # noqa: E402  (registered thermal models)

P = C.P
OUT, GO = C.OUT, C.GIT_OUT
UNITS = list(C.UNITS)
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    LOG.append(s)
    C.log(s)


def q(x, p):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if len(x) else np.nan


def set_e(c):
    """Q2 registered depth-reliable set E (quality cuts only), as a mask."""
    return (c.loc_source.ne("none") & c.tier.isin(["A", "B"]) & c.depth_quality.eq("ok") & ~c.floor_limited
            & ~c.far_only & ~c.deep_pass & ~c.five_phase & c.is_eq & ~c.review_P1 & (c.sig_z <= 3.0))


# ------------------------------------------------------------------ 1. our catalog by unit
def counts_ours(c):
    rows = []
    for u in UNITS:
        d = c[c.unit == u]
        e = d[set_e(d)]
        r = dict(unit=u, name=C.UNITS[u][0], end=C.UNITS[u][1], n=len(d), n_eq=int(d.is_eq.sum()))
        for t in "ABCD":
            r[f"tier_{t}"] = int((d.tier == t).sum())
        r["tier_AB"] = r["tier_A"] + r["tier_B"]
        for k in ("ok", "unconstrained", "biased_deep"):
            r[f"dq_{k}"] = int((d.depth_quality == k).sum())
        r["floor_limited"] = int(d.floor_limited.sum())
        r["far_only"] = int(d.far_only.sum())
        r["five_phase"] = int(d.five_phase.sum())
        r["set_E"] = len(e)
        r["set_E_obs15"] = int((e.d_obs_op <= 15).sum())
        r["abc_obs15"] = int((d.abc & (d.d_obs_op <= 15)).sum())
        r["all_obs15"] = int((d.d_obs_op <= 15).sum())
        r["all_sta15"] = int((d.dist_min <= 15).sum())
        r["dist_min_p50"] = q(d.dist_min, 50)
        r["dist_min_p10"] = q(d.dist_min, 10)
        r["dist_min_p90"] = q(d.dist_min, 90)
        r["d_obs_op_p50"] = q(d.d_obs_op, 50)
        r["dist_min_AB_p50"] = q(d.dist_min[d.tier.isin(["A", "B"])], 50)
        r["sig_z_p50"] = q(d.sig_z, 50)
        r["sig_z_p90"] = q(d.sig_z, 90)
        r["sig_z_AB_p50"] = q(d.sig_z[d.tier.isin(["A", "B"])], 50)
        r["h_max_p50"] = q(d.h_max, 50)
        r["gap_p50"] = q(d.gap, 50)
        r["n_sta_p50"] = q(d.n_sta, 50)
        r["nphs_p50"] = q(d.nphs, 50)
        for m in (1.5, 2.0, 2.5, 3.0, 4.0):
            r[f"M_ge_{m}"] = int((d.M >= m).sum())
        r["M_max"] = float(d.M.max()) if d.M.notna().any() else np.nan
        r["n_with_M"] = int(d.M.notna().sum())
        r["in_GK_window"] = int(d.in_gk.sum())
        r["set_E_outside_GK"] = int((~e.in_gk).sum())
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(GO / "inv_units.csv", index=False)
    say("units:\n" + t[["unit", "n", "tier_AB", "set_E", "set_E_obs15", "dist_min_p50", "sig_z_AB_p50",
                        "M_ge_2.5", "in_GK_window"]].to_string(index=False))
    return t


def by_year(c):
    t = (c[c.unit.ne("")].assign(tAB=c.tier.isin(["A", "B"]), E=set_e(c))
         .groupby(["unit", "year"]).agg(n=("ID", "size"), n_AB=("tAB", "sum"), set_E=("E", "sum"),
                                        d_obs_op_p50=("d_obs_op", "median"))
         .reset_index())
    t.to_csv(GO / "inv_units_by_year.csv", index=False)
    return t


def bins_half_degree(c):
    """Power for a Q2-type depth test: number of 0.5 deg bins with >= 20 set-E events (Q2 decision units) and >= 40
    events per unit (Gorda gate minimum). Counts only."""
    e = c[set_e(c) & c.unit.ne("")].copy()
    e["bin"] = (np.floor(e.lon / 0.5).astype(int).astype(str) + "_" + np.floor(e.lat / 0.5).astype(int).astype(str))
    g = e.groupby(["unit", "bin"]).size().rename("n").reset_index()
    t = g.groupby("unit").agg(bins=("bin", "size"), bins_ge20=("n", lambda x: int((x >= 20).sum())),
                              events_in_bins_ge20=("n", lambda x: int(x[x >= 20].sum()))).reset_index()
    t.to_csv(GO / "inv_bins.csv", index=False)
    say("0.5 deg bins with >= 20 set-E events:\n" + t.to_string(index=False))
    return t


# ------------------------------------------------------------------ 2. stations
def station_geometry(c, st, picks):
    """Per unit and Cascadia Initiative year: OBS operating within 50 km of the unit's events (median over events of the
    count), NEPTUNE/land stations picked, pick counts of the NV (NEPTUNE) stations."""
    obs = st[st.elev < 0]
    rows = []
    yrs = P.CI_YEARS if hasattr(P, "CI_YEARS") else None
    import pbv2_common as V
    for u in UNITS:
        d = c[c.unit == u]
        if not len(d):
            continue
        for yname, (a, b) in V.CI_YEARS.items():
            k = d[(d.t >= pd.Timestamp(a, tz="UTC")) & (d.t < pd.Timestamp(b, tz="UTC"))]
            if not len(k):
                rows.append(dict(unit=u, period=yname, n=0))
                continue
            t0, t1 = pd.Timestamp(a).value / 1e9, pd.Timestamp(b).value / 1e9
            on = obs[(obs.s0 < t1) & (obs.s1 > t0)]
            lat0, lon0 = k.lat.median(), k.lon.median()
            dd = P.hav(lat0, lon0, on.lat.values, on.lon.values)
            rows.append(dict(unit=u, period=yname, n=len(k), n_AB=int(k.tier.isin(["A", "B"]).sum()),
                             obs_within_50km_of_centre=int((dd <= 50).sum()),
                             obs_within_100km_of_centre=int((dd <= 100).sum()),
                             d_obs_op_p50=float(k.d_obs_op.median()),
                             share_obs15=float((k.d_obs_op <= 15).mean())))
    t = pd.DataFrame(rows)
    t.to_csv(GO / "inv_station_geometry.csv", index=False)
    # NEPTUNE / ONC stations in the picks (all NV stations)
    p = picks
    nv = (p[p.station.str.endswith(".NV")].groupby("station")
          .agg(n_picks=("phase", "size"), n_events=("event_ID", "nunique"), first=("pick_datetime", "min"),
               last=("pick_datetime", "max")).reset_index())
    stc = st.drop_duplicates("code").set_index("code")
    nv["lat"] = nv.station.map(stc.lat)
    nv["lon"] = nv.station.map(stc.lon)
    nv["elev_m"] = nv.station.map(stc.elev)
    nv.to_csv(GO / "inv_neptune_picks.csv", index=False)
    say("NEPTUNE (NV) stations in the v6.1 picks:\n" + nv.to_string(index=False))
    # events of each northern unit that have a pick on an Endeavour station (KEMF.NV or NCHR.NV)
    end = set(p.loc[p.station.isin(["KEMF.NV", "NCHR.NV"]), "event_ID"].astype(int))
    c["has_endeavour_pick"] = c.ID.astype(int).isin(end)
    nc27 = set(p.loc[p.station.eq("NC27.NV"), "event_ID"].astype(int))
    c["has_nc27_pick"] = c.ID.astype(int).isin(nc27)
    c["d_kemf"] = P.hav(c.lat.values, c.lon.values, 47.94956, -129.098691)
    c["d_nc27"] = P.hav(c.lat.values, c.lon.values, 47.76258, -127.758102)
    c["AB"] = c.tier.isin(["A", "B"])
    c["near_nv"] = (c.d_kemf <= 30) | (c.d_nc27 <= 30)
    c["AB_near_nv"] = c.AB & c.near_nv
    e = (c[c.unit.ne("")].groupby("unit")
         .agg(n=("ID", "size"), with_endeavour_pick=("has_endeavour_pick", "sum"),
              with_nc27_pick=("has_nc27_pick", "sum"),
              within_15km_kemf=("d_kemf", lambda x: int((x <= 15).sum())),
              within_30km_kemf=("d_kemf", lambda x: int((x <= 30).sum())),
              within_15km_nc27=("d_nc27", lambda x: int((x <= 15).sum())),
              within_30km_nc27=("d_nc27", lambda x: int((x <= 30).sum())),
              AB_within_30km_kemf_or_nc27=("AB_near_nv", "sum"))
         .reset_index())
    e.to_csv(GO / "inv_endeavour_pick_share.csv", index=False)
    say("events with a KEMF/NCHR pick:\n" + e.to_string(index=False))
    return t, nv, e


# ------------------------------------------------------------------ 3. external catalogs: coverage and overlap
def ext_coverage(c):
    """Per external catalog and unit: event count in the unit's footprint (segment rule at the external epicentre),
    years, fraction of fixed/default depths, and how many of our events match it (|dt| <= 5 s, <= 25 km; one-to-one
    greedy matcher of the Gorda gate; counts only)."""
    rows, mrows = [], []

    def seg_of(lon, lat):
        df = pd.DataFrame({"lon": np.asarray(lon, float), "lat": np.asarray(lat, float), "depth": np.nan})
        df["region"] = G.region(df.lat.values, df.lon.values)
        s = P.assign_segments(df)
        return C.unit_of(s.seg.values, df.lat.values)

    cats = {}
    k2 = C.krauss(2)
    k1 = C.krauss(1)
    cats["Krauss v2 (NV, 2016-07 to 2023-12)"] = (k2, k2.lat, k2.lon, k2.depth, (k2.dtype == 1))
    cats["Krauss v1 (1995, 2003-06, 2016-21)"] = (k1, k1.lat, k1.lon, k1.depth, (k1.dtype == 1))
    try:
        nr = C.nrcan()
        cats["NRCan (GSC bulletin)"] = (nr, nr.Latitude, nr.Longitude, nr["Depth/km"],
                                        nr["Depth/km"].round(2).isin([0.0, 1.0, 5.0, 10.0, 15.0, 20.0, 33.0]))
    except ValueError:
        say("NRCan not available")
    import os
    for box in ("north", "south"):
        try:
            if os.environ.get("PE_SKIP_ISC"):
                raise ValueError("skipped (PE_SKIP_ISC)")
            isc = C.isc(box)
            cats[f"ISC Bulletin ({box})"] = (isc, isc.Latitude, isc.Longitude, isc["Depth/km"],
                                             isc["Depth/km"].round(2).isin([0.0, 10.0, 33.0, 35.0]))
        except ValueError:
            say(f"ISC {box} not available")
        try:
            cc = C.comcat(box)
            cats[f"ComCat ({box})"] = (cc, cc.latitude, cc.longitude, cc.depth,
                                       cc.depth.round(2).isin([0.0, 5.0, 10.0, 33.0]))
        except ValueError:
            say(f"ComCat {box} not available")
        try:
            g = C.gcmt(box)
            cats[f"GCMT ({box})"] = (g, g.lat, g.lon, g.depth, g.depth.round(1).isin([10.0, 12.0, 15.0, 33.0]))
        except Exception as e:  # noqa: BLE001
            say(f"GCMT {box} not available: {e}")
    for box in ("north", "south"):
        eh = C.ehb(box)
        cats[f"ISC-EHB ({box})"] = (eh, eh.lat, eh.lon, eh.depth, eh.depfix)
    nk = pd.read_csv(C.NIKSEJEL)
    nk.columns = ["date", "time", "lat", "lon", "depth", "magtype", "mag"]
    nk["te"] = G.ts(nk.date + "T" + nk.time)
    nk["t"] = pd.to_datetime(nk.te, unit="s", utc=True)
    cats["Niksejel & Zhang 2026"] = (nk, nk.lat, nk.lon, nk.depth, pd.Series(False, index=nk.index))
    gg = pd.read_csv(C.GONG, usecols=["EVID", "Lat", "Lon", "Depth", "Time"])
    gg["t"] = pd.to_datetime(gg.Time, utc=True, format="mixed")
    cats["Gong & Lee 2025 GrowClust"] = (gg, gg.Lat, gg.Lon, gg.Depth, pd.Series(False, index=gg.index))
    for name, (d, lat, lon, dep, fixed) in cats.items():
        u = seg_of(lon.values, lat.values)
        d = d.assign(unit=u, fixed=np.asarray(fixed, bool))
        tt = d.t if "t" in d else None
        for un in UNITS:
            k = d[d.unit == un]
            if not len(k):
                continue
            rows.append(dict(catalog=name, unit=un, n=len(k), first=str(k.t.min())[:10], last=str(k.t.max())[:10],
                             n_2010_2016=int(((k.t >= pd.Timestamp(C.T_CAT[0], tz="UTC")) &
                                              (k.t < pd.Timestamp(C.T_CAT[1], tz="UTC"))).sum()),
                             share_fixed_depth=float(k.fixed.mean())))
        # matching with ours inside 2010-2016 (all units at once, then counted by our unit)
        if "te" not in d:
            d["te"] = d.t.astype("int64").to_numpy() / 1e9
        w = d[(d.t >= pd.Timestamp(C.T_CAT[0], tz="UTC")) & (d.t < pd.Timestamp(C.T_CAT[1], tz="UTC"))]
        if not len(w):
            continue
        a = c[c.unit.ne("")]
        mm = G.match(a.te.values, a.lat.values, a.lon.values, w.te.values, np.asarray(lat.loc[w.index], float),
                     np.asarray(lon.loc[w.index], float))
        ia = mm.ia.values.astype(int) if len(mm) else np.array([], dtype=int)
        ib = mm.ib.values.astype(int) if len(mm) else np.array([], dtype=int)
        au = a.unit.values[ia]
        aab = a.tier.isin(["A", "B"]).values[ia].astype(bool)
        aE = set_e(a).values[ia].astype(bool)
        bfix = w.fixed.values[ib].astype(bool)
        for un in UNITS:
            sel = au == un
            mrows.append(dict(catalog=name, unit=un, matched=int(sel.sum()), matched_AB=int((sel & aab).sum()),
                              matched_setE=int((sel & aE).sum()),
                              matched_setE_free_ext_depth=int((sel & aE & ~bfix).sum()),
                              ours_in_unit=int((a.unit == un).sum())))
    cov = pd.DataFrame(rows)
    mt = pd.DataFrame(mrows)
    cov.to_csv(GO / "inv_external_coverage.csv", index=False)
    mt.to_csv(GO / "inv_external_matches.csv", index=False)
    say("external coverage:\n" + cov.to_string(index=False))
    say("matches (counts):\n" + mt[mt.matched > 0].to_string(index=False))
    return cov, mt, cats


def kemf_overlap(c):
    """KEMF single-station catalog (Krauss et al. 2025; time, S-P range, moment) against our events: counts of our
    events with a KEMF event within 3 s of the predicted KEMF arrival-time difference (origin-time match |dt| <= 5 s)
    and our epicentral distance to KEMF. No range or depth comparison is computed."""
    k = C.kemf_single_station()
    kemf = (47.94956, -129.098691)
    a = c[c.unit.ne("") & (c.t >= k.t.min()) & (c.t <= k.t.max())].copy()
    a["d_kemf"] = P.hav(a.lat.values, a.lon.values, kemf[0], kemf[1])
    near = a[a.d_kemf <= 100]
    o = np.argsort(k.te.values)
    kt = k.te.values[o]
    i = np.searchsorted(kt, near.te.values)
    best = np.full(len(near), np.inf)
    for j in (i - 1, i, i + 1):
        jj = np.clip(j, 0, len(kt) - 1)
        best = np.minimum(best, np.abs(kt[jj] - near.te.values))
    near = near.assign(kemf_dt=best, kemf_match=best <= 5.0)
    t = (near.groupby("unit").agg(ours_within_100km=("ID", "size"), matched=("kemf_match", "sum"),
                                  matched_AB=("kemf_match", lambda x: int((x & near.loc[x.index, "tier"]
                                                                           .isin(["A", "B"])).sum())),
                                  d_kemf_p50=("d_kemf", "median"))
         .reset_index())
    t.to_csv(GO / "inv_kemf_overlap.csv", index=False)
    say(f"KEMF single-station catalog: {len(k)} events {k.t.min()} - {k.t.max()}; range p50 "
        f"{k.range_km.median():.1f} km, p90 {k.range_km.quantile(0.9):.1f} km")
    say("KEMF overlap:\n" + t.to_string(index=False))
    return t, k


def moment_tensors(c, cats):
    """Moment tensors by unit: ComCat MT table (wt_figs2, all products; counted per event id) and GCMT. Counts by
    magnitude and by period."""
    m = pd.read_csv(C.COMCAT_MT)
    m["t"] = pd.to_datetime(m.time, utc=True, format="ISO8601")
    df = pd.DataFrame({"lon": m.lon, "lat": m.lat, "depth": np.nan})
    df["region"] = G.region(df.lat.values, df.lon.values)
    s = P.assign_segments(df)
    m["unit"] = C.unit_of(s.seg.values, df.lat.values)
    ev = m.drop_duplicates("id")
    rows = []
    for un in UNITS:
        k = ev[ev.unit == un]
        g = pd.DataFrame()
        for box in ("north", "south"):
            key = f"GCMT ({box})"
            if key in cats:
                gd = cats[key][0]
                df2 = pd.DataFrame({"lon": gd.lon, "lat": gd.lat, "depth": np.nan})
                df2["region"] = G.region(df2.lat.values, df2.lon.values)
                gs = P.assign_segments(df2)
                gd = gd.assign(unit=C.unit_of(gs.seg.values, df2.lat.values))
                g = pd.concat([g, gd[gd.unit == un]])
        g = g.drop_duplicates("name") if len(g) else g
        prod = m[m.unit == un]
        us = prod[prod.mt_source == "us"]
        usr = us[us.mt_type.isin(["Mwr", "Mww", "Mwb", "Mwc"])]
        dflt = usr.mt_depth.round(1).isin([10.0, 11.5, 12.0, 15.0, 33.0])
        rows.append(dict(unit=un, comcat_mt_events=len(k),
                         us_mt_events=int(us.id.nunique()), us_Mwr_events=int(us[us.mt_type == "Mwr"].id.nunique()),
                         nc_mt_events=int(prod[prod.mt_source == "nc"].id.nunique()),
                         us_products=len(usr), us_products_share_default_depth=float(dflt.mean()) if len(usr) else np.nan,
                         us_events_with_a_nondefault_depth=int(usr[~dflt].id.nunique()),
                         comcat_mt_2010_2016=int(((k.t >= "2010-01-01") & (k.t < "2017-01-01")).sum()),
                         comcat_mt_sources=";".join(sorted(m[m.unit == un].mt_source.unique())),
                         gcmt_events=len(g),
                         gcmt_2010_2016=int(((g.t >= pd.Timestamp("2010-01-01", tz="UTC")) &
                                             (g.t < pd.Timestamp("2017-01-01", tz="UTC"))).sum()) if len(g) else 0,
                         gcmt_mw_max=float(g.mw.max()) if len(g) else np.nan,
                         gcmt_share_depth_12km=float((g.depth == 12).mean()) if len(g) else np.nan))
    t = pd.DataFrame(rows)
    t.to_csv(GO / "inv_moment_tensors.csv", index=False)
    say("moment tensors:\n" + t.to_string(index=False))
    return t


# ------------------------------------------------------------------ 4. thermal-model inputs
def thermal_inputs(c):
    """Plate age (Seton et al. 2020) at the events of each unit and the registered HSC/GDH1 600 and 800 C isotherm
    depths at those ages (below the seafloor). Inputs only: never compared with event depths here. Heat-flow sites
    (GHFDB R2024) within 25 km of a unit's events."""
    age = Q.Grid(C.AGE)
    rows = []
    for un in UNITS:
        d = c[c.unit == un]
        if not len(d):
            continue
        a = age(d.lon.values, d.lat.values)
        r = dict(unit=un, n=len(d), age_p10=q(a, 10), age_p50=q(a, 50), age_p90=q(a, 90),
                 share_age_nan=float(np.isnan(a).mean()))
        for model in ("HSC", "GDH1"):
            p = Q.THERMAL[model]
            for T in (600.0, 800.0):
                z = Q.isotherm_depth(T / p["Tm"], Q.a_of(np.array([r["age_p10"], r["age_p50"], r["age_p90"]]),
                                                         p["kappa"]), L=p["L"])
                r[f"z{int(T)}_{model}_at_age_p10_p50_p90"] = "/".join(f"{v:.1f}" for v in z)
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(GO / "inv_thermal_inputs.csv", index=False)
    say("thermal inputs:\n" + t.to_string(index=False))
    # heat flow sites in both boxes
    hf = Q.heat_flow_table()                     # GHFDB R2024 rows, 37-52 N, 133-120 W (Q2 reader)
    hrows = []
    from scipy.spatial import cKDTree
    for un in UNITS:
        d = c[c.unit == un]
        if not len(d):
            continue
        tr = cKDTree(P.ecef(d.lon.values, d.lat.values))
        dd, _ = tr.query(P.ecef(hf.lon.values, hf.lat.values))
        near = hf[dd <= 25.0]
        hrows.append(dict(unit=un, hf_sites_within_25km=len(near), hf_q_p50=q(near.q, 50), hf_q_p10=q(near.q, 10),
                          hf_q_p90=q(near.q, 90)))
    ht = pd.DataFrame(hrows)
    ht.to_csv(GO / "inv_heat_flow.csv", index=False)
    say("heat flow:\n" + ht.to_string(index=False))
    hf_box = hf[[any((r.lon >= b[0]) & (r.lon <= b[1]) & (r.lat >= b[2]) & (r.lat <= b[3]) for b in C.BOX.values())
                 for r in hf.itertuples()]]
    hf_box.to_csv(C.WORK / "heat_flow_boxes.csv", index=False)
    # ODP Leg 168 eastern-flank transect (Davis et al. 1999): sites counted in a box around it (approximate box)
    odp = hf[(hf.lat >= 47.55) & (hf.lat <= 47.95) & (hf.lon >= -128.95) & (hf.lon <= -127.55)]
    say(f"GHFDB sites in the box 47.55-47.95 N, 128.95-127.55 W (ODP Leg 168 eastern-flank transect area): {len(odp)}"
        f"; environments {odp.environment.value_counts().head(5).to_dict()}")
    gp = hf[(hf.lat >= 40.5) & (hf.lat <= 42.8) & (hf.lon >= -127.3) & (hf.lon <= -124.9)]
    say(f"GHFDB sites in the Gorda plate box 40.5-42.8 N, 127.3-124.9 W: {len(gp)}; environments "
        f"{gp.environment.value_counts().head(5).to_dict()}")
    return t, ht


# ------------------------------------------------------------------ 5. sequences (counts)
def mainshocks():
    """M >= 5 ComCat events 2009-09 to 2016-12 in both boxes (for Gardner-Knopoff windows)."""
    ms = pd.concat([C.comcat("north"), C.comcat("south")], ignore_index=True)
    ms = ms[(ms.mag >= 5.0) & (ms.t >= pd.Timestamp("2009-09-01", tz="UTC")) &
            (ms.t < pd.Timestamp("2017-01-01", tz="UTC"))].copy()
    ms = ms.rename(columns={"latitude": "lat", "longitude": "lon"})
    df = pd.DataFrame({"lon": ms.lon.values, "lat": ms.lat.values, "depth": np.nan})
    df["region"] = G.region(df.lat.values, df.lon.values)
    s = P.assign_segments(df)
    ms["unit"] = C.unit_of(s.seg.values, df.lat.values)
    ms["seg"] = s.seg.values
    ms = ms[["id", "time", "lat", "lon", "depth", "mag", "magType", "unit", "seg", "te"]].reset_index(drop=True)
    ms.to_csv(GO / "inv_mainshocks_M5.csv", index=False)
    say(f"M>=5 ComCat 2009-09..2016: {len(ms)} events; by unit {ms.unit.value_counts().to_dict()}")
    return ms


def power(t):
    """Power from counts. b-value: Aki (1965) standard error b/sqrt(N) (Shi & Bolt 1982 is similar for large N); the N
    needed per unit to resolve a b difference of 0.2 or 0.3 at about 2 sigma with b near 1. Depth D90: the Gorda gate
    minimum (one 0.5 deg unit with >= 20 events, >= 40 events per segment)."""
    b = 1.0
    rows = []
    for _, r in t.iterrows():
        for m in (2.0, 2.5, 3.0):
            n = r[f"M_ge_{m}"]
            se = b / np.sqrt(n) if n > 0 else np.inf
            rows.append(dict(unit=r.unit, M_threshold=m, N=int(n), b_se_if_b1=se,
                             resolves_db_0p3_2sigma=bool(np.sqrt(2) * 2 * se <= 0.3),
                             resolves_db_0p2_2sigma=bool(np.sqrt(2) * 2 * se <= 0.2)))
    p = pd.DataFrame(rows)
    p.to_csv(GO / "inv_power_bvalue.csv", index=False)
    need = {db: int(np.ceil((2 * np.sqrt(2) * b / db) ** 2)) for db in (0.2, 0.3)}
    say(f"N per unit needed (Aki SE, two units, 2 sigma): {need}")
    return p, need


def mt_calibration_counts():
    """Counts for a moment-tensor depth calibration (draft rule K2): ComCat MT events at Blanco inside the Lange et al.
    (2026) OBS window that match a Lange absolute event (|dt| <= 5 s, <= 25 km), and Gorda/Mendocino MT events that
    match a Niksejel & Zhang event located within 15 km of an operating OBS. Counts by agency only; no depth
    difference is computed."""
    m = pd.read_csv(C.COMCAT_MT)
    m["te"] = pd.to_datetime(m.time, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9
    df = pd.DataFrame({"lon": m.lon, "lat": m.lat, "depth": np.nan})
    df["region"] = G.region(df.lat.values, df.lon.values)
    m["seg"] = P.assign_segments(df).seg.values
    rows = []
    L = G.lange("ABSOLUTE")
    bl = m[m.seg.eq("BL")].drop_duplicates("id").reset_index(drop=True)
    mm = G.match(bl.te.values, bl.lat.values, bl.lon.values, L.te.values, L.lat.values, L.lon.values)
    for src in ("us", "nc"):
        k = bl[bl.mt_source == src]
        mk = mm[mm.ia.isin(k.index)] if len(mm) else mm
        rows.append(dict(reference="Lange 2026 absolute (Blanco OBS)", mt_agency=src, mt_events_in_segment=len(k),
                         mt_events_in_reference_window=int(((k.te >= L.te.min()) & (k.te <= L.te.max())).sum()),
                         matched=len(mk)))
    nk = G.niksejel()
    st = C.stations()
    nk["d_obs"] = G.nearest_station(nk.te.values, nk.lat.values, nk.lon.values, st, obs_only=True)
    near = nk[nk.d_obs <= 15].reset_index(drop=True)
    gm = m[m.seg.isin(["GP", "MFZ", "MTJ"])].drop_duplicates("id").reset_index(drop=True)
    mm = G.match(gm.te.values, gm.lat.values, gm.lon.values, near.te.values, near.lat.values, near.lon.values)
    for src in ("us", "nc"):
        k = gm[gm.mt_source == src]
        mk = mm[mm.ia.isin(k.index)] if len(mm) else mm
        rows.append(dict(reference="Niksejel & Zhang 2026, events <= 15 km from an operating OBS", mt_agency=src,
                         mt_events_in_segment=len(k),
                         mt_events_in_reference_window=int(((k.te >= near.te.min()) & (k.te <= near.te.max())).sum()),
                         matched=len(mk)))
    # northern MT events by period and magnitude band (counts)
    df = pd.DataFrame({"lon": m.lon, "lat": m.lat, "depth": np.nan})
    df["region"] = G.region(df.lat.values, df.lon.values)
    m["unit"] = C.unit_of(m.seg.values, df.lat.values)
    ev = m.drop_duplicates("id")
    ev = ev.assign(decade=(pd.to_datetime(ev.time, utc=True, format="ISO8601").dt.year // 5 * 5),
                   mband=pd.cut(ev.mag, [0, 4, 4.5, 5, 5.5, 9], right=False).astype(str))
    t2 = (ev[ev.unit.isin(["N-EXP", "N-JP", "S-GP", "S-MFZ", "N-EXR", "N-SOV"])]
          .groupby(["unit", "mt_source", "mband"]).size().rename("events").reset_index())
    t2.to_csv(GO / "inv_mt_by_magnitude.csv", index=False)
    # cross-method overlap (counts): us MT events that also have a GCMT centroid (|dt| <= 30 s, <= 60 km) or an ISC-EHB
    # free-depth hypocentre (DEPFIX false, |dt| <= 10 s, <= 50 km)
    gc = pd.concat([C.gcmt("north"), C.gcmt("south")], ignore_index=True)
    gc["te"] = gc.t.astype("int64").to_numpy() / 1e9
    eh = pd.concat([C.ehb("north"), C.ehb("south")], ignore_index=True)
    ehf = eh[~eh.depfix].reset_index(drop=True)
    xrows = []
    for un in ["S-GP", "S-MFZ", "N-EXP", "N-EXR", "N-SOV", "N-JP"]:
        for src in ("us", "nc"):
            k = ev[(ev.unit == un) & (ev.mt_source == src)].reset_index(drop=True)
            if not len(k):
                continue
            k_te = pd.to_datetime(k.time, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9
            a = G.match(k_te, k.lat.values, k.lon.values, gc.te.values, gc.lat.values, gc.lon.values, 30.0, 60.0)
            b = G.match(k_te, k.lat.values, k.lon.values, ehf.te.values, ehf.lat.values, ehf.lon.values, 10.0, 50.0)
            xrows.append(dict(unit=un, mt_agency=src, mt_events=len(k), with_gcmt=len(a), with_ehb_free_depth=len(b),
                              with_both=len(set(a.ia) & set(b.ia)) if len(a) and len(b) else 0))
    xt = pd.DataFrame(xrows)
    xt.to_csv(GO / "inv_mt_cross_method.csv", index=False)
    say("MT cross-method overlap (counts):\n" + xt.to_string(index=False))
    t = pd.DataFrame(rows)
    t.to_csv(GO / "inv_mt_calibration_counts.csv", index=False)
    say("MT calibration counts:\n" + t.to_string(index=False))
    say("MT events by unit, agency, magnitude band:\n" + t2.to_string(index=False))
    return t


def main():
    GO.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    say(f"plate_ends_inventory {C.now()} git {C.git_head()}")
    c = C.ours()
    st = C.stations()
    c["d_obs_op"] = G.nearest_station(c.te.values, c.lat.values, c.lon.values, st, obs_only=True)
    ms = mainshocks()
    ms_g = ms.rename(columns={"mag": "mag"})
    c["in_gk"] = G.in_sequence(c.te.values, c.lat.values, c.lon.values, ms_g, kind="gk")
    c[c.unit.ne("")][["ID", "unit", "seg", "lat", "lon", "tier", "te", "year", "dist_min", "d_obs_op", "in_gk",
                      "sig_z", "h_max", "M"]].to_parquet(C.WORK / "units_events.parquet")
    t = counts_ours(c)
    by_year(c)
    bins_half_degree(c)
    picks = C.picked_stations()
    station_geometry(c, st, picks)
    cov, mt, cats = ext_coverage(c)
    kemf_overlap(c)
    moment_tensors(c, cats)
    thermal_inputs(c)
    power(t)
    mt_calibration_counts()
    (C.WORK / "inventory.log").write_text("\n".join(LOG) + "\n")
    meta = dict(time=C.now(), git=C.git_head(), segments_md5=C.SEG_MD5, catalog=str(C.CAT),
                note="counts only; no depth percentile of any unit computed")
    (GO / "inv_meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
