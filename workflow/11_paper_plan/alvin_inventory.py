"""D-B119 (3) step 2: inventory of the v6.1 events near the Alvin Canyon fault and of independent catalogs.

ALLOWED (scoping): counts per zone, tier and year; location quality (sig_z, h_max, gap, picks, station distances);
v4 -> v6.1 shifts; magnitudes as counts above fixed thresholds; which independent catalogs and mechanisms exist (counts,
ids, dates; NOT their strike/dip/rake); time-and-epicentre matching to independent catalogs (counts only).
NOT COMPUTED: depth relative to any interface model, absolute depth distributions of the zones, mechanism classes,
cluster orientation, b-values, swarm/repeater statistics. Depth columns are read only to pass them through untouched to
the frozen per-event table used later by the registered test (alvin_zone_events.csv.gz, md5 logged).

Run: python -I alvin_inventory.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

import alvin_common as A                # noqa: E402

OUT = A.BIG
MATCH_DT, MATCH_DH = 5.0, 20.0          # s, km: same event in two catalogs (origin time and epicentre only)
M_THRESH = (1.0, 1.5, 2.0, 2.5, 3.0)


def q(x, p):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if len(x) else np.nan


def match(ta, la, loa, tb, lb, lob):
    """For each event of A: True when an event of B is within MATCH_DT s and MATCH_DH km (epicentres)."""
    ta, tb = np.asarray(ta, float), np.asarray(tb, float)
    o = np.argsort(tb)
    tb, lb, lob = tb[o], np.asarray(lb)[o], np.asarray(lob)[o]
    out = np.zeros(len(ta), bool)
    for i in range(len(ta)):
        j0, j1 = np.searchsorted(tb, ta[i] - MATCH_DT), np.searchsorted(tb, ta[i] + MATCH_DT)
        if j1 > j0 and (A.hav(la[i], loa[i], lb[j0:j1], lob[j0:j1]) <= MATCH_DH).any():
            out[i] = True
    return out


def epoch(s):
    return pd.to_datetime(s, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9


def morton2018():
    """Table S1 of Morton, Bilek & Rowe (2018) GSA DR 2018361 (CC BY-NC 4.0): date, time, lat, lon, cluster label.
    Depth is parsed but not used in scoping."""
    import pymupdf
    doc = pymupdf.open(str(A.MORTON))
    L = [ln.strip() for p in doc for ln in p.get_text().splitlines()]
    heads = {"Seamount Events": "S", "Northern Cluster Events": "N", "Non-Cluster Events": "other"}
    cur, rows = None, []
    for i, ln in enumerate(L):
        if ln in heads:
            cur = heads[ln]
            continue
        if ln.startswith("*T indicates"):
            cur = None
        if cur and re.match(r"^\d\d/\d\d/\d\d$", ln):
            try:
                tm, la, lo = L[i + 1], float(L[i + 2]), float(L[i + 3])
                rows.append(dict(date=ln, time=tm, lat=la, lon=lo, m_cluster=cur))
            except (ValueError, IndexError):
                continue
    m = pd.DataFrame(rows)
    m["t"] = pd.to_datetime("20" + m.date.str[6:8] + "-" + m.date.str[0:2] + "-" + m.date.str[3:5] + "T" + m.time,
                            utc=True, format="ISO8601")
    return m


def main():
    A.log("catalog")
    c = A.catalog_box()
    c["zone"] = A.zone_of(c.lat.values, c.lon.values)
    g = A.geometry()
    se = g["alvin_canyon"]["se_tip"]
    c["d_tip_km"] = A.hav(c.lat.values, c.lon.values, se[1], se[0])
    c["in_tip"] = c.d_tip_km <= A.TIP_R_KM
    z = c[(c.zone != "") | c.in_tip].copy()
    A.log("events in zones", (z.zone != "").sum(), "in tip zone", z.in_tip.sum())

    # stations operating; nearest any / OBS / land
    st = A.stations()
    for w in ("any", "obs", "land"):
        z[f"near_{w}_km"] = A.nearest_station(z.t.values, z.lat.values, z.lon.values, st, w)

    # picks: P and S counts, nearest S station
    A.log("picks")
    ids = set(z.ID.astype(int))
    pk = []
    for ch in pd.read_csv(A.PICKS, usecols=[0, 4, 5], skipinitialspace=True, chunksize=2_000_000):
        ch.columns = ["ID", "station", "phase"]
        pk.append(ch[ch.ID.isin(ids)])
    pk = pd.concat(pk)
    sc = st.drop_duplicates("code").set_index("code")
    pk["slat"], pk["slon"] = pk.station.map(sc.lat), pk.station.map(sc.lon)
    pk = pk.merge(z[["ID", "lat", "lon"]], on="ID")
    pk["dist"] = A.hav(pk.lat.values, pk.lon.values, pk.slat.values, pk.slon.values)
    pk["obs"] = pk.station.map(sc.obs).fillna(False).astype(bool)
    agg = pk.groupby("ID").agg(nP=("phase", lambda s: int((s == "P").sum())),
                               nS=("phase", lambda s: int((s == "S").sum())))
    sS = pk[pk.phase == "S"].groupby("ID").dist.min().rename("nearest_S_km")
    nobs = pk[pk.obs].groupby("ID").station.nunique().rename("n_obs_sta")
    z = z.merge(agg, left_on="ID", right_index=True, how="left").merge(sS, left_on="ID", right_index=True, how="left")
    z = z.merge(nobs, left_on="ID", right_index=True, how="left")
    z["n_obs_sta"] = z.n_obs_sta.fillna(0).astype(int)
    z["S_within_25km"] = z.nearest_S_km <= 25.0

    # stations that recorded each zone, per deployment year (picks, not epicentral geometry)
    pk = pk.merge(z[["ID", "zone", "dep_year"]], on="ID")
    sta_year = (pk[pk.zone != ""].groupby(["zone", "dep_year", "station"])
                .agg(n_picks=("phase", "size"), n_S=("phase", lambda s: int((s == "S").sum())),
                     dist_km=("dist", "median"), obs=("obs", "first")).reset_index())
    sta_year.to_csv(OUT / "inventory_stations_by_zone_year.csv", index=False, float_format="%.1f")

    # ---------------------------------------------------------------- tables
    zz = z[z.zone != ""]
    t_tier = pd.crosstab(zz.zone, zz.tier).reindex(columns=list("ABCD"), fill_value=0)
    t_tier["all"] = t_tier.sum(axis=1)
    t_year = pd.crosstab(zz.zone, zz.year)
    t_dep = pd.crosstab(zz.zone, zz.dep_year)
    t_tierAB_year = pd.crosstab(zz[zz.tier.isin(["A", "B"])].zone, zz[zz.tier.isin(["A", "B"])].year)
    rows = []
    for k, d in list(zz.groupby("zone")) + [("TIP", z[z.in_tip])]:
        r = dict(zone=k, n=len(d), n_AB=int(d.tier.isin(["A", "B"]).sum()))
        for col in ("sig_z", "h_max", "ell_len3", "gap", "nphs", "n_sta", "near_any_km", "near_obs_km", "near_land_km",
                    "nearest_S_km", "nS", "nP", "n_obs_sta", "rms"):
            r[f"{col}_med"] = q(d[col], 50)
        for col in ("sig_z", "near_any_km"):
            r[f"{col}_q10"], r[f"{col}_q90"] = q(d[col], 10), q(d[col], 90)
        r["frac_sig_z_le2"] = float((d.sig_z <= 2).mean())
        r["frac_sig_z_le3"] = float((d.sig_z <= 3).mean())
        r["frac_S_within_25km"] = float(d.S_within_25km.mean())
        r["frac_with_S"] = float((d.nS > 0).mean())
        r["frac_obs_recorded"] = float((d.n_obs_sta > 0).mean())
        r["n_floor_limited"] = int(d.floor_limited.fillna(False).astype(bool).sum())
        r["n_far_only"] = int(d.far_only.fillna(False).astype(bool).sum())
        r["n_five_phase"] = int(d.five_phase.fillna(False).astype(bool).sum())
        r["n_above_surface"] = int(d.above_surface.fillna(False).astype(bool).sum())
        r["depth_quality"] = d.depth_quality.value_counts().to_dict()
        r["n_event_flag"] = int(d.event_flag.notna().sum())
        r["shift_z_v4_med"] = q(d.shift_z_km, 50)
        r["shift_z_v4_q10"], r["shift_z_v4_q90"] = q(d.shift_z_km, 10), q(d.shift_z_km, 90)
        r["abs_shift_z_v4_med"] = q(np.abs(d.shift_z_km), 50)
        r["shift_h_v4_med"] = q(d.shift_h_km, 50)
        r["n_in_v4"] = int(d.v4_lat.notna().sum())
        r["shift_z_v51_med"] = q(d.shift_z_v51_km, 50)
        r["M_max"] = float(d.M.max())
        for m in M_THRESH:
            r[f"n_M_ge_{m}"] = int((d.M >= m).sum())
            r[f"n_AB_M_ge_{m}"] = int(((d.M >= m) & d.tier.isin(["A", "B"])).sum())
        r["n_with_comcat_id"] = int(d.comcat_id.notna().sum())
        r["n_with_Mw_mt"] = int(d.Mw_mt.notna().sum())
        r["first"], r["last"] = str(d.t.min())[:10], str(d.t.max())[:10]
        rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "inventory_zone_summary.csv", index=False, float_format="%.3f")

    # the per-event table for the registered test (depth passed through untouched; md5 logged)
    keep = ["ID", "time", "lat", "lon", "depth", "tier", "sig_z", "h_max", "ell_len3", "gap", "nphs", "n_sta", "M",
            "zone", "in_tip", "d_tip_km", "near_any_km", "near_obs_km", "near_land_km", "nP", "nS", "nearest_S_km",
            "n_obs_sta", "depth_quality", "floor_limited", "far_only", "five_phase", "event_flag", "shift_z_km",
            "shift_h_km", "comcat_id", "Mw_mt", "year", "dep_year"]
    z[keep].to_csv(OUT / "alvin_zone_events.csv.gz", index=False, float_format="%.5f")

    # box-wide counts on a 0.1 deg grid (as the PI's coarse grid), for context
    c["cell"] = (np.floor(c.lat / 0.1) * 0.1).round(1).astype(str) + "N_" + (np.floor(c.lon / 0.1) * 0.1).round(1).astype(str) + "E"
    top = c.groupby("cell").size().sort_values(ascending=False).head(15)

    # ---------------------------------------------------------------- independent catalogs (counts + matching)
    A.log("independent catalogs")
    ind = []
    cc = pd.read_csv(A.COMCAT)
    cc["t"] = pd.to_datetime(cc.time, utc=True, format="ISO8601")
    cc["zone"] = A.zone_of(cc.latitude.values, cc.longitude.values)
    cc["in_tip"] = A.hav(cc.latitude.values, cc.longitude.values, se[1], se[0]) <= A.TIP_R_KM
    c_all = A.catalog_box()          # full box for matching
    te_all = c_all.t.astype("int64").to_numpy() / 1e9
    for k in ["S", "N", "W"]:
        d = cc[cc.zone == k]
        inwin = d[(d.t >= A.W0) & (d.t < A.W1)]
        mt = match(inwin.t.astype("int64").to_numpy() / 1e9, inwin.latitude.values, inwin.longitude.values,
                   te_all, c_all.lat.values, c_all.lon.values) if len(inwin) else np.zeros(0, bool)
        ind.append(dict(catalog="ComCat (ANSS; PNSN = net uw)", zone=k, n_all_years=len(d),
                        n_pre2010=int((d.t < A.W0).sum()), n_2010_2016=len(inwin), n_post2016=int((d.t >= A.W1).sum()),
                        n_2010_2016_matched_v61=int(mt.sum()), mag_max=float(d.mag.max()) if len(d) else np.nan,
                        nets=",".join(sorted(d.net.astype(str).unique()))))
    cc[(cc.zone != "") | cc.in_tip].to_csv(OUT / "comcat_zone_events.csv", index=False)
    mo = morton2018()
    mo["zone"] = A.zone_of(mo.lat.values, mo.lon.values)
    me = match(mo.t.astype("int64").to_numpy() / 1e9, mo.lat.values, mo.lon.values, te_all, c_all.lat.values,
               c_all.lon.values)
    mo["matched_v61"] = me
    for k, d in mo.groupby("m_cluster"):
        ind.append(dict(catalog="Morton et al. 2018 Table S1 (CI subspace detection 2011-2015)", zone=f"their {k}",
                        n_all_years=len(d), n_2010_2016=len(d), n_2010_2016_matched_v61=int(d.matched_v61.sum()),
                        n_in_our_zone_S=int((d.zone == "S").sum()), n_in_our_zone_N=int((d.zone == "N").sum())))
    nz = pd.read_csv(A.NZ)
    nz.columns = ["date", "time", "lat", "lon", "depth", "magtype", "mag"]
    nz["t"] = pd.to_datetime(nz.date + "T" + nz.time, utc=True, format="ISO8601")
    nz["zone"] = A.zone_of(nz.lat.values, nz.lon.values)
    for k in ["S", "N", "W"]:
        d = nz[nz.zone == k]
        mt = match(d.t.astype("int64").to_numpy() / 1e9, d.lat.values, d.lon.values, te_all, c_all.lat.values,
                   c_all.lon.values) if len(d) else np.zeros(0, bool)
        ind.append(dict(catalog="Niksejel & Zhang 2026 (Zenodo 19003903)", zone=k, n_all_years=len(d),
                        n_2010_2016=int(((d.t >= A.W0) & (d.t < A.W1)).sum()), n_2010_2016_matched_v61=int(mt.sum()),
                        first=str(d.t.min())[:10] if len(d) else "", last=str(d.t.max())[:10] if len(d) else ""))
    indep = pd.DataFrame(ind)
    indep.to_csv(OUT / "inventory_independent_catalogs.csv", index=False)
    # reverse: our zone events that have an independent counterpart
    zz = z[z.zone != ""].copy()
    te_z = zz.t.astype("int64").to_numpy() / 1e9
    zz["in_comcat"] = match(te_z, zz.lat.values, zz.lon.values, cc.t.astype("int64").to_numpy() / 1e9,
                            cc.latitude.values, cc.longitude.values)
    zz["in_morton"] = match(te_z, zz.lat.values, zz.lon.values, mo.t.astype("int64").to_numpy() / 1e9, mo.lat.values,
                            mo.lon.values)
    zz["in_nz"] = match(te_z, zz.lat.values, zz.lon.values, nz.t.astype("int64").to_numpy() / 1e9, nz.lat.values,
                        nz.lon.values)
    rev = zz.groupby("zone")[["in_comcat", "in_morton", "in_nz"]].sum().astype(int)
    rev["n"] = zz.groupby("zone").size()

    # ---------------------------------------------------------------- mechanisms available (ids only)
    mts = []
    for src, f in (("ComCat moment-tensor", A.COMCAT_MT), ("ComCat focal-mechanism", A.COMCAT_FM)):
        for ft in json.loads(Path(f).read_text())["features"]:
            p, gg = ft["properties"], ft["geometry"]["coordinates"]
            mts.append(dict(source=src, id=ft["id"], time=pd.to_datetime(p["time"], unit="ms", utc=True),
                            lon=gg[0], lat=gg[1], mag=p["mag"], magType=p["magType"], types=p.get("types", "")))
    mts = pd.DataFrame(mts)
    mts["zone"] = A.zone_of(mts.lat.values, mts.lon.values)
    mts["d_tip_km"] = A.hav(mts.lat.values, mts.lon.values, se[1], se[0])
    mts["in_2010_2016"] = (mts.time >= A.W0) & (mts.time < A.W1)
    mts.sort_values("time").to_csv(OUT / "inventory_mechanisms_available.csv", index=False)
    f2 = pd.read_csv("/home/mdenolle/wt_figs2/data/focal/comcat_mt.csv", usecols=["id", "time", "lat", "lon", "mag",
                                                                                  "mt_source", "mt_type"])
    f2["zone"] = A.zone_of(f2.lat.values, f2.lon.values)

    # Track A DBSCAN membership (ids only; no Track A depth/orientation columns are read)
    mem = pd.read_csv(A.TRACKA_CLU / "dbscan_members_v61.csv")
    zz2 = zz.merge(mem, left_on="ID", right_on="event_id", how="left")
    dbs = zz2.groupby("zone").agg(n_in_dbscan=("cluster", lambda s: int(s.notna().sum())),
                                  n_dbscan_clusters=("cluster", lambda s: int(s.dropna().nunique())))

    res = dict(
        generated=pd.Timestamp.now(tz="America/Los_Angeles").strftime("%Y-%m-%d %H:%M:%S %Z"),
        catalog=str(A.CAT), catalog_md5=A.md5(A.CAT), geometry_md5=A.md5(A.GEOM),
        zone_events_md5=A.md5(OUT / "alvin_zone_events.csv.gz"),
        n_box=len(c), n_box_tier=c.tier.value_counts().to_dict(),
        tier=t_tier.to_dict(orient="index"), year=t_year.to_dict(orient="index"),
        dep_year=t_dep.to_dict(orient="index"), tierAB_year=t_tierAB_year.to_dict(orient="index"),
        top_cells=top.to_dict(), summary=summ.to_dict(orient="records"),
        independent=indep.to_dict(orient="records"), reverse_match=rev.to_dict(orient="index"),
        mechanisms=dict(n_box=len(mts), n_zone=mts.groupby("zone").size().to_dict(),
                        zone_rows=mts[(mts.zone != "") | (mts.d_tip_km <= A.TIP_R_KM)][
                            ["source", "id", "time", "mag", "magType", "zone", "in_2010_2016"]].astype(str).to_dict(
                            orient="records"),
                        figs2_comcat_mt_in_zones=f2[f2.zone != ""][["id", "time", "mag", "mt_source", "mt_type", "zone"]]
                        .astype(str).to_dict(orient="records")),
        dbscan=dbs.to_dict(orient="index"),
        n_tip_zone=int(z.in_tip.sum()), n_tip_and_S=int((z.in_tip & (z.zone == "S")).sum()),
        morton_n=len(mo), morton_by_cluster=mo.m_cluster.value_counts().to_dict(),
    )
    (OUT / "inventory.json").write_text(json.dumps(res, indent=1, default=str))
    A.log("wrote", OUT / "inventory.json")
    print(t_tier, "\n", t_year, "\n", t_dep, "\n", t_tierAB_year)
    print(summ.drop(columns=["depth_quality"]).T.to_string())
    print(indep.to_string()); print(rev); print(dbs); print(top)
    print(mts[(mts.zone != "") | (mts.d_tip_km <= A.TIP_R_KM)][["source", "id", "time", "mag", "magType", "zone"]])
    print(f2[f2.zone != ""][["id", "time", "mag", "mt_source", "zone"]])


if __name__ == "__main__":
    main()
