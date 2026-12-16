#!/usr/bin/env python
"""D-B214 (B): the v4B station set in 2010 and the station geometry behind offshore forearc traces FA-04 and FA-06
(plan EL-351). PI 2026-12-16 07:30 PST: "start the trace, the 2010 station set check".

1. Stations with v4B picks for offshore v4B earthquakes (ingest/v4B_events.parquet, EL-023 time fix,
   is_earthquake_v4b) by month of 2010; OBS flag from network 7D or OO, the seafloor column or elevation < 0.
2. Per event: nearest picked-station epicentral distance, azimuthal gap, pick count, picks within 150 km, for FA-04
   and FA-06 members (January 2010 and the rest), Blanco (labelled BL, 2012-2015, inside the Lange 2026 data box)
   and Axial (labelled AX).
3. Orientation: trace strike against the direction to the pick-weighted station centroid, the axis of the largest
   azimuthal gap and the principal axis of the members' epicentres (bootstrap over events, two seeds), for every FA
   trace as context. Thresholds declared here before the first run: 20 degrees, axis ratio 1.5.
Epicentres only (D-B211); descriptive, no p-values; nothing moved or dropped. Outputs on /wd1 only (private).
"""
import glob
import hashlib
import json
import os
import subprocess

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LightSource  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

R = "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream"
V4B = "/home/mdenolle/cascadia_obs_ensemble/data/catalog_v4B"
PICKS = f"{V4B}/Cascadia_picks_ver_2.csv"
RELOC = f"{V4B}/Cascadia_relocated_file_ver_2.csv"
EVENTS = f"{R}/ingest/v4B_events.parquet"
MEMBERS = f"{R}/FINAL_DB212/faults/work/members_FA.parquet"
TRACES = f"{R}/FINAL_DB212/faults/traces_offshore_v4B.csv"
LABELS = f"{R}/minimal/FINAL_DB210/v4B/events_labels.parquet"
STATIONS = "/wd1/mdenolle_data/picks_share/stations/stations_ver5_v6.csv"
RS2010 = f"{R}/FINAL_DB213/tj_fulltext/data/rollins2010_fig2ST_digitized_aftershocks.csv"
LANGE_DIR = "/wd1/mdenolle_data/external_geo/ngeo_lange2026_blanco"
GEBCO = "/wd1/mdenolle_data/external_geo/derived/gebco_subset/gebco_2026_cascadia.bil"
OUT = f"{R}/FINAL_DB214/station_2010"
FIGDIR = f"{R}/figs_DB214"
EPI = (-124.692, 40.652)  # 2010-01-10 M 6.5, Rollins and Stein 2010 Table 1
P80_KM = 22.04            # v4B spatial_sigma p80 (D-B212)
SEEDS = (20261216, 20261217)
NBOOT = 500
TOL = 20.0                # degrees, declared before the run
RATIO_MIN = 1.5
RE = 6371.0
JAN0, JAN1 = pd.Timestamp("2010-01-01"), pd.Timestamp("2010-02-01")


def hav(la1, lo1, la2, lo2):
    p1, p2 = np.radians(la1), np.radians(la2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lo2 - lo1) / 2) ** 2
    return 2 * RE * np.arcsin(np.sqrt(a))


def azim(la1, lo1, la2, lo2):
    p1, p2, dl = np.radians(la1), np.radians(la2), np.radians(lo2 - lo1)
    return np.degrees(np.arctan2(np.sin(dl) * np.cos(p2),
                                 np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl))) % 360


def axdiff(a, b):
    d = np.abs((np.asarray(a, float) - np.asarray(b, float)) % 180)
    return np.minimum(d, 180 - d)


def axial_mean(az, w=None):
    th = np.radians(2 * np.asarray(az, float))
    w = np.ones_like(th) if w is None else np.asarray(w, float)
    return (np.degrees(np.arctan2((w * np.sin(th)).sum(), (w * np.cos(th)).sum())) / 2) % 180


def pca_axis(lon, lat):
    x = (lon - lon.mean()) * 111.195 * np.cos(np.radians(lat.mean()))
    y = (lat - lat.mean()) * 111.195
    w, v = np.linalg.eigh(np.cov(np.vstack([x, y])))
    return np.degrees(np.arctan2(v[0, 1], v[1, 1])) % 180, float(np.sqrt(w[1] / max(w[0], 1e-12)))


def boot_axis(lon, lat, seed):
    rng = np.random.default_rng(seed)
    ref = pca_axis(lon, lat)[0]
    d = []
    for _ in range(NBOOT):
        i = rng.integers(0, len(lon), len(lon))
        d.append(((pca_axis(lon[i], lat[i])[0] - ref + 90) % 180) - 90)
    return (ref + np.percentile(d, 16)) % 180, (ref + np.percentile(d, 84)) % 180


def pct(s):
    s = pd.Series(s).dropna()
    return [float(s.median()), float(s.quantile(0.16)), float(s.quantile(0.84))] if len(s) else [np.nan] * 3


def save(df, name):
    p = f"{OUT}/{name}"
    df.to_csv(p, index=False)
    os.chmod(p, 0o600)
    print("wrote", p, len(df))


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    for d in (OUT, FIGDIR):
        os.makedirs(d, exist_ok=True)
        os.chmod(d, 0o700)
    # ---- events and the ID mapping to the picks file
    ev = pd.read_parquet(EVENTS, columns=["event_id", "raw_ID", "time", "time_fix", "lat", "lon", "spatial_sigma_km",
                                          "offshore", "is_earthquake_v4b", "seg", "dist_min_km", "n_sta"])
    ev["t"] = pd.to_datetime(ev.time, utc=True, format="ISO8601").dt.tz_localize(None)
    ev = ev.rename(columns={"n_sta": "n_sta_ev"})  # keep the catalog count apart from the picked-station count
    rel = pd.read_csv(RELOC, skipinitialspace=True)
    rel.columns = [c.strip() for c in rel.columns]
    a = ev.merge(rel[["ID", "latitude", "longitude"]], left_on="event_id", right_on="ID", how="left")
    ok_id = ((a.lat - a.latitude).abs() < 1e-3) & ((a.lon - a.longitude).abs() < 1e-3)
    print(f"events {len(ev)}, relocated rows {len(rel)}, raw_ID unique in relocated file {rel.raw_ID.is_unique}")
    print(f"event_id == relocated ID with same lat/lon: {ok_id.sum()} of {len(ev)}")
    key_pk = "event_ID" if ok_id.mean() > 0.999 else "raw_event_ID"
    key_ev = "event_id" if key_pk == "event_ID" else "raw_ID"
    print("picks joined on", key_pk, "->", key_ev, "| time-fixed events:", int((ev.time_fix.astype(str) != "").sum()))
    print("offshore dtype", ev.offshore.dtype, ev.offshore.value_counts(dropna=False).to_dict())

    # ---- groups
    tr = pd.read_csv(TRACES)
    mem = pd.read_parquet(MEMBERS)
    lab = pd.read_parquet(LABELS, columns=["ID", "seg", "lon", "lat"])
    b = lab.merge(ev[["event_id", "lon", "lat"]], left_on="ID", right_on="event_id", how="left", suffixes=("", "_ev"))
    print("labels ID == event_id with same lon/lat:", int((((b.lon - b.lon_ev).abs() < 1e-3) & ((b.lat - b.lat_ev).abs() < 1e-3)).sum()), "of", len(lab))
    E = ev.set_index("event_id")
    fa = mem.merge(ev, on="event_id", how="left")
    print("FA members", len(mem), "found in events", int(fa.lat.notna().sum()), "is_earthquake", int(fa.is_earthquake_v4b.fillna(False).sum()),
          "sigma<=p80", int((fa.spatial_sigma_km <= P80_KM).sum()))
    # members-to-trace distance check (mapping sanity)
    for tid in ("FA-04", "FA-06"):
        r = tr[tr.id == tid].iloc[0]
        f = fa[fa.trace_id == tid]
        lat0 = r.mid_lat
        kx = 111.195 * np.cos(np.radians(lat0))
        p = np.c_[(f.lon - r.lon1) * kx, (f.lat - r.lat1) * 111.195]
        q = np.array([(r.lon2 - r.lon1) * kx, (r.lat2 - r.lat1) * 111.195])
        s = np.clip(p @ q / (q @ q), 0, 1)
        dd = np.hypot(*(p - np.outer(s, q)).T)
        n30 = int(((f.t >= pd.Timestamp("2010-01-10")) & (f.t < pd.Timestamp("2010-02-09"))).sum())
        print(f"{tid}: n {len(f)}, median distance to trace {np.median(dd):.2f} km (band {r.band_width_km} km), "
              f"Jan-2010 {int(((f.t >= JAN0) & (f.t < JAN1)).sum())}, 30 d after 2010-01-10 {n30}")
    # Lange 2026 data box
    boxes = []
    for f in sorted(glob.glob(f"{LANGE_DIR}/**/*", recursive=True)):
        if not (os.path.isfile(f) and f.lower().endswith((".csv", ".txt", ".tsv", ".dat"))):
            continue
        try:
            d = pd.read_csv(f, sep=None, engine="python", nrows=100000)
        except Exception:
            continue
        cl = {c.lower().strip(): c for c in d.columns}
        la = next((cl[k] for k in cl if k in ("lat", "latitude")), None)
        lo = next((cl[k] for k in cl if k in ("lon", "long", "longitude")), None)
        if la and lo:
            x, y = pd.to_numeric(d[lo], errors="coerce"), pd.to_numeric(d[la], errors="coerce")
            k = x.between(-135, -120) & y.between(40, 47)
            if k.sum() > 50:
                boxes.append((f, x[k].min(), x[k].max(), y[k].min(), y[k].max(), int(k.sum())))
    for bx in boxes:
        print("Lange file", bx)
    lbox = max(boxes, key=lambda z: z[5]) if boxes else None
    bl = lab[lab.seg == "BL"].merge(ev, left_on="ID", right_on="event_id", how="left", suffixes=("_lab", ""))
    bl = bl[(bl.t >= "2012-01-01") & (bl.t < "2016-01-01")]
    if lbox:
        bl = bl[bl.lon.between(lbox[1], lbox[2]) & bl.lat.between(lbox[3], lbox[4])]
    ax_ = lab[lab.seg == "AX"].merge(ev, left_on="ID", right_on="event_id", how="left", suffixes=("_lab", ""))
    off10 = ev[ev.is_earthquake_v4b & (ev.offshore == True) & (ev.t >= "2010-01-01") & (ev.t < "2011-01-01")]  # noqa: E712
    need = set(fa.event_id) | set(bl.event_id) | set(ax_.event_id) | set(off10.event_id)
    print("BL group", len(bl), "AX group", len(ax_), "offshore 2010", len(off10), "events needing picks", len(need))

    # ---- picks, stations
    pk = pd.read_csv(PICKS, skipinitialspace=True, dtype=str)
    pk.columns = [c.strip() for c in pk.columns]
    pk[key_pk] = pk[key_pk].astype(int)
    pk["station"] = pk.station.str.strip()
    ev2pk = ev[["event_id", key_ev]].rename(columns={key_ev: key_pk}) if key_ev != "event_id" else None
    if ev2pk is not None:
        pk = pk.merge(ev2pk, on=key_pk, how="inner")
    else:
        pk["event_id"] = pk[key_pk]
    pk = pk[pk.event_id.isin(need)]
    es = pk.groupby(["event_id", "station"]).size().rename("n_picks").reset_index()
    es = es.merge(ev[["event_id", "t", "lat", "lon"]], on="event_id", how="left")
    st = pd.read_csv(STATIONS)
    st["key"] = st.station + "." + st.network
    st["t0"] = pd.to_datetime(st.epoch_start, errors="coerce")
    st["t1"] = pd.to_datetime(st.epoch_end, errors="coerce").fillna(pd.Timestamp("2100-01-01")) + pd.Timedelta(days=1)
    sf = st.seafloor.astype(str).str.lower().eq("true")
    st["obs_rule"] = np.where(st.network.isin(["7D", "OO"]), "network " + st.network,
                              np.where(sf, "seafloor column", np.where(st.elev_m < 0, "elevation < 0", "")))
    mm = es.merge(st[["key", "network", "lat", "lon", "elev_m", "obs_rule", "t0", "t1"]].rename(
        columns={"key": "station", "lat": "s_lat", "lon": "s_lon"}), on="station", how="left")
    mm["cover"] = (mm.t0 <= mm.t) & (mm.t < mm.t1)
    mm = mm.sort_values(["event_id", "station", "cover"], ascending=[True, True, False]).drop_duplicates(["event_id", "station"])
    print("event-station rows", len(mm), "without coordinates", int(mm.s_lat.isna().sum()),
          "outside every epoch (first epoch used)", int((~mm.cover & mm.s_lat.notna()).sum()))
    mm = mm[mm.s_lat.notna()].copy()
    mm["dist"] = hav(mm.lat, mm.lon, mm.s_lat, mm.s_lon)
    mm["az"] = azim(mm.lat, mm.lon, mm.s_lat, mm.s_lon)
    mm["is_obs"] = mm.obs_rule != ""
    # per-event geometry
    mm = mm.sort_values(["event_id", "az"])
    g = mm.groupby("event_id")
    nxt = g.az.shift(-1)
    mm["gap_after"] = np.where(nxt.isna(), g.az.transform("first") + 360 - mm.az, nxt - mm.az)
    mm["bis"] = (mm.az + mm.gap_after / 2) % 360
    imax = mm.groupby("event_id").gap_after.idxmax()
    geo = pd.DataFrame({"nearest_km": g.dist.min(), "n_sta": g.size(), "n_picks": g.n_picks.sum(),
                        "n_picks_150": mm.assign(p=mm.n_picks * (mm.dist <= 150)).groupby("event_id").p.sum(),
                        "n_obs_sta": g.is_obs.sum()})
    geo["gap"] = mm.loc[imax.values, "gap_after"].values
    geo["gap_bis"] = mm.loc[imax.values, "bis"].values
    chk = geo.join(E[["dist_min_km", "n_sta_ev"]])
    print("nearest_km minus v4B_events dist_min_km: median", round(float((chk.nearest_km - chk.dist_min_km).median()), 3),
          "max abs", round(float((chk.nearest_km - chk.dist_min_km).abs().max()), 3),
          "| n_sta equal", int((chk.n_sta == chk.n_sta_ev).sum()), "of", len(chk))

    # ---- 1. stations by month 2010
    m10 = mm[mm.event_id.isin(off10.event_id)].copy()
    m10["month"] = m10.t.dt.strftime("%Y-%m")
    fa46 = set(fa.event_id[fa.trace_id.isin(["FA-04", "FA-06"])])
    m10["fa46"] = m10.event_id.isin(fa46)
    sbm = m10.groupby(["month", "station"]).agg(network=("network", "first"), lat=("s_lat", "first"), lon=("s_lon", "first"),
                                                 elev_m=("elev_m", "first"), obs_rule=("obs_rule", "first"),
                                                 n_events=("event_id", "nunique"), n_picks=("n_picks", "sum"),
                                                 n_events_FA04_FA06=("fa46", "sum"),
                                                 median_dist_km=("dist", "median")).reset_index()
    sbm["is_obs"] = sbm.obs_rule != ""
    save(sbm.sort_values(["month", "n_picks"], ascending=[True, False]), "stations_by_month_2010.csv")
    summ = m10.groupby("month").agg(n_events=("event_id", "nunique"), n_sta=("station", "nunique"),
                                    n_obs_sta=("is_obs", lambda s: m10.loc[s.index][s].station.nunique()))
    summ["nearest_km_median"] = geo.loc[off10.event_id].assign(month=off10.set_index("event_id").t.dt.strftime("%Y-%m")).groupby("month").nearest_km.median()
    print(summ.to_string())
    jan = sbm[sbm.month == "2010-01"].sort_values("median_dist_km")
    print("January 2010 stations (offshore events):", len(jan), "OBS:", int(jan.is_obs.sum()))
    print(jan[["station", "n_events", "n_picks", "n_events_FA04_FA06", "median_dist_km", "elev_m", "obs_rule"]].round(1).to_string(index=False))
    print("all 2010 OBS rows:", sbm[sbm.is_obs][["month", "station", "obs_rule", "n_picks"]].to_string(index=False) if sbm.is_obs.any() else "none")

    # ---- 2. geometry by group
    fa = fa.join(geo, on="event_id")
    fa["jan10"] = (fa.t >= JAN0) & (fa.t < JAN1)
    groups = {}
    for tid in ("FA-04", "FA-06"):
        f = fa[fa.trace_id == tid]
        groups[f"{tid} Jan 2010"] = f[f.jan10]
        groups[f"{tid} rest"] = f[~f.jan10]
        groups[f"{tid} all"] = f
    bln = "BL labelled 2012-2015" + (" in Lange box" if lbox else ", no Lange box found (all BL)")
    groups[bln] = bl.join(geo, on="event_id")
    groups["BL same, sigma <= p80"] = groups[bln].query("spatial_sigma_km <= @P80_KM")
    groups["AX labelled"] = ax_.join(geo, on="event_id")
    groups["AX labelled, sigma <= p80"] = groups["AX labelled"].query("spatial_sigma_km <= @P80_KM")
    groups["offshore 2010 all (context)"] = off10.join(geo, on="event_id")
    rows = []
    for name, d in groups.items():
        row = dict(group=name, n_events=len(d), n_with_picks=int(d.nearest_km.notna().sum()))
        for c in ("nearest_km", "gap", "n_picks", "n_picks_150", "n_sta", "spatial_sigma_km"):
            row[f"{c}_median"], row[f"{c}_p16"], row[f"{c}_p84"] = pct(d[c])
        row["share_gap_gt_180"] = float((d.gap > 180).mean())
        row["share_with_obs_pick"] = float((d.n_obs_sta > 0).mean())
        rows.append(row)
    gbg = pd.DataFrame(rows)
    save(gbg, "geometry_by_group.csv")
    print(gbg[["group", "n_events", "nearest_km_median", "nearest_km_p16", "nearest_km_p84", "gap_median", "gap_p16",
               "gap_p84", "n_picks_median", "n_picks_150_median", "share_with_obs_pick"]].round(1).to_string(index=False))

    # ---- 3. orientation
    orows = []
    famm = mm.merge(fa[["event_id", "trace_id", "jan10"]], on="event_id")
    for tid in sorted(fa.trace_id.unique()):
        r = tr[tr.id == tid].iloc[0]
        parts = [("all", fa.trace_id == tid)]
        if tid in ("FA-04", "FA-06"):
            parts += [("Jan 2010", (fa.trace_id == tid) & fa.jan10), ("rest", (fa.trace_id == tid) & ~fa.jan10),
                      # post hoc (added after the first run, 07:40 PST): subsets with near or seafloor stations
                      ("with OBS pick", (fa.trace_id == tid) & (fa.n_obs_sta > 0)),
                      ("without OBS pick", (fa.trace_id == tid) & (fa.n_obs_sta == 0)),
                      ("nearest station <= 15 km", (fa.trace_id == tid) & (fa.nearest_km <= 15))]
        for part, msk in parts:
            f = fa[msk & fa.lat.notna()]
            p = famm[famm.event_id.isin(f.event_id) & (famm.trace_id == tid)]
            if len(f) < 10:
                orows.append(dict(trace=tid, part=part, n_events=len(f)))
                continue
            ax0, ratio = pca_axis(f.lon.values, f.lat.values)
            ci = [boot_axis(f.lon.values, f.lat.values, s) for s in SEEDS]
            clat, clon = f.lat.mean(), f.lon.mean()
            slat, slon = np.average(p.s_lat, weights=p.n_picks), np.average(p.s_lon, weights=p.n_picks)
            az_cen = float(azim(clat, clon, slat, slon))
            g_ax = axial_mean(f.gap_bis.dropna())
            evsta = axial_mean(p.az, p.n_picks)
            orows.append(dict(trace=tid, part=part, n_events=len(f), strike_deg=r.strike_deg,
                              pca_axis_deg=ax0, pca_p16_s1=ci[0][0], pca_p84_s1=ci[0][1], pca_p16_s2=ci[1][0], pca_p84_s2=ci[1][1],
                              axis_ratio=ratio, az_station_centroid_deg=az_cen, dist_station_centroid_km=float(hav(clat, clon, slat, slon)),
                              axial_mean_event_to_station_deg=evsta, gap_bisector_axis_deg=g_ax,
                              d_strike_pca=float(axdiff(r.strike_deg, ax0)), d_strike_centroid=float(axdiff(r.strike_deg, az_cen)),
                              d_strike_gap=float(axdiff(r.strike_deg, g_ax)), d_pca_centroid=float(axdiff(ax0, az_cen)),
                              d_pca_gap=float(axdiff(ax0, g_ax)),
                              holds=bool(axdiff(r.strike_deg, ax0) <= TOL and ratio >= RATIO_MIN),
                              strike_along_geometry=bool(min(axdiff(r.strike_deg, az_cen), axdiff(r.strike_deg, g_ax)) <= TOL)))
    rs = pd.read_csv(RS2010)
    a0, rr = pca_axis(rs.lon.values, rs.lat.values)
    orows.append(dict(trace="Rollins and Stein 2010 aftershocks (digitized)", part="all", n_events=len(rs), pca_axis_deg=a0,
                      axis_ratio=rr, pca_p16_s1=boot_axis(rs.lon.values, rs.lat.values, SEEDS[0])[0],
                      pca_p84_s1=boot_axis(rs.lon.values, rs.lat.values, SEEDS[0])[1],
                      d_strike_pca=float(axdiff(62.9, a0))))
    oc = pd.DataFrame(orows)
    save(oc, "orientation_check.csv")
    print(oc.round(1).to_string(index=False))

    # ---- map
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 18, "axes.labelsize": 15, "legend.fontsize": 14,
                         "xtick.labelsize": 14, "ytick.labelsize": 14})
    n = 3840
    Z = np.fromfile(GEBCO, dtype="<i2").reshape(n, n).astype(float)
    Z[Z == -32767] = np.nan
    LON = -133.997916666667 + np.arange(n) * 0.00416666666666667
    LAT = 53.4979166666667 - np.arange(n) * 0.00416666666666667

    def basemap(ax, bb, step):
        j = np.where((LON >= bb[0]) & (LON <= bb[1]))[0]
        i = np.where((LAT >= bb[2]) & (LAT <= bb[3]))[0]
        z = Z[i[0]:i[-1] + 1:step, j[0]:j[-1] + 1:step]
        lo, la = LON[j[0]:j[-1] + 1:step], LAT[i[0]:i[-1] + 1:step]
        rgb = LightSource(azdeg=315, altdeg=45).shade(np.clip(z, -5000, 2000), cmap=plt.get_cmap("Blues_r"), vmin=-4500,
                                                       vmax=1500, blend_mode="soft", vert_exag=0.02)
        land = z >= 0
        rgb[land, :3] = 0.86
        ax.imshow(rgb, extent=[lo[0], lo[-1], la[-1], la[0]], origin="upper", aspect="auto", zorder=0)
        ax.contour(lo, la[::-1], z[::-1], levels=[0], colors="k", linewidths=0.9, zorder=1)
        ax.set_xlim(bb[0], bb[1])
        ax.set_ylim(bb[2], bb[3])
        ax.set_aspect(1 / np.cos(np.radians(np.mean(bb[2:]))))

    s10 = sbm.groupby("station").agg(lat=("lat", "first"), lon=("lon", "first"), is_obs=("is_obs", "any")).reset_index()
    sjan = set(jan.station)
    fig, (A, B) = plt.subplots(1, 2, figsize=(13, 8.8), gridspec_kw=dict(width_ratios=[1, 1.05]))
    bbA, bbB = (-127.6, -119.0, 38.0, 44.6), (-125.35, -123.85, 40.25, 41.05)
    basemap(A, bbA, 3)
    basemap(B, bbB, 1)
    for ax, ms in ((A, 70), (B, 160)):
        o = s10[~s10.station.isin(sjan)]
        ax.scatter(o.lon, o.lat, marker="^", s=ms, c="0.55", ec="k", lw=0.6, zorder=4)
        o = s10[s10.station.isin(sjan)]
        ax.scatter(o.lon, o.lat, marker="^", s=ms, c="#d62728", ec="k", lw=0.6, zorder=5)
        o = s10[s10.is_obs]
        ax.scatter(o.lon, o.lat, marker="s", s=ms, c="gold", ec="k", lw=0.8, zorder=6)
    nout = int((~(s10.lon.between(bbA[0], bbA[1]) & s10.lat.between(bbA[2], bbA[3]))).sum())
    col = {"FA-04": "#1f5fa8", "FA-06": "#e07b00"}
    for tid in ("FA-04", "FA-06"):
        f = fa[fa.trace_id == tid]
        A.scatter(f.lon, f.lat, s=3, c=col[tid], zorder=3)
        B.scatter(f[~f.jan10].lon, f[~f.jan10].lat, s=7, c=col[tid], alpha=0.35, lw=0, zorder=3)
        B.scatter(f[f.jan10].lon, f[f.jan10].lat, s=14, c=col[tid], ec="k", lw=0.3, zorder=3)
        r = tr[tr.id == tid].iloc[0]
        B.plot([r.lon1, r.lon2], [r.lat1, r.lat2], c="w", lw=6, zorder=7)
        B.plot([r.lon1, r.lon2], [r.lat1, r.lat2], c=col[tid], lw=3.5, zorder=8)
        B.text(r.lon2 + (0.03 if tid == "FA-04" else -0.03), r.lat2 + 0.02, tid, color=col[tid], fontsize=16, weight="bold",
               ha="left" if tid == "FA-04" else "right", zorder=9)
        o = oc[(oc.trace == tid) & (oc.part == "all")].iloc[0]
        clat, clon = f.lat.mean(), f.lon.mean()
        L = 0.12
        B.annotate("", xy=(clon + L * np.sin(np.radians(o.az_station_centroid_deg)) / np.cos(np.radians(clat)),
                           clat + L * np.cos(np.radians(o.az_station_centroid_deg))), xytext=(clon, clat),
                   arrowprops=dict(arrowstyle="-|>", color="k", lw=2.2, mutation_scale=22), zorder=10)
    for ax in (A, B):
        ax.scatter(rs.lon, rs.lat, marker="+", s=40, c="k", lw=1.2, zorder=6)
        ax.scatter(*EPI, marker="*", s=420, c="yellow", ec="k", lw=1.2, zorder=11)
    A.add_patch(plt.Rectangle((bbB[0], bbB[2]), bbB[1] - bbB[0], bbB[3] - bbB[2], fill=False, ec="k", lw=1.5, zorder=9))
    A.set_title(f"Stations with picks, 2010 ({len(s10)}; {nout} off map)")
    B.set_title("FA-04, FA-06 and 2010 aftershocks")
    for ax in (A, B):
        ax.set_xlabel("longitude")
    A.set_ylabel("latitude")
    h = [Line2D([], [], marker="^", ls="", ms=11, mfc="#d62728", mec="k", label="January 2010"),
         Line2D([], [], marker="^", ls="", ms=11, mfc="0.55", mec="k", label="other 2010 months"),
         Line2D([], [], marker="s", ls="", ms=11, mfc="gold", mec="k", label=f"OBS ({int(s10.is_obs.sum())})"),
         Line2D([], [], marker="+", ls="", ms=11, mec="k", mew=1.5, label="Rollins & Stein 2010"),
         Line2D([], [], marker="*", ls="", ms=17, mfc="yellow", mec="k", label="M 6.5 epicentre"),
         Line2D([], [], marker="o", ls="", ms=6, mfc="0.3", mec="k", label="members, Jan 2010"),
         Line2D([], [], color="k", lw=2, marker=">", label="to station centroid")]
    fig.legend(handles=h, loc="lower center", ncol=4, framealpha=0.9, fontsize=14, bbox_to_anchor=(0.5, 0.0))
    A.text(0.03, 0.97, f"{int(s10.is_obs.sum())} OBS (Jul-Dec 2010) are off map;\nnone recorded in January 2010",
           transform=A.transAxes, va="top", fontsize=14, bbox=dict(fc="w", ec="k", alpha=0.9), zorder=12)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    p = f"{FIGDIR}/F1_stations_2010_FA.png"
    fig.savefig(p, dpi=150)
    os.chmod(p, 0o600)
    print("wrote", p)

    meta = dict(code="workflow/12_cascade_driven/db214_station_2010.py",
                commit_base=subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "--short", "HEAD"],
                                           capture_output=True, text=True).stdout.strip(),
                inputs={k: dict(path=v, md5=md5(v)) for k, v in dict(picks=PICKS, relocated=RELOC, events=EVENTS, members=MEMBERS,
                                                                       traces=TRACES, labels=LABELS, stations=STATIONS, rollins=RS2010).items()},
                lange_box=list(lbox[1:]) if lbox else None, lange_file=lbox[0] if lbox else None, join_key=[key_pk, key_ev],
                seeds=SEEDS, nboot=NBOOT, tol_deg=TOL, ratio_min=RATIO_MIN, p80_km=P80_KM)
    with open(f"{OUT}/run_meta.json", "w") as fo:
        json.dump(meta, fo, indent=1, default=str)
    os.chmod(f"{OUT}/run_meta.json", 0o600)


if __name__ == "__main__":
    main()
