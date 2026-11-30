#!/usr/bin/env python3
"""Gate test "Gorda depths" (D-B118): data inventory written BEFORE the pre-registration commit.

Allowed before the RULES commit (RULES_draft.md): file formats, columns, counts, time spans, coverage (epicentres),
event matching counts. NOT done here: no depth value of any catalog is compared with another, no depth statistic of the
test units (GP, MFZ) is computed. The depth columns of the independent catalogs are never read by this script; the
depth column of v6.1 is dropped right after loading (the segment table already carries the segment of every event).

Writes  data/paper_plan/ngeo_gates/gorda_depths/inventory/*.csv  and  <BIG>/inventory_coverage.png

  python ngeo_gorda_inventory.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "08_relocation"))
import pb_common as P          # noqa: E402
import q2_common as Q          # noqa: E402

ROOT = HERE.parents[1]
OUT = ROOT / "data/paper_plan/ngeo_gates/gorda_depths/inventory"
BIG = Path("/wd1/mdenolle_data/paper_plan/ngeo_gates/gorda_depths")
EXT = Path("/wd1/mdenolle_data/external_geo")
NZ = EXT / "pbv2_niksejel2026_offcasc/cascadia_catalog_Niksejel_Zhang_2026.csv"
GONG = EXT / "pbv2_gong2025_mtj/growclust_catalog.txt"
LIU = EXT / "pbv2_liu2026_mendocino_otf"
LANGE = EXT / "ngeo_lange2026_blanco/extract/ZENODO-DATASUBMISSION-BLANCO-SEISMICITY/HYPOCENTERS-BLANCO"
ZHOU = EXT / "pbv2_zhou2024_blanco/Blanco_EQ_2012to2013.csv"
MT = Path("/home/mdenolle/wt_figs2/data/focal/comcat_mt.csv")
STA = ROOT / "data/station_coverage_review_2026-09-30.csv"
BOX = (40.0, 43.2, -128.0, -124.3)       # lat0, lat1, lon0, lon1 (coordinator's Gorda/Mendocino box)
TOLS = [(3.0, 20.0), (5.0, 25.0), (8.0, 40.0)]   # (|dt| s, horizontal km) candidates for the RULES
REGIONS = [("Axial", 45.7, 46.2, -130.3, -129.7), ("Endeavour", 47.7, 48.3, -129.5, -128.7),
           ("Explorer", 48.3, 51.5, -131.5, -127.5), ("Blanco", 42.8, 44.7, -130.8, -126.4),
           ("Gorda", 40.5, 42.8, -128.0, -124.9), ("Mendocino", 39.5, 40.5, -128.5, -123.5),
           ("JdF ridge/plate", 44.7, 48.3, -131.5, -127.3), ("Offshore forearc", 40.5, 51.5, -127.3, -124.0),
           ("Puget/Georgia", 46.8, 49.5, -123.5, -121.8), ("Cascades", 40.5, 49.5, -122.4, -120.5)]  # a2_parse_hyp


def region(lat, lon):
    out = np.full(len(lat), "Other onshore", dtype=object)
    done = np.zeros(len(lat), bool)
    for name, a, b, c, d in REGIONS:
        m = ~done & (lat >= a) & (lat < b) & (lon >= c) & (lon < d)
        out[m] = name
        done |= m
    return out


def segments_epicentre(lon, lat):
    """Segment of an epicentre with the adopted v2 rule (pb_common.assign_segments); depth set to NaN: GP, MFZ, GR,
    MTJ and BL do not depend on depth (only the east-of-trench slab classes do)."""
    df = pd.DataFrame({"lon": lon, "lat": lat, "depth": np.nan})
    df["region"] = region(df.lat.values, df.lon.values)
    return P.assign_segments(df).seg.values


def ts(x):
    """Epoch seconds (UTC) from 'YYYY-mm-dd[T ]HH:MM:SS.sss[+00:00]' strings; tolerates seconds = 60 (Lange files)."""
    s = pd.Series(np.asarray(x, dtype=str)).str.replace("Z", "", regex=False).str.replace(r"\+00:00$", "", regex=True)
    s = s.str.replace("/", "-", regex=False).str.replace(" ", "T", regex=False)
    d = s.str.slice(0, 10)
    hms = s.str.slice(11).str.split(":", expand=True).astype(float)
    day = pd.to_datetime(d, format="%Y-%m-%d", utc=True).astype("int64").to_numpy() / 1e9
    return day + hms[0].to_numpy() * 3600 + hms[1].to_numpy() * 60 + hms[2].to_numpy()


def match(a_t, a_lat, a_lon, b_t, b_lat, b_lon, dtm, dxm):
    """One-to-one greedy (sorted by |dt| then horizontal distance) matching; returns (ia, ib, dt, dx) arrays.
    Depth is not used (a depth-aware match would bias the paired offsets)."""
    o = np.argsort(b_t)
    bt = b_t[o]
    lo = np.searchsorted(bt, a_t - dtm, "left")
    hi = np.searchsorted(bt, a_t + dtm, "right")
    ia = np.repeat(np.arange(len(a_t)), hi - lo)
    ib = np.concatenate([np.arange(l, h) for l, h in zip(lo, hi)]) if len(a_t) else np.array([], int)
    ib = o[ib.astype(int)]
    if len(ia) == 0:
        return (np.array([], int),) * 2 + (np.array([]),) * 2
    dt = np.abs(a_t[ia] - b_t[ib])
    dx = P.hav(a_lat[ia], a_lon[ia], b_lat[ib], b_lon[ib])
    ok = dx <= dxm
    p = pd.DataFrame({"ia": ia[ok], "ib": ib[ok], "dt": dt[ok], "dx": dx[ok]}).sort_values(["dt", "dx"])
    keep_a, keep_b, rows = set(), set(), []
    for r in p.itertuples(index=False):
        if r.ia in keep_a or r.ib in keep_b:
            continue
        keep_a.add(r.ia)
        keep_b.add(r.ib)
        rows.append(r)
    q = pd.DataFrame(rows, columns=["ia", "ib", "dt", "dx"])
    return q.ia.values.astype(int), q.ib.values.astype(int), q.dt.values, q.dx.values


def in_box(lat, lon):
    return (lat >= BOX[0]) & (lat <= BOX[1]) & (lon >= BOX[2]) & (lon <= BOX[3])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    BIG.mkdir(parents=True, exist_ok=True)
    rows, meta = [], {}

    def put(source, item, value, note=""):
        rows.append(dict(source=source, item=item, value=value, note=note))

    # ---------------- ours: v6.1 with the v2 segments; Q2 depth-reliable set E (quality cuts only)
    c, m = Q.load_events("v6.1")
    # q2_common.CATS carries a stale axes label for v6.1 ("D-B113 (plate_axes_v1)"); the segment table md5 cc5e6918 is
    # the v2 table (Q2 RESUME.md, 2026-11-27 19:26:29 PST: recomputing assign_segments with PB_AXES=v2 gives identical
    # segments). The label is overridden here, q2_common stays unchanged.
    m = dict(m, axes=f"D-B117 plate boundaries v2 (PB_AXES={P.AXES}); q2_common label '{m['axes']}' is stale")
    assert P.AXES == "v2" and m["segments_md5"] == "cc5e6918962fe73be3e91ae72da92f9d"
    meta["v61_segments"] = m
    c = c.drop(columns=["depth", "bsf", "rel_slab", "z8", "z8_bsf", "rel_z8", "z75", "z75_bsf", "rel_z75"],
               errors="ignore")
    c["year"] = c.t.dt.year
    sets = {"all_located": c, "abc": Q.select(c, ("A", "B", "C"), None), "E_q2": Q.select(c, ("A", "B"), 3.0)}
    for nm, s in sets.items():
        for seg in ("GP", "MFZ"):
            g = s[s.seg.eq(seg)]
            put("v6.1", f"{nm}:{seg}:n", len(g))
            for y, n in g.year.value_counts().sort_index().items():
                put("v6.1", f"{nm}:{seg}:year{y}", int(n))
            if len(g):
                put("v6.1", f"{nm}:{seg}:time_span", f"{g.t.min():%Y-%m-%d} to {g.t.max():%Y-%m-%d}")
                put("v6.1", f"{nm}:{seg}:dist_min_le10km", int((g.dist_min <= 10).sum()), "nearest station (geometry)")
                put("v6.1", f"{nm}:{seg}:dist_min_le15km", int((g.dist_min <= 15).sum()))
                put("v6.1", f"{nm}:{seg}:tiers", json.dumps(g.tier.value_counts().to_dict()))
                put("v6.1", f"{nm}:{seg}:regions", json.dumps(g.region.value_counts().to_dict()))
                put("v6.1", f"{nm}:{seg}:depth_quality", json.dumps(g.depth_quality.value_counts().to_dict()))
                put("v6.1", f"{nm}:{seg}:M_p10_p50_p90",
                    json.dumps([round(float(x), 2) for x in np.nanpercentile(g.M, [10, 50, 90])]))
    put("v6.1", "time_span_all", f"{c.t.min():%Y-%m-%d} to {c.t.max():%Y-%m-%d}")

    # ---------------- Niksejel & Zhang 2026 (no depth column read)
    nz = pd.read_csv(NZ, usecols=[0, 1, 2, 3, 5, 6])
    nz.columns = ["date", "time", "lat", "lon", "magtype", "mag"]
    nz["t"] = pd.to_datetime(nz.date + " " + nz.time, format="%Y/%m/%d %H:%M:%S.%f", utc=True)
    nz["seg"] = segments_epicentre(nz.lon.values, nz.lat.values)
    nz["year"] = nz.t.dt.year
    put("Niksejel2026", "n_rows", len(nz))
    put("Niksejel2026", "time_span", f"{nz.t.min():%Y-%m-%d} to {nz.t.max():%Y-%m-%d}")
    put("Niksejel2026", "magtypes", json.dumps(nz.magtype.value_counts().to_dict()))
    put("Niksejel2026", "mag_min_p50_max", json.dumps([float(nz.mag.min()), float(nz.mag.median()), float(nz.mag.max())]))
    b = in_box(nz.lat.values, nz.lon.values)
    put("Niksejel2026", "n_in_box_40-43.2N_128-124.3W", int(b.sum()))
    put("Niksejel2026", "box_years", json.dumps(nz[b].year.value_counts().sort_index().to_dict()))
    put("Niksejel2026", "segments_own_epicentre", json.dumps(nz.seg.value_counts().to_dict()))
    for seg in ("GP", "MFZ", "GR", "MTJ", "BL"):
        g = nz[nz.seg.eq(seg)]
        put("Niksejel2026", f"{seg}:years", json.dumps(g.year.value_counts().sort_index().to_dict()))
        if len(g):
            put("Niksejel2026", f"{seg}:months_with_events", int(g.t.dt.to_period("M").nunique()))
            put("Niksejel2026", f"{seg}:time_span", f"{g.t.min():%Y-%m-%d} to {g.t.max():%Y-%m-%d}")
    # monthly coverage (counts) in GP+MFZ for both catalogs
    mon = pd.DataFrame({
        "Niksejel_GP_MFZ": nz[nz.seg.isin(["GP", "MFZ"])].t.dt.tz_convert(None).dt.to_period("M").value_counts(),
        "v61_E_GP_MFZ": sets["E_q2"][sets["E_q2"].seg.isin(["GP", "MFZ"])].t.dt.tz_convert(None).dt.to_period(
            "M").value_counts(),
        "v61_abc_GP_MFZ": sets["abc"][sets["abc"].seg.isin(["GP", "MFZ"])].t.dt.tz_convert(None).dt.to_period(
            "M").value_counts()}).fillna(0).astype(int).sort_index()
    mon.index = mon.index.astype(str)
    mon.to_csv(OUT / "monthly_counts_GP_MFZ.csv", index_label="month")

    # matching counts ours <-> Niksejel (epicentre and time only); v6.1 time and epicentre
    allc = c
    a_t = ts(allc.time)
    nzt = nz.t.astype("int64").to_numpy() / 1e9
    mrows = []
    for dtm, dxm in TOLS:
        ia, ib, dt, dx = match(a_t, allc.lat.values, allc.lon.values, nzt, nz.lat.values, nz.lon.values, dtm, dxm)
        mm = allc.iloc[ia].assign(seg_nz=nz.seg.values[ib])
        for nm, ids in (("all_located", None), ("abc", set(sets["abc"].ID)), ("E_q2", set(sets["E_q2"].ID))):
            mk = mm if ids is None else mm[mm.ID.isin(ids)]
            for seg in ("GP", "MFZ", "BL", "GR", "MTJ"):
                mrows.append(dict(ref="Niksejel2026", dt_s=dtm, dx_km=dxm, ours_set=nm, seg_ours=seg,
                                  n_pairs=int(mk.seg.eq(seg).sum()),
                                  n_pairs_same_seg=int((mk.seg.eq(seg) & mk.seg_nz.eq(seg)).sum())))
    # ---------------- Lange 2026 (Blanco): Niksejel <-> Lange counts (calibration), ours <-> Lange counts
    L = []
    for f in sorted(LANGE.glob("*ABSOLUTE*.dat")):
        for ln in open(f):
            if ln.startswith("#") or not ln.strip():
                continue
            p = ln.split()
            L.append((p[0] + "T" + p[1], float(p[2]), float(p[3])))
    L = pd.DataFrame(L, columns=["time", "lat", "lon"])
    lt = ts(L.time)
    put("Lange2026_abs", "n_rows", len(L))
    put("Lange2026_abs", "time_span", f"{L.time.min()} to {L.time.max()}")
    for dtm, dxm in TOLS:
        ia, ib, dt, dx = match(nzt, nz.lat.values, nz.lon.values, lt, L.lat.values, L.lon.values, dtm, dxm)
        mrows.append(dict(ref="Niksejel2026<->Lange2026_abs", dt_s=dtm, dx_km=dxm, ours_set="", seg_ours="",
                          n_pairs=len(ia), n_pairs_same_seg=np.nan))
        # three-way: our E/abc events matched to both
        ja, jb, _, _ = match(a_t, allc.lat.values, allc.lon.values, lt, L.lat.values, L.lon.values, dtm, dxm)
        ka, kb, _, _ = match(a_t, allc.lat.values, allc.lon.values, nzt, nz.lat.values, nz.lon.values, dtm, dxm)
        both = set(allc.ID.values[ja]) & set(allc.ID.values[ka])
        for nm in ("abc", "E_q2"):
            mrows.append(dict(ref="ours<->Lange & ours<->Niksejel (3-way)", dt_s=dtm, dx_km=dxm, ours_set=nm,
                              seg_ours="BL", n_pairs=len(both & set(sets[nm][sets[nm].seg.eq("BL")].ID)),
                              n_pairs_same_seg=np.nan))
    # ---------------- Zhou et al. 2024 Blanco (another Blanco OBS catalog; no depth read)
    z = pd.read_csv(ZHOU, usecols=[0, 1, 2, 3])
    z.columns = ["date", "time", "lat", "lon"]
    zt = ts(z.date + "T" + z.time)
    put("Zhou2024_Blanco", "n_rows", len(z))
    put("Zhou2024_Blanco", "time_span", f"{z.date.min()} to {z.date.max()}")
    ia, ib, _, _ = match(nzt, nz.lat.values, nz.lon.values, zt, z.lat.values, z.lon.values, 5.0, 25.0)
    mrows.append(dict(ref="Niksejel2026<->Zhou2024", dt_s=5.0, dx_km=25.0, ours_set="", seg_ours="",
                      n_pairs=len(ia), n_pairs_same_seg=np.nan))

    # ---------------- Gong & Lee 2025 MTJ GrowClust (no depth read)
    g = pd.read_csv(GONG, usecols=["EVID", "Lat", "Lon", "Time", "ClusterID"])
    g["t"] = pd.to_datetime(g.Time, utc=True, format="ISO8601")
    g["seg"] = segments_epicentre(g.Lon.values, g.Lat.values)
    put("Gong2025", "n_rows", len(g))
    put("Gong2025", "time_span", f"{g.t.min():%Y-%m-%d} to {g.t.max():%Y-%m-%d}")
    put("Gong2025", "lon_range", json.dumps([float(g.Lon.min()), float(g.Lon.max())]))
    put("Gong2025", "lat_range", json.dumps([float(g.Lat.min()), float(g.Lat.max())]))
    put("Gong2025", "n_clusters", int(g.ClusterID.nunique()))
    put("Gong2025", "segments_own_epicentre", json.dumps(g.seg.value_counts().head(12).to_dict()))
    for seg in ("GP", "MFZ"):
        gg = g[g.seg.eq(seg)]
        put("Gong2025", f"{seg}:years", json.dumps(gg.t.dt.year.value_counts().sort_index().to_dict()))
        put("Gong2025", f"{seg}:in_2010_2016", int(((gg.t.dt.year >= 2010) & (gg.t.dt.year <= 2016)).sum()))
        put("Gong2025", f"{seg}:lon_p10_p90", json.dumps([round(float(x), 3) for x in np.percentile(gg.Lon, [10, 90])])
            if len(gg) else "[]")
    gt = g.t.astype("int64").to_numpy() / 1e9
    for dtm, dxm in TOLS:
        ia, ib, dt, dx = match(a_t, allc.lat.values, allc.lon.values, gt, g.Lat.values, g.Lon.values, dtm, dxm)
        mm = allc.iloc[ia]
        for nm, ids in (("abc", set(sets["abc"].ID)), ("E_q2", set(sets["E_q2"].ID))):
            mk = mm[mm.ID.isin(ids)]
            for seg in ("GP", "MFZ"):
                mrows.append(dict(ref="Gong2025", dt_s=dtm, dx_km=dxm, ours_set=nm, seg_ours=seg,
                                  n_pairs=int(mk.seg.eq(seg).sum()), n_pairs_same_seg=np.nan))

    # ---------------- Liu et al. 2026 (Mendocino OTF sequences; no depth read)
    for f in sorted(LIU.glob("Dataset_S*.dat")):
        if f.name == "Dataset_S3.dat":
            d = pd.read_csv(f, sep="\t", usecols=["Time", "LAT", "LON"])
            d.columns = ["time", "lat", "lon"]
        else:
            d = pd.read_csv(f, sep=r"\s+", skiprows=1, header=None, usecols=[0, 1, 2])
            d.columns = ["time", "lat", "lon"]
        dt_ = ts(d.time.str.replace("Z", "", regex=False))
        d["seg"] = segments_epicentre(d.lon.values, d.lat.values)
        put(f"Liu2026_{f.stem}", "n_rows", len(d))
        put(f"Liu2026_{f.stem}", "time_span", f"{pd.to_datetime(dt_.min(), unit='s'):%Y-%m-%d} to "
            f"{pd.to_datetime(dt_.max(), unit='s'):%Y-%m-%d}")
        put(f"Liu2026_{f.stem}", "segments_own_epicentre", json.dumps(d.seg.value_counts().head(8).to_dict()))
        ia, ib, _, _ = match(a_t, allc.lat.values, allc.lon.values, dt_, d.lat.values, d.lon.values, 5.0, 25.0)
        mm = allc.iloc[ia]
        for nm, ids in (("abc", set(sets["abc"].ID)), ("E_q2", set(sets["E_q2"].ID))):
            mk = mm[mm.ID.isin(ids)]
            for seg in ("GP", "MFZ"):
                mrows.append(dict(ref=f"Liu2026_{f.stem}", dt_s=5.0, dx_km=25.0, ours_set=nm, seg_ours=seg,
                                  n_pairs=int(mk.seg.eq(seg).sum()), n_pairs_same_seg=np.nan))

    # ---------------- ComCat moment tensors (preferred, file of phase18; no mt_depth read)
    mt = pd.read_csv(MT, usecols=["id", "time", "lat", "lon", "mag", "magtype", "mt_source", "mt_type"])
    mt["t"] = pd.to_datetime(mt.time, utc=True, format="ISO8601")
    mt["seg"] = segments_epicentre(mt.lon.values, mt.lat.values)
    win = (mt.t >= "2010-01-01") & (mt.t < "2017-01-01")
    put("ComCat_MT_preferred", "n_rows", len(mt))
    put("ComCat_MT_preferred", "time_span", f"{mt.t.min():%Y-%m-%d} to {mt.t.max():%Y-%m-%d}")
    for seg in ("GP", "MFZ", "MTJ", "GR"):
        s = mt[mt.seg.eq(seg)]
        sw = s[win[s.index]]
        put("ComCat_MT_preferred", f"{seg}:n_all_years", len(s))
        put("ComCat_MT_preferred", f"{seg}:n_2010_2016", len(sw))
        put("ComCat_MT_preferred", f"{seg}:2010_2016_sources", json.dumps(
            (sw.mt_source.astype(str) + "/" + sw.mt_type.astype(str)).value_counts().to_dict()))
        put("ComCat_MT_preferred", f"{seg}:2010_2016_mag_min_max",
            json.dumps([float(sw.mag.min()), float(sw.mag.max())]) if len(sw) else "[]")
    mtt = mt.t.astype("int64").to_numpy() / 1e9
    ia, ib, _, _ = match(mtt, mt.lat.values, mt.lon.values, a_t, allc.lat.values, allc.lon.values, 5.0, 50.0)
    mm = allc.iloc[ib].assign(mt_seg=mt.seg.values[ia])
    for nm, ids in (("all_located", None), ("abc", set(sets["abc"].ID)), ("E_q2", set(sets["E_q2"].ID))):
        mk = mm if ids is None else mm[mm.ID.isin(ids)]
        for seg in ("GP", "MFZ"):
            mrows.append(dict(ref="ComCat_MT_preferred (phase18 tol)", dt_s=5.0, dx_km=50.0, ours_set=nm,
                              seg_ours=seg, n_pairs=int(mk.seg.eq(seg).sum()), n_pairs_same_seg=np.nan))

    # ---------------- stations (geometry only): OBS operating in the box by year
    st = pd.read_csv(STA)
    sb = st[in_box(st.lat.values, st.lon.values) & (st.lon < -124.3)]
    for y in range(2010, 2017):
        a, b_ = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-12-31")
        on = sb[(pd.to_datetime(sb.start) <= b_) & (pd.to_datetime(sb.end) >= a)]
        put("stations", f"box_offshore_stations_operating_{y}", len(on),
            json.dumps(on.network.value_counts().to_dict()))

    # ---------------- geometry: nearest station operating at the event time (any network), horizontal km
    def d_sta(t_epoch, lat, lon):
        s0 = pd.to_datetime(st.start).astype("int64").to_numpy() / 1e9
        s1 = pd.to_datetime(st.end).astype("int64").to_numpy() / 1e9 + 86400.0
        out = np.full(len(t_epoch), np.nan)
        for k in range(len(t_epoch)):
            on = (s0 <= t_epoch[k]) & (s1 >= t_epoch[k])
            if on.any():
                out[k] = np.min(P.hav(lat[k], lon[k], st.lat.values[on], st.lon.values[on]))
        return out
    sel = nz.seg.isin(["GP", "MFZ"]).values
    nz["d_sta"] = np.nan
    nz.loc[sel, "d_sta"] = d_sta(nzt[sel], nz.lat.values[sel], nz.lon.values[sel])
    grows = []

    def units_count(lat, lon, seg):
        bx = np.floor((lon + 132.0) / 0.5).astype(int)
        by = np.floor((lat - 38.0) / 0.5).astype(int)
        u = pd.Series(1, index=pd.MultiIndex.from_arrays([seg, bx, by])).groupby(level=[0, 1, 2]).size()
        return {s: (int((u.loc[s] >= 20).sum()) if s in u.index.get_level_values(0) else 0,
                    int(u.loc[s][u.loc[s] >= 20].sum()) if s in u.index.get_level_values(0) else 0)
                for s in ("GP", "MFZ")}
    for lab, d in (("Niksejel own epicentre, all", nz[sel]),
                   ("Niksejel own epicentre, d_sta<=15km", nz[sel & (nz.d_sta <= 15).values]),
                   ("Niksejel own epicentre, d_sta<=10km", nz[sel & (nz.d_sta <= 10).values])):
        uc = units_count(d.lat.values, d.lon.values, d.seg.values)
        for s in ("GP", "MFZ"):
            grows.append(dict(set=lab, seg=s, n=int(d.seg.eq(s).sum()), n_units_ge20=uc[s][0],
                              n_events_in_units=uc[s][1]))
    # pairs (5 s, 25 km) with our segment; Niksejel geometry at its own epicentre; our sets
    ia, ib, _, _ = match(a_t, allc.lat.values, allc.lon.values, nzt, nz.lat.values, nz.lon.values, 5.0, 25.0)
    pr = allc.iloc[ia][["ID", "lat", "lon", "seg", "tier", "dist_min"]].reset_index(drop=True)
    pr["nz_i"] = ib
    pr = pr[pr.seg.isin(["GP", "MFZ"])].copy()
    pr["d_sta_nz"] = d_sta(nzt[pr.nz_i.values], nz.lat.values[pr.nz_i.values], nz.lon.values[pr.nz_i.values])
    for lab, ids in (("pairs, ours all located", None), ("pairs, ours tiers A-C (abc)", set(sets["abc"].ID)),
                     ("pairs, ours set E", set(sets["E_q2"].ID))):
        d0 = pr if ids is None else pr[pr.ID.isin(ids)]
        for glab, d in (("", d0), (", Niksejel d_sta<=15km", d0[d0.d_sta_nz <= 15]),
                        (", both <=15km (our dist_min, Niksejel d_sta)", d0[(d0.d_sta_nz <= 15) & (d0.dist_min <= 15)])):
            uc = units_count(d.lat.values, d.lon.values, d.seg.values)
            for s in ("GP", "MFZ"):
                grows.append(dict(set=lab + glab, seg=s, n=int(d.seg.eq(s).sum()), n_units_ge20=uc[s][0],
                                  n_events_in_units=uc[s][1]))
    pd.DataFrame(grows).to_csv(OUT / "geometry_counts.csv", index=False)
    print(pd.DataFrame(grows).to_string())

    pd.DataFrame(rows).to_csv(OUT / "inventory.csv", index=False)
    pd.DataFrame(mrows).to_csv(OUT / "match_counts.csv", index=False)
    (OUT / "inventory_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    coverage_map(sets["E_q2"], sets["abc"], nz, g, mt[win], sb)
    extra_inventory(c, sets, nz, nzt, a_t, st, mt, mtt)
    print(pd.DataFrame(rows).to_string())
    print(pd.DataFrame(mrows).to_string())


MAINSHOCKS = EXT / "ngeo_comcat_mainshocks_gorda/comcat_M5_2009-09-01_2015-10-16_box.csv"


def gk_window(M):
    """Gardner & Knopoff (1974) window: distance L (km) and time T (days) for magnitude M."""
    M = np.asarray(M, float)
    L = 10 ** (0.1238 * M + 0.983)
    T = np.where(M >= 6.5, 10 ** (0.032 * M + 2.7389), 10 ** (0.5409 * M - 0.547))
    return L, T


def mainshocks():
    """ComCat M >= 5.0 (fetched 2026-11-30 06:38 PST) with the v2 segment of the epicentre; kept: GP, MFZ, MTJ."""
    ms = pd.read_csv(MAINSHOCKS, usecols=["time", "latitude", "longitude", "mag", "magType", "id"])
    ms = ms.rename(columns={"latitude": "lat", "longitude": "lon"})
    ms["seg"] = segments_epicentre(ms.lon.values, ms.lat.values)
    ms["t"] = ts(ms.time.str.replace("Z", "", regex=False))
    ms["L_km"], ms["T_days"] = gk_window(ms.mag.values)
    return ms


def in_sequence(t_epoch, lat, lon, ms):
    """True where an event lies within a Gardner-Knopoff window of a kept mainshock: epicentral distance <= L and
    t_m - 1 day <= t <= t_m + T."""
    out = np.zeros(len(t_epoch), bool)
    for r in ms.itertuples(index=False):
        d = P.hav(lat, lon, r.lat, r.lon)
        dt = t_epoch - r.t
        out |= (d <= r.L_km) & (dt >= -86400.0) & (dt <= r.T_days * 86400.0)
    return out


def extra_inventory(c, sets, nz, nzt, a_t, st, mt, mtt):
    """Counts only (review of the draft, 2026-11-30): selection diagnostics of the GP match rate, nearest-OBS counts,
    Niksejel M >= 4 and its matches to moment tensors, mainshock list and sequence-window counts, duplicate epicentres."""
    rows = []

    def put(item, value, note=""):
        rows.append(dict(item=item, value=value, note=note))
    # (1) match rate of our GP events (set E, abc) by magnitude, dist_min, tier, year (5 s / 25 km pairs)
    ia, ib, _, _ = match(a_t, c.lat.values, c.lon.values, nzt, nz.lat.values, nz.lon.values, 5.0, 25.0)
    matched = set(c.ID.values[ia])
    for nm in ("E_q2", "abc"):
        g = sets[nm][sets[nm].seg.eq("GP")].copy()
        g["m"] = g.ID.isin(matched)
        g["Mc"] = pd.cut(g.M, [-9, 1.0, 1.5, 2.0, 2.5, 9], right=False).astype(str)
        g["dc"] = pd.cut(g.dist_min, [0, 5, 10, 15, 30, 1e9], right=False).astype(str)
        for col in ("Mc", "dc", "tier", "year"):
            for k, gg in g.groupby(col):
                put(f"GP_{nm}_match_rate_by_{col}:{k}", f"{int(gg.m.sum())}/{len(gg)}")
    # (2) nearest OBS (station elevation < 0 m) at the event time, Niksejel own epicentre GP/MFZ
    obs = st[st.elev < 0].copy()
    s0 = pd.to_datetime(obs.start).astype("int64").to_numpy() / 1e9
    s1 = pd.to_datetime(obs.end).astype("int64").to_numpy() / 1e9 + 86400.0

    def d_obs(t, la, lo):
        out = np.full(len(t), np.nan)
        for k in range(len(t)):
            on = (s0 <= t[k]) & (s1 >= t[k])
            if on.any():
                out[k] = np.min(P.hav(la[k], lo[k], obs.lat.values[on], obs.lon.values[on]))
        return out
    sel = nz.seg.isin(["GP", "MFZ"]).values
    dob = d_obs(nzt[sel], nz.lat.values[sel], nz.lon.values[sel])
    sub = nz[sel].assign(d_obs=dob)
    for s in ("GP", "MFZ"):
        for thr in (10, 15, 20):
            d = sub[sub.seg.eq(s) & (sub.d_obs <= thr)]
            bx = np.floor((d.lon + 132.0) / 0.5).astype(int)
            by = np.floor((d.lat - 38.0) / 0.5).astype(int)
            u = d.groupby([bx, by]).size()
            put(f"Niksejel_{s}_d_obs_le{thr}km", len(d), f"units>=20: {int((u >= 20).sum())}, events in them "
                f"{int(u[u >= 20].sum())}")
    put("OBS_station_rows_elev_lt_0", len(obs), json.dumps(obs.network.value_counts().to_dict()))
    # (3) Niksejel M >= 4 in the box; matches to ComCat moment tensors (phase18 tolerances, one-to-one)
    b = in_box(nz.lat.values, nz.lon.values)
    big = nz[b & (nz.mag >= 4.0)]
    put("Niksejel_box_M_ge_4", len(big), json.dumps(big.seg.value_counts().to_dict()))
    ja, jb, _, _ = match(mtt, mt.lat.values, mt.lon.values, nzt, nz.lat.values, nz.lon.values, 5.0, 50.0)
    mm = nz.iloc[jb]
    put("Niksejel_matched_to_MT_any_M_box", int(in_box(mm.lat.values, mm.lon.values).sum()),
        json.dumps(mm[in_box(mm.lat.values, mm.lon.values)].seg.value_counts().to_dict()))
    # (4) duplicate epicentres in the box
    dup = nz[b].groupby(["lat", "lon"]).size()
    put("Niksejel_box_rows_sharing_epicentre", int(dup[dup > 1].sum()), f"{int((dup > 1).sum())} epicentres")
    # (5) mainshocks and Gardner-Knopoff sequence windows (counts)
    ms = mainshocks()
    ms.to_csv(OUT / "mainshocks_all_box.csv", index=False)
    keep = ms[ms.seg.isin(["GP", "MFZ", "MTJ"])]
    put("mainshocks_M5_GP_MFZ_MTJ", len(keep), ";".join(f"{r.time[:10]} M{r.mag} {r.seg}" for r in keep.itertuples()))
    seqn = in_sequence(nzt, nz.lat.values, nz.lon.values, keep)
    for s in ("GP", "MFZ"):
        m_ = nz.seg.eq(s).values
        put(f"Niksejel_{s}_in_GK_sequence", f"{int((seqn & m_).sum())}/{int(m_.sum())}")
        e = sets["E_q2"][sets["E_q2"].seg.eq(s)]
        se = in_sequence(ts(e.time), e.lat.values, e.lon.values, keep)
        put(f"v61_E_{s}_in_GK_sequence", f"{int(se.sum())}/{len(e)}")
        pr_ = c.iloc[ia]
        pr_ = pr_[pr_.seg.eq(s)]
        sp = in_sequence(ts(pr_.time), pr_.lat.values, pr_.lon.values, keep)
        put(f"pairs_all_located_{s}_in_GK_sequence", f"{int(sp.sum())}/{len(pr_)}")
    pd.DataFrame(rows).to_csv(OUT / "inventory_extra.csv", index=False)
    print(pd.DataFrame(rows).to_string())


def coverage_map(E, A, nz, g, mt, sta):
    """Epicentres only (no depth): v6.1 tiers A-C and set E in GP/MFZ, Niksejel GP/MFZ, Gong offshore, MT, OBS."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    okabe = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True, constrained_layout=True)
    for ax, (title, layers) in zip(axs, [
        ("v6.1 (this study)", [(A[A.seg.isin(["GP", "MFZ"])], "tiers A-C", okabe[4], 1.0),
                               (E[E.seg.isin(["GP", "MFZ"])], "Q2 set E (A-B, sig_z <= 3 km)", okabe[5], 3.0)]),
        ("independent", [(nz[nz.seg.isin(["GP", "MFZ"])], "Niksejel & Zhang 2026", okabe[2], 1.0),
                         (g[(g.Lon < -124.3) & g.seg.isin(["GP", "MFZ"])].rename(columns={"Lon": "lon", "Lat": "lat"}),
                          "Gong & Lee 2025", okabe[0], 1.0),
                         (mt[mt.seg.isin(["GP", "MFZ"])], "ComCat MT 2010-2016", okabe[6], 12.0)])]):
        for d, lab, col, s in layers:
            ax.scatter(d.lon, d.lat, s=s, c=col, lw=0, label=f"{lab} (n {len(d):,})", rasterized=True)
        ax.scatter(sta.lon, sta.lat, s=10, marker="^", facecolor="none", edgecolor="k", lw=0.5,
                   label=f"stations in box (n {len(sta)})")
        pts, sub, tj = P.pb2002()
        for k in ("OSR", "OTF"):
            xy = pts[k]
            ax.plot(xy[:, 0], xy[:, 1], ".", ms=0.4, c="0.4")
        ax.set_xlim(BOX[2], BOX[3])
        ax.set_ylim(BOX[0], BOX[1])
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Longitude (deg)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, loc="upper right", markerscale=2)
        ax.set_aspect(1 / np.cos(np.radians(41.6)))
    axs[0].set_ylabel("Latitude (deg)", fontsize=8)
    fig.savefig(BIG / "inventory_coverage.png", dpi=300)


if __name__ == "__main__":
    main()
