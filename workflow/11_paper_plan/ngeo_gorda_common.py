"""Gate test "Gorda depths" (D-B118): shared paths, loaders, matching, geometry and sequence windows.

Pre-registration: data/paper_plan/ngeo_gates/gorda_depths/RULES.md (commit fbdd4c77, 2026-11-30 06:45:58 PST).
Depths: km below sea level (bsl), positive down. Independent catalogs: reading R1 (as given = bsl) and R2 (bsf: depth -
surface_km), RULES section 4.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "10_tomography"))
import pb_common as P          # noqa: E402
import q2_common as Q          # noqa: E402

ROOT = HERE.parents[1]
OUT = ROOT / "data/paper_plan/ngeo_gates/gorda_depths"
BIG = Path("/wd1/mdenolle_data/paper_plan/ngeo_gates/gorda_depths")
EXT = Path("/wd1/mdenolle_data/external_geo")
NZ = EXT / "pbv2_niksejel2026_offcasc/cascadia_catalog_Niksejel_Zhang_2026.csv"
GONG = EXT / "pbv2_gong2025_mtj/growclust_catalog.txt"
LIU = EXT / "pbv2_liu2026_mendocino_otf"
LANGE = EXT / "ngeo_lange2026_blanco/extract/ZENODO-DATASUBMISSION-BLANCO-SEISMICITY/HYPOCENTERS-BLANCO"
ZHOU = EXT / "pbv2_zhou2024_blanco/Blanco_EQ_2012to2013.csv"
MAINSHOCKS = EXT / "ngeo_comcat_mainshocks_gorda/comcat_M5_2009-09-01_2015-10-16_box.csv"
STA = ROOT / "data/station_coverage_review_2026-09-30.csv"
TIMING = Path("/wd1/mdenolle_data/catalog_v6/v6.1/pick_timing_confirmed_epochs.csv")
SEGS = ("GP", "MFZ")
W0, W1 = pd.Timestamp("2012-09-01", tz="UTC"), pd.Timestamp("2015-10-15", tz="UTC")
W0s, W1s = W0.value / 1e9, W1.value / 1e9
TOL = (5.0, 25.0)
TOL_SWITCH = (3.0, 20.0)
DELTA = 3.0
K = 1000
PREREG_COMMIT = "fbdd4c77b7fc66f901aa9652190276914dd00834"
PREREG_TIME = "2026-11-30 06:45:58 PST"
HASHES = {"workflow/11_paper_plan/q2_analysis.py": "2ae3527aabfa76c5056dada468a98ba213bd45f1",
          "workflow/11_paper_plan/q2_common.py": "f77391b1b07cbc0592d0e738578d7498817960ef",
          "workflow/11_paper_plan/pb_common.py": "be932ea28bb91d86ba53cbfb0a56b9cdbb1f012d"}
SEG_MD5 = "cc5e6918962fe73be3e91ae72da92f9d"
SEED = dict(off_day=2026113001, off_cell=2026113002, cal=2026113003, mt=2026113004, blockD=2026113005,
            b=2026113011, b_cal=2026113012, c_pop=2026113013, geom=2026113014, b_decl=2026113015,
            c_pop_decl=2026113016, q2_main=20261127, q2_lit_med=20261137, q2_lange=20261140)
REGIONS = [("Axial", 45.7, 46.2, -130.3, -129.7), ("Endeavour", 47.7, 48.3, -129.5, -128.7),
           ("Explorer", 48.3, 51.5, -131.5, -127.5), ("Blanco", 42.8, 44.7, -130.8, -126.4),
           ("Gorda", 40.5, 42.8, -128.0, -124.9), ("Mendocino", 39.5, 40.5, -128.5, -123.5),
           ("JdF ridge/plate", 44.7, 48.3, -131.5, -127.3), ("Offshore forearc", 40.5, 51.5, -127.3, -124.0),
           ("Puget/Georgia", 46.8, 49.5, -123.5, -121.8), ("Cascades", 40.5, 49.5, -122.4, -120.5)]  # a2_parse_hyp
log = P.log


def git_hash(path):
    return subprocess.run(["git", "hash-object", str(ROOT / path)], capture_output=True, text=True,
                          check=True).stdout.strip()


def assert_inputs():
    """RULES 13.1 (h): code hashes, PB_AXES and the segment table md5."""
    for p, h in HASHES.items():
        got = git_hash(p)
        assert got == h, f"{p}: hash {got} != registered {h}"
    assert P.AXES == "v2", P.AXES
    m = Q.md5(Q.CATS["v6.1"]["seg"])
    assert m == SEG_MD5, m
    return dict(hashes=HASHES, PB_AXES=P.AXES, segments_md5=m)


# ------------------------------------------------------------------ time, regions, segments, surface
def ts(x):
    """Epoch seconds (UTC) from 'YYYY-mm-dd[T ]HH:MM:SS.sss[+00:00|Z]' or 'YYYY/mm/dd ...'; tolerates seconds = 60."""
    s = pd.Series(np.asarray(x, dtype=str)).str.replace("Z", "", regex=False).str.replace(r"\+00:00$", "", regex=True)
    s = s.str.replace("/", "-", regex=False).str.replace(" ", "T", regex=False)
    d = s.str.slice(0, 10)
    hms = s.str.slice(11).str.split(":", expand=True).astype(float)
    day = pd.to_datetime(d, format="%Y-%m-%d", utc=True).astype("int64").to_numpy() / 1e9
    return day + hms[0].to_numpy() * 3600 + hms[1].to_numpy() * 60 + hms[2].to_numpy()


def region(lat, lon):
    out = np.full(len(lat), "Other onshore", dtype=object)
    done = np.zeros(len(lat), bool)
    for name, a, b, c, d in REGIONS:
        m = ~done & (lat >= a) & (lat < b) & (lon >= c) & (lon < d)
        out[m] = name
        done |= m
    return out


def segments_epicentre(lon, lat):
    """v2 segment (and d_otf) of an epicentre; depth NaN (GP, MFZ, GR, MTJ, BL do not depend on depth)."""
    df = pd.DataFrame({"lon": np.asarray(lon, float), "lat": np.asarray(lat, float), "depth": np.nan})
    df["region"] = region(df.lat.values, df.lon.values)
    s = P.assign_segments(df)
    return s.seg.values, s.d_otf.values, df.region.values


def surface_km(lon, lat):
    import b4_surface
    return np.asarray(b4_surface.surface_m(np.asarray(lon, float), np.asarray(lat, float)), float) / 1e3


def utc_day(t_epoch):
    return np.floor(np.asarray(t_epoch) / 86400.0).astype(np.int64)


def dep_year(t_epoch):
    """Cascadia Initiative deployment year: 1 August Y to 31 July Y+1 (UTC) -> Y."""
    d = pd.to_datetime(np.asarray(t_epoch), unit="s", utc=True)
    return np.where(d.month >= 8, d.year, d.year - 1)


def cell_only(lon, lat):
    a = np.floor(np.asarray(lon, float) / 0.1).astype(int)
    b = np.floor(np.asarray(lat, float) / 0.1).astype(int)
    return np.array([f"{x}_{y}" for x, y in zip(a, b)], dtype=object)


def cell_id(lon, lat, t_epoch):
    return np.array([f"{c}_{y}" for c, y in zip(cell_only(lon, lat), dep_year(t_epoch))], dtype=object)


# ------------------------------------------------------------------ catalogs
def ours():
    """v6.1 located events with the v2 segments (Q2 loader) + epoch time."""
    c, meta = Q.load_events("v6.1")
    meta = dict(meta, axes=f"D-B117 plate boundaries v2 (PB_AXES={P.AXES})")
    c["te"] = ts(c.time)
    return c.reset_index(drop=True), meta


def niksejel():
    n = pd.read_csv(NZ)
    n.columns = ["date", "time", "lat", "lon", "depth", "magtype", "mag"]
    n["te"] = ts(n.date + "T" + n.time)
    n["nid"] = -(np.arange(len(n)) + 1)                    # pseudo-catalog IDs (negative, RULES 9.1)
    return n


def lange(kind="ABSOLUTE"):
    """RULES 3.3 parse rule: first fields positional, 'X.X' -> NaN, malformed (15/12-field) rows kept."""
    f = next(LANGE.glob(f"*{kind}*.dat"))
    rows = []
    for ln in open(f):
        if ln.startswith("#") or not ln.strip():
            continue
        p = ln.split()
        v = lambda s: np.nan if "X" in s else float(s)   # noqa: E731
        if kind == "ABSOLUTE":
            r = dict(tstr=p[0] + "T" + p[1], lat=float(p[2]), lon=float(p[3]), depth=float(p[4]), ex=v(p[5]),
                     ey=v(p[6]), ez=v(p[7]), ml=v(p[8]), nsta=int(p[9]), rms=v(p[10]),
                     mw=v(p[11]) if len(p) == 12 else np.nan, nf=len(p))
        else:
            r = dict(tstr=p[0] + "T" + p[1], lat=float(p[2]), lon=float(p[3]), depth=float(p[4]), ml=v(p[5]),
                     nsta=int(p[6]), rms=v(p[7]), mw=v(p[8]) if len(p) == 9 else np.nan, nf=len(p))
        rows.append(r)
    L = pd.DataFrame(rows)
    L["te"] = ts(L.tstr)
    return L


def zhou():
    z = pd.read_csv(ZHOU)
    z.columns = ["date", "time", "lat", "lon", "depth", "ml"]
    z["te"] = ts(z.date + "T" + z.time)
    return z


def stations():
    st = pd.read_csv(STA)
    st["s0"] = pd.to_datetime(st.start).astype("int64").to_numpy() / 1e9
    st["s1"] = pd.to_datetime(st.end).astype("int64").to_numpy() / 1e9 + 86400.0
    return st


def nearest_station(t_epoch, lat, lon, st, obs_only=True):
    """Horizontal km to the nearest station operating at t (start <= t <= end + 1 day); OBS = elev < 0 m."""
    s = st[st.elev < 0] if obs_only else st
    s0, s1, sla, slo = s.s0.values, s.s1.values, s.lat.values, s.lon.values
    t_epoch, lat, lon = np.asarray(t_epoch), np.asarray(lat), np.asarray(lon)
    out = np.full(len(t_epoch), np.nan)
    day = utc_day(t_epoch)
    for d in np.unique(day):
        k = day == d
        on = (s0 <= t_epoch[k].min()) & (s1 >= t_epoch[k].max())
        on2 = (s0 <= t_epoch[k].max()) & (s1 >= t_epoch[k].min())
        if not on2.any():
            continue
        if on.sum() == on2.sum():
            dd = P.hav(lat[k][:, None], lon[k][:, None], sla[on][None], slo[on][None])
            out[np.where(k)[0]] = dd.min(axis=1)
        else:
            for i in np.where(k)[0]:
                o = (s0 <= t_epoch[i]) & (s1 >= t_epoch[i])
                if o.any():
                    out[i] = np.min(P.hav(lat[i], lon[i], sla[o], slo[o]))
    return out


# ------------------------------------------------------------------ matching
def candidates(a_t, a_lat, a_lon, b_t, b_lat, b_lon, dtm, dxm):
    o = np.argsort(b_t, kind="stable")
    bt = b_t[o]
    lo = np.searchsorted(bt, a_t - dtm, "left")
    hi = np.searchsorted(bt, a_t + dtm, "right")
    ia = np.repeat(np.arange(len(a_t)), hi - lo)
    if len(ia) == 0:
        return pd.DataFrame(columns=["ia", "ib", "dt", "dx"])
    ib = o[np.concatenate([np.arange(l_, h_) for l_, h_ in zip(lo, hi)]).astype(int)]
    dt = a_t[ia] - b_t[ib]
    dx = P.hav(a_lat[ia], a_lon[ia], b_lat[ib], b_lon[ib])
    ok = (np.abs(dt) <= dtm) & (dx <= dxm)
    return pd.DataFrame({"ia": ia[ok], "ib": ib[ok], "dt": dt[ok], "dx": dx[ok]})


def greedy(p, cost=None):
    """One-to-one greedy assignment on the candidate table; default order |dt| then dx (RULES 6.1)."""
    if len(p) == 0:
        return p.assign(n_cand_a=[])
    p = p.copy()
    p["adt"] = p.dt.abs()
    p["n_cand_a"] = p.groupby("ia").ib.transform("size")
    p = p.sort_values(["adt", "dx"] if cost is None else [cost, "adt", "dx"], kind="stable")
    ua, ub, keep = set(), set(), []
    for r in p[["ia", "ib"]].itertuples(index=True):
        if r.ia in ua or r.ib in ub:
            continue
        ua.add(r.ia)
        ub.add(r.ib)
        keep.append(r.Index)
    return p.loc[keep].drop(columns="adt").reset_index(drop=True)


def match(a_t, a_lat, a_lon, b_t, b_lat, b_lon, dtm=TOL[0], dxm=TOL[1], combined=False):
    p = candidates(a_t, a_lat, a_lon, b_t, b_lat, b_lon, dtm, dxm)
    if combined and len(p):
        p["cost"] = np.abs(p.dt) / dtm + p.dx / dxm
        return greedy(p, "cost")
    return greedy(p)


# ------------------------------------------------------------------ sequence windows
def gk_window(M):
    M = np.asarray(M, float)
    L = 10 ** (0.1238 * M + 0.983)
    T = np.where(M >= 6.5, 10 ** (0.032 * M + 2.7389), 10 ** (0.5409 * M - 0.547))
    return L, T


def uh_window(M):
    M = np.asarray(M, float)
    return np.exp(-1.024 + 0.804 * M), np.exp(-2.87 + 1.235 * M)


def mainshocks():
    ms = pd.read_csv(MAINSHOCKS, usecols=["time", "latitude", "longitude", "mag", "magType", "id"])
    ms = ms.rename(columns={"latitude": "lat", "longitude": "lon"})
    ms["seg"] = segments_epicentre(ms.lon.values, ms.lat.values)[0]
    ms["te"] = ts(ms.time)
    ms = ms[ms.seg.isin(["GP", "MFZ", "MTJ"])].reset_index(drop=True)
    assert len(ms) == 11, len(ms)
    return ms


def in_sequence(t_epoch, lat, lon, ms, kind="gk"):
    L, T = (gk_window if kind == "gk" else uh_window)(ms.mag.values)
    out = np.zeros(len(t_epoch), bool)
    for r, l_, t_ in zip(ms.itertuples(index=False), L, T):
        d = P.hav(np.asarray(lat), np.asarray(lon), r.lat, r.lon)
        dt = np.asarray(t_epoch) - r.te
        out |= (d <= l_) & (dt >= -86400.0) & (dt <= t_ * 86400.0)
    return out


# ------------------------------------------------------------------ spikes
def resolution(depth):
    """Depth resolution of a catalog (km): smallest positive step between distinct values rounded to 1 m."""
    u = np.unique(np.round(np.asarray(depth, float)[np.isfinite(depth)], 3))
    d = np.diff(u)
    return float(np.round(d[d > 0].min(), 3))


def spike_values(depth, threshold, res=0.1):
    """RULES 7.2: grid values (resolution res) with count >= threshold and >= 5 x max(median count of the neighbours
    v +- k res, k = 1..1.0/res, zeros included, 1)."""
    g = np.round(np.asarray(depth, float) / res).astype(np.int64)
    vc = pd.Series(g).value_counts()
    nk = int(round(1.0 / res))
    out = []
    for v, n in vc.items():
        if n < threshold:
            continue
        nb = [vc.get(v + k, 0) for k in range(-nk, nk + 1) if k != 0]
        if n >= 5 * max(np.median(nb), 1):
            out.append(dict(value_km=round(v * res, 3), count=int(n), neigh_median=float(np.median(nb)),
                            threshold=threshold))
    return pd.DataFrame(out, columns=["value_km", "count", "neigh_median", "threshold"])


def is_spike(depth, spikes, res=0.1):
    return np.isin(np.round(np.asarray(depth, float) / res).astype(np.int64),
                   np.round(spikes.value_km.values / res).astype(np.int64))


# ------------------------------------------------------------------ bootstrap
def block_boot(vals, blocks, K_, seed, stat=np.median):
    """Block bootstrap of stat over the values; vals may be 2-D [n, r] (readings share the resample indices).
    Each call starts the stream from `seed`."""
    vals = np.asarray(vals, float)
    if vals.ndim == 1:
        vals = vals[:, None]
    ub, inv = np.unique(np.asarray(blocks), return_inverse=True)
    members = [np.where(inv == j)[0] for j in range(len(ub))]
    rng = np.random.default_rng(seed)
    out = None
    for k in range(K_):
        pick = rng.integers(0, len(ub), len(ub))
        idx = np.concatenate([members[j] for j in pick])
        v = np.atleast_1d(stat(vals[idx], axis=0))
        if out is None:
            out = np.full((K_, len(v)), np.nan)
        out[k] = v
    return out


def q(x, p):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if len(x) else np.nan
