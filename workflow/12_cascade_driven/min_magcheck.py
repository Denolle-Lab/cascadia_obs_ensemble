"""One magnitude sanity check of the v4B magnitudes (D-B205 step 4; plan EL-308, check card EL-309).

v4B M (McBrearty's local magnitude, as delivered) and the v6.1 M of the same detections are compared with three
external references, per segment (the seg column of the v4B ingest table: pb_common.assign_segments, boundaries v2):
  1. ComCat (the ANSS table on disk, 2010-2016): "ComCat Mw" where the preferred magnitude is a moment magnitude
     (mw, mww, mwr, mwc, mwb) or where a ComCat tensor Mw is listed for the ComCat id in comcat_mt_matched_v61.csv;
     otherwise the preferred non-Mw magnitude, one row per type (ML, Md, mb, ...). Mw and non-Mw are never pooled.
  2. Lange et al. 2026, Blanco (catalog_compare_1214 cache; its mag column is the Mw column of the Zenodo absolute
     file). The Ml column of the same file is read beside it, as a separate row.
  3. Ren et al. 2023, Blanco (cache; mag is the Mw column of Data Set S1). Ml beside it, as a separate row.

Matching: McBrearty's one-to-one bipartite assignment (tools/event_matching/event_matching.match_catalogs, solver
lsa), epicentral distance, windows 10 s and 50 km (the paper Methods rule). The problem is solved on time blocks
that are separated by gaps longer than the time window in the merged time series of both catalogs; no candidate pair
crosses such a gap, so the blocks give the same optimum as one global solve (--selftest compares the two).
A rematch with the reference times shifted by +600 s gives the count of chance matches.

Statistics per reference scale x segment x magnitude column (v4B M on all pairs; v4B M and v6.1 M on the pairs that
have both): n, median and quartiles of (M - reference M), and a slope range: the OLS slope of M on the reference M
(selection on the reference) and the inverse of the OLS slope of the reference M on M (selection on M), on individual
pairs (EL-258, EL-263; no bin medians). No p-value or test (D-B187). Pairs with a non-earthquake flag on either side
stay in the pair table and are left out of the statistics.

Nothing is dropped, clamped or corrected. v4B is PRIVATE: outputs go to the study folder on /wd1 only (chmod 700);
this file holds no v4B number.

  python min_magcheck.py [--selftest]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/wd1/mdenolle_data/paper_plan/tools/event_matching")
from event_matching import match_catalogs  # noqa: E402

STUDY = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream")
OUT = STUDY / "minimal/mag_check_v4BM"
INGEST = STUDY / "ingest/v4B_events.parquet"
V4B_SOURCE = Path("/home/mdenolle/cascadia_obs_ensemble/data/catalog_v4B/Cascadia_relocated_file_ver_2.csv")
ANSS = Path("/home/mdenolle/cascadia_obs_ensemble/data/magnitude_v4/anss_2010-16.csv")
MT = Path("/wd1/mdenolle_data/magnitude_converged/v6.1/comcat_mt_matched_v61.csv")
CC = Path("/wd1/mdenolle_data/paper_plan/catalog_compare_1214/data")
LANGE_CACHE, REN_CACHE = CC / "cache_ref_lange.parquet", CC / "cache_ref_ren.parquet"
LANGE_RAW = Path("/wd1/mdenolle_data/external_geo/ngeo_lange2026_blanco/extract/ZENODO-DATASUBMISSION-BLANCO-SEISMICITY/"
                 "HYPOCENTERS-BLANCO/BLANCO-DLANGE-ETAL-2025-ABSOLUTE-LOCATIONS.dat")
REN_RAW = Path("/home/mdenolle/cascadia_obs_ensemble/paper_inbox/2022jb026045-sup-0002-data set si-s01.dat")
MATCHER = Path("/wd1/mdenolle_data/paper_plan/tools/event_matching/event_matching.py")

TW, SW = 10.0, 50e3            # matcher windows: seconds, metres (paper Methods rule; sigma_t = 10 s, sigma_d = 50 km)
SHIFT = 600.0                  # s, reference times shifted for the chance-match count
SLOPE_NMIN, SLOPE_RANGE_MIN = 10, 0.5   # a slope needs >= 10 pairs and a reference range >= 0.5 units
# segment order and roles of s1_common.py (D-B115)
HOT = ["AX", "JR", "EN", "EXR", "GR", "BL", "SOV", "MSH"]
COLD = ["GP", "MFZ", "MTJ", "GS"]
OUTGROUP = ["EXP", "JP"]
SEGS = HOT + COLD + OUTGROUP
ROLE = {**{s: "hot" for s in HOT}, **{s: "cold" for s in COLD}, **{s: "outgroup" for s in OUTGROUP}, "AX": "hot (known)",
        "MSH": "hot (known)"}
LABEL = "exploratory (v4B), D-B205 magnitude sanity check, private"
V4B_COLS = ["event_id", "raw_ID", "time", "lat", "lon", "magnitude", "seg", "v61_ID", "v61_M", "v61_M_type",
            "is_earthquake_v4b", "event_flag_v4b"]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def posix(s):
    t = pd.to_datetime(pd.Series(np.asarray(s)), utc=True, format="mixed")
    return (t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()


def posix_hms(date, hms):
    """POSIX seconds from 'YYYY-mm-dd' and 'HH:MM:SS.ss' strings; seconds are added as a duration, so a written
    second of 60.00 (7 rows of the Lange file) rolls into the next minute, as in the catalog_compare_1214 cache."""
    date, hms = pd.Series(np.asarray(date)), pd.Series(np.asarray(hms))
    p = hms.str.split(":", expand=True)
    t = pd.to_datetime(date, utc=True, format="%Y-%m-%d") + pd.to_timedelta(p[0].astype(int), unit="h") + \
        pd.to_timedelta(p[1].astype(int), unit="m") + pd.to_timedelta(p[2].astype(float), unit="s")
    return (t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()


def km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


# ----------------------------------------------------------------------------------------------------------- loaders
def load_v4b():
    v = pd.read_parquet(INGEST, columns=V4B_COLS)
    v["t"] = posix(v.time)
    if not np.isfinite(v.t).all() or not np.isfinite(v.lat).all() or not np.isfinite(v.lon).all():
        raise SystemExit("v4B ingest: a row without time or epicentre")
    return v.reset_index(drop=True)


def load_comcat():
    a = pd.read_csv(ANSS, usecols=["time", "latitude", "longitude", "mag", "magType", "net", "id", "type"])
    a = a.rename(columns={"latitude": "lat", "longitude": "lon", "id": "ref_id", "type": "ref_event_type"})
    a["t"] = posix(a.time)
    a["pref_type"] = a.magType.astype(str).str.lower()
    mt = pd.read_csv(MT, usecols=["comcat_id", "Mw_mt", "mt_type"])
    if mt.groupby("comcat_id").Mw_mt.nunique().gt(1).any():
        raise SystemExit("comcat_mt_matched_v61.csv: a ComCat id with two different tensor Mw")
    mt = mt.drop_duplicates("comcat_id")
    a = a.merge(mt.rename(columns={"comcat_id": "ref_id"}), on="ref_id", how="left")
    pref_mw = a.pref_type.str.startswith("mw")
    a["ref_Mw"] = np.where(pref_mw, a.mag, a.Mw_mt)
    a["ref_Mw_source"] = np.where(pref_mw, "preferred " + a.magType.astype(str),
                                  np.where(a.Mw_mt.notna(), "tensor Mw (" + a.mt_type.astype(str) + ")", ""))
    names = {"ml": "ML", "md": "Md", "mb": "mb", "mh": "Mh", "m": "M (unspecified)"}
    names["nan"] = "(no magnitude type)"
    a["ref_nonMw_scale"] = np.where(a.ref_Mw.notna(), "", "ComCat " + a.pref_type.map(names).fillna(a.pref_type))
    a["ref_nonMw"] = np.where(a.ref_Mw.notna(), np.nan, a.mag)
    a["ref_is_eq"] = a.ref_event_type.eq("earthquake")
    return a.reset_index(drop=True)


def load_lange():
    c = pd.read_parquet(LANGE_CACHE)
    rows = [x.split() for x in LANGE_RAW.read_text().splitlines() if x.strip() and not x.startswith("#")]
    rows = [r for r in rows if len(r) >= 5]
    d = pd.DataFrame([r[:12] + [None] * (12 - len(r[:12])) for r in rows])
    if len(d) != len(c):
        raise SystemExit("Lange: raw file and cache differ in rows")
    t = posix_hms(d[0], d[1])
    mw, ml = pd.to_numeric(d[11], errors="coerce").to_numpy(), pd.to_numeric(d[8], errors="coerce").to_numpy()
    if not (np.allclose(t, c.t, atol=1e-3) and np.allclose(mw, c.mag, equal_nan=True)):
        raise SystemExit("Lange: raw file rows do not align with the cache (t or Mw)")
    c = c[["t", "lat", "lon", "mag"]].rename(columns={"mag": "ref_Mw"})
    c["ref_Ml"] = ml
    c["ref_id"] = ["lange_%05d" % i for i in range(len(c))]
    c["ref_is_eq"] = True
    return c


def load_ren():
    c = pd.read_parquet(REN_CACHE)
    r = pd.read_csv(REN_RAW, sep=r"\s+", comment="#", header=None)
    if len(r) != len(c):
        raise SystemExit("Ren: raw file and cache differ in rows")
    t = posix_hms(r[0], r[1])
    mw, ml = pd.to_numeric(r[10], errors="coerce").to_numpy(), pd.to_numeric(r[9], errors="coerce").to_numpy()
    if not (np.allclose(t, c.t, atol=1e-3) and np.allclose(mw, c.mag, equal_nan=True)):
        raise SystemExit("Ren: raw file rows do not align with the cache (t or Mw)")
    c = c[["t", "lat", "lon", "mag"]].rename(columns={"mag": "ref_Mw"})
    c["ref_Ml"] = ml
    c["ref_id"] = ["ren_%03d" % i for i in range(len(c))]
    c["ref_is_eq"] = True
    return c


# ---------------------------------------------------------------------------------------------------------- matching
def _arr(lat, lon, t):
    return np.c_[np.asarray(lat, float), np.asarray(lon, float), np.zeros(len(lat)), np.asarray(t, float)]


def match(cat, ref, shift=0.0, chunked=True):
    """One-to-one McBrearty matches between cat (v4B) and ref. Returns DataFrame i_cat, i_ref, weight."""
    rt = ref.t.to_numpy() + shift
    lo, hi = rt.min() - TW - 1.0, rt.max() + TW + 1.0
    ci_all = np.nonzero((cat.t.to_numpy() >= lo) & (cat.t.to_numpy() <= hi))[0]
    A = _arr(cat.lat.to_numpy()[ci_all], cat.lon.to_numpy()[ci_all], cat.t.to_numpy()[ci_all])
    B = _arr(ref.lat.to_numpy(), ref.lon.to_numpy(), rt)
    if not chunked:
        m, _, w = match_catalogs(A, B, temporal_win=TW, spatial_win=SW, distance="epicentral", return_weights=True)
        return pd.DataFrame(dict(i_cat=ci_all[m[:, 0]], i_ref=m[:, 1], weight=w))
    nA = len(A)
    allt = np.r_[A[:, 3], B[:, 3]]
    o = np.argsort(allt, kind="stable")
    ts, side = allt[o], np.r_[np.zeros(nA, int), np.ones(len(B), int)][o]
    loc = np.r_[np.arange(nA), np.arange(len(B))][o]
    gap = np.diff(ts) > TW                                   # no candidate pair crosses such a gap
    block = np.r_[0, np.cumsum(gap)]
    first = ts[np.r_[0, np.nonzero(gap)[0] + 1]]
    chunk = np.floor(first / 86400.0).astype(np.int64)[block]  # whole blocks grouped by the day they start
    cuts = np.r_[0, np.flatnonzero(np.diff(chunk)) + 1, len(ts)]
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        s, l = side[a:b], loc[a:b]
        ia, ib = np.sort(l[s == 0]), np.sort(l[s == 1])
        if len(ia) == 0 or len(ib) == 0:
            continue
        m, _, w = match_catalogs(A[ia], B[ib], temporal_win=TW, spatial_win=SW, distance="epicentral",
                                 return_weights=True)
        if len(m):
            out.append(pd.DataFrame(dict(i_cat=ci_all[ia[m[:, 0]]], i_ref=ib[m[:, 1]], weight=w)))
    if not out:
        return pd.DataFrame(dict(i_cat=[], i_ref=[], weight=[]))
    return pd.concat(out, ignore_index=True).sort_values("i_cat").reset_index(drop=True)


def pair_table(v, ref, m, reference):
    p = v.iloc[m.i_cat.to_numpy()].reset_index(drop=True).add_prefix("v4B_")
    r = ref.iloc[m.i_ref.to_numpy()].reset_index(drop=True).add_prefix("ref_").rename(columns=lambda c: c.replace(
        "ref_ref_", "ref_"))
    p = pd.concat([p, r], axis=1)
    p.insert(0, "reference", reference)
    p["dt_s"] = p.v4B_t - p.ref_t
    p["dist_km"] = km(p.v4B_lat, p.v4B_lon, p.ref_lat, p.ref_lon)
    p["weight"] = m.weight.to_numpy()
    if (p.dt_s.abs() > TW + 1e-6).any() or (p.dist_km > SW / 1e3 * 1.01).any():
        raise SystemExit(f"{reference}: a matched pair lies outside the windows (computation error)")
    if p.v4B_event_id.duplicated().any() or p.ref_id.duplicated().any():
        raise SystemExit(f"{reference}: a v4B or reference event matched twice (computation error)")
    return p


# -------------------------------------------------------------------------------------------------------- statistics
def stats(x_ref, y):
    """Median and quartiles of y - x_ref; slope range on individual pairs (forward OLS y on x; inverse of OLS x on y)."""
    d = y - x_ref
    q = np.quantile(d, [0.25, 0.5, 0.75]) if len(d) else [np.nan] * 3
    row = dict(n=len(d), median_diff=q[1], q25=q[0], q75=q[2], IQR=q[2] - q[0],
               ref_M_min=np.min(x_ref) if len(d) else np.nan, ref_M_max=np.max(x_ref) if len(d) else np.nan,
               slope_fwd=np.nan, slope_rev_inv=np.nan, slope_lo=np.nan, slope_hi=np.nan, r_pearson=np.nan,
               slope_note="")
    if len(d) < SLOPE_NMIN:
        row["slope_note"] = f"n < {SLOPE_NMIN}"
        return row
    if np.ptp(x_ref) < SLOPE_RANGE_MIN:
        row["slope_note"] = f"reference range < {SLOPE_RANGE_MIN}"
        return row
    cxy = np.cov(x_ref, y)
    fwd, rev = cxy[0, 1] / cxy[0, 0], cxy[0, 1] / cxy[1, 1]
    row.update(slope_fwd=fwd, slope_rev_inv=1.0 / rev if rev != 0 else np.nan,
               r_pearson=cxy[0, 1] / np.sqrt(cxy[0, 0] * cxy[1, 1]))
    row["slope_lo"], row["slope_hi"] = np.nanmin([fwd, row["slope_rev_inv"]]), np.nanmax([fwd, row["slope_rev_inv"]])
    if cxy[0, 1] <= 0:
        row["slope_note"] = "covariance <= 0"
    return row


def long_pairs(P):
    """One row per (pair, reference scale): reference M and its scale name."""
    rows = []
    for ref, g in P.groupby("reference"):
        if ref == "ComCat":
            a = g[g.ref_Mw.notna()].assign(ref_scale="ComCat Mw", ref_M=lambda x: x.ref_Mw)
            b = g[g.ref_Mw.isna()].assign(ref_scale=lambda x: x.ref_nonMw_scale, ref_M=lambda x: x.ref_nonMw)
            rows += [a, b]
        else:
            rows += [g.assign(ref_scale=f"{ref} Mw", ref_M=g.ref_Mw), g.assign(ref_scale=f"{ref} Ml", ref_M=g.ref_Ml)]
    return pd.concat(rows, ignore_index=True)


def table(L, Lshift):
    L = L[L.in_stats & np.isfinite(L.ref_M)].copy()
    rows = []
    for (ref, scale, seg), g in L.groupby(["reference", "ref_scale", "v4B_seg"]):
        ns = int(((Lshift.reference == ref) & (Lshift.ref_scale == scale) & (Lshift.v4B_seg == seg)).sum())
        base = dict(label=LABEL, reference=ref, ref_scale=scale, seg=seg, role=ROLE.get(seg, "other"),
                    n_matched_all=len(g), n_chance_shift600s=ns)
        a = g[np.isfinite(g.v4B_magnitude)]
        both = a[np.isfinite(a.v4B_v61_M)]
        for mag, sub, col in [("v4B M (all pairs with v4B M)", a, "v4B_magnitude"),
                              ("v4B M (pairs with v6.1 M)", both, "v4B_magnitude"),
                              ("v6.1 M (same pairs)", both, "v4B_v61_M")]:
            r = dict(base, magnitude=mag, **stats(sub.ref_M.to_numpy(float), sub[col].to_numpy(float)))
            # ComCat writes 0.00 for some events (uw md and nn ml rows of the ANSS table): kept as
            # ComCat gives them, counted here because a few of them set the slope of a small sample
            r["n_ref_M_exactly_0"] = int((sub.ref_M == 0).sum())
            r["n_days"] = int(pd.to_datetime(sub.v4B_t, unit="s").dt.floor("D").nunique()) if len(sub) else 0
            r["n_v61_Mw_type"] = int(sub.v4B_v61_M_type.isin(["Mw", "Mw_cal"]).sum()) if "v6.1" in mag else np.nan
            rows.append(r)
    T = pd.DataFrame(rows)
    T["seg_order"] = T.seg.map({s: i for i, s in enumerate(SEGS)}).fillna(99)
    T = T.sort_values(["reference", "ref_scale", "seg_order", "seg", "magnitude"]).drop(columns="seg_order")
    return T


# ---------------------------------------------------------------------------------------------------- D-B168 cases
def db168(v, cc, Pc):
    day = pd.to_datetime(v.t, unit="s").dt.strftime("%Y-%m-%d")
    caseA = (v.seg == "AX") & (day == "2015-04-24") & (v.magnitude >= 5.0)
    caseB = v.magnitude >= 5.5
    mc = Pc.set_index("v4B_event_id")
    mw_diff = (mc.v4B_magnitude - mc.ref_Mw)
    caseC_ids = set(mw_diff[mw_diff.abs() >= 0.5].index)
    sel = caseA | caseB | v.event_id.isin(caseC_ids)
    S = v[sel].copy()
    S["case_A_axial_20150424_M5"] = caseA[sel].to_numpy()
    S["case_B_M_ge_5p5"] = caseB[sel].to_numpy()
    S["case_C_off_ComCat_Mw_ge_0p5"] = S.event_id.isin(caseC_ids).to_numpy()
    keep = ["ref_id", "ref_mag", "ref_magType", "ref_Mw", "ref_Mw_source", "ref_nonMw", "ref_nonMw_scale",
            "ref_ref_event_type" if "ref_ref_event_type" in mc else "ref_event_type", "dt_s", "dist_km", "weight"]
    S = S.join(mc[keep], on="event_id")
    S["comcat_match"] = np.where(S.ref_id.notna(), "matched", "none")
    # context: ComCat events within the windows of the v4B event (any type), nearest ComCat event within 60 s
    ct, clat, clon = cc.t.to_numpy(), cc.lat.to_numpy(), cc.lon.to_numpy()
    o = np.argsort(ct)
    ct, clat, clon, cid = ct[o], clat[o], clon[o], cc.ref_id.to_numpy()[o]
    n_in, near_id, near_dt, near_d = [], [], [], []
    for t0, la, lo in zip(S.t, S.lat, S.lon):
        i0, i1 = np.searchsorted(ct, t0 - 60.0), np.searchsorted(ct, t0 + 60.0)
        dt, dd = t0 - ct[i0:i1], km(la, lo, clat[i0:i1], clon[i0:i1])
        n_in.append(int(((np.abs(dt) <= TW) & (dd <= SW / 1e3)).sum()))
        if i1 > i0:
            k = np.argmin(np.abs(dt))
            near_id.append(cid[i0 + k]); near_dt.append(dt[k]); near_d.append(dd[k])
        else:
            near_id.append(""); near_dt.append(np.nan); near_d.append(np.nan)
    S["n_comcat_in_windows"] = n_in
    S["nearest_comcat_60s_id"], S["nearest_comcat_60s_dt_s"], S["nearest_comcat_60s_dist_km"] = near_id, near_dt, near_d
    # context for matched events: v4B events inside the windows of the matched ComCat event
    vt, vla, vlo = v.t.to_numpy(), v.lat.to_numpy(), v.lon.to_numpy()
    ov = np.argsort(vt)
    vt, vla, vlo = vt[ov], vla[ov], vlo[ov]
    n_v4b = []
    for rid in S.ref_id:
        if not isinstance(rid, str):
            n_v4b.append(np.nan)
            continue
        r = cc.loc[cc.ref_id == rid].iloc[0]
        i0, i1 = np.searchsorted(vt, r.t - TW), np.searchsorted(vt, r.t + TW, side="right")
        n_v4b.append(int((km(r.lat, r.lon, vla[i0:i1], vlo[i0:i1]) <= SW / 1e3).sum()))
    S["n_v4B_in_windows_of_comcat"] = n_v4b
    S["v4B_minus_ComCat_Mw"] = S.magnitude - S.ref_Mw
    S["v61_minus_ComCat_Mw"] = S.v61_M - S.ref_Mw
    S.insert(0, "label", LABEL)
    S = S.drop(columns=["t"]).rename(columns={"magnitude": "v4B_M", "v61_M": "v61_M_same_detection"})
    return S.sort_values("time").reset_index(drop=True)


# ------------------------------------------------------------------------------------------------------------- main
def selftest(v, lange, ren):
    """Chunked and global solves give the same pairs (Ren: whole catalog; Lange: one month)."""
    res = {}
    lm = lange[(lange.t >= posix(["2013-03-01"])[0]) & (lange.t < posix(["2013-04-01"])[0])].reset_index(drop=True)
    for name, ref in [("Ren", ren), ("Lange 2013-03", lm)]:
        a, b = match(v, ref), match(v, ref, chunked=False)
        same = a[["i_cat", "i_ref"]].sort_values("i_cat").to_numpy().tolist() == \
            b[["i_cat", "i_ref"]].sort_values("i_cat").to_numpy().tolist()
        res[name] = dict(n_chunked=len(a), n_global=len(b), identical=bool(same))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="compare chunked and global solves, then exit")
    a = ap.parse_args()
    t0 = time.process_time()
    v, cc, lange, ren = load_v4b(), load_comcat(), load_lange(), load_ren()
    if a.selftest:
        r = selftest(v, lange, ren)
        print(json.dumps(r, indent=1))
        (OUT / "selftest_chunking.json").write_text(json.dumps(r, indent=1))
        if not all(x["identical"] for x in r.values()):
            raise SystemExit("chunked and global matches differ")
        return
    refs = [("ComCat", cc), ("Lange 2026", lange), ("Ren 2023", ren)]
    P, Ps, counts = [], [], {}
    for name, ref in refs:
        m = match(v, ref)
        p = pair_table(v, ref, m, name)
        ms = match(v, ref, shift=SHIFT)
        ps = pair_table(v, ref.assign(t=ref.t + SHIFT), ms, name)
        P.append(p); Ps.append(ps)
        counts[name] = dict(n_ref=len(ref), n_matched=len(p), n_chance_shift600s=len(ps),
                            n_v4B_in_ref_period=int(((v.t >= ref.t.min() - TW) & (v.t <= ref.t.max() + TW)).sum()))
    P = pd.concat(P, ignore_index=True)
    Ps = pd.concat(Ps, ignore_index=True)
    for X in (P, Ps):
        X["in_stats"] = X.v4B_is_earthquake_v4b.astype(bool) & X.ref_is_eq.astype(bool)
    P.insert(1, "label", LABEL)
    P.to_parquet(OUT / "matches.parquet", index=False)
    L, Ls = long_pairs(P), long_pairs(Ps)
    Ls = Ls[Ls.in_stats & np.isfinite(Ls.ref_M)]
    T = table(L, Ls)
    T.to_csv(OUT / "mag_vs_ref_by_segment.csv", index=False, float_format="%.3f")
    S = db168(v, cc, P[P.reference.eq("ComCat")])
    S.to_csv(OUT / "db168_cases.csv", index=False, float_format="%.3f")
    # unmatched ComCat Mw earthquakes (AP-15: reference events with no v4B counterpart are counted)
    matched_ids = set(P.loc[P.reference.eq("ComCat"), "ref_id"])
    um = cc[cc.ref_Mw.notna() & cc.ref_is_eq & ~cc.ref_id.isin(matched_ids)]
    counts["ComCat"]["n_Mw_earthquakes"] = int((cc.ref_Mw.notna() & cc.ref_is_eq).sum())
    counts["ComCat"]["n_Mw_earthquakes_unmatched"] = len(um)
    counts["ComCat"]["n_Mw_ge_5p5_unmatched"] = int((um.ref_Mw >= 5.5).sum())
    counts["pairs_out_of_stats_non_earthquake"] = {k: int((~g.in_stats).sum()) for k, g in P.groupby("reference")}
    counts["pairs_without_v4B_M"] = {k: int(g.v4B_magnitude.isna().sum()) for k, g in P.groupby("reference")}
    counts["pairs_without_v61_M"] = {k: int(g.v4B_v61_M.isna().sum()) for k, g in P.groupby("reference")}
    counts["db168"] = dict(case_A=int(S.case_A_axial_20150424_M5.sum()), case_B=int(S.case_B_M_ge_5p5.sum()),
                           case_C=int(S.case_C_off_ComCat_Mw_ge_0p5.sum()), rows=len(S))
    counts["cpu_s"] = round(time.process_time() - t0, 1)
    (OUT / "counts.json").write_text(json.dumps(counts, indent=1))
    try:
        commit = subprocess.run(["git", "-C", str(Path(__file__).parent), "log", "-1", "--format=%H", "--",
                                 Path(__file__).name], capture_output=True, text=True).stdout.strip()
    except Exception:                                   # noqa: BLE001
        commit = "unknown"
    man = dict(schema="seismo-agents/manifest/1", label=LABEL, plan=["EL-308", "EL-309"], decision="D-B205",
               created=pd.Timestamp.now(tz="America/Los_Angeles").isoformat(timespec="seconds"),
               code=dict(path=str(Path(__file__).resolve()), md5=md5(__file__), last_commit_of_file=commit or "uncommitted"),
               parameters=dict(matcher="event_matching.match_catalogs, solver lsa", distance="epicentral",
                               temporal_win_s=TW, spatial_win_km=SW / 1e3, chance_shift_s=SHIFT,
                               slope_nmin=SLOPE_NMIN, slope_ref_range_min=SLOPE_RANGE_MIN),
               inputs={str(p): md5(p) for p in [V4B_SOURCE, INGEST, ANSS, MT, LANGE_CACHE, REN_CACHE, LANGE_RAW,
                                                REN_RAW, MATCHER]},
               licences={"v4B": "private, unpublished (McBrearty); never public",
                         "ComCat": "USGS, public domain",
                         "Lange 2026 Zenodo 16879726": "see Zenodo record (not read here)",
                         "Ren 2023 Data Set S1": "JGR supporting information (Wiley terms)"},
               privacy="private-unpublished",
               outputs={f.name: md5(f) for f in [OUT / "matches.parquet", OUT / "mag_vs_ref_by_segment.csv",
                                                 OUT / "db168_cases.csv", OUT / "counts.json"]})
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
