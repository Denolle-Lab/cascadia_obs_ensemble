"""Coverage of the along-ridge style comparison (D-B119 study 2): counts, tiers, years, station distances, depth
uncertainty, magnitude coverage and completeness from counts, per along-axis segment, in catalog v6.1 and in the
external catalogs; station coverage through time; contemporaneous windows. SCOPING ONLY: no swarm share, migration
speed, b-value, tidal or other style statistic is computed here. Run with python -I (reads untrusted external files).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import ridge_common as R
import ridge_external as X

T = R.OUT / "tables"
T.mkdir(parents=True, exist_ok=True)
W = R.WORK / "coverage"
W.mkdir(parents=True, exist_ok=True)


def mc_maxc(m, dm=0.1):
    """Completeness from counts: maximum curvature (mode of the 0.1 histogram) + 0.2 (Woessner & Wiemer 2005)."""
    m = np.asarray(m, float)
    m = m[np.isfinite(m)]
    if m.size < 50:
        return np.nan
    b = np.round(m / dm) * dm
    v, n = np.unique(b, return_counts=True)
    return float(v[n.argmax()] + 0.2)


def v61():
    c = R.load_catalog()
    c = c[c.loc_source.eq("nll3d")].copy()
    d, code = R.dist_to_axis(c.lon.values, c.lat.values)
    c["d_axis"] = d
    c["axis_code"] = code
    c["aseg"] = R.along_segment(c.lon.values, c.lat.values, d)
    c.to_parquet(W / "v61_aseg.parquet")
    return c


def table_v61(c):
    rows = []
    eq = c.event_flag.isna() & c.review_P1.ne(True)
    for code in R.SEG_CODES:
        g = c[(c.aseg == code) & eq]
        if not len(g):
            rows.append(dict(segment=code, name=R.SEG_NAMES[code], n=0))
            continue
        yrs = g.t.dt.year.value_counts().sort_index()
        mc = mc_maxc(g.M)
        rows.append(dict(
            segment=code, name=R.SEG_NAMES[code], n=len(g),
            tier_A=int((g.tier == "A").sum()), tier_B=int((g.tier == "B").sum()), tier_C=int((g.tier == "C").sum()),
            tier_D=int((g.tier == "D").sum()),
            first=str(g.t.min())[:10], last=str(g.t.max())[:10],
            per_year="; ".join(f"{int(y)}:{n}" for y, n in yrs.items()),
            depth_quality="; ".join(f"{k}:{v}" for k, v in g.depth_quality.value_counts().items()),
            dist_min_median_km=round(float(g.dist_min.median()), 1),
            frac_dist_min_le15=round(float((g.dist_min <= 15).mean()), 3),
            sig_z_median_km=round(float(g.sig_z.median()), 2), frac_sig_z_le2=round(float((g.sig_z <= 2).mean()), 3),
            h_max_median_km=round(float(g.h_max.median()), 2),
            n_with_M=int(g.M.notna().sum()), M_min=round(float(g.M.min()), 2), M_max=round(float(g.M.max()), 2),
            Mc_maxc=mc, n_abc_ge_Mc=int(((g.M >= mc) & g.tier.isin(["A", "B", "C"])).sum()) if np.isfinite(mc) else 0,
            n_ge_M2=int((g.M >= 2).sum()), n_ge_M3=int((g.M >= 3).sum()),
            seg_labels_pb_common="; ".join(f"{k}:{v}" for k, v in g.seg.value_counts().items())))
    out = pd.DataFrame(rows)
    out.to_csv(T / "coverage_v61_segments.csv", index=False)
    return out


def stations_by_month(c):
    st = R.stations()
    st = st[st.elev_m < -500].copy()  # seafloor stations
    st["t0"] = pd.to_datetime(st.epoch_start)
    st["t1"] = pd.to_datetime(st.epoch_end).fillna(pd.Timestamp("2016-12-31"))
    months = pd.date_range("2010-01-01", "2016-12-01", freq="MS")
    rows = []
    for _, code, a, b, axcodes in R.SEGMENTS:
        d, _ = R.dist_to_axis(st.lon.values, st.lat.values, codes=axcodes)
        inb = st.lat.between(a - 0.15, b + 0.15).to_numpy()
        near = st[(d <= 30) & inb]
        for m in months:
            on = near[(near.t0 <= m + pd.offsets.MonthEnd(0)) & (near.t1 >= m)]
            rows.append(dict(segment=code, month=m, n_obs_30km=len(on), stations=",".join(sorted(on.sid))))
    s = pd.DataFrame(rows)
    s.to_csv(T / "coverage_obs_within30km_by_month.csv", index=False)
    return s


def external(c):
    rows = []
    per_year = []
    for name, f in X.READERS.items():
        d = f()
        if name == "krauss2025_kemf":
            g = d
            seg = "ENDV (KEMF range <= 60 km, no epicentre)"
            rows.append(dict(catalog=name, segment=seg, n=len(g), first=str(g.t.min())[:10], last=str(g.t.max())[:10],
                             mag_type=g.mag_type.iloc[0], Mc_maxc=mc_maxc(g.mag), n_ge_Mc=int((g.mag >= mc_maxc(g.mag)).sum()),
                             n_ge_M2=int((g.mag >= 2).sum()), depth_median=np.nan, frac_depth_fixed=np.nan))
            for y, n in g.t.dt.year.value_counts().sort_index().items():
                per_year.append(dict(catalog=name, segment="ENDV", year=int(y), n=int(n)))
            continue
        d = d[np.isfinite(d.lat) & np.isfinite(d.lon)]
        dd, _ = R.dist_to_axis(d.lon.values, d.lat.values)
        d["aseg"] = R.along_segment(d.lon.values, d.lat.values, dd)
        for code in R.SEG_CODES:
            g = d[d.aseg == code]
            if len(g) == 0:
                continue
            mc = mc_maxc(g.mag)
            rows.append(dict(catalog=name, segment=code, n=len(g), first=str(g.t.min())[:10], last=str(g.t.max())[:10],
                             mag_type=str(g.mag_type.iloc[0]), Mc_maxc=mc,
                             n_ge_Mc=int((g.mag >= mc).sum()) if np.isfinite(mc) else 0,
                             n_ge_M2=int((g.mag >= 2).sum()), depth_median=round(float(g.depth.median()), 2),
                             frac_depth_fixed=round(float(g.depth_fixed.mean()), 3) if "depth_fixed" in g else np.nan,
                             erh_median=round(float(g.erh.median()), 2) if "erh" in g else np.nan))
            for y, n in g.t.dt.year.value_counts().sort_index().items():
                per_year.append(dict(catalog=name, segment=code, year=int(y), n=int(n)))
    e = pd.DataFrame(rows)
    e.to_csv(T / "coverage_external_segments.csv", index=False)
    pd.DataFrame(per_year).to_csv(T / "coverage_external_per_year.csv", index=False)
    return e


def windows(c, s):
    """Contemporaneous windows: months in which each segment has >= 1 OBS within 30 km (v6.1), and spans of the
    external catalogs; pairwise overlap in months."""
    cov = s[s.n_obs_30km > 0].groupby("segment").month.apply(lambda x: set(x.dt.to_period("M")))
    src = {f"v6.1 OBS<=30km {k}": v for k, v in cov.items()}
    e = pd.read_csv(T / "coverage_external_segments.csv")
    for _, r in e.iterrows():
        if r.n >= 200:
            src[f"{r.catalog} {r.segment.split(' ')[0]}"] = set(pd.period_range(r["first"][:7], r["last"][:7], freq="M"))
    keys = list(src)
    M = pd.DataFrame(0, index=keys, columns=keys)
    for a in keys:
        for b in keys:
            M.loc[a, b] = len(src[a] & src[b])
    M.to_csv(T / "coverage_overlap_months.csv")
    spans = pd.DataFrame([dict(source=k, months=len(v), first=str(min(v)) if v else "", last=str(max(v)) if v else "")
                          for k, v in src.items()])
    spans.to_csv(T / "coverage_spans.csv", index=False)
    return M, spans


if __name__ == "__main__":
    c = v61()
    print(table_v61(c).to_string())
    s = stations_by_month(c)
    print(s.groupby("segment").n_obs_30km.agg(["max", lambda x: int((x > 0).sum())]))
    print(external(c).to_string())
    M, spans = windows(c, s)
    print(spans.to_string())
