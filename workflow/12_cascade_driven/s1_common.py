"""S1 (D-B123): real-catalog inputs for the catalog tests (RULES_catalog_tests.md section 3).

Reads a catalog CSV (v6.1 layout; v6.2 is expected to keep the columns used here), builds the event set E0, joins the
plate-boundary segments (pb_common.assign_segments, boundaries v2, recomputed from the hypocentres of the catalog
given), fixes the windows, the segment Mc and the uniform Mc, and returns one s1_tests.Seg per segment and Mc.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "11_paper_plan"))
os.environ.setdefault("PB_AXES", "v2")
import pb_common as PB  # noqa: E402
import s1_tests as TS   # noqa: E402

HOT = ["AX", "JR", "EN", "EXR", "GR", "BL", "SOV", "MSH"]
COLD = ["GP", "MFZ", "MTJ", "GS"]
KNOWN = ["AX", "MSH"]          # known forcing (eruption, volcano): reported, not evidence (RULES 9.4)
OUTGROUP = ["EXP", "JP"]       # declared out-of-group check (RULES 9.4)
SEG_ORDER = HOT + COLD + OUTGROUP
EPOCH = pd.Timestamp("2010-01-01", tz="UTC")
W_OFF = ("2012-01-01", "2015-09-01")
W_AX = ("2014-11-01", "2017-01-01")
W_K9 = {"default": ("2011-10-01", "2015-10-01"), "MSH": ("2010-01-01", "2017-01-01"),
        "GS": ("2010-01-01", "2017-01-01"), "MTJ": ("2010-01-01", "2017-01-01")}
HIST_DAYS = 365.0
N1_MIN = 200
COLS = ["ID", "time", "lat", "lon", "depth", "loc_source", "tier", "region", "h_max", "h_min", "event_flag",
        "review_problems", "M", "M_type", "ML"]


def md5(path, n=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()


def role(seg):
    if seg in KNOWN:
        return "known"
    if seg in HOT:
        return "hot"
    if seg in COLD:
        return "cold"
    if seg in OUTGROUP:
        return "outgroup"
    return "none"


def load_events(csv, ml_only=False, tiers=("A", "B", "C")) -> pd.DataFrame:
    """Event set E0 (RULES 3.2) with segments. ml_only: control K3 (ML column instead of M)."""
    head = pd.read_csv(csv, nrows=0).columns
    cols = [c for c in COLS + ["review_not_earthquake"] if c in head]
    c = pd.read_csv(csv, usecols=cols, low_memory=False)
    c = c[c.loc_source.ne("none")].copy()
    keep = c.event_flag.isna() & c.tier.isin(list(tiers)) & ~c.review_problems.fillna("").str.contains("P1")
    if "review_not_earthquake" in c:
        keep &= ~c.review_not_earthquake.astype(str).str.lower().eq("true")
    c = c[keep].copy()
    if ml_only:
        c["M"] = c.ML
        c["M_type"] = "ML"
    c = c[np.isfinite(c.M)].copy()
    c["t"] = pd.to_datetime(c.time, utc=True, format="ISO8601")
    c["tday"] = (c.t - EPOCH).dt.total_seconds() / 86400.0
    c = PB.assign_segments(c.reset_index(drop=True))
    c["role"] = c.seg.map(role)
    c["is_mw"] = c.M_type.isin(["Mw", "Mw_cal"])
    return c


def window(seg, k9=False):
    if k9:
        w = W_K9.get(seg, W_K9["default"])
    else:
        w = W_AX if seg == "AX" else W_OFF
    return tuple(float((pd.Timestamp(x, tz="UTC") - EPOCH).total_seconds() / 86400.0) for x in w)


def mc_maxc(m, corr=0.2, nmin=50):
    m = m[np.isfinite(m)]
    if len(m) < nmin:
        return np.nan
    h, ed = np.histogram(m, bins=np.arange(-2, 8, 0.1))
    return float(ed[np.argmax(h)] + 0.05 + corr)


def segment_mc(E: pd.DataFrame, seg, k9=False):
    """Mc_s: the largest calendar-year MAXC+0.2 inside W_s over years with >= 50 events (RULES 3.4)."""
    T0, T1 = window(seg, k9)
    g = E[(E.seg == seg) & (E.tday >= T0) & (E.tday < T1)]
    yr = g.groupby(g.t.dt.year).M.apply(lambda x: mc_maxc(x.values.astype(float)))
    return float(np.nanmax(yr.values)) if np.isfinite(yr.values).any() else np.nan


def mc_table(E: pd.DataFrame, k9=False, n1_min=N1_MIN):
    rows = []
    for s in SEG_ORDER:
        T0, T1 = window(s, k9)
        mcs = segment_mc(E, s, k9)
        g = E[(E.seg == s) & (E.tday >= T0) & (E.tday < T1)]
        n = int((g.M >= mcs - 1e-9).sum()) if np.isfinite(mcs) else 0
        rows.append(dict(seg=s, role=role(s), T0=T0, T1=T1, Mc_s=mcs, n_ge_Mcs=n, testable_Mcs=n >= n1_min))
    T = pd.DataFrame(rows)
    ev = T.role.isin(["hot", "cold", "known"]) & T.testable_Mcs
    T["Mc_C"] = float(T.loc[ev, "Mc_s"].max())
    T["n_ge_McC"] = [int(((E.seg == s) & (E.tday >= a) & (E.tday < b) & (E.M >= T.Mc_C.iloc[0] - 1e-9)).sum())
                     for s, a, b in zip(T.seg, T.T0, T.T1)]
    T["testable_McC"] = T.n_ge_McC >= n1_min
    return T


def project(lon, lat, lon0, lat0):
    return (lon - lon0) * PB.KM * np.cos(np.radians(lat0)), (lat - lat0) * PB.KM


def make_seg(E: pd.DataFrame, seg, Mc, k9=False, ex=None, tmem=None) -> TS.Seg:
    T0, T1 = window(seg, k9)
    g = E[(E.seg == seg) & (E.tday >= T0 - HIST_DAYS) & (E.tday < T1) & (E.M >= Mc - 1e-9)]
    tg = g.tday.values >= T0
    lon0 = float(g.lon[tg].median()) if tg.any() else float(g.lon.median())
    lat0 = float(g.lat[tg].median()) if tg.any() else float(g.lat.median())
    x, y = project(g.lon.values, g.lat.values, lon0, lat0)
    kw = {} if tmem is None else dict(tmem=tmem)
    s = TS.Seg(name=seg, t=g.tday.values, M=g.M.values.astype(float), x=x, y=y, herr=g.h_max.values.astype(float),
               is_target=tg, T0=T0, T1=T1, Mc=float(Mc), is_mw=g.is_mw.values, ex=list(ex or []), **kw)
    s.ids = g.ID.values
    return s


def day(s):
    return float((pd.Timestamp(s, tz="UTC") - EPOCH).total_seconds() / 86400.0)


# K8 named instances (RULES 11); the generic rule (largest S1 sequence + 90 days) is applied by the runner
K8_NAMED = {"AX": [(day("2015-01-01"), day("2015-06-01"))], "GP": [(day("2014-03-10"), day("2014-06-10"))]}
