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

HOT = ["AX", "JR", "EN", "EXR", "GR", "BL", "SOV", "MSH"]     # D-B115
COLD = ["GP", "MFZ", "MTJ", "GS"]                               # D-B115
KNOWN = ["AX", "MSH"]          # magmatic systems: reported, not evidence; AX is the T1 known-answer check (RULES 1)
HOT_EVIDENCE = [s for s in HOT if s not in KNOWN]
OUTGROUP = ["EXP", "JP"]       # declared out-of-group check (RULES 9.4)
SEG_ORDER = HOT + COLD + OUTGROUP
# seismogenic width (km) used by T3 (RULES 7), fixed before any T3 quantity is computed
W_SEIS = {"AX": 3.0, "JR": 3.0, "EN": 3.0, "EXR": 3.0, "SOV": 3.0, "GR": 6.0, "BL": 8.0, "MFZ": 15.0, "GP": 20.0,
          "MTJ": 20.0, "GS": 20.0, "MSH": 10.0, "EXP": 10.0, "JP": 10.0}
GAP_TAIL = 10.0                # days added after a recording gap: the gap length, at most 10 days
EPOCH_MIN = 30.0               # days of open time; shorter epochs merge into the next one
INV = HERE.parents[1] / "data/paper_plan/cascade_driven/s1/inventory"
EPOCH = pd.Timestamp("2010-01-01", tz="UTC")
W_OFF = ("2012-01-01", "2015-09-01")
W_AX = ("2014-11-01", "2017-01-01")
W_K9 = {"default": ("2011-10-01", "2015-10-01"), "MSH": ("2010-01-01", "2017-01-01"),
        "GS": ("2010-01-01", "2017-01-01"), "MTJ": ("2010-01-01", "2017-01-01")}
HIST_DAYS = 365.0
N1_MIN = 200
COLS = ["ID", "time", "lat", "lon", "depth", "loc_source", "tier", "region", "h_max", "h_min", "event_flag",
        "review_problems", "M", "M_type", "ML", "M_unc"]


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


def load_events(csv, ml_only=False, tiers=("A", "B", "C"), keep_nomag=False) -> pd.DataFrame:
    """Event set E0 (RULES 3.2) with segments. ml_only: control K3 (ML column instead of M). keep_nomag: control K16
    (events without a magnitude are kept with M = NaN; make_seg adds them as triggers at Mc)."""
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
    if not keep_nomag:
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


def sigma_loc(h_max, h_min):
    """Location error per horizontal coordinate (1 sigma) from the 68 % error-ellipse semi-axes (RULES 3.6)."""
    return np.sqrt((np.asarray(h_max, float) ** 2 + np.asarray(h_min, float) ** 2) / 2.0) / 1.515


def epochs_and_gaps(seg, ep_tab=None, gap_tab=None, k9=False):
    """Excluded intervals (recording gaps + GAP_TAIL) and station-epoch edges of a segment (RULES 3.3)."""
    ep_tab = pd.read_csv(INV / "epochs.csv") if ep_tab is None else ep_tab
    gap_tab = pd.read_csv(INV / "gaps.csv") if gap_tab is None else gap_tab
    T0, T1 = window(seg, k9)
    g = gap_tab[gap_tab.seg == seg]
    ex = [(max(T0, a), min(T1, b + min(GAP_TAIL, b - a))) for a, b in zip(g.t0, g.t1)
          if b + min(GAP_TAIL, b - a) > T0 and a < T1]
    ex = TS.merge_intervals(ex)
    br = sorted(set(ep_tab[(ep_tab.seg == seg)].t0.tolist()) - {T0})
    br = [b for b in br if T0 < b < T1 and not any(a <= b < c for a, c in ex)]
    edges = sorted(set([T0, T1] + br))

    def open_len(a0, a1):
        L = a1 - a0
        for a, b in ex:
            L -= max(0.0, min(b, a1) - max(a, a0))
        return L
    changed = True
    while changed and len(edges) > 2:
        changed = False
        for i in range(len(edges) - 1):
            if open_len(edges[i], edges[i + 1]) < EPOCH_MIN:
                if i + 1 < len(edges) - 1:
                    del edges[i + 1]           # merge into the next epoch
                else:
                    del edges[i]               # last epoch merges into the previous one
                changed = True
                break
    return ex, edges


def mc_maxc(m, corr=0.2, nmin=50):
    m = m[np.isfinite(m)]
    if len(m) < nmin:
        return np.nan
    h, ed = np.histogram(m, bins=np.arange(-2, 8, 0.1))
    return float(ed[np.argmax(h)] + 0.05 + corr)


def segment_mc(E: pd.DataFrame, seg, k9=False, ep_tab=None, gap_tab=None):
    """Mc_s: the largest MAXC+0.2 over the segment's station epochs (open time only) with >= 50 events; AX and
    segments with one epoch: over calendar years with >= 50 events (RULES 3.4)."""
    T0, T1 = window(seg, k9)
    ex, edges = epochs_and_gaps(seg, ep_tab, gap_tab, k9)
    g = E[(E.seg == seg) & (E.tday >= T0) & (E.tday < T1)]
    inex = np.zeros(len(g), bool)
    for a, b in ex:
        inex |= (g.tday.values >= a) & (g.tday.values < b)
    g = g[~inex]
    if len(edges) > 2:
        lab = np.searchsorted(edges, g.tday.values, side="right") - 1
    else:
        lab = g.t.dt.year.values
    vals = [mc_maxc(g.M.values[lab == k].astype(float)) for k in np.unique(lab)]
    vals = np.array(vals, float)
    return float(np.nanmax(vals)) if np.isfinite(vals).any() else np.nan


def _n_open(E, seg, Mc, k9=False, ep_tab=None, gap_tab=None):
    T0, T1 = window(seg, k9)
    ex, _ = epochs_and_gaps(seg, ep_tab, gap_tab, k9)
    g = E[(E.seg == seg) & (E.tday >= T0) & (E.tday < T1) & (E.M >= Mc - 1e-9)]
    inex = np.zeros(len(g), bool)
    for a, b in ex:
        inex |= (g.tday.values >= a) & (g.tday.values < b)
    return int((~inex).sum())


def mc_table(E: pd.DataFrame, k9=False, n1_min=N1_MIN, ep_tab=None, gap_tab=None):
    """Segment Mc, the uniform Mc_C and testability (RULES 3.4), in this order: candidates are the evidence segments
    (hot evidence and cold) with >= n1_min events at their own Mc_s; Mc_C is the largest Mc_s over the candidates;
    a segment is testable in the uniform run when it has >= n1_min events at Mc_C. No iteration."""
    rows = []
    for s in SEG_ORDER:
        T0, T1 = window(s, k9)
        mcs = segment_mc(E, s, k9, ep_tab, gap_tab)
        n = _n_open(E, s, mcs, k9, ep_tab, gap_tab) if np.isfinite(mcs) else 0
        rows.append(dict(seg=s, role=role(s), T0=T0, T1=T1, Mc_s=mcs, n_ge_Mcs=n, testable_Mcs=n >= n1_min))
    T = pd.DataFrame(rows)
    cand = T.seg.isin(HOT_EVIDENCE + COLD) & T.testable_Mcs
    T["Mc_C"] = float(T.loc[cand, "Mc_s"].max())
    T["n_ge_McC"] = [_n_open(E, s, T.Mc_C.iloc[0], k9, ep_tab, gap_tab) for s in T.seg]
    T["testable_McC"] = T.n_ge_McC >= n1_min
    return T


def project(lon, lat, lon0, lat0):
    return (lon - lon0) * PB.KM * np.cos(np.radians(lat0)), (lat - lat0) * PB.KM


def make_seg(E: pd.DataFrame, seg, Mc, k9=False, ex=None, tmem=None, ep_tab=None, gap_tab=None,
             err_scale=1.0, stic=True, nomag_trig=False, no_gaps=False) -> TS.Seg:
    """One segment at one Mc: 365-day history, targets in W_s, recording gaps and extra intervals ex excluded, station
    epochs, location error sigma_loc x err_scale, magnitude error = median M_unc of the targets.
    stic=False: control K12. nomag_trig: control K16 (events without magnitude become triggers at Mc, never targets).
    no_gaps: control K18 (no recording gaps, one station epoch)."""
    T0, T1 = window(seg, k9)
    gx, edges = epochs_and_gaps(seg, ep_tab, gap_tab, k9)
    if no_gaps:
        gx, edges = [], [T0, T1]
    E = E[(E.seg == seg) & (E.tday >= T0 - HIST_DAYS) & (E.tday < T1)].copy()
    nomag = ~np.isfinite(E.M.values.astype(float))
    if nomag_trig:
        E.loc[nomag, "M"] = Mc
    else:
        E = E[~nomag]
    g = E[E.M.values.astype(float) >= Mc - 1e-9]
    nm = nomag[np.isin(E.index, g.index)] if nomag_trig else np.zeros(len(g), bool)
    tg = (g.tday.values >= T0) & ~nm
    lon0 = float(g.lon[tg].median()) if tg.any() else float(g.lon.median())
    lat0 = float(g.lat[tg].median()) if tg.any() else float(g.lat.median())
    x, y = project(g.lon.values, g.lat.values, lon0, lat0)
    kw = {} if tmem is None else dict(tmem=tmem)
    herr = sigma_loc(g.h_max.values, g.h_min.values) * err_scale
    herr = np.where(np.isfinite(herr), herr, np.nanmedian(herr))
    sm = float(np.nanmedian(g.M_unc.values[tg])) if "M_unc" in g and np.isfinite(g.M_unc.values[tg]).any() \
        else TS.SIGMA_M_DEFAULT
    s = TS.Seg(name=seg, t=g.tday.values, M=g.M.values.astype(float), x=x, y=y, herr=herr, is_target=tg, T0=T0, T1=T1,
               Mc=float(Mc), is_mw=g.is_mw.values, ex=TS.merge_intervals(gx + list(ex or [])), edges=edges,
               sigma_m=sm, w_seis=W_SEIS.get(seg, 10.0), stic=stic, **kw)
    s.ids = g.ID.values[np.argsort(g.tday.values, kind="stable")]     # same order as the Seg arrays (sorted by t)
    return s


def day(s):
    return float((pd.Timestamp(s, tz="UTC") - EPOCH).total_seconds() / 86400.0)


# K8 (RULES 11): calendar intervals, applied identically to the real and the null catalogs. Each starts at the first
# event of the segment's largest v6.1 family inside W_s (inventory largest_families.csv, already seen, section 15)
# and lasts 90 days; AX covers the whole 2015 magmatic episode and GP one year after the Mw 6.8.
K8_NAMED = {"AX": [(day("2015-01-01"), day("2015-07-01"))], "GP": [(day("2014-03-10"), day("2015-03-10"))]}
K8_START = {"BL": "2012-10-02", "GR": "2013-05-20", "MFZ": "2015-04-23", "MTJ": "2015-01-28", "GS": "2012-02-13",
            "JR": "2014-01-09", "EXP": "2014-04-24", "MSH": "2013-08-03"}
for _s, _d in K8_START.items():
    K8_NAMED[_s] = [(day(_d), day(_d) + 90.0)]
