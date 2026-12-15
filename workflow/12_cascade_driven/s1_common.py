"""S1 (D-B123): real-catalog inputs for the catalog tests (RULES_catalog_tests.md section 3).

Reads a catalog CSV (v6.1 layout; v6.2 is expected to keep the columns used here; or the v4B runner input of amendment
A3, built by s1_v4b_input.py in the same layout plus catalog_version, above_surface, v61_status and the pick counts),
builds the event set E0, joins the plate-boundary segments (pb_common.assign_segments, boundaries v2, recomputed from
the hypocentres of the catalog given), fixes the windows, the segment Mc and the uniform Mc, and returns one
s1_tests.Seg per segment and Mc.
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
# Amendment A3 (RULES 17): catalog v4B (McBrearty; GENIE + station terms + GraphDD) as an exploratory run. Its runner
# input (s1_v4b_input.py) has the v6.1 columns plus catalog_version = "v4B", above_surface, v61_status, n_p_picks and
# n_s_picks. A v4B run makes no paper claim (A3.1); its label says so and avoids the word of the pre-registered run.
V4B_KIND = "v4B"
V4B_LABEL = "exploratory (v4B), no paper claim (RULES A3)"
# Amendment A4 (RULES 17; the PI's answer of 2026-12-08): a v4B run with v4B epicentres and times and the v6.1
# magnitude of the same detection (variant v61M); events without a v6.1 M are not targets; the v4B M is not used. The
# runner input names its magnitude source in the column mag_source (s1_v4b_input.py --magnitude); an A3 input without
# the column carries the v4B M (A3.3). The label of a v61M run says so and, as A3.1 asks, avoids the word of the
# pre-registered run.
MAG_V61M, MAG_V4BM = "v61M", "v4BM"
MAG_SOURCES = {MAG_V61M: "v6.1 M, M_type and ML of the same detection (A4.3)", MAG_V4BM: "v4B M read as Mw (A3.3)"}
# A4 revision (review R4): the words of the PI's Q3 record ("exploratory (v4B)", "not gated") kept, the magnitude
# source added; run_s1.sh writes the label that matches the input's column mag_source.
V4B_LABEL_V61M = "exploratory (v4B), v6.1 M, not gated, no paper claim (RULES A3, A4)"
# D-B205 (PI, 2026-12-15 13:30 PST): for the swarm-share analysis (minimal design, RULES_minimal.md) v4B places + v4B M
# is the primary arm; this supersedes, for that analysis only, D-B167/D-B168 "v4B-promotion: never" and "v4B M not
# used". Nothing here refused a v4BM input; only the label of a v4BM runner input (s1_v4b_input.py) changes. The S1
# path (s1_run.py, run_s1.sh) keeps V4B_LABEL and its PI-line check: S1 stays stopped (D-B185).
V4B_LABEL_V4BM_DB205 = ("v4B places + v4B M (McBrearty), primary for the swarm share (D-B205), not gated, private")
# A4.3: the v6.1 magnitudes at Axial carry the open anchor gap of D-B091 (study 20261207-v4b-downstream, checks
# CK-SEQ-AX) and the completeness break of the eruption day (seismology review of A4, F3); moved to v4B places, the
# AX ML shifts by a level and the MSH ML scatters (review F4; the sizes are v4B-derived and stay in the private
# A4_numbers.md, keys M9 and M10). Stated beside AX and MSH in a v61M run; they decide nothing.
AX_NOTE_V61M = ("v6.1 M at Axial carries the open anchor gap of D-B091 (+0.39); checks against Wilcock et al. (2016) "
                "read it +0.40 above Mw before the 2015 eruption and +0.86 on the eruption day, post hoc; on "
                "2015-04-24 v6.1 is complete above about M 2.2 only; at v4B places the AX ML moves by a level that is "
                "constant across the eruption (A4_numbers.md M9), and Hutton-Boore at 1-5 km is not verified "
                "(RULES A4.3)")
MSH_NOTE_V61M = ("at v4B places the MSH ML scatters (A4_numbers.md M10); MSH is reported only (RULES A4.3)")
# A3.5: v4B has no per-event location error (spatial_sigma is the GENIE association value, equal to v4's). Every v4B
# event takes the v6.1 median sigma_loc of its segment at the Mc of the run (RULES 3.6): planning_table.csv columns
# sigma_loc_med_McC (uniform run) and sigma_loc_med_Mcs (segment run), data/paper_plan/cascade_driven/s1/inventory,
# commit 04bfadd0; test_s1_v4b.py checks these copies against the file. EN and SOV have no Mc_s value (NaN): in the
# segment run their tests use the Mc_C value and their q95_ref lookup is NOT COMPUTABLE (A3.5).
SIGMA_LOC_V4B = {"AX": 0.24, "JR": 2.25, "EN": 3.07, "EXR": 1.37, "GR": 0.99, "BL": 0.81, "SOV": 1.30, "MSH": 0.09,
                 "GP": 0.50, "MFZ": 0.62, "MTJ": 0.55, "GS": 0.44, "EXP": 1.31, "JP": 0.98}
SIGMA_LOC_V4B_MCS = {"AX": 0.36, "JR": 2.53, "EN": np.nan, "EXR": 1.39, "GR": 0.99, "BL": 0.92, "SOV": np.nan,
                     "MSH": 0.25, "GP": 0.52, "MFZ": 0.70, "MTJ": 0.58, "GS": 0.50, "EXP": 1.26, "JP": 0.98}
# A4.5 (review P-F9): a v61M input reads Mc on v6.1's scale, so its segment run takes the v6.1 medians at the CF4 Mc_s
# where they moved: MFZ 0.62 km (Mc_s 2.15) and GS 0.49 km (Mc_s 1.55) (CF4 entry of RULES 17; verify/CF4 review F3).
SIGMA_LOC_V4B_MCS_V61M = dict(SIGMA_LOC_V4B_MCS, MFZ=0.62, GS=0.49)
# A3.2 quality rule, v4B-native, fixed from the v6.1 tier definition and not from v4B data: v6.1 rates every event
# located with 5 phases or fewer tier D (one degree of freedom, D-B066; workflow/08_relocation/a2_build_catalog.py,
# function tier; data/catalog_v6/v6.1/README_v6.1.md, column tier), and the tier-B floor is 8 phases. v4B has pick
# counts and no gap or error ellipse, so the pick-count part is the rule: E0 keeps n_p_picks + n_s_picks >= 6 (the
# floor below which v6.1 has no tier A-C event); control K4_tierAB on v4B uses >= 8; control K4_noqc uses none.
QC_MIN_PHASES_V4B = 6
QC_MIN_PHASES_V4B_AB = 8
# A3.3 recording class: the ridge and transform segments, where most events have no land pick (A3_numbers.md N8).
# The per-event class is not in the runner input; the K3 recording-class controls shift the moment on these segments.
OBS_SEGMENTS = ("AX", "JR", "EN", "EXR", "SOV", "GR", "BL")
# Fake catalogs (s1_fake_catalog.py) carry a marker column and a sidecar <file>.fake.json; s1_run.py --dry-run refuses
# any file without both (A3.7, FIXLIST item 1). The guard stops a mistaken dry run on real data, not a forgery.
FAKE_COL = "fake_marker"
FAKE_VALUE = "FAKE: written by s1_fake_catalog.py, not a catalog"


def fake_sidecar(csv) -> Path:
    return Path(str(csv) + ".fake.json")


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


def catalog_kind(csv) -> str:
    """'v4B' for the A3 runner input (column catalog_version), 'v6' for the v6.x layout. s1_run.py also refuses a file
    that looks like v4B by content or md5 without this column (A3.7)."""
    return V4B_KIND if "catalog_version" in pd.read_csv(csv, nrows=0).columns else "v6"


V4B_COLS = ["catalog_version", "above_surface", "v61_status", "n_p_picks", "n_s_picks"]


def mag_source(csv) -> str:
    """A4: the magnitude source of a v4B runner input, one value of MAG_SOURCES on every row; an A3 input without the
    column mag_source carries the v4B M."""
    if "mag_source" not in pd.read_csv(csv, nrows=0).columns:
        return MAG_V4BM
    v = pd.read_csv(csv, usecols=["mag_source"]).mag_source.astype(str).unique()
    if len(v) != 1 or v[0] not in MAG_SOURCES:
        raise SystemExit(f"{csv}: column mag_source must hold one of {sorted(MAG_SOURCES)} on every row (A4), "
                         f"not {sorted(v)[:5]}")
    return str(v[0])


def load_events(csv, ml_only=False, tiers=None, keep_nomag=False, no_above_surface=False, qc=None,
                shared_only=False) -> pd.DataFrame:
    """Event set E0 (RULES 3.2) with segments. ml_only: control K3 (ML column instead of M). keep_nomag: control K16
    (events without a magnitude are kept with M = NaN; make_seg adds them as triggers at Mc).
    tiers: None = the catalog's own rule (v6.x: tiers A, B, C; v4B, A3: no tier filter); a tuple keeps those tiers
    (v4B: the joined v6.1 tier, so events new in v4B drop out).
    v4B only (A3): qc = None is the A3.2 quality rule (n_p_picks + n_s_picks >= QC_MIN_PHASES_V4B), qc = 0 removes it
    (control K4_noqc), qc = k keeps n_p_picks + n_s_picks >= k; no_above_surface and shared_only (events joined to a
    v6.1 row, control K_shared) are A3 controls."""
    head = pd.read_csv(csv, nrows=0).columns
    v4b = "catalog_version" in head
    extra = ["review_not_earthquake"] + (V4B_COLS + ["mag_source"] if v4b else [])
    cols = [c for c in COLS + extra if c in head]
    c = pd.read_csv(csv, usecols=cols, low_memory=False)
    if v4b:
        miss = [k for k in V4B_COLS if k not in c]
        if miss:
            raise SystemExit(f"{csv}: the A3 runner input lacks {miss} (rebuild it with s1_v4b_input.py)")
        if not c.catalog_version.eq(V4B_KIND).all():
            raise SystemExit(f"{csv}: catalog_version must be '{V4B_KIND}' on every row (A3 runner input)")
    elif no_above_surface or shared_only or qc is not None:
        raise SystemExit("no_above_surface, shared_only and qc are A3 controls of the v4B input only")
    if tiers is None and not v4b:
        tiers = ("A", "B", "C")
    c = c[c.loc_source.ne("none")].copy()
    keep = c.event_flag.isna() & ~c.review_problems.fillna("").str.contains("P1")
    if tiers is not None:
        keep &= c.tier.isin(list(tiers))
    if "review_not_earthquake" in c:
        keep &= ~c.review_not_earthquake.astype(str).str.lower().eq("true")
    if v4b:
        kmin = QC_MIN_PHASES_V4B if qc is None else int(qc)
        if kmin > 0:
            keep &= (c.n_p_picks.fillna(0) + c.n_s_picks.fillna(0)) >= kmin
        if shared_only:
            keep &= c.v61_status.eq("joined")
    if no_above_surface:
        keep &= ~c.above_surface.astype(str).str.lower().eq("true")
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
    if v4b:                                                # A3.5 location-error rule; make_seg reads them
        c["sigma_loc_McC"] = c.seg.map(SIGMA_LOC_V4B).astype(float)
        v61m = "mag_source" in c and len(c) and c.mag_source.astype(str).eq(MAG_V61M).all()     # A4.5
        c["sigma_loc_Mcs"] = c.seg.map(SIGMA_LOC_V4B_MCS_V61M if v61m else SIGMA_LOC_V4B_MCS).astype(float)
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


# Code fix CF4 (RULES 17; P-16): exact integer-tenth magnitude bins. Bin k holds k/10 <= M < (k+1)/10, so a magnitude
# on a tenth goes in the upper bin. The float edges np.arange(-2, 8, 0.1) used before sit above the decimal tenth
# (98 of 100 edges, e.g. 2.600000000000004), which put every magnitude written on a tenth in the bin below.
# TENTH_TOL (in tenths) absorbs float error: M within 1e-7 below a tenth (2.9999999999) counts as on that tenth.
TENTH_TOL = 1e-6
MC_K_LO, MC_K_HI = -20, 80                     # range in tenths: -2.0 <= M < 8.0 (before CF4 the top bin closed at 7.9)
# Lower edge of each bin as the old code wrote it (np.arange): Mc keeps the same float value wherever the mode bin is
# unchanged, so results that do not depend on a magnitude on a tenth stay bit-identical.
MC_EDGES = np.arange(-2, 8, 0.1)


def tenth_bin(m):
    """Integer tenth bin of each magnitude: floor(10 M), with a magnitude on a tenth in the upper bin (CF4)."""
    return np.floor(np.asarray(m, float) * 10.0 + TENTH_TOL).astype(np.int64)


def mc_maxc(m, corr=0.2, nmin=50):
    """Maximum curvature + corr (RULES 3.4): the lower edge of the most populated 0.1 bin + 0.05 + corr; ties go to
    the lower bin, as np.argmax did before CF4."""
    m = np.asarray(m, float)
    m = m[np.isfinite(m)]
    if len(m) < nmin:
        return np.nan
    k = tenth_bin(m)
    k = k[(k >= MC_K_LO) & (k < MC_K_HI)]
    h = np.bincount(k - MC_K_LO, minlength=MC_K_HI - MC_K_LO)
    return float(MC_EDGES[np.argmax(h)] + 0.05 + corr)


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
             err_scale=1.0, stic=True, nomag_trig=False, no_gaps=False, sigma_run="McC") -> TS.Seg:
    """One segment at one Mc: 365-day history, targets in W_s, recording gaps and extra intervals ex excluded, station
    epochs, location error sigma_loc x err_scale, magnitude error = median M_unc of the targets.
    stic=False: control K12. nomag_trig: control K16 (events without magnitude become triggers at Mc, never targets).
    no_gaps: control K18 (no recording gaps, one station epoch).
    v4B (A3.5): sigma_run "McC" (uniform run) or "Mcs" (segment run) picks the v6.1 median column; where the Mc_s value
    is missing the tests use the Mc_C value, and s.sigma_lookup (the value of the q95_ref lookup) stays NaN."""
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
    lookup = None
    if "sigma_loc_McC" in g:                               # v4B (A3.5)
        run_sig = g[f"sigma_loc_{sigma_run}"].values.astype(float)
        herr = np.where(np.isfinite(run_sig), run_sig, g.sigma_loc_McC.values.astype(float)) * err_scale
        lookup = float(np.median(run_sig * err_scale)) if len(g) else np.nan
    else:
        herr = sigma_loc(g.h_max.values, g.h_min.values) * err_scale
    herr = np.where(np.isfinite(herr), herr, np.nanmedian(herr))
    sm = float(np.nanmedian(g.M_unc.values[tg])) if "M_unc" in g and np.isfinite(g.M_unc.values[tg]).any() \
        else TS.SIGMA_M_DEFAULT
    s = TS.Seg(name=seg, t=g.tday.values, M=g.M.values.astype(float), x=x, y=y, herr=herr, is_target=tg, T0=T0, T1=T1,
               Mc=float(Mc), is_mw=g.is_mw.values, ex=TS.merge_intervals(gx + list(ex or [])), edges=edges,
               sigma_m=sm, w_seis=W_SEIS.get(seg, 10.0), stic=stic, **kw)
    s.ids = g.ID.values[np.argsort(g.tday.values, kind="stable")]     # same order as the Seg arrays (sorted by t)
    if lookup is not None:
        s.sigma_lookup = lookup                            # A3.5: NaN -> q95_ref NOT COMPUTABLE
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
