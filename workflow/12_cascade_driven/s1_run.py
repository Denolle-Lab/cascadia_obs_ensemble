#!/usr/bin/env python3
"""S1 (D-B123): the catalog tests T1-T4 on one catalog (RULES_catalog_tests.md sections 3-13).

NOT to be run on catalog v6.1 or v6.2 before the PI approves the rules (D-B140-D-B149) and v6.2 passes G0 (RULES 13).
run_s1.sh is the entry point: it checks the git state and the catalog md5 first.

Order (RULES 13, step 5):
  1. checks: clean git tree, catalog md5, md5 of the rules and of s1_tests.py recorded; on v6.1 the E0 count must
     equal the inventory (108,707 events with a magnitude);
  2. known answer: the ETAS fit recovers the parameters of one synthetic catalog within its 95 % bootstrap interval;
  3. station epochs and recording gaps of the catalog (s1_epochs.py), Mc table (3.4);
  4. primary runs (uniform at Mc_C, segment at Mc_s) for every segment: T1, calm fit, T2-T4;
  5. primary run per test (3.4); calibration check (4.6); study amendments (section 17); q95_ref (9.1);
  6. segment calls, group calls, verdict, falsification, contrasts, out-group, known answer (9-10);
  7. controls K1-K18 (11), each the full pipeline -> FRAGILE (10.4) -> permitted claim (10.5).
Every (run, segment) result is cached as JSON in OUT/runs/, so a stopped run resumes.
Code fix CF5 (RULES 17): steps 4-7 share one process pool (TaskPool): a setting's calibration check starts when its own
main runs have ended, its decision when its calibration has ended, while other settings use the free workers; seeds and
outputs are those of the barrier version. OUT/progress.json (Progress) tells a monitor the tasks done per setting and
stage; JSON outputs are written atomically.
Code fix CF6 (RULES 17, s1_runctl.py): sessions in run_meta.json and no resume across code or inputs; one runner per
output folder (lock); stop with kill -TERM -- -<PGID>; workers die with the main process; failures logged at once;
fsync and quarantine of unreadable cached files; task exceptions not cached, retried once, settings flagged INCOMPLETE;
memory per task and a submission hold; pid, pgid, host, memory and rates in progress.json.

Run: python s1_run.py --catalog CSV --md5 MD5 --out DIR [--stage all|primary|calib|controls|decide]
       [--controls K1_mc_plus,...] [--workers N] [--syn DIR] [--families CSV.GZ] [--v61 CSV] [--dry-run]
--dry-run is for fake catalogs only (s1_fake_catalog.py): Monte Carlo sizes divided by 20, 10 calibration catalogs,
no inventory count check; every output is marked DRY RUN.
--dry-run refuses a file that is not marked fake (column C.FAKE_COL and sidecar <file>.fake.json from
s1_fake_catalog.py) or whose md5 is a registered real input (A3.7). --preflight-only runs the checks and stops.
Amendment A3 (RULES 17): a v4B runner input (s1_v4b_input.py; column catalog_version) runs as an exploratory catalog
version that makes no paper claim: every table, JSON and log line carries the label C.V4B_LABEL; the main setting is
named v4B_main; a real run needs --pi-decision (an adopted PI decision of the decision log that names S1 and v4B),
the runner input of the private s1_v4b/input/ built by the committed script at this commit, and an output folder
outside git. A file that looks like v4B without the column catalog_version is refused. K7 (v6.1) is not run;
K6_families needs a v4B families file; K3 conversions use the ML reading; A3 controls are added (V4B_CONTROLS); the
verdict-inert controls (V4B_INERT) leave the FRAGILE denominator; seed spread (A3.8) and the T1-window diagnostic of
new and missing events are reported.
Amendment A4 (RULES 17): a v4B run with the v6.1 magnitude of the same detection (input column mag_source "v61M",
s1_v4b_input.py --magnitude v61M). A real run needs the line "S1-v4B-magnitude: ... (variant v61M) ..." in the PI's
adopted entry, equal to input_meta.json's magnitude_source and the input's column, with no later entry holding an
S1-v4B key or a declaration; the input names the registered v6.1 release (V61_MD5) and its M, M_type and ML equal the
release's for each v6.1 ID. The label is C.V4B_LABEL_V61M. Controls (A4.6): K3 follows section 11 as on the primary;
K3_ml_only counts in the 20 % denominator (inert_of); K3_obs_hi runs on the v6.1 basis, K3_obs_lo is not run; a control
whose decision-test input equals the main setting's is a seed repeat and leaves the denominator (seed_repeat_tests).
AX and MSH carry notes (A4.3); the AX known answer is also read with 2015-04-24 excluded (AX_EXDAY) and in the K8
setting, beside the 9.4 call and deciding nothing (ax_readings.csv); gs_depth_labels.csv compares the GS labels under
three depth readings (A4.7, a diagnostic). Each run (the primary too) reports the events without a magnitude beside
the T1 windows (RULES 3.2; t1_windows_nomag.csv, or the columns of t1_windows_new_missing.csv on v4B).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
import heapq  # noqa: E402
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import s1_common as C  # noqa: E402
import s1_decide as D  # noqa: E402
import s1_etas as E  # noqa: E402
import s1_runctl as ctl  # noqa: E402
import s1_tests as TS  # noqa: E402

HERE = Path(__file__).resolve().parent
SEED = 2026120501
SEG_INDEX = {s: i for i, s in enumerate(C.SEG_ORDER)}
TEST_INDEX = {"T1": 1, "T2": 2, "T3": 3, "T4": 4}
E0_V61 = 108707                     # RULES 3.2: E0 on v6.1 (events with a magnitude)
V61 = "/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv"
# A4 revision (reviews R6, R12): the registered md5 of the v6.1 release file, from RULES 3.1 and the release's MD5SUMS
# (registered 2026-11-27, D-B085). A v61M runner input must name it (input_meta.json v61_catalog_md5).
V61_MD5 = "1cd909b59cb8493bc823ad60a07fbcde"
SYN = "/wd1/mdenolle_data/paper_plan/cascade_driven/s1/synthetic"
# Amendment A5 (P-4, RULES 17): a run on an input with the v6.1 magnitude (column mag_source "v61M", A4) reads the A2
# replicates plus the P-4 replicates (S4-S7 at N 200 and 2,000), with amendments.json recomputed at the cells of a
# v61M run. Private study output, not in git; a run refuses the folder unless its files have these md5s.
SYN_V61M = "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/s1_v4b/p4/combined"
SYN_V61M_MD5 = {"replicates_partial.jsonl": "5c0b7da52efa97625a61719cb02b58f3",
                "amendments.json": "d4815163f706b71b1bed21d2f4076a69"}
# A5 (review F7): s1_power.calibrate_p applies a listed cell only with at least this many testable replicates; a real
# run refuses a study that lists a cell below it (it would be left unapplied without a word)
CAL_MIN = 30
# A5 (review F3, ruling L3): T2 in the 200 cell reads the raw p; its false-alarm rate was not measured (3-18 testable
# catalogs of 200 per null scenario). A label column of the segment table; it changes no p and no call.
A5_T2_CELL = 200
A5_T2_LABEL = "T2 at 200: false-alarm rate not measured (A5)"
FAMILIES = "/wd1/mdenolle_data/catalog_v6/v6.1_analysis/clusters/events_zbz_v61.csv.gz"
N_CALIB, B_CALIB, CALIB_MAX = 100, 99, 0.094      # RULES 4.6
# Amendment A3 (RULES 17): catalog v4B, exploratory, no paper claim. No v4B-derived value is kept in git (D6): the
# source md5 and the withdrawn trial input are in the private A3_registry.json; the runner-input md5 is read from the
# private input/MD5SUMS, whose input_meta.json must name this commit and a committed script.
V4B_PRIVATE = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/s1_v4b")
V4B_INPUT_NAME = "v4B_s1_input.csv"
DECISION_LOG = Path("/home/mdenolle/wt_tomo_res/workflow/10_tomography/DECISIONS.md")     # read only
# Code fix CF3 (RULES 17, review N1): the PI's go for a real v4B run is one line "S1-v4B: GO option=B" or
# "S1-v4B: GO option=D" in the adopted entry, with the three declarations of A3.1 as lines of the same entry.
# Option D runs the known-answer segments only. Options A, C and E, "stop" and anything else are refused.
GO_KEY = "S1-v4B"
GO_FORMAT = "'S1-v4B: GO option=B' or 'S1-v4B: GO option=D'"
GO_SEGMENTS = {"B": None, "D": ("AX", "MSH")}                       # None: every testable segment
GO_REFUSED = {
    "A": "option A means no real-data v4B run before the v6.3 primary",
    "C": "option C (v4B as the primary) is not an exploratory run under A3; it needs a re-declaration (D-B123)",
    "E": "option E (sealed run) needs a sealed mode, and this runner has none: its log and outputs can be read while "
         "it runs (CF3, review N2)"}
DECLARATIONS = ("S1-headline", "S1-fallback", "v4B-promotion")      # A3.1 step 4
# Amendment A4: the PI's magnitude choice is one line of the adopted entry, naming the variant of C.MAG_SOURCES.
MAG_KEY = "S1-v4B-magnitude"
MAG_FORMAT = "'S1-v4B-magnitude: <text> (variant v61M) <text>' (or variant v4BM)"
# A4.6: controls not run when the magnitude is v6.1 M (reason in controls_verdicts.csv; out of the 20 % denominator)
A4_NOT_RUN = {"K3_obs_lo": "NOT RUN (A4.6: its basis, local Ml above Mw offshore, is a scale above Mw; v6.1 ocean-bottom "
                           "ML lies below ComCat and Mw, mag_bias/README.md)"}
# A4.6 (reviews R3, P-F4): spec keys that act on a setting only through its event set, Mc, testability floor or segment
# inputs (s1_common.make_seg). A control whose keys are all here and whose decision-test inputs equal the main
# setting's differs from it by Monte Carlo seeds only (a seed repeat). Any other key acts in the tests themselves.
EVENT_KEYS = {"mc_shift", "group_mc", "n1_min", "ml_only", "tiers", "qc", "no_above_surface", "shared_only", "nomag",
              "err_scale", "k8", "k9", "k17", "stic", "no_gaps", "tmem"}
# the other spec keys and the decision tests they act in beyond the inputs (s1_run.analyse, s1_tests.t1, calm_fit and
# t234): durs sets the T1 scan and the calm windows of the T2 null; full_fit, dscale, q and t2_windows act in T2;
# eta_shift, df, conv, conv_class, conv_obs and families act in T3 and T4 only. A key outside KNOWN_KEYS (catalog)
# never repeats.
ACTS_IN = {"T1": {"durs"}, "T2": {"durs", "full_fit", "dscale", "q", "t2_windows"}}
KNOWN_KEYS = EVENT_KEYS | {"durs", "full_fit", "dscale", "q", "t2_windows", "eta_shift", "df", "conv", "conv_class",
                           "conv_obs", "families"}
# A4.3 (seismology review F3): beside the 9.4 call, AX T1 in the segment run with the UTC day 2015-04-24 an excluded
# calendar interval, applied alike to the real and null catalogs as K8's intervals are; T1 only, its own 4.6 check, the
# main setting's seeds. A v61M run only; it decides nothing.
AX_EXDAY = "v4B_AX_ex20150424"
AX_EXDAY_SPEC = dict(ex_named={"AX": [(C.day("2015-04-24"), C.day("2015-04-25"))]}, segs=("AX",), runs=("segment",),
                     t1_only=True)
AX_EXDAY_RULE = ("the AX known answer rests on 2015-04-24: AX T1 is DRIVEN with that day in and not without it, and its "
                 "raw p crosses 0.05 (v6.1 Mc 2.2 that day; scale offset +0.86, post hoc; RULES A4.3)")
AX_EXDAY_RULE_NT = ("the AX known answer rests on 2015-04-24: AX T1 is DRIVEN with that day in and not testable "
                    "without it (v6.1 Mc 2.2 that day; scale offset +0.86, post hoc; RULES A4.3)")
AX_LABEL_P = D.Q_BH                 # A4.3 (re-check N2): the raw p of the two readings must cross the level of DRIVEN
ONLY_SEGS = None                    # CF3: the segments of option D in a v4B run (None: no restriction)
MAGSRC = ""                         # A4: the magnitude source of a v4B run (C.MAG_V61M or C.MAG_V4BM)
V4B_CONTROLS = {"K4_noqc": dict(qc=0),                               # A3.2 quality rule removed
                "K4_v61tierABC": dict(tiers=("A", "B", "C")),       # joined v6.1 tiers A-C (new events out)
                "K4_no_above_surface": dict(no_above_surface=True),  # events above the surface removed
                "K_shared": dict(shared_only=True),                 # detections shared with v6.1 only (new events out)
                # recording class (A3.3): moment shifted on the ocean-bottom segments only (C.OBS_SEGMENTS), up to
                # +0.6 at M >= 3.5 (Ristau 2004: Canadian ML 0.62 below Mw on oceanic paths) or down to -0.7 at
                # M >= 4.0 (Lange et al. 2026 data release: local Ml - Mw +0.7 above Ml 4); offset 0 at M 2.0.
                # A4.3 (v61M): K3_obs_hi on the measured v6.1 deficit of ocean-bottom-only events (-0.62 against Mw,
                # mag_bias/README.md), ML-typed events of the ocean-bottom segments only; K3_obs_lo not run
                "K3_obs_hi": dict(conv=dict(s=1.4, Mt=3.5, d=0.6), conv_obs=True),
                "K3_obs_lo": dict(conv=dict(s=0.65, Mt=4.0, d=-0.7), conv_obs=True)}
V4B_SPEC = {"K4_tierAB": dict(qc=C.QC_MIN_PHASES_V4B_AB)}           # on v4B: the pick floor of v6.1 tier B
# RULES 3.5 and 11 (P-18 (a), D-B177): each K3 conversion variant applies separately to the ocean-bottom and to the
# land segments (recording class of the segment, s1_common.OBS_SEGMENTS, A3.3); the other class keeps the main
# conversion (D-B146: s 2/3, M_t 3.0). Two settings per variant, K3_<variant>_obs and K3_<variant>_land.
K3_CONV = {"s060": dict(s=0.60, Mt=3.0, d=0.0), "s075": dict(s=0.75, Mt=3.0, d=0.0),
           "Mt25": dict(s=2.0 / 3.0, Mt=2.5, d=0.0), "Mt40": dict(s=2.0 / 3.0, Mt=4.0, d=0.0)}
K3_CONV_CONTROLS = tuple(f"K3_{v}_{c}" for v in K3_CONV for c in ("obs", "land"))
V4B_K3_ML = K3_CONV_CONTROLS                                         # on v4B: conversion variants of the ML reading
# A3.8: controls that reach only the descriptive tests T3 and T4 on v4B (moment or clustering); in T1 and T2 they
# differ from the main setting through Monte Carlo seeds only. Out of the FRAGILE denominator of a v4B run. A4.6: with
# v6.1 M, K3_ml_only reads the v6.1 ML, which differs from M on the tensor events, so it reaches T1 and T2 and counts
# (inert_of); the conversion variants still reach the moment only.
V4B_INERT = ("K3_ml_only", *K3_CONV_CONTROLS, "K3_obs_hi", "K3_obs_lo",
             "K6_eta_minus", "K6_eta_plus", "K6_df10", "K6_df13", "K6_df20")
LABEL = ""                                                          # C.V4B_LABEL in a v4B run (A3)
MAIN = "primary"                                                    # name of the main setting; "v4B_main" on v4B

# Controls (RULES 11). Keys understood by build(): mc ("C", "s", "C+0.3", "group"), n1_min, ml_only, tiers, conv,
# conv_class ("obs" or "land": the recording class the conversion applies to), err_scale, eta_shift, df, families,
# catalog ("v61"), k8, k9, durs, t2_windows, stic, full_fit, dscale, q, tmem, nomag, k17, no_gaps.
CONTROLS = {
    "K1_mc_plus": dict(mc_shift=0.3),          # Mc_C + 0.3 and each Mc_s + 0.3 (RULES 11; amendment K1, Q6 (b))
    "K1_group_mc": dict(group_mc=True),
    "K2_n100": dict(n1_min=100),
    "K2_n400": dict(n1_min=400),
    "K3_ml_only": dict(ml_only=True),
    **{f"K3_{v}_obs": dict(conv=dict(cv), conv_class="obs") for v, cv in K3_CONV.items()},   # P-18 (a): joint slots
    "K4_tierAB": dict(tiers=("A", "B")),
    "K5_err_half": dict(err_scale=0.5),
    "K5_err_double": dict(err_scale=2.0),
    "K6_eta_minus": dict(eta_shift=-0.5),
    "K6_eta_plus": dict(eta_shift=0.5),
    "K6_df10": dict(df=1.0),
    "K6_df13": dict(df=1.3),
    "K6_df20": dict(df=2.0),
    "K6_families": dict(families=True),
    "K7_v61": dict(catalog="v61"),
    "K8_largest_out": dict(k8=True),
    "K9_window": dict(k9=True),
    "K10_no1h60d": dict(durs=(0.25, 1.0, 3.0, 10.0, 30.0)),
    "K10_ge1d": dict(durs=(1.0, 3.0, 10.0, 30.0, 60.0)),
    "K11_w0": dict(t2_windows=(TS.T2_WINDOWS[0],)),
    "K11_w1": dict(t2_windows=(TS.T2_WINDOWS[1],)),
    "K11_w2": dict(t2_windows=(TS.T2_WINDOWS[2],)),
    "K12_no_stic": dict(stic=False),
    "K13_full_fit": dict(full_fit=True),
    "K14_kernel_x3": dict(dscale=3.0),
    "K14_q25": dict(q=2.5),
    "K15_tmem100": dict(tmem=100.0),
    "K16_nomag": dict(nomag=True),
    "K17_external": dict(k17=True),
    "K18_no_gaps": dict(no_gaps=True),
    **{f"K3_{v}_land": dict(conv=dict(cv), conv_class="land") for v, cv in K3_CONV.items()},  # P-18 (a): last
}
MANDATORY = ("K7_v61", "K8_largest_out")


def control_names(v4b) -> list:
    """The controls of a run in run-index order (run index 10 + 2 i; seeds, RULES 4.7). P-18 (a): K3_<variant>_obs
    takes the place of the joint K3_<variant> and the four K3_<variant>_land come last, after the v4B controls, so
    every control of 1abc08ac keeps its run index and seeds."""
    names = list(CONTROLS) + (list(V4B_CONTROLS) if v4b else [])
    land = [n for n in names if n in K3_CONV_CONTROLS and CONTROLS[n]["conv_class"] == "land"]
    return [n for n in names if n not in land] + land


# ------------------------------------------------------------------ helpers
def now():
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def say(msg):
    """One log line; a v4B run carries its label (A3)."""
    print(f"[{now()}] " + (f"{LABEL}: " if LABEL else "") + msg, flush=True)


def wcsv(df, path):
    """Write an output table; a v4B run puts its label in a first column run_label (A3)."""
    if LABEL and "run_label" not in df:
        df = df.copy()
        df.insert(0, "run_label", LABEL)
    ctl.write_atomic(path, lambda p: df.to_csv(p, index=False))     # CF6 F4: fsync, rename, fsync of the folder


def seg_rows(t):
    """CF3: under option D a per-segment table keeps the rows of the option's segments only."""
    return t if ONLY_SEGS is None or "seg" not in t else t[t.seg.isin(ONLY_SEGS)]


# Code fix CF4b (RULES 17; CF4 review F9): the segment rule (3.3) uses the plate boundaries v2 (D-B117). pb_common
# uses the PB2002 traces, without an error, when the axes file is missing or PB_AXES names another set, and the
# segments then change. The runner refuses such a run, dry runs included, and records the axes file in run_meta.
def segment_axes_state() -> dict:
    f, v2 = Path(C.PB.AXES_FILE), Path(C.PB.AXES_FILES["v2"])
    bad = []
    if C.PB.AXES != "v2":
        bad.append(f"PB_AXES={C.PB.AXES!r}: the segment rule (3.3) uses the v2 axes (D-B117)")
    elif f.resolve() != v2.resolve():
        bad.append(f"PB_AXES_FILE={f} is not the adopted v2 axes file {v2}")
    if not f.exists():
        bad.append(f"axes file {f} not found: pb_common would use the PB2002 traces, so other segments, with no error")
    return dict(axes=C.PB.AXES, file=str(f), md5=C.md5(f) if f.exists() else None, problems=bad)


def git_state():
    def g(*a):
        return subprocess.run(["git", "-C", str(HERE), *a], capture_output=True, text=True).stdout.strip()
    return dict(sha=g("rev-parse", "HEAD"), dirty=g("status", "--porcelain", "--", str(HERE)))


def seed_of(run_idx, seg, test=0, k=0):
    """RULES 4.7: base + 100,000 x run index + 1,000 x segment index + test index (+ k for calibration catalogs)."""
    return SEED + 100000 * run_idx + 1000 * SEG_INDEX.get(seg, 99) + TEST_INDEX.get(test, 0) + 10 * k


def jdump(obj, path):
    def conv(v):
        if isinstance(v, (np.floating, np.integer, np.bool_)):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        return str(v)
    if LABEL and isinstance(obj, dict):
        obj = {"run_label": LABEL, **obj}
    path = Path(path)                           # CF5: written atomically, so a stopped run never leaves half a file
    txt = json.dumps(obj, indent=1, default=conv)
    ctl.write_atomic(path, txt)                 # CF6 F4: the file fsynced before the rename, the folder after


def k17_intervals(Eall, seg, T0, T1):
    """K17: 7 days after each regional M >= 6 and after each M >= 5 within 30 km of the segment but outside it."""
    big6 = Eall[(Eall.M >= 6.0) & (Eall.tday >= T0 - 7) & (Eall.tday < T1)]
    ex = [(t, t + 7.0) for t in big6.tday.values]
    s = Eall[Eall.seg == seg]
    o = Eall[(Eall.seg != seg) & (Eall.M >= 5.0) & (Eall.tday >= T0 - 7) & (Eall.tday < T1)]
    if len(s) and len(o):
        lat0 = float(s.lat.median())
        sx, sy = C.project(s.lon.values, s.lat.values, float(s.lon.median()), lat0)
        ox, oy = C.project(o.lon.values, o.lat.values, float(s.lon.median()), lat0)
        from scipy.spatial import cKDTree
        d, _ = cKDTree(np.c_[sx, sy]).query(np.c_[ox, oy])
        ex += [(t, t + 7.0) for t in o.tday.values[d <= 30.0]]
    return TS.merge_intervals(ex)


def family_members(seg: TS.Seg, fam: pd.DataFrame):
    """K6: the v6.x families as sequences (indices into seg arrays, target events only)."""
    if fam is None or not hasattr(seg, "ids"):
        return None
    f = fam.set_index("event_id").family_id
    fid = pd.Series(seg.ids).map(f).values
    out = []
    for k in np.unique(fid[np.isfinite(fid.astype(float))]):
        if k <= 0:
            continue
        m = np.where((fid == k) & seg.is_target)[0]
        if len(m) >= TS.NMIN_T4:
            out.append(m)
    return out


# ------------------------------------------------------------------ one control setting -> segments of both runs
class Setting:
    """Event set, Mc table, epochs and gaps for one control setting (or the primary analysis)."""

    def __init__(self, catalog, spec, out, families=None):
        self.spec = spec
        self.catalog = catalog
        a3 = {k: spec[k] for k in ("qc", "shared_only", "no_above_surface") if k in spec}    # v4B only (A3)
        self.E0 = C.load_events(catalog, ml_only=spec.get("ml_only", False), tiers=spec.get("tiers"),
                                keep_nomag=spec.get("nomag", False), **a3)
        if spec.get("conv_obs") is True:        # A3.3: the conversion applies on the ocean-bottom segments only (v4B M
            self.E0.loc[self.E0.seg.isin(C.OBS_SEGMENTS), "is_mw"] = False      # is read as Mw on every row)
        # A4.3 (conv_obs "ml", v6.1 M): the tensor events keep their Mw; the ML-typed events of the ocean-bottom
        # segments take the control's conversion and the land segments the main one (analyse, conv_of)
        Em = self.E0[np.isfinite(self.E0.M.values.astype(float))]
        inv = Path(out) / "inventory"
        self.ep_tab = pd.read_csv(inv / "epochs.csv")
        self.gap_tab = pd.read_csv(inv / "gaps.csv")
        if spec.get("no_gaps"):
            self.gap_tab = self.gap_tab.iloc[0:0]
            self.ep_tab = self.ep_tab.iloc[0:0]
        self.mct = C.mc_table(Em, k9=spec.get("k9", False), n1_min=spec.get("n1_min", C.N1_MIN),
                              ep_tab=self.ep_tab, gap_tab=self.gap_tab)
        self.fam = pd.read_csv(families, usecols=["event_id", "family_id"]) if (spec.get("families") and families) \
            else None

    def mc_of(self, run):
        T = self.mct
        # K1_mc_plus (RULES 11 with amendment K1, option (b) of Q6): + 0.3 to Mc_C in the uniform run and to each Mc_s
        # in the segment run (CF4 had shifted Mc_C only; the code before CF4 shifted both, as here)
        sh = self.spec.get("mc_shift", 0.0)
        mcC = float(T.Mc_C.iloc[0]) + sh
        if run == "segment":
            return {r.seg: r.Mc_s + sh for r in T.itertuples()}
        if self.spec.get("group_mc"):
            ev = T[T.seg.isin(C.HOT_EVIDENCE + C.COLD) & T.testable_Mcs]
            mh = float(ev[ev.role == "hot"].Mc_s.max())
            mc_ = float(ev[ev.role == "cold"].Mc_s.max())
            return {r.seg: (mh if r.role in ("hot", "known") else mc_) for r in T.itertuples()}
        return {r.seg: mcC for r in T.itertuples()}

    def segments(self, run):
        """[(name, Seg)] of the segments with >= n1_min targets in this run (testable for an ETAS fit). CF5: built once
        per run (and option-D restriction), as every later call gave the same segments."""
        key = (run, ONLY_SEGS)
        cache = self.__dict__.setdefault("_segments", {})
        if key not in cache:
            cache[key] = self._segments_of(run)
        return cache[key]

    def _segments_of(self, run):
        n1 = self.spec.get("n1_min", C.N1_MIN)
        out = []
        for s, mc in self.mc_of(run).items():
            if not np.isfinite(mc) or (ONLY_SEGS is not None and s not in ONLY_SEGS):     # CF3: option D
                continue
            T0, T1 = C.window(s, self.spec.get("k9", False))
            if self.spec.get("segs") and s not in self.spec["segs"]:      # A4.3: the AX excluded-day reading
                continue
            if self.spec.get("runs") and run not in self.spec["runs"]:
                continue
            ex = list(self.spec.get("ex_named", {}).get(s, []))
            if self.spec.get("k8"):
                ex += C.K8_NAMED.get(s, [])
            if self.spec.get("k17"):
                ex += k17_intervals(self.E0, s, T0, T1)
            sg = C.make_seg(self.E0, s, mc, k9=self.spec.get("k9", False), ex=ex, tmem=self.spec.get("tmem"),
                            ep_tab=self.ep_tab, gap_tab=self.gap_tab, err_scale=self.spec.get("err_scale", 1.0),
                            stic=self.spec.get("stic", True), nomag_trig=self.spec.get("nomag", False),
                            no_gaps=self.spec.get("no_gaps", False), sigma_run="Mcs" if run == "segment" else "McC")
            if sg.n_target >= n1:
                out.append((s, sg))
        return out


# ------------------------------------------------------------------ worker: one segment, one run
def conv_of(spec, seg_name):
    """The ML -> Mw conversion of a setting in one segment (RULES 3.5, section 11). A recording-class control (conv_obs)
    converts on the ocean-bottom segments only; the land segments keep the main conversion (A3.3; A4.3). A K3
    conversion variant (conv_class "obs" or "land") converts on the segments of its class only; the other class keeps
    the main conversion (RULES 3.5 and 11, P-18 (a))."""
    obs = seg_name in C.OBS_SEGMENTS
    if spec.get("conv_obs") and not obs:
        return TS.CONV
    if spec.get("conv_class") and (spec["conv_class"] == "obs") != obs:
        return TS.CONV
    return spec.get("conv", TS.CONV)


def analyse(seg, spec, rng, b1, b2, n_refit2, fam_members=None):
    """T1 (refitted null, sequential stop), calm fit (or the full fit, K13), T2-T4, with the options of a setting.
    The one code path for a segment of a run and for a catalog of the calibration check (4.6). t1_only (A4.3, the AX
    excluded-day reading): T2-T4 are not computed."""
    r1, st, refits = TS.t1(seg, rng, bmax=b1, hseq=TS.H_SEQ, durs=spec.get("durs", TS.DURS))
    if st is None:
        return None
    if spec.get("t1_only"):
        no = dict(testable=False, note="not computed: T1-only reading (RULES A4.3)")
        return r1, st, st, [], dict(no), dict(no), dict(no)
    if spec.get("full_fit"):
        st2, refits2, wins = st, refits, []
    else:
        st2, refits2, wins = TS.calm_fit(seg, st, r1, rng, n_refit=n_refit2, refits1=refits)
    o2, o3, o4, info = TS.t234(seg, st2, refits2, rng, b=b2, bg_w=TS.bg_weights(seg, st2),
                               dscale=spec.get("dscale", 1.0), q=spec.get("q", TS.Q_KERNEL),
                               eta_shift=spec.get("eta_shift", 0.0), df=spec.get("df", TS.CL.DF),
                               windows=spec.get("t2_windows", TS.T2_WINDOWS),
                               conv=conv_of(spec, seg.name), obs_members=fam_members)
    return r1, st, st2, wins, o2, o3, o4


def task_segment(args):
    """T1-T4 for one segment of one run. Returns rows (one per test) + fit."""
    name, run, run_idx, seg_name, seg, spec, sizes, fam_members = args[:8]
    seed = args[8] if len(args) > 8 else seed_of(run_idx, seg_name)       # a 9th item: seed-spread rerun (A3.8)
    t0 = time.time()
    rng = np.random.default_rng(seed)
    sig = getattr(seg, "sigma_lookup", None)                               # v4B: the q95_ref lookup value (A3.5)
    base = dict(setting=name, run=run, seg=seg_name, role=C.role(seg_name), Mc=seg.Mc, n_target=seg.n_target,
                sigma_loc_med=float(sig) if sig is not None else
                (float(np.median(seg.herr[seg.is_target])) if seg.n_target else np.nan),
                n_epochs=len(seg.edges) - 1, seed=seed)
    try:
        a = analyse(seg, spec, rng, sizes["B1"], sizes["B2"], sizes["N_REFIT2"], fam_members)
        if a is None:
            return dict(base, error="ETAS fit failed"), None
        r1, st, st2, wins, o2, o3, o4 = a
        wl = r1.pop("windows", [])
        rows = []
        rows.append(dict(base, test="T1", testable=not r1.get("undetermined", False), size=seg.n_target,
                         **{k: v for k, v in r1.items() if not isinstance(v, (list, dict))}))
        for T, o, unit in (("T2", o2, "n_ms"), ("T3", o3, "n_scored"), ("T4", o4, "n_scored")):
            rows.append(dict(base, test=T, size=o.get(unit, 0),
                             **{k: v for k, v in o.items() if not isinstance(v, (list, dict))}))
        fit = dict(st=st, calm=st2, calm_windows=wins, top_windows=wl[:20], sec=round(time.time() - t0))
        return dict(base, rows=rows, sec=round(time.time() - t0)), fit
    except Exception:
        return dict(base, error=traceback.format_exc()[-1500:]), None


def task_calib(args):
    """RULES 4.6: one catalog simulated from the segment's T1 fit, run through T1-T4 with B1 = B2 = 99 and the
    options of the setting (a control's calibration uses the control's windows, fit, kernel and clustering; K6's
    v6.x families do not exist in a simulated catalog, so its own sequences are used)."""
    seg_name, seg, st, k, seed, sizes, spec = args
    rng = np.random.default_rng(seed)
    try:
        s = TS.null_seg(seg, st, rng, space=True, bg_w=TS.bg_weights(seg, st))
        if s.capped or s.n_target < 20:
            return dict(seg=seg_name, k=k, error="capped or too small")
        s.name = seg_name
        a = analyse(s, spec, rng, sizes["B_CALIB"], sizes["B_CALIB"], sizes["N_REFIT2"], None)
        if a is None:
            return dict(seg=seg_name, k=k, error="fit failed")
        r1, _, _, _, o2, o3, o4 = a
        return dict(seg=seg_name, k=k, T1=r1["p"], T2=o2.get("p", np.nan) if o2.get("testable") else np.nan,
                    T3=o3.get("p", np.nan) if o3.get("testable") else np.nan,
                    T4=o4.get("p", np.nan) if o4.get("testable") else np.nan)
    except Exception:
        return dict(seg=seg_name, k=k, error=traceback.format_exc()[-800:])


# ------------------------------------------------------------------ pipeline pieces
def setting_main_jobs(name, spec, catalog, out, sizes, families, run_idx0):
    """Build one setting, write its Mc table and list the (file, task_segment args) of both runs not yet cached.
    Returns (S, rdir, jobs, n_cached)."""
    rdir = Path(out) / "runs" / name
    rdir.mkdir(parents=True, exist_ok=True)
    S = Setting(catalog, spec, out, families)
    wcsv(seg_rows(S.mct), rdir / "mc_table.csv")
    jobs, n_cached = [], 0
    for ri, run in enumerate(("uniform", "segment")):
        for s, sg in S.segments(run):
            f = rdir / f"{run}_{s}.json"
            if ctl.cached(f):                   # CF6 F4: parsed; an unreadable file goes to quarantine, recomputed
                n_cached += 1
                continue
            if not ctl.runnable(f):             # CF6 F5: raised in two sessions: not run again (INCOMPLETE)
                continue
            fm = family_members(sg, S.fam) if S.fam is not None else None
            jobs.append((f, (name, run, run_idx0 + ri, s, sg, spec, sizes, fm)))
    return S, rdir, jobs, n_cached


def save_segment(name, f, out_):
    """Write one task_segment result and its log line (the same line in a barrier run and in the pool)."""
    res, fit = out_
    jdump(dict(res, fit=fit), f)
    print((f"{LABEL}: " if LABEL else "") + f"  {name} {res['run']} {res['seg']}: {res.get('sec', '?')} s"
          + (f" ERROR {res['error'][-200:]}" if "error" in res else ""), flush=True)


def setting_rows(rdir):
    """The result rows of one setting, from its cached files in name order."""
    rows = []
    for f in sorted(Path(rdir).glob("*_*.json")):
        r = json.loads(f.read_text())
        rows += r.get("rows", [])
    return pd.DataFrame(rows)


def run_setting(name, spec, catalog, out, sizes, workers, families, run_idx0):
    """Both runs of one setting, with a pool of its own; cached per (setting, run, segment). The runner itself
    queues every setting in one pool (CF5, run_all); this function keeps the single-setting path."""
    S, rdir, jobs, _ = setting_main_jobs(name, spec, catalog, out, sizes, families, run_idx0)
    if jobs:
        with ProcessPoolExecutor(workers) as ex:
            futs = {ex.submit(task_segment, a): f for f, a in jobs}
            for fu in as_completed(futs):
                save_segment(name, futs[fu], fu.result())
    return setting_rows(rdir), S


# ------------------------------------------------------------------ CF5: one task pool across settings
# EL-031 power-law fits of CPU seconds per task at the real sizes (cpu_s = exp(a) n_target^b; "forced": hot and
# known segments, "null": cold and out-group). They set the order in which ready tasks start, longest first, and the
# estimate beside the measured rate in progress.json; no result depends on them.
COST_FIT = {("main", "forced"): (-6.45, 1.968), ("main", "null"): (-15.47, 3.108),
            ("calib", "forced"): (-8.78, 1.876), ("calib", "null"): (-7.00, 1.574)}
PROGRESS_EVERY = 10.0               # seconds between two writes of progress.json (stage changes are written at once)
PROGRESS_LOG_EVERY = 600.0          # seconds between two progress lines in the log


def est_cpu(kind, seg, n):
    """Estimated CPU seconds of one task (kind "main" or "calib"; a seed-spread task costs as a main task)."""
    cls = "forced" if C.role(seg) in ("hot", "known") else "null"
    a, b = COST_FIT[("calib" if kind == "calib" else "main", cls)]
    return float(np.exp(a) * max(float(n), 1.0) ** b)


class TaskPool:
    """CF5 (P-10 option 2): one process pool for the tasks of every setting. A task is queued with a callback that
    runs in the main process when it ends and may queue the next stage of its setting, so the dependencies stay as in
    the barrier version (a setting's calibration waits for its own main tasks, its seed spread for its verdict) while
    the tasks of other settings fill the free workers. Among ready tasks the longest (est_cpu) starts first; every
    task draws from its own seed (seed_of), so the start order changes no value."""

    def __init__(self, workers):
        self.workers = max(1, int(workers))
        self.cap = self.workers + max(2, self.workers // 4)     # tasks handed to the executor at a time
        self.ex = None
        self.ready, self.running, self.seq = [], {}, 0

    def add(self, fn, args, done, prio=0.0):
        heapq.heappush(self.ready, (-float(prio), self.seq, fn, args, done))
        self.seq += 1

    def group(self, jobs, then):
        """Queue [(fn, args, done, prio)]; then() runs after the last of them has ended (at once if there is none)."""
        if not jobs:
            then()
            return
        left = [len(jobs)]

        def wrap(done):
            def cb(res, cpu):
                done(res, cpu)
                left[0] -= 1
                if left[0] == 0:
                    then()
            return cb
        for fn, args, done, prio in jobs:
            self.add(fn, args, wrap(done), prio)

    def n_ready(self):
        return len(self.ready)

    def busy(self):
        return bool(self.ready or self.running)

    def fill(self):
        while self.ready and len(self.running) < self.cap:
            if ctl.hold(len(self.running), len(self.ready)):     # CF6 F6: no new task while memory is short
                break
            _, _, fn, args, done = heapq.heappop(self.ready)
            if self.ex is None:                 # CF6 F2: workers die with the main process (ctl.worker_init)
                self.ex = ProcessPoolExecutor(self.workers, initializer=ctl.worker_init, initargs=(os.getpid(),))
            self.running[self.ex.submit(ctl.timed, fn, args)] = done

    def step(self, timeout=None):
        """Start ready tasks, wait until one ends (or the timeout), run the callbacks of the ended ones."""
        self.fill()
        if not self.running:
            ctl.idle(timeout)                   # CF6 F6: waits while submission is held
            return 0
        fin, _ = wait(list(self.running), timeout=timeout, return_when=FIRST_COMPLETED)
        for fu in fin:
            done = self.running.pop(fu)
            res, cpu, info = fu.result()
            ctl.task_info(info)                 # CF6: peak RSS and kernel of the task, read by ctl.task_done
            done(res, cpu)
        self.fill()
        return len(fin)

    def drain(self, tick=None, timeout=PROGRESS_EVERY):
        while self.busy():
            self.step(timeout)
            if tick:
                tick()

    def close(self, error=False):
        if self.ex is not None:
            self.ex.shutdown(wait=True, cancel_futures=error)
            self.ex = None


class Progress:
    """CF5: OUT/progress.json for a monitor, written atomically (jdump; a v4B run labels it). Per setting and stage
    (main, calib, seed_spread): tasks total, cached (from a stopped run), done (cached included), errors, measured CPU
    seconds and the EL-031 estimate of the tasks run; per setting its state. Totals: wall and CPU hours, effective
    cores, and the measured CPU time over the EL-031 real-size estimate (about 1 at the real sizes if the cost model
    holds; far below 1 in a dry run). The run never reads this file."""

    def __init__(self, out, workers, names):
        self.f = Path(out) / "progress.json"
        self.t0, self.last, self.last_log = time.time(), 0.0, time.time()
        self.workers = workers
        self.started = now()
        self.S = {nm: dict(state="waiting") for nm in names}
        self.finished = None

    def state(self, nm, st, note=""):
        d = self.S.setdefault(nm, dict(state="waiting"))
        d["state"] = st
        if note:
            d["note"] = note
        self.write(force=True)

    def stage(self, nm, st, total, cached):
        d = self.S.setdefault(nm, dict(state="waiting"))
        d[st] = dict(total=int(total), cached=int(cached), done=int(cached), errors=0, cpu_s=0.0, est_cpu_s=0.0,
                     started=now(), finished=now() if total == cached else None, t0=time.time())
        d["state"] = st
        self.write(force=True)

    def task(self, nm, st, cpu, est, error=False):
        g = self.S[nm][st]
        g["done"] += 1
        g["errors"] += int(bool(error))
        g["cpu_s"] += float(cpu)
        g["est_cpu_s"] += float(est)
        if g["done"] >= g["total"]:
            g["finished"] = now()
            g["wall_s"] = round(time.time() - g["t0"], 1)
            self.write(force=True)
        else:
            self.write()

    def summary(self):
        tot = dict(total=0, done=0, cached=0, errors=0, cpu_s=0.0, est_cpu_s=0.0)
        for d in self.S.values():
            for st in ("main", "calib", "seed_spread"):
                for k in tot:
                    tot[k] += d.get(st, {}).get(k, 0)
        wall = time.time() - self.t0
        states = [d["state"] for d in self.S.values()]
        return dict(tasks_known=tot["total"], tasks_done=tot["done"], tasks_cached=tot["cached"],
                    task_errors=tot["errors"], cpu_h=round(tot["cpu_s"] / 3600, 3), wall_h=round(wall / 3600, 3),
                    effective_cores=round(tot["cpu_s"] / wall, 1) if wall > 0 else None,
                    measured_over_EL031_estimate=round(tot["cpu_s"] / tot["est_cpu_s"], 4) if tot["est_cpu_s"]
                    else None,
                    settings=len(states), settings_done=sum(s in ("done", "skipped") for s in states),
                    settings_waiting=states.count("waiting"))

    def write(self, force=False):
        t = time.time()
        if not force and t - self.last < PROGRESS_EVERY:
            return
        self.last = t
        sm = self.summary()
        S = {nm: {k: ({kk: vv for kk, vv in v.items() if kk != "t0"} if isinstance(v, dict) else v)
                  for k, v in d.items()} for nm, d in self.S.items()}
        jdump(dict(progress="CF5 task pool", started=self.started, updated=now(), finished=self.finished,
                   workers=self.workers, totals=sm, settings=S,
                   note="tasks known: settings not yet built and calibration stages not yet started are not counted",
                   **ctl.progress_extra(sm, self.t0)),      # CF6 F7: state, pid, pgid, host, memory, rates
              self.f)
        if t - self.last_log >= PROGRESS_LOG_EVERY:
            self.last_log = t
            say(f"progress: {sm['tasks_done']}/{sm['tasks_known']} tasks known, settings {sm['settings_done']}/"
                f"{sm['settings']} done, {sm['cpu_h']} CPU h in {sm['wall_h']} h ({sm['effective_cores']} cores)")

    def close(self):
        self.finished = now()
        self.write(force=True)


def queue_setting(pool, prog, name, spec, catalog, out, sizes, families, run_idx0, then):
    """CF5: build one setting, queue the main tasks of both runs (cached ones skipped) and call then(R, S) when they
    have all ended. R are the rows of the setting, as run_setting returns them."""
    S, rdir, jobs, n_cached = setting_main_jobs(name, spec, catalog, out, sizes, families, run_idx0)
    prog.stage(name, "main", len(jobs) + n_cached, n_cached)

    def saver(f, est):
        def cb(res, cpu):
            if ctl.task_done(name, "main", f, res[0]):      # CF6 F5: an exception is logged, not cached
                save_segment(name, f, res)
            prog.task(name, "main", cpu, est, error="error" in res[0])
        return cb
    tasks = []
    for f, a in jobs:
        est = est_cpu("main", a[3], a[4].n_target)
        tasks.append((task_segment, a, saver(f, est), est))
    pool.group(tasks, lambda: then(setting_rows(rdir), S))


def queue_calibration(pool, prog, prim, S_by_run, out, sizes, spec, name, then):
    """CF5: the 4.6 check of one setting in the pool; then(cal) when its catalogs have all ended."""
    cdir, jobs, n_cached = calib_jobs(prim, S_by_run, out, sizes, spec, name)
    prog.stage(name or MAIN, "calib", len(jobs) + n_cached, n_cached)

    def saver(f, est):
        def cb(res, cpu):
            if ctl.task_done(name or MAIN, "calib", f, res):    # CF6 F5
                jdump(res, f)
            prog.task(name or MAIN, "calib", cpu, est, error="error" in res)
        return cb
    tasks = []
    for f, a in jobs:
        est = est_cpu("calib", a[0], a[1].n_target)
        tasks.append((task_calib, a, saver(f, est), est))
    pool.group(tasks, lambda: then(calib_rows(cdir)))


def queue_seed_spread(pool, prog, d, S, out, sizes, spec, then):
    """CF5: A3.8 in the pool; then(table) when the extra seeds have all ended."""
    near, sdir, jobs, n_cached = seed_jobs(d, S, out, sizes, spec)
    prog.stage(MAIN, "seed_spread", len(jobs) + n_cached, n_cached)

    def saver(f, est):
        def cb(res, cpu):
            if ctl.task_done(MAIN, "seed_spread", f, res[0]):     # CF6 F5
                jdump(dict(res[0], fit=res[1]), f)
            prog.task(MAIN, "seed_spread", cpu, est, error="error" in res[0])
        return cb
    tasks = []
    for f, a in jobs:
        est = est_cpu("main", a[3], a[4].n_target)
        tasks.append((task_segment, a, saver(f, est), est))
    pool.group(tasks, lambda: then(seed_table(near, sdir)))


def rows_or_stop(R, name):
    """Re-check N4: a setting whose rows table is empty stops the run with a message naming it (CF6 logs it at once
    with the run label), in place of an AttributeError in primary_choice. No rule changes: the run stopped before too."""
    if not len(R) or "run" not in R:
        raise RuntimeError(f"setting {name}: no result rows (no segment of either run reaches n1_min, or every task of "
                           "the setting failed); the run stops (re-check N4)")
    return R


def primary_choice(R):
    """RULES 3.4: the uniform run is primary for a test when it has >= 2 testable segments in both the hot evidence
    and the cold group in the test's own unit; otherwise the segment run."""
    ch = {}
    for T in D.TESTS:
        g = R[(R.run == "uniform") & (R.test == T) & R.testable.astype(bool) & R.p.notna()]
        nh = g.seg.isin(C.HOT_EVIDENCE).sum()
        nc = g.seg.isin(C.COLD).sum()
        ch[T] = "uniform" if (nh >= 2 and nc >= 2) else "segment"
    return ch


def listed_below_floor(syn) -> list:
    """A5 (review F7): the cells listed in a study's amendments.json ("calibrated") with fewer than CAL_MIN testable
    replicates, counted as s1_power.calibrate_p counts them. [] when the list is empty or there is no amendments.json."""
    f = Path(syn) / "amendments.json"
    if not f.exists():
        return []
    try:
        cal = json.loads(f.read_text()).get("calibrated") or []
    except ValueError as e:
        return [f"{f} is not readable JSON ({e})"]
    if not cal:
        return []
    import s1_power as P
    try:
        d = P.load(syn)
    except Exception as e:
        return [f"the replicates of {syn} are not readable ({type(e).__name__}: {e})"]
    bad = []
    for T, scen, var, N in cal:
        n = len(d[(d.scen == scen) & (d.variant == var) & (d.N == int(N)) & d[f"{T}_ok"]])
        if n < CAL_MIN:
            bad.append(f"{T} {scen} {var} N={int(N)} has {n} testable replicates (fewer than {CAL_MIN})")
    return bad


def study_for(magsrc, syn, dry_run=False):
    """A5: the synthetic study a run reads. A v4B input with magnitude source v61M (A4) reads SYN_V61M; the run is
    refused when a file of that folder differs from SYN_V61M_MD5, and when --syn names another folder outside a dry
    run. Any other input reads --syn (default SYN, as before A5); a real run of such an input refuses SYN_V61M
    (review F8). A real run also refuses a study that lists a cell with fewer than CAL_MIN testable replicates
    (review F7; listed_below_floor). Decides nothing: the study read is the only output."""
    if magsrc != C.MAG_V61M:
        if not dry_run and Path(syn).resolve() == Path(SYN_V61M).resolve():
            raise SystemExit(f"refusing to run (A5, F8): the study {SYN_V61M} is for v61M inputs only; this input's "
                             f"magnitude source is {magsrc or 'none (not a v4B input)'}; give --syn {SYN} or leave "
                             "--syn out")
        bad = [] if dry_run else listed_below_floor(syn)
        if bad:
            raise SystemExit(f"refusing to run (A5, F7): {syn}: listed cells not applicable: " + "; ".join(bad))
        return syn
    if syn not in (SYN, SYN_V61M):
        if dry_run:
            return syn
        raise SystemExit(f"refusing to run (A5): a v61M input reads the study {SYN_V61M}, not {syn}")
    bad = [f for f, h in SYN_V61M_MD5.items()
           if not (Path(SYN_V61M) / f).exists() or C.md5(Path(SYN_V61M) / f) != h]
    if bad:
        raise SystemExit(f"refusing to run (A5): {SYN_V61M}: {bad} missing or not the registered md5 (SYN_V61M_MD5)")
    bad = [] if dry_run else listed_below_floor(SYN_V61M)
    if bad:
        raise SystemExit(f"refusing to run (A5, F7): {SYN_V61M}: listed cells not applicable: " + "; ".join(bad))
    return SYN_V61M


def t2_cell_labels(prim, units, P) -> list:
    """A5 (review F3, ruling L3): A5_T2_LABEL on each testable T2 row decided in the A5_T2_CELL cell (s1_power.size_cell,
    the cell q95_ref and the study calibration read), '' elsewhere. A report column: it changes no p and no call."""
    out = []
    for _, r in prim.iterrows():
        hit = (units is not None and r.test == "T2" and bool(r.testable)
               and P.size_cell("T2", r.n_target, r["size"], units) == A5_T2_CELL)
        out.append(A5_T2_LABEL if hit else "")
    return out


def ax_study_columns(t, d_syn, am, P):
    """A5 (review F11): beside each AX reading, the p after the study calibration (12.4) as the decision table would
    apply it, and its label. Reported only: 9.4 reads p before the study calibration (A2: plan_cells leave AX out),
    so the call is unchanged."""
    t = t.copy()
    ps, ls = [], []
    units = P.unit_medians(d_syn) if d_syn is not None and P is not None else None
    for _, r in t.iterrows():
        p, n = r.get("p"), r.get("n_target")
        ok = units is not None and p is not None and n is not None and np.isfinite(float(p)) \
            and np.isfinite(float(n))
        pc, lab = study_calibrate(float(p), "T1", int(n), int(n), d_syn, am, P, units) if ok else (np.nan, "")
        ps.append(pc)
        ls.append(lab)
    t["p_study_calibrated"] = ps
    t["study_calibrated"] = ls
    return t


def load_study(syn):
    """Synthetic replicates (s1_power.load) and the amendment triggers of 12.4 (amendments.json), if present."""
    try:
        import s1_power as P
        d = P.load(syn)
    except Exception:
        return None, {}, None
    am = {}
    f = Path(syn) / "amendments.json"
    if f.exists():
        am = json.loads(f.read_text())
    return d, am, P


def study_calibrate(p, test, n_events, size, d, am, P, units=None):
    """12.4 as amended (A2): p at a flagged (test, scenario, N) cell replaced by its rank among that scenario's
    replicate p-values when N is the segment's own cell (s1_power.calibrate_p, the code the group table uses)."""
    if d is None or not am.get("calibrated"):
        return p, ""
    return P.calibrate_p(p, test, n_events, size, d, am["calibrated"], units or P.unit_medians(d))


def calibration_check(prim, S_by_run, out, sizes, workers, spec, name=None):
    """RULES 4.6 for every testable segment of the runs of one setting (the primary analysis or a control: section 11,
    each control reruns the full pipeline, so its p-values are calibrated by its own check, never the primary's)."""
    cdir, jobs, _ = calib_jobs(prim, S_by_run, out, sizes, spec, name)
    if jobs:
        with ProcessPoolExecutor(workers) as ex:
            futs = {ex.submit(task_calib, a): f for f, a in jobs}
            for fu in as_completed(futs):
                jdump(fu.result(), futs[fu])
    return calib_rows(cdir)


def calib_jobs(prim, S_by_run, out, sizes, spec, name=None):
    """The (file, task_calib args) of the 4.6 check of one setting not yet cached. Returns (cdir, jobs, n_cached)."""
    name = name or MAIN
    cdir = Path(out) / "calibration" if name == MAIN else Path(out) / "calibration_controls" / name
    cdir.mkdir(parents=True, exist_ok=True)
    fits = {}
    for f in (Path(out) / "runs" / name).glob("*.json"):
        r = json.loads(f.read_text())
        if r.get("fit"):
            fits[(r["run"], r["seg"])] = r["fit"]["st"]
    jobs, n_cached = [], 0
    for run, segs in S_by_run.items():
        for s, sg in segs:
            if (run, s) not in fits or not prim[(prim.run == run) & (prim.seg == s)].testable.astype(bool).any():
                continue
            st = fits[(run, s)]
            for k in range(sizes["N_CALIB"]):
                f = cdir / f"{run}_{s}_{k:03d}.json"
                if ctl.cached(f):               # CF6 F4, F5 (as in setting_main_jobs)
                    n_cached += 1
                elif ctl.runnable(f):
                    jobs.append((f, (s, sg, st, k, seed_of(7, s, 0, k), sizes, spec)))
    return cdir, jobs, n_cached


def calib_rows(cdir):
    """The calibration p-values of one setting, from its cached files (row order follows the file system)."""
    rows = []
    for f in Path(cdir).glob("*.json"):
        r = json.loads(f.read_text())
        run = f.name.split("_")[0]
        rows.append(dict(r, run=run))
    return pd.DataFrame(rows)


def apply_calibration(prim, cal):
    """Replace p by its rank among the calibration p-values where the share below 0.05 exceeds 0.094 (RULES 4.6)."""
    prim = prim.copy()
    prim["calib_share05"] = np.nan
    prim["calibrated"] = ""
    if cal is None or cal.empty:
        return prim
    for i, r in prim.iterrows():
        c = cal[(cal.run == r.run) & (cal.seg == r.seg)]
        if r.test not in c:
            continue
        v = c[r.test].astype(float).dropna().values
        if len(v) < 10:
            continue
        sh = float(np.mean(v < 0.05))
        prim.loc[i, "calib_share05"] = sh
        if sh > CALIB_MAX and np.isfinite(r.p):
            pc = (1 + np.sum(v <= r.p + 1e-12)) / (len(v) + 1)
            prim.loc[i, "p_raw"] = r.p
            prim.loc[i, "p"] = max(r.p, pc)
            prim.loc[i, "p_mid"] = max(r.p_mid, pc) if np.isfinite(r.p_mid) else pc
            prim.loc[i, "calibrated"] = "4.6"
    return prim


def decide(R, choice, d_syn=None, am=None, P=None):
    """Segment calls (primary run per test), group calls, verdict (RULES 9-10). Returns (d, G, res, extra)."""
    am = am or {}
    rows = []
    for T in D.TESTS:
        g = R[(R.run == choice[T]) & (R.test == T)].copy()
        rows.append(g)
    prim = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if prim.empty:
        return None
    prim["testable"] = prim.testable.fillna(False).astype(bool)
    prim["undetermined"] = prim.get("undetermined", False)
    prim["undetermined"] = prim.undetermined.fillna(False).astype(bool)
    # study calibration (12.4) and q95_ref (9.1)
    q, lab = [], []
    units = P.unit_medians(d_syn) if d_syn is not None else None
    for i, r in prim.iterrows():
        if d_syn is not None and np.isfinite(r.p):
            pc, l = study_calibrate(r.p, r.test, r.n_target, r["size"], d_syn, am, P, units)
            if l:
                prim.loc[i, "p_raw_study"] = r.p
                prim.loc[i, "p"] = pc
                prim.loc[i, "p_mid"] = max(r.p_mid, pc) if np.isfinite(r.p_mid) else pc
            lab.append(l)
            if LABEL and not np.isfinite(r.sigma_loc_med):      # A3.5: no v6.1 sigma at this run's Mc
                q.append(np.nan)
            else:
                q.append(P.q95_ref(d_syn, r.test, r["size"], r.sigma_loc_med, units))
        else:
            lab.append("")
            q.append(np.nan)
    prim["study_calibrated"] = lab
    prim["q95_ref"] = q
    if MAGSRC == C.MAG_V61M:                     # A5 (review F3): label only, no p or call changes
        prim["a5_label"] = t2_cell_labels(prim, units, P)
    if LABEL:                                    # A3.5: a missing threshold is NOT COMPUTABLE, never a pass
        prim["q95_status"] = [q95_status(r, qq, d_syn) for (_, r), qq in zip(prim.iterrows(), q)]
    prim["role"] = prim.seg.map(C.role)          # hot = hot evidence; AX, MSH = known (s1_common.role)
    desc = tuple(am.get("descriptive", ()))      # A2: T3, T4 are reported and leave the decision table (CF2)
    d = D.segment_calls(prim, descriptive=desc)
    seg_primary = tuple(T for T in D.TESTS if choice[T] == "segment")
    same = {}
    for T in seg_primary:       # sign of Delta in the uniform run (10.1 SEPARATES)
        u = R[(R.run == "uniform") & (R.test == T)].copy()
        if len(u):
            u["role"] = np.where(u.seg.isin(C.HOT_EVIDENCE), "hot", u.seg.map(C.role))
            du = D.segment_calls(u.assign(q95_ref=np.nan), descriptive=desc)
            Gu = D.group_calls(du, descriptive=desc)
            gp = D.group_calls(d, descriptive=desc)
            a = Gu[Gu.test == T].delta.iloc[0]
            b = gp[gp.test == T].delta.iloc[0]
            same[T] = bool(np.isfinite(a) and np.isfinite(b) and np.sign(a) == np.sign(b))
    G = D.group_calls(d, same_sign_uniform=same, segment_primary=seg_primary, descriptive=desc)
    # known answer (9.4): AX in the segment run, T1, within the known family
    known_ok, _ = known_answer_ax(R)
    res = D.overall(G, d, known_ok=known_ok, descriptive=desc, dependent=tuple(am.get("dependent", ())))
    res.update(D.falsified(G, d, desc))
    res["known_answer_AX_T1"] = known_ok
    return d, G, res, dict(choice=choice, same_sign_uniform=same)


def contrasts(d):
    """RULES 9.3, reported only: permutation p of the group labels and leave-one-out Stouffer sums."""
    from itertools import combinations
    out = []
    for T in D.TESTS:
        g = d[(d.test == T) & d.use & d.role.isin(["hot", "cold"])]
        z, lab = g.z.values, (g.role == "hot").values
        nh = int(lab.sum())
        row = dict(test=T, n_hot=nh, n_cold=int((~lab).sum()))
        if nh >= 1 and (~lab).sum() >= 1:
            obs = z[lab].mean() - z[~lab].mean()
            idx = np.arange(len(z))
            dl = [z[list(c)].mean() - np.delete(z, list(c)).mean() for c in combinations(idx, nh)]
            row["delta"] = float(obs)
            row["perm_p"] = float(np.mean(np.array(dl) >= obs - 1e-12))
            for s, zz, h in zip(g.seg, z, lab):
                rest = z[lab] if h else z[~lab]
                rest = rest[rest != zz] if len(rest) > 1 else rest[:0]
                row[f"loo_{'hot' if h else 'cold'}_without_{s}"] = float(rest.sum() / np.sqrt(len(rest))) \
                    if len(rest) else np.nan
        out.append(row)
    return pd.DataFrame(out)


def known_answer_etas(seed=SEED, n_boot=50):
    """RULES 13.5: the fit recovers alpha, c, p and the branching ratio of one synthetic catalog (simulated at Mc, no
    magnitude or location error) within the 95 % interval of a parametric bootstrap."""
    import s1_synth as SY
    rng = np.random.default_rng(seed)
    pool = SY.gr_pool(np.random.default_rng(seed + 1), mc=SY.MC)
    K = SY.k_from_n(0.45, pool, SY.ALPHA)
    mu = 2000 * 0.55 / SY.T_WIN
    sim = E.simulate(K, SY.ALPHA, SY.C, SY.P, SY.MC, -SY.T_BURN, SY.T_WIN, pool, rng, mu=mu)
    t, M = sim["t"], sim["M"]
    seg = TS.Seg(name="ka", t=t, M=M, x=np.zeros(len(t)), y=np.zeros(len(t)), herr=np.ones(len(t)),
                 is_target=t >= 0, T0=0.0, T1=SY.T_WIN, Mc=SY.MC, stic=False)
    st = E.fit_stationary(seg.cat())
    bs = []
    for _ in range(n_boot):
        s = TS.null_seg(seg, st, rng, space=False)
        fb = E.fit_stationary(s.cat())
        if fb is not None:
            bs.append(fb)
    true = dict(alpha=SY.ALPHA, c=SY.C, p=SY.P, br=0.45)
    out = dict(fit={k: st[k] for k in true}, true=true, ok=True)
    for k, v in true.items():
        # basic bootstrap interval: 2 fit - quantiles of the refits
        q = np.quantile([b[k] for b in bs], [0.025, 0.975])
        lo, hi = 2 * st[k] - q[1], 2 * st[k] - q[0]
        out[f"{k}_ci"] = (float(lo), float(hi))
        out["ok"] &= bool(lo <= v <= hi)
    return out


def verdict_of(R, d_syn, am, P):
    ch = primary_choice(R)
    r = decide(R, ch, d_syn, am, P)
    return (None, None, dict(verdict="NO RESULT"), dict(choice=ch)) if r is None else r


def not_testable_tests(G):
    return sorted(G[G.verdict.str.startswith("NOT TESTABLE")].test) if G is not None else []


# ------------------------------------------------------------------ amendment A3: guards (A3.7)
def a3_registry() -> dict:
    """The private registry of v4B-derived values (A3_registry.json); {} when absent."""
    f = V4B_PRIVATE / "A3_registry.json"
    return json.loads(f.read_text()) if f.exists() else {}


def md5s_in(f) -> dict:
    """{md5: name} of an MD5SUMS file ('md5  name' lines)."""
    out = {}
    if Path(f).exists():
        for line in Path(f).read_text().splitlines():
            w = line.split(None, 1)
            if len(w) == 2 and re.fullmatch(r"[0-9a-f]{32}", w[0]):
                out[w[0]] = w[1].strip()
    return out


def v4b_md5s() -> set:
    """md5s of v4B files: the source, the runner inputs (built and withdrawn) and the ingest table."""
    reg = a3_registry()
    s = {reg.get("source_md5")} | set(reg.get("withdrawn_inputs", {}))
    for d in ("input", "input_trial"):
        s |= set(md5s_in(V4B_PRIVATE / d / "MD5SUMS"))
    return {x for x in s if x}


def registered_real_md5s() -> set:
    """md5s of registered real inputs: v4B (v4b_md5s) and the v6.1 release files (MD5SUMS next to V61)."""
    return v4b_md5s() | set(md5s_in(Path(V61).parent / "MD5SUMS"))


def _is_key(line, key) -> bool:
    """A line that mentions 'key:' in any case or spacing (a candidate GO or declaration line)."""
    return re.search(rf"{re.escape(key)}\s*:", line, re.I) is not None


def _key_value(line, key):
    """The value of a line 'key: value' (optionally a list item '- '), exact key; None if the line has another form."""
    mt = re.fullmatch(rf"\s*(?:[-*]\s+)?{re.escape(key)}:\s*(\S.*?)\s*", line)
    return mt.group(1) if mt else None


def pi_go(did, log=None):
    """A3.1 and A3.7 with code fix CF3 (review N1). Returns (problems, go); an empty list of problems is a go.
    --pi-decision must be a header of the decision log marked '(adopted ..., PI)', not superseded, revoked or withdrawn
    by another header. Its entry must hold exactly one line 'S1-v4B: GO option=B' or 'S1-v4B: GO option=D' and exactly
    one line of each declaration 'S1-headline: ...', 'S1-fallback: ...', 'v4B-promotion: ...' (A3.1 step 4). No
    later entry of the log may hold an 'S1-v4B:' line. A4: exactly one line 'S1-v4B-magnitude: ... (variant v61M) ...'
    (or v4BM), and no later entry may hold an 'S1-v4B-magnitude:' line or a declaration line (review R5): a later
    change of any of them needs a new go. go = dict(decision, option, segments, declarations, go_line, magnitude,
    magnitude_line)."""
    log = Path(log or DECISION_LOG)
    if not did:
        return ["no --pi-decision: a real-data v4B run waits for the PI's recorded go (A3.1)"], {}
    if not re.fullmatch(r"D-B\d{3,4}", did):
        return [f"--pi-decision {did!r} is not a decision id of the form D-Bnnn"], {}
    if not log.exists():
        return [f"decision log {log} not found"], {}
    lines = log.read_text().splitlines()
    heads = [k for k, x in enumerate(lines) if re.match(r"^#{1,3}\s", x)]
    hit = [i for i, x in enumerate(lines) if re.match(rf"^#+\s+{re.escape(did)}\s", x)]
    if not hit:
        return [f"{did} is not a header of the decision log {log}"], {}
    if len(hit) > 1:
        return [f"{did} is a header {len(hit)} times in the decision log"], {}
    i = hit[0]
    if not re.search(r"\(adopted[^)]*\bPI\)", lines[i]):
        return [f"{did} is not marked '(adopted ..., PI)' in the decision log"], {}
    if re.search(r"\b(superseded|revoked|withdrawn|rescinded|cancell?ed|replaced)\b", lines[i], re.I):
        return [f"{did}: its header says it is superseded, revoked or withdrawn"], {}
    off = r"\b(supersed|revok|withdr|rescind|cancel|replac)\w*"
    later = [lines[k] for k in heads if k != i and re.search(off, lines[k], re.I)
             and re.search(rf"\b{re.escape(did)}\b", lines[k])]
    if later:
        return [f"{did} is superseded, revoked or withdrawn by: {later[0][:120]}"], {}
    j = next((k for k in heads if k > i), len(lines))
    entry = lines[i:j]
    bad = []
    if "v4B" not in "\n".join(entry) or "S1" not in "\n".join(entry):
        bad.append(f"{did} does not name S1 and v4B (A3.1)")
    go_lines = [x for x in entry if _is_key(x, GO_KEY)]
    opt = None
    if not go_lines:
        bad.append(f"{did} has no GO line: the adopted entry holds one line {GO_FORMAT} (CF3)")
    elif len(go_lines) > 1:
        bad.append(f"{did} has {len(go_lines)} lines with '{GO_KEY}:'; exactly one GO line (CF3)")
    else:
        v = _key_value(go_lines[0], GO_KEY)
        mt = re.fullmatch(r"GO option=([A-Z])", v or "")
        if not mt:
            bad.append(f"{did}: {go_lines[0].strip()!r} is not a GO line; the format is {GO_FORMAT} (CF3)")
        elif mt.group(1) in GO_REFUSED:
            bad.append(f"{did}: {GO_REFUSED[mt.group(1)]}: refused (CF3)")
        elif mt.group(1) not in GO_SEGMENTS:
            bad.append(f"{did}: option {mt.group(1)} is not an option of the PI question: refused (CF3)")
        else:
            opt = mt.group(1)
    decl = {}
    for key in DECLARATIONS:
        found = [x for x in entry if _is_key(x, key)]
        v = _key_value(found[0], key) if len(found) == 1 else None
        if v is None:
            bad.append(f"{did}: the declaration line '{key}: ...' must appear once, with a value "
                       f"({len(found)} found; A3.1 step 4, CF3)")
        else:
            decl[key] = v
    mag_lines = [x for x in entry if _is_key(x, MAG_KEY)]
    mag = None
    if len(mag_lines) != 1:
        bad.append(f"{did}: the line {MAG_FORMAT} must appear once ({len(mag_lines)} found; A4)")
    else:
        v = _key_value(mag_lines[0], MAG_KEY)
        var = re.findall(r"\(variant (\w+)\)", v or "")
        if len(var) != 1 or var[0] not in C.MAG_SOURCES:
            bad.append(f"{did}: {mag_lines[0].strip()!r} names no variant of {sorted(C.MAG_SOURCES)}; the format is "
                       f"{MAG_FORMAT} (A4)")
        else:
            mag = var[0]
    for key, why in [(GO_KEY, "CF3")] + [(x, "A4, review R5") for x in (MAG_KEY,) + DECLARATIONS]:
        for k in heads:
            if k >= j:
                e = lines[k:next((h for h in heads if h > k), len(lines))]
                if any(_is_key(x, key) for x in e):
                    bad.append(f"a later entry of the decision log holds an '{key}:' line: {lines[k][:100]} "
                               f"(the go must be the last such entry; {why})")
                    break
    if bad:
        return bad, {}
    seg = GO_SEGMENTS[opt]
    return [], dict(decision=did, option=opt, segments=list(seg) if seg else "all testable segments",
                    declarations=decl, go_line=go_lines[0].strip(), magnitude=mag,
                    magnitude_line=mag_lines[0].strip())


def pi_decision_problems(did, log=None) -> list:
    """A3.1 and A3.7 with CF3: the problems of --pi-decision (empty: go). See pi_go."""
    return pi_go(did, log)[0]


def dry_run_guard(catalog, md5_cat) -> list:
    """A3.7 (FIXLIST item 1): a dry run reads fake catalogs only, whatever their layout. Problems (empty: go)."""
    bad = []
    c = Path(catalog)
    if "fake" not in c.name:
        bad.append("file name must contain 'fake'")
    sc = C.fake_sidecar(c)
    if not sc.exists():
        bad.append(f"no sidecar {sc.name} (written by s1_fake_catalog.py)")
    else:
        j = json.loads(sc.read_text())
        if j.get("fake") is not True or j.get("md5") != md5_cat:
            bad.append(f"{sc.name} does not mark this file as fake (fake: true and its md5)")
    if C.FAKE_COL not in pd.read_csv(c, nrows=0).columns:
        bad.append(f"no column {C.FAKE_COL}")
    elif not pd.read_csv(c, usecols=[C.FAKE_COL])[C.FAKE_COL].eq(C.FAKE_VALUE).all():
        bad.append(f"column {C.FAKE_COL} is not the fake marker on every row")
    if md5_cat in registered_real_md5s():
        bad.append(f"md5 {md5_cat} is a registered real input")
    if (c.parent / "input_meta.json").exists():
        bad.append("an input_meta.json of a real runner input sits next to the file")
    return bad


def v4b_lookalike(catalog, md5_cat) -> str:
    """A3.7: why a file without catalog_version looks like v4B ('' if it does not)."""
    if md5_cat in v4b_md5s():
        return f"its md5 {md5_cat} is a v4B file of the private registry"
    head = pd.read_csv(catalog, nrows=0).columns
    if {"Num_p_picks", "n_p_picks", "v61_status"} & set(head):
        return "it has v4B columns"
    if "loc_source" in head and pd.read_csv(catalog, usecols=["loc_source"]).loc_source.eq("v4B").any():
        return "its loc_source says v4B"
    return ""


def v4b_preflight(catalog, md5_cat, dry_run, pi_decision, out, head=None):
    """A3 checks before a v4B run. Returns the problems (empty list: go). A dry run checks the output folder here and
    the fake marker in dry_run_guard. A real run: an adopted PI decision naming S1 and v4B; the runner input of the
    private s1_v4b/input/ with its MD5SUMS md5, built by the committed script at this commit (input_meta.json); the
    source on disk with the registry md5; matching row counts; A4: the magnitude source of input_meta.json, of the
    input's column mag_source and of the PI's line 'S1-v4B-magnitude: ... (variant ...)' agree."""
    bad = []
    probe = Path(out).resolve()
    while not probe.exists():                   # the nearest existing parent of a folder not made yet
        probe = probe.parent
    inside = subprocess.run(["git", "-C", str(probe), "rev-parse", "--is-inside-work-tree"], capture_output=True,
                            text=True).stdout.strip()
    if inside == "true":
        bad.append(f"output {out} is inside a git work tree (v4B outputs stay private)")
    if dry_run:
        return bad
    bad_go, go = pi_go(pi_decision)
    bad += bad_go
    inp = V4B_PRIVATE / "input"
    if Path(catalog).resolve() != (inp / V4B_INPUT_NAME).resolve():
        bad.append(f"a real v4B run reads {inp / V4B_INPUT_NAME} only")
    want = [m for m, n in md5s_in(inp / "MD5SUMS").items() if Path(n).name == V4B_INPUT_NAME]
    if not want:
        bad.append(f"no {V4B_INPUT_NAME} entry in {inp / 'MD5SUMS'}")
    elif md5_cat != want[0]:
        bad.append(f"runner input md5 {md5_cat} is not the md5 of {inp / 'MD5SUMS'}")
    reg = a3_registry()
    if md5_cat in reg.get("withdrawn_inputs", {}):
        bad.append(f"md5 {md5_cat} is a withdrawn runner input (A3_registry.json)")
    if C.FAKE_COL in pd.read_csv(catalog, nrows=0).columns:
        bad.append("a fake catalog cannot be a real run")
    f = inp / "input_meta.json"
    if not f.exists():
        return bad + [f"no {f} (written by s1_v4b_input.py)"]
    im = json.loads(f.read_text())
    head = head if head is not None else git_state()["sha"]
    if im.get("script_uncommitted") is not False:
        bad.append("the runner input was built by an uncommitted script (input_meta.json script_uncommitted)")
    if im.get("code_commit") != head:
        bad.append(f"the runner input was built at commit {im.get('code_commit')}, not at the runner's HEAD {head}")
    if im.get("derived_md5") != md5_cat:
        bad.append("input_meta.json derived_md5 is not the md5 of the runner input")
    src, smd5 = im.get("source", ""), reg.get("source_md5")
    if not smd5:
        bad.append(f"no source md5 in {V4B_PRIVATE / 'A3_registry.json'}")
    elif im.get("source_md5") != smd5 or not Path(src).exists() or C.md5(src) != smd5:
        bad.append(f"source catalog {src} does not have the registry md5")
    with open(catalog) as fh:
        n = sum(1 for _ in fh) - 1
    if n != im.get("n_rows"):
        bad.append(f"runner input has {n} rows, input_meta.json {im.get('n_rows')}")
    ms = im.get("magnitude_source")             # A4: the input's magnitude source is the one the PI chose
    if ms not in C.MAG_SOURCES:
        bad.append("input_meta.json names no magnitude_source (an input built before A4): rebuild it with "
                   "s1_v4b_input.py --magnitude")
    else:
        try:
            mc = C.mag_source(catalog)
        except SystemExit as e:
            mc = str(e)
        if mc != ms:
            bad.append(f"the runner input's column mag_source ({mc}) is not input_meta.json's {ms} (A4)")
        if go and go.get("magnitude") != ms:
            bad.append(f"the PI's line {go.get('magnitude_line')!r} names variant {go.get('magnitude')}, the runner "
                       f"input carries {ms} (A4)")
        if ms == C.MAG_V61M:
            bad += v61_pin_problems(catalog, im)
    return bad


def v61_pin_problems(catalog, im) -> list:
    """A4 revision (reviews R6, R12): a v61M runner input names the registered v6.1 release (V61_MD5) in
    input_meta.json, the file V61 on disk is that release, and the input's M, M_type and ML equal the release's for
    each v6.1 ID of the input (column v61_ID); rows without a v6.1 ID carry no M. Problems (empty: go)."""
    bad = []
    if im.get("v61_catalog_md5") != V61_MD5:
        bad.append(f"input_meta.json names the v6.1 file md5 {im.get('v61_catalog_md5')}, not the registered release "
                   f"{V61_MD5} (RULES 3.1, D-B085; A4)")
    if not Path(V61).exists() or C.md5(V61) != V61_MD5:
        bad.append(f"{V61} is not the registered v6.1 release (md5 {V61_MD5}; A4)")
        return bad
    if "v61_ID" not in pd.read_csv(catalog, nrows=0).columns:
        return bad + ["the runner input has no column v61_ID (an input built before the A4 revision): rebuild it "
                      "with s1_v4b_input.py --magnitude v61M"]
    q = pd.read_csv(catalog, usecols=["v61_ID", "M", "M_type", "ML"], low_memory=False)
    j = q.v61_ID.notna().to_numpy()
    if np.isfinite(q.M.to_numpy(float)[~j]).any():
        bad.append(f"{int(np.isfinite(q.M.to_numpy(float)[~j]).sum())} rows without a v6.1 ID carry an M (A4)")
    V = pd.read_csv(V61, usecols=["ID", "M", "M_type", "ML"], low_memory=False).set_index("ID")
    ids = q.v61_ID[j].astype("int64").to_numpy()
    known = np.isin(ids, V.index.to_numpy())
    if not known.all():
        bad.append(f"{int((~known).sum())} v6.1 IDs of the runner input are not in the release (A4)")
        return bad
    Vj = V.loc[ids]

    def same(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        return (np.isnan(a) == np.isnan(b)) & (np.isnan(a) | (np.abs(np.nan_to_num(a) - np.nan_to_num(b)) < 1e-9))
    n_m = int((~same(q.M[j], Vj.M)).sum())
    n_ml = int((~same(q.ML[j], Vj.ML)).sum())
    n_t = int((q.M_type[j].fillna("").astype(str).to_numpy() != Vj.M_type.fillna("").astype(str).to_numpy()).sum())
    if n_m or n_ml or n_t:
        bad.append(f"the runner input's v6.1 magnitudes differ from the release on {n_m} M, {n_t} M_type and {n_ml} ML "
                   f"values (A4)")
    return bad


# ------------------------------------------------------------------ amendment A3: reports of a v4B run
def control_plan(nm, spec0, v4b, magsrc, has_families, dry_run, same_v61):
    """The spec of one control and the reason it is not run ('' if it runs). Section 11; on v4B A3.8 and, with v6.1
    magnitudes, A4.6. same_v61: a callable, true when the run's catalog is v6.1 itself (read only when needed)."""
    spec = dict(spec0)
    if v4b and nm in V4B_K3_ML and magsrc != C.MAG_V61M:     # A3.3: the ML reading of v4B M; A4.6: section 11
        spec["ml_only"] = True
    if v4b and nm in V4B_SPEC:
        spec = dict(V4B_SPEC[nm])
    if v4b and magsrc == C.MAG_V61M and nm in A4_NOT_RUN:
        return spec, A4_NOT_RUN[nm]
    if v4b and magsrc == C.MAG_V61M and spec.get("conv_obs"):     # A4.3: tensor events keep Mw (K3_obs_hi)
        spec["conv_obs"] = "ml"
    if v4b and spec.get("catalog") == "v61":
        return spec, "NOT RUN (A3.8: K7 reads catalog v6.1)"
    if v4b and spec.get("families") and not has_families:
        return spec, "NOT RUN (A3: no v4B families file)"
    if spec.get("catalog") == "v61" and dry_run:     # a dry run never reads a real catalog
        return spec, "SKIPPED IN DRY RUN (real catalog)"
    if spec.get("catalog") == "v61" and same_v61():
        return spec, "SAME CATALOG (v6.1 is the primary)"
    return spec, ""


def ax_noted(d):
    """A4.3: in a run with v6.1 magnitudes, the AX and MSH rows of the segment calls carry the magnitude notes."""
    if d is None or MAGSRC != C.MAG_V61M:
        return d
    return d.assign(magnitude_note=np.select([d.seg.eq("AX"), d.seg.eq("MSH")], [C.AX_NOTE_V61M, C.MSH_NOTE_V61M], ""))


# ------------------------------------------------------------------ amendment A4: seed repeats and the AX readings
def seg_fingerprint(sg) -> str:
    """md5 of everything a segment hands to T1 and T2 (events, magnitudes, places, errors, targets, intervals, epochs,
    window, Mc, memory, magnitude error, width and the q95_ref lookup value)."""
    import hashlib
    h = hashlib.md5()
    for k in ("ids", "t", "M", "x", "y", "herr", "is_target", "is_mw"):
        v = getattr(sg, k, None)
        h.update(k.encode())
        h.update(np.ascontiguousarray(np.asarray(v).astype(str if k == "ids" else float)).tobytes()
                 if v is not None else b"none")
    rest = (sg.name, sg.Mc, sg.T0, sg.T1, sg.tmem, sg.stic, sg.sigma_m, sg.w_seis,
            [tuple(map(float, e)) for e in sg.ex_fixed], [tuple(map(float, e)) for e in sg.ex],
            [float(e) for e in sg.edges], float(getattr(sg, "sigma_lookup", np.nan)))
    h.update(repr(rest).encode())
    return h.hexdigest()


def setting_fingerprint(S) -> dict:
    """{run: (Mc per segment, {segment: seg_fingerprint})} of one setting: what its decision tests read per run."""
    out = {}
    for run in ("uniform", "segment"):
        mc = tuple(sorted((k, round(float(v), 9)) for k, v in S.mc_of(run).items() if np.isfinite(v)))
        out[run] = (mc, {s: seg_fingerprint(sg) for s, sg in S.segments(run)})
    return out


def seed_repeat_tests(spec, fp_k, fp_main, choice_k, choice_main, tests) -> list:
    """A4.6 (reviews R3, P-F4), a v61M run only: the decision tests whose input in the control equals the main
    setting's: no spec key acts in the test itself (ACTS_IN; a key outside KNOWN_KEYS always acts), and in both runs
    (uniform and segment) the same Mc per segment and the same segments with the same events and the rest of their
    inputs (seg_fingerprint). Re-check N1: both runs are compared whatever run 3.4 chooses, as before a control runs,
    because the decision also reads the run not chosen (9.4: AX T1 in the segment run; 10.1 SEPARATES: the sign in the
    uniform run). choice_k and choice_main are not read; they stay in the signature for the callers."""
    if not fp_k or not fp_main or not set(spec) <= KNOWN_KEYS:
        return []
    same = all(fp_k.get(r) == fp_main.get(r) for r in ("uniform", "segment"))
    return [T for T in tests if same and not set(spec) & ACTS_IN.get(T, KNOWN_KEYS - EVENT_KEYS)]


def known_answer_ax(R):
    """RULES 9.4 as decide reads it: AX in the segment run, T1, within the known family. Returns (DRIVEN, row)."""
    ax = R[(R.run == "segment") & (R.test == "T1") & R.seg.isin(C.KNOWN)].copy() if R is not None and len(R) else []
    if not len(ax):
        return False, {}
    ax["role"] = "known"
    ax["testable"] = ax.testable.fillna(False).astype(bool)
    dk = D.segment_calls(ax.assign(q95_ref=np.nan))
    a = dk[dk.seg == "AX"]
    if not len(a):
        return False, {}
    r = a.iloc[0]
    keep = ("seg", "Mc", "n_target", "testable", "p", "p_raw", "calibrated", "call")
    return bool(r.call == "DRIVEN"), {k: (r[k].item() if hasattr(r[k], "item") else r[k]) for k in keep if k in r}


def raw_p(row) -> float:
    """The p of an AX reading before the 4.6 calibration: p_raw when the check replaced p, else p (NaN if none)."""
    for k in ("p_raw", "p"):
        v = (row or {}).get(k)
        if v is not None and np.isfinite(float(v)):
            return float(v)
    return np.nan


def ax_readings(main_row, main_driven, k8, exday, incomplete=()) -> tuple:
    """A4.3: the AX T1 readings beside the 9.4 call (table) and the label rule (text or ''). k8, exday: (DRIVEN, row)
    or None when not run. incomplete: the readings ("main", "k8", "exday") whose setting has a task that raised (CF6),
    marked in the table. The label is written only when AX is DRIVEN with 2015-04-24 in and not DRIVEN without it,
    the raw p crosses AX_LABEL_P between the two readings (re-check N2: a difference of the two 4.6 checks alone does
    not fire it) and neither reading is INCOMPLETE (re-check N3). Its second text (AX_EXDAY_RULE_NT, lead 14:03) is
    written when AX is DRIVEN with raw p below AX_LABEL_P with the day in, and the complete excluded-day reading is
    not testable: no AX T1 row, testable false or no target."""
    inc = set(incomplete)
    rows = [dict(reading="9.4 (decides)", **main_row, driven=main_driven, incomplete="main" in inc)]
    for key, name, r in (("k8", "K8 AX setting (reported, decides nothing)", k8),
                         ("exday", "2015-04-24 excluded (reported, decides nothing)", exday)):
        note = (r[1].get("note", "") if r else "not run") or ""
        if key in inc:
            note = "INCOMPLETE (CF6): a task of this setting raised" + (f"; {note}" if note else "")
        rows.append(dict(reading=name, **{k: v for k, v in (r[1] if r else {}).items() if k != "note"},
                         driven=r[0] if r else None, incomplete=key in inc, note=note))
    p_in, p_out = raw_p(main_row), raw_p(exday[1]) if exday else np.nan
    base = (main_driven and exday is not None and not exday[0] and p_in < AX_LABEL_P and not inc & {"main", "exday"})
    xr = exday[1] if exday else {}
    not_testable = not bool(xr.get("testable")) or not (xr.get("n_target") or 0) > 0
    rule = AX_EXDAY_RULE if base and AX_LABEL_P <= p_out else AX_EXDAY_RULE_NT if base and not_testable else ""
    return pd.DataFrame(rows), rule


def gs_depth_labels(catalog, S) -> pd.DataFrame:
    """A4.7, a diagnostic and not a call: the main setting's events at or above the GS Mc of each run, in the GS window,
    with the GS label under the depth the run uses (v4B, below sea level, R1), under the depth below the local surface
    (R2) and under the v6.1 depth of the same detection on the v4B epicentre (input columns seg_depth_R2 and
    seg_depth_v61, s1_v4b_input.py)."""
    head = pd.read_csv(catalog, nrows=0).columns
    if not {"seg_depth_R2", "seg_depth_v61"} <= set(head):
        return pd.DataFrame([dict(note="no depth-label columns in the runner input (an input built before A4)")])
    L = pd.read_csv(catalog, usecols=["ID", "seg_depth_R2", "seg_depth_v61"], low_memory=False)
    E = S.E0.merge(L, on="ID", how="left")
    T0, T1 = C.window("GS")
    rows = []
    for run in ("uniform", "segment"):
        mc = S.mc_of(run).get("GS", np.nan)
        if not np.isfinite(mc):
            rows.append(dict(run=run, Mc=mc, note="GS has no Mc in this run"))
            continue
        g = E[(E.M >= mc - 1e-9) & (E.tday >= T0) & (E.tday < T1)]
        r1, r2, z61 = g.seg.eq("GS"), g.seg_depth_R2.astype(str).eq("GS"), g.seg_depth_v61.astype(str).eq("GS")
        rows.append(dict(run=run, Mc=mc, n_GS_R1_used=int(r1.sum()), n_GS_R2=int(r2.sum()),
                         n_GS_v61_depth=int(z61.sum()), n_R1_not_R2=int((r1 & ~r2).sum()),
                         n_R2_not_R1=int((r2 & ~r1).sum()), n_R1_not_v61_depth=int((r1 & ~z61).sum()),
                         n_v61_depth_not_R1=int((z61 & ~r1).sum()),
                         note="counts of E0 events, not targets: recording gaps and epochs are not removed"))
    t = pd.DataFrame(rows)
    for k in [c for c in t.columns if c.startswith("n_")]:
        t[k] = t[k].astype("Int64")             # counts stay integers beside a run without a GS Mc
    return t


def q95_status(r, q, d_syn) -> str:
    """A3.5: why a row has no equivalence threshold (a missing threshold is NOT COMPUTABLE, never a pass)."""
    if np.isfinite(q):
        return "ok"
    if d_syn is None:
        return "NOT COMPUTABLE (no synthetic study)"
    if not np.isfinite(r.sigma_loc_med):
        return "NOT COMPUTABLE (no v6.1 sigma_loc at this run's Mc)"
    if r.sigma_loc_med > 1.3:
        return "NOT COMPUTABLE (sigma_loc above 1.3 km, the largest synthetic level)"
    return "NOT COMPUTABLE (no synthetic cell at this size)"


def exp_condition(d) -> str:
    """A3.5 / 10.5: the out-group condition 'EXP not CASCADE-CONSISTENT in T1'. Only 'not CASCADE-CONSISTENT' meets it;
    a missing call or threshold is NOT COMPUTABLE and does not meet it."""
    e = d[(d.seg == "EXP") & (d.test == "T1")] if len(d) else d
    if not len(e):
        return "NOT COMPUTABLE (EXP has no T1 row)"
    r = e.iloc[0]
    if not bool(r.use):
        return "NOT COMPUTABLE (EXP T1 not testable or undetermined)"
    if not np.isfinite(float(r.q95_ref)):
        return "NOT COMPUTABLE (EXP T1 has no q95_ref)"
    return "CASCADE-CONSISTENT" if r.call == "CASCADE-CONSISTENT" else "not CASCADE-CONSISTENT"


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def p_sd(r, sizes) -> float:
    """Monte Carlo SD of a p-value: Besag-Clifford for a sequentially stopped T1, binomial otherwise (F7)."""
    p = _num(r.get("p_raw", np.nan))
    p = p if np.isfinite(p) else _num(r.p)
    if not np.isfinite(p):
        return np.nan
    if r.test == "T1" and str(r.get("stopped", False)).lower() == "true":
        return float(p * np.sqrt(max(1.0 - p, 0.0) / TS.H_SEQ))
    B = _num(r.get("B", np.nan))
    if not (B > 0):
        B = float(sizes["B1"] if r.test == "T1" else sizes["B2"])
    return float(np.sqrt(p * (1.0 - p) / B))


def near_threshold(d, sizes, k=2.0) -> pd.DataFrame:
    """A3.8 (F7): the calls whose p lies within k SD of a call threshold: the BH comparator Q_BH x rank / m of its
    family (DRIVEN) or max(P_CC, q95_ref) (CASCADE-CONSISTENT; not T3)."""
    rows = []
    u = d[d.use]
    for (_, _), fam in u.groupby(["role", "descriptive"]):
        rank = fam.p.rank(method="first")
        for i, r in fam.iterrows():
            sd = p_sd(r, sizes)
            thr = {"DRIVEN": D.Q_BH * rank[i] / len(fam)}
            if r.test != "T3" and np.isfinite(float(r.q95_ref)):
                thr["CASCADE-CONSISTENT"] = max(D.P_CC, float(r.q95_ref))
            for nm, t in thr.items():
                if np.isfinite(sd) and abs(float(r.p) - t) <= k * sd:
                    rows.append(dict(run=r.run, seg=r.seg, test=r.test, call=r.call, p=float(r.p), sd=sd,
                                     threshold=nm, threshold_value=t))
    return pd.DataFrame(rows)


def seed_spread(d, S, out, sizes, workers, spec, families):
    """A3.8 (F7): two more seeds for each (run, segment) with a call near its threshold; reported, changes no call."""
    near, sdir, jobs, _ = seed_jobs(d, S, out, sizes, spec)
    if near.empty:
        return near
    if jobs:
        with ProcessPoolExecutor(min(workers, len(jobs))) as ex:
            futs = {ex.submit(task_segment, a): f for f, a in jobs}
            for fu in as_completed(futs):
                res, fit = fu.result()
                jdump(dict(res, fit=fit), futs[fu])
    return seed_table(near, sdir)


def seed_jobs(d, S, out, sizes, spec):
    """A3.8: the calls near their threshold and the (file, task_segment args) of their two extra seeds not yet
    cached. Returns (near, sdir, jobs, n_cached)."""
    near = near_threshold(d, sizes)
    sdir = Path(out) / "runs" / f"{MAIN}_seed_spread"
    if near.empty:
        return near, sdir, [], 0
    sdir.mkdir(parents=True, exist_ok=True)
    segs = {run: dict(S.segments(run)) for run in set(near.run)}
    jobs, n_cached = [], 0
    for run, seg in sorted(set(zip(near.run, near.seg))):
        ri = 0 if run == "uniform" else 1
        for j in (1, 2):
            f = sdir / f"{run}_{seg}_s{j}.json"
            if ctl.cached(f):                   # CF6 F4, F5 (as in setting_main_jobs)
                n_cached += 1
            elif seg in segs[run] and ctl.runnable(f):
                fm = family_members(segs[run][seg], S.fam) if S.fam is not None else None
                jobs.append((f, (f"{MAIN}_seed_spread", run, ri, seg, segs[run][seg], spec, sizes, fm,
                                 [seed_of(ri, seg), 0xF7, j])))
    return near, sdir, jobs, n_cached


def seed_table(near, sdir):
    """A3.8: the p-values of the two extra seeds and whether either crosses the threshold."""
    if near.empty:
        return near
    for j in (1, 2):
        ps = []
        for r in near.itertuples():
            f = sdir / f"{r.run}_{r.seg}_s{j}.json"
            row = [x for x in json.loads(f.read_text()).get("rows", []) if x["test"] == r.test] if f.exists() else []
            ps.append(float(row[0]["p"]) if row and row[0].get("p") is not None else np.nan)
        near[f"p_seed{j}"] = ps
    side = np.sign(near.p - near.threshold_value)
    near["crosses"] = [bool(any(np.isfinite(q) and np.sign(q - t) != s for q in (a, b)))
                       for a, b, t, s in zip(near.p_seed1, near.p_seed2, near.threshold_value, side)]
    return near


def window_diagnostic(out, catalog, S, v61, dry_run, v4b=True) -> pd.DataFrame:
    """Per T1 window of the main setting above the 95th percentile of the null maximum (a diagnostic, not a call):
    RULES 3.2 (review P-F6), every run: the flag-passing events of the main setting's rules without a magnitude of the
    run's scale (any magnitude; on v61M: no v6.1 M) in that segment and window, their share of the flag-passing events
    there, and the same share over the segment's whole window W_s for reference.
    A3.8 (S8), v4B: the new v4B events (no v6.1 row) and the v4 events missing from v4B in that segment and window; with
    v6.1 M the new events have no magnitude, so n_new and n_new_ge_Mc (0 by construction) give way to the 3.2 columns
    (A4.6, reviews P-F5, S-F7)."""
    E = S.E0
    F = C.load_events(catalog, keep_nomag=True)
    F_nomag = ~np.isfinite(F.M.to_numpy(float))
    ws_share = {}
    for seg in F.seg.unique():
        T0, T1 = C.window(seg)
        w = (F.seg == seg).to_numpy() & (F.tday >= T0).to_numpy() & (F.tday < T1).to_numpy()
        ws_share[seg] = round(float(F_nomag[w].mean()), 4) if w.any() else np.nan
    new = E[E.v61_status.ne("joined")] if v4b else E.iloc[0:0]
    with_new = v4b and MAGSRC != C.MAG_V61M
    miss = None
    if v4b and not dry_run:                      # a dry run never reads a real catalog
        ids = set(pd.read_csv(catalog, usecols=["raw_ID"]).raw_ID)
        V = pd.read_csv(v61, usecols=["raw_ID", "time", "lat", "lon", "depth", "region", "v4_time", "v4_lat",
                                      "v4_lon", "v4_depth"], low_memory=False)
        V = V[~V.raw_ID.isin(ids)].copy()
        for k in ("lat", "lon", "depth", "time"):
            V[k] = V[k].where(V[k].notna(), V[f"v4_{k}"])
        V = V[V.lat.notna() & V.lon.notna()]
        V["tday"] = (pd.to_datetime(V.time, utc=True, format="ISO8601") - C.EPOCH).dt.total_seconds() / 86400.0
        miss = C.PB.assign_segments(V[["lat", "lon", "depth", "region", "tday"]].reset_index(drop=True))
    rows = []
    for f in sorted((Path(out) / "runs" / MAIN).glob("*_*.json")):
        r = json.loads(f.read_text())
        t1 = [x for x in r.get("rows", []) if x["test"] == "T1"]
        if not t1 or not r.get("fit"):
            continue
        q95, seg, Mc = t1[0].get("Smax_null_q95", np.nan), r["seg"], r["Mc"]
        for w in r["fit"].get("top_windows", []):
            if not (q95 is not None and np.isfinite(q95) and w["LR"] >= q95):
                continue
            a, b = w["t0"], w["t1"]
            row = dict(run=r["run"], seg=seg, start=str((C.EPOCH + pd.Timedelta(days=a)).date()),
                       days=round(b - a, 3), LR=w["LR"], n_window=w["n"])
            if with_new:
                g = new[(new.seg == seg) & (new.tday >= a) & (new.tday < b)]
                row.update(n_new=int(len(g)), n_new_ge_Mc=int((g.M >= Mc - 1e-9).sum()))
            fw = (F.seg == seg).to_numpy() & (F.tday >= a).to_numpy() & (F.tday < b).to_numpy()
            row.update(n_flag_nomag=int(F_nomag[fw].sum()),
                       share_nomag=round(float(F_nomag[fw].mean()), 4) if fw.any() else np.nan,
                       share_nomag_Ws=ws_share.get(seg, np.nan))
            if v4b and miss is not None:
                row["n_v4_missing"] = int(((miss.seg == seg) & (miss.tday >= a) & (miss.tday < b)).sum())
            elif v4b:
                row["n_v4_missing"] = np.nan
                row["note"] = "dry run: v6.1 not read"
            rows.append(row)
    return pd.DataFrame(rows)


def fragile_of(run_k, inert=(), repeat=()):
    """RULES 10.4: FRAGILE if a mandatory control changes the verdict or more than 20 % of the other controls do
    (those that leave no test newly NOT TESTABLE). A3.8: on v4B the verdict-inert controls leave the denominator.
    A4.6: in a v61M run the seed repeats (repeat) leave it too. Returns (fragile, size of the denominator)."""
    if not len(run_k):
        return False, 0
    mand = run_k[run_k.control.isin(MANDATORY)]
    other = run_k[~run_k.control.isin(MANDATORY) & (run_k.newly_not_testable == "") & ~run_k.control.isin(inert)
                  & ~run_k.control.isin(repeat)]
    return bool(mand.differs.any() or (len(other) and other.differs.mean() > 0.2)), int(len(other))


def inert_of(v4b, magsrc):
    """A3.8 with A4.6 (reviews R2, S-F1, P-F1): the verdict-inert controls of a run. None on a v6.x catalog; on v4B
    V4B_INERT, less K3_ml_only when the magnitude is v6.1 M (the v6.1 ML differs from M on the tensor events, so the
    control moves Mc, the 3.7 intervals and the T2 mainshocks)."""
    if not v4b:
        return ()
    return tuple(c for c in V4B_INERT if not (magsrc == C.MAG_V61M and c == "K3_ml_only"))


# ------------------------------------------------------------------ main
def main():
    global LABEL, MAIN, ONLY_SEGS, MAGSRC
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--md5", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="all", choices=["all", "primary", "calib", "controls", "decide"])
    ap.add_argument("--controls", default="all")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--syn", default=SYN)
    ap.add_argument("--families", default=FAMILIES)
    ap.add_argument("--v61", default=V61)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pi-decision", default="", help="A3: decision id of the PI's go for a real-data v4B run")
    ap.add_argument("--dry-run-option", default="", choices=["", "B", "D"],
                    help="CF3: a v4B dry run as under option B or D of the PI's go (a real run reads the option from "
                         "the GO line of --pi-decision)")
    ap.add_argument("--preflight-only", action="store_true", help="run the checks, then stop (run_s1.sh)")
    a = ap.parse_args()
    out = Path(a.out)
    m = C.md5(a.catalog)
    if m != a.md5:
        raise SystemExit(f"refusing to run: catalog md5 {m} != {a.md5}")
    axes = segment_axes_state()                 # CF4b (review F9): no silent PB2002 segments
    if axes["problems"]:
        raise SystemExit("refusing to run (CF4b): " + "; ".join(axes["problems"]))
    if a.dry_run:                               # A3.7: fake catalogs only, whatever the layout
        bad = dry_run_guard(a.catalog, m)
        if bad:
            raise SystemExit("refusing a dry run (A3.7): " + "; ".join(bad))
    v4b = C.catalog_kind(a.catalog) == C.V4B_KIND
    if a.dry_run_option and not (a.dry_run and v4b):
        raise SystemExit("refusing to run (CF3): --dry-run-option is for a dry run of a v4B-layout catalog; a real run "
                         "takes its option from the GO line of --pi-decision")
    if not v4b:
        why = v4b_lookalike(a.catalog, m)
        if why:
            raise SystemExit(f"refusing to run (A3.7): the file has no catalog_version column but {why}")
    gs = git_state()
    if gs["dirty"]:
        raise SystemExit(f"refusing to run: uncommitted changes in {HERE}:\n{gs['dirty']}")
    if v4b:                                     # amendment A3: exploratory catalog-version run, no paper claim
        MAGSRC = C.mag_source(a.catalog)        # A4: v6.1 M (v61M) or v4B M (an A3 input)
        LABEL = C.V4B_LABEL_V61M if MAGSRC == C.MAG_V61M else C.V4B_LABEL
        MAIN = "v4B_main"
        warnings.showwarning = lambda msg, cat, fn, ln, file=None, line=None: \
            print(f"{LABEL}: {cat.__name__}: {msg} ({Path(fn).name}:{ln})", file=sys.stderr, flush=True)
        bad = v4b_preflight(a.catalog, m, a.dry_run, a.pi_decision, out, head=gs["sha"])
        if bad:
            raise SystemExit("refusing to run (A3): " + "; ".join(bad))
        if a.dry_run:                           # CF3: a dry run simulates the option; it reads no decision
            o = a.dry_run_option or "B"
            go = dict(decision="", option=o, segments=list(GO_SEGMENTS[o]) if GO_SEGMENTS[o] else
                      "all testable segments", declarations={}, go_line="dry run: option simulated")
        else:
            bad, go = pi_go(a.pi_decision)
            if bad:
                raise SystemExit("refusing to run (A3, CF3): " + "; ".join(bad))
        ONLY_SEGS = GO_SEGMENTS[go["option"]]
        if a.families == FAMILIES:              # v6.1 family ids are not v4B ids
            a.families = None
        elif a.families:
            ids = set(pd.read_csv(a.catalog, usecols=["ID"]).ID.astype(str))
            fid = pd.read_csv(a.families, usecols=["event_id"]).event_id.astype(str)
            if fid.isin(ids).mean() < 0.99:
                raise SystemExit("refusing to run (A3): the families file is not keyed by the v4B runner-input ID")
    a.syn = study_for(MAGSRC, a.syn, a.dry_run)          # A5: before the session record (CF6) names the study
    if a.preflight_only:
        print("preflight ok" + (f" ({LABEL})" if LABEL else ""))
        print(f"study (A5): {a.syn}")         # review F9: run_s1.sh hands this study to the CF6 check
        return
    meta_f = out / "run_meta.json"
    meta = ctl.read_meta(meta_f)                # CF6 F4: an unreadable run_meta.json refuses the run
    if v4b and meta.get("pi_go") and meta["pi_go"].get("option") != go["option"]:
        raise SystemExit(f"refusing to run (CF3): {out} holds a run under option {meta['pi_go'].get('option')}, "
                         f"not {go['option']}; use a new output folder")
    out.mkdir(parents=True, exist_ok=True)      # after the checks: a refused run makes no folder
    sizes = dict(B1=TS.B1_MAX, B2=TS.B2, N_REFIT2=TS.N_REFIT2, N_CALIB=N_CALIB, B_CALIB=B_CALIB)
    if a.dry_run:
        sizes = dict(B1=50, B2=50, N_REFIT2=10, N_CALIB=10, B_CALIB=20)
    # CF6 (F2, F3): lock of the output folder, session record, no resume across code or inputs, stop handlers
    ctl.begin(out, meta, meta_f, say=say, dump=jdump, sha=gs["sha"], sizes=sizes, syn=a.syn, label=LABEL,
              inputs=ctl.inputs_of(m, a.families, None if (v4b or a.dry_run) else a.v61))
    meta.update(catalog=a.catalog, md5=m, git=gs, rules_md5=C.md5(HERE / "RULES_catalog_tests.md"),
                tests_md5=C.md5(HERE / "s1_tests.py"), sizes=sizes, dry_run=a.dry_run,
                segment_axes={k: axes[k] for k in ("axes", "file", "md5")},
                note="DRY RUN on a fake catalog: not a result" if a.dry_run else "")
    if v4b:
        meta.update(magnitude_source=MAGSRC, magnitude_rule=C.MAG_SOURCES[MAGSRC],
                    **({"magnitude_notes": {"AX": C.AX_NOTE_V61M, "MSH": C.MSH_NOTE_V61M}}
                       if MAGSRC == C.MAG_V61M else {}))     # A4.3: the notes of RULES A4.3 (AX and MSH)
        meta.update(catalog_kind=C.V4B_KIND, status="exploratory: no paper claim (RULES A3.1)",
                    pi_decision=a.pi_decision, pi_go=go, main_setting=MAIN,
                    sigma_loc_rule="A3.5: v6.1 segment median at the run's Mc (C.SIGMA_LOC_V4B, C.SIGMA_LOC_V4B_MCS"
                    + (", with MFZ and GS at the CF4 Mc_s, C.SIGMA_LOC_V4B_MCS_V61M; A4.5)" if MAGSRC == C.MAG_V61M
                       else ")"),
                    quality_rule=f"A3.2: n_p_picks + n_s_picks >= {C.QC_MIN_PHASES_V4B}")
        if not a.dry_run:
            meta["v4b_input"] = json.loads((V4B_PRIVATE / "input" / "input_meta.json").read_text())
    else:
        meta.update(catalog_kind="v6", sigma_loc_rule="RULES 3.6 (h_max, h_min)")
    meta.setdefault("started", now())
    jdump(meta, meta_f)
    say(f"S1 runner, catalog {a.catalog} md5 {m}, commit {gs['sha'][:8]}" + (" DRY RUN" if a.dry_run else ""))

    # 1-3: known answer, inventory, epochs
    if "known_answer_etas" not in meta:
        ka = known_answer_etas()
        meta["known_answer_etas"] = ka
        jdump(meta, meta_f)
        say(f"ETAS known answer: {ka['ok']} {ka['fit']}")
        if not ka["ok"]:
            raise SystemExit("ETAS known-answer recovery failed: see run_meta.json")
    inv = out / "inventory"
    if not (inv / "epochs.csv").exists():
        part = ctl.partial_dir(inv)             # CF6 F4: built in inventory.partial, renamed when complete
        ep = subprocess.run([sys.executable, str(HERE / "s1_epochs.py"), "--catalog", a.catalog, "--out", str(part)],
                            capture_output=True, text=True, preexec_fn=ctl.child_guard())
        for line in (ep.stdout + ep.stderr).splitlines():   # A3.1: every log line of a v4B run carries the label
            print((f"{LABEL}: " if LABEL else "") + line, flush=True)
        if ep.returncode:
            raise SystemExit(f"s1_epochs.py failed (exit {ep.returncode})")      # labelled() adds the label
        ctl.publish_dir(part, inv)
    if LABEL:                                   # the inventory tables are outputs of this run too (A3)
        for f in inv.glob("*.csv"):
            t = pd.read_csv(f)
            if "run_label" not in t:
                wcsv(t, f)
    E0 = C.load_events(a.catalog)
    meta["n_E0_withM"] = int(len(E0))
    if not a.dry_run and m == C.md5(a.v61) and len(E0) != E0_V61:
        raise SystemExit(f"E0 on v6.1 has {len(E0)} events, inventory {E0_V61}")
    jdump(meta, meta_f)
    d_syn, am, P = load_study(a.syn)
    meta["study"] = dict(path=a.syn, replicates=0 if d_syn is None else int(len(d_syn)), amendments=am,
                         md5={f: C.md5(Path(a.syn) / f) for f in SYN_V61M_MD5 if (Path(a.syn) / f).exists()})
    if d_syn is None:
        meta["study"]["note"] = "no synthetic study: q95_ref NaN, so no segment can be CASCADE-CONSISTENT"

    # 4-7 (CF5, P-10 option 2): the tasks of every setting go to one pool. Each setting keeps its order (main runs ->
    # calibration check -> decision; on v4B the main setting's seed spread after its decision); the controls are built
    # while the pool has fewer ready tasks than FEED, so a few settings are in memory at a time. A setting's outputs
    # are the files of the barrier version; the control table is assembled in the order of the names at the end.
    allc = {**CONTROLS, **(V4B_CONTROLS if v4b else {})}
    names = control_names(v4b) if a.controls == "all" else a.controls.split(",")
    with_controls = a.stage not in ("primary", "calib", "decide")
    prog = Progress(out, a.workers, [MAIN] + (names if with_controls else []))
    pool = TaskPool(a.workers)
    ctl.attach(pool, prog)                      # CF6: abort() terminates this pool's workers
    feed = 2 * pool.workers
    st = dict(main_done=False)
    krow, kG = {}, {}                           # control name -> row of controls_verdicts.csv, group calls
    v61m = v4b and MAGSRC == C.MAG_V61M         # A4: v4B places with v6.1 magnitudes
    dec_tests = [T for T in D.TESTS if T not in am.get("descriptive", ())]     # the decision tests (A2, CF2)
    kfp, axr = {}, {}                           # A4.6: control specs and fingerprints; A4.3: the AX readings

    def main_fp():
        """A4.6: the main setting's fingerprint (setting_fingerprint), built once."""
        if "fp" not in st:
            st["fp"] = setting_fingerprint(Setting(a.catalog, {}, out, None))
        return st["fp"]

    def write_ax_readings():
        """A4.3: ax_readings.csv and run_meta keys ax_readings, ax_known_answer_label (rewritten as readings end)."""
        if not v61m or "main" not in axr:
            return
        inc = [k for k, nm in (("main", MAIN), ("k8", "K8_largest_out"), ("exday", AX_EXDAY))     # N3 (CF6)
               if set(ctl.incomplete(nm)) & {"main", "calib"}]
        t, rule = ax_readings(axr["main"][1], axr["main"][0], axr.get("k8"), axr.get("exday"), inc)
        t = ax_study_columns(t, d_syn, am, P)   # A5 (review F11): reported beside the call
        wcsv(t, out / "ax_readings.csv")
        meta.update(ax_readings=t.to_dict("records"), ax_known_answer_label=rule)
        jdump(meta, meta_f)
        if rule:
            say(f"A4.3 label: {rule}")

    def start_ax_exday():
        """A4.3: AX T1 in the segment run with 2015-04-24 excluded, its own 4.6 check; decides nothing."""
        if ONLY_SEGS is not None and "AX" not in ONLY_SEGS:
            return

        def runs_done(Rx, Sx):
            if not len(Rx):                     # N3: a task that raised is INCOMPLETE (CF6), not "not testable"
                inc = ctl.flag(AX_EXDAY)
                axr["exday"] = (False, dict(note="" if inc else "AX not testable with 2015-04-24 excluded"))
                prog.state(AX_EXDAY, "done")
                return write_ax_readings()
            queue_calibration(pool, prog, Rx[Rx.run == "segment"], {"segment": Sx.segments("segment")}, out, sizes,
                              AX_EXDAY_SPEC, AX_EXDAY, lambda cal: calib_done(Rx, cal))

        def calib_done(Rx, cal):
            Rx = apply_calibration(Rx, cal)
            wcsv(Rx, out / "runs" / AX_EXDAY / "segments_calibrated.csv")
            ctl.flag(AX_EXDAY)                  # N3: CF6 F5 for this setting (run_meta.json settings_incomplete, log)
            axr["exday"] = known_answer_ax(Rx)
            prog.state(AX_EXDAY, "done")
            say(f"AX T1 with 2015-04-24 excluded (A4.3, decides nothing): DRIVEN {axr['exday'][0]}")
            write_ax_readings()
        queue_setting(pool, prog, AX_EXDAY, AX_EXDAY_SPEC, a.catalog, out, sizes, None, 0, runs_done)

    # 4: main runs (the primary analysis; on v4B the exploratory main setting)
    def main_runs_done(R, S):
        wcsv(R, out / f"segments_{MAIN}.csv")
        wcsv(seg_rows(S.mct), out / "mc_table.csv")
        if a.stage == "primary":
            return main_finished()
        R = rows_or_stop(R, MAIN)               # N4: before primary_choice
        if v61m and a.stage != "calib":         # A4.3: beside the 9.4 call (main setting's seeds, run index 0)
            start_ax_exday()
        # 5: calibration check on the main runs
        choice = primary_choice(R)
        S_by_run = {run: S.segments(run) for run in set(choice.values()) | {"segment"}}
        queue_calibration(pool, prog, R[R.run.isin(list(S_by_run))], S_by_run, out, sizes, {}, None,
                          lambda cal: main_calib_done(R, S, cal))

    def main_calib_done(R, S, cal):
        wcsv(cal, out / "calibration_pvalues.csv")
        Rc = apply_calibration(R, cal)
        wcsv(Rc, out / f"segments_{MAIN}_calibrated.csv")
        if a.stage == "calib":
            return main_finished()
        # 6: decision on the main setting
        d, G, res, ext = verdict_of(Rc, d_syn, am, P)
        wcsv(ax_noted(d), out / f"{MAIN}_segment_calls.csv")
        if v61m:                                # A4.3: the 9.4 reading beside the reported ones
            axr["main"] = known_answer_ax(Rc)
            write_ax_readings()
        wcsv(G, out / f"{MAIN}_group_calls.csv")
        wcsv(contrasts(d), out / f"{MAIN}_contrasts.csv")
        og = d[d.role == "outgroup"] if d is not None else pd.DataFrame()
        exp_cc_t1 = bool(len(og[(og.seg == "EXP") & (og.test == "T1") & (og.call == "CASCADE-CONSISTENT")]))
        st.update(d=d, G=G, res=res, exp_cc_t1=exp_cc_t1, choice=ext.get("choice"))
        if v4b and d is not None:               # A3.5: NOT COMPUTABLE never meets the out-group condition of 10.5
            exp_status = exp_condition(d)
            st["exp_cc_t1"] = exp_status != "not CASCADE-CONSISTENT"
            res["exp_condition_10_5"] = exp_status
            wcsv(window_diagnostic(out, a.catalog, S, a.v61, a.dry_run), out / "t1_windows_new_missing.csv")
            wcsv(gs_depth_labels(a.catalog, S), out / "gs_depth_labels.csv")
            queue_seed_spread(pool, prog, d, S, out, sizes, {}, lambda sp: main_decided(res, ext, sp))
        else:
            if d is not None:                   # RULES 3.2 (review P-F6): the primary reports it too
                wcsv(window_diagnostic(out, a.catalog, S, a.v61, a.dry_run, v4b=False), out / "t1_windows_nomag.csv")
            main_decided(res, ext, None)

    def main_decided(res, ext, sp):
        if sp is not None:
            wcsv(sp, out / "seed_spread.csv")
            res["seed_spread_crossing"] = int(sp.crosses.sum()) if len(sp) else 0
        ctl.flag(MAIN, res)                     # CF6 F5: INCOMPLETE if a task of the main setting raised
        meta.update(**{MAIN: dict(res, **ext), f"finished_{MAIN}": now()})
        jdump(meta, meta_f)
        say(f"{MAIN} verdict: {res['verdict']} (H-driven {res.get('h_driven')}, H-cascade {res.get('h_cascade')})")
        main_finished()

    def main_finished():
        st["main_done"] = True
        prog.state(MAIN, "done")

    # 7: controls, each the full pipeline with its own calibration check (4.6)
    def start_control(i, nm):
        spec, skip = control_plan(nm, allc[nm], v4b, MAGSRC, bool(a.families), a.dry_run,
                                  lambda: C.md5(a.v61) == m)
        cat = a.v61 if spec.get("catalog") == "v61" else a.catalog
        rep = []
        if not skip and v61m and nm not in MANDATORY and set(spec) <= EVENT_KEYS:   # A4.6: equal in both runs
            rep = seed_repeat_tests(spec, setting_fingerprint(Setting(cat, spec, out, a.families)), main_fp(), None,
                                    None, dec_tests)
            if dec_tests and rep == dec_tests:
                skip = ("SEED REPEAT (A4.6): its inputs equal the main setting's in both runs; not run, out of the "
                        "20 % denominator")
                say(f"control {nm}: {skip}")
        if skip:
            krow[nm] = dict(control=nm, verdict=skip, differs=False, skipped=True,
                            **({"seed_repeat_tests": ";".join(rep)} if v61m else {}))
            prog.state(nm, "skipped", skip)
            return

        def runs_done(Rk, Sk):
            Rk = rows_or_stop(Rk, nm)
            if v61m and nm not in MANDATORY and set(spec) <= KNOWN_KEYS:
                kfp[nm] = (spec, setting_fingerprint(Sk))
            Sk_by_run = {run: Sk.segments(run) for run in set(primary_choice(Rk).values()) | {"segment"}}
            queue_calibration(pool, prog, Rk[Rk.run.isin(list(Sk_by_run))], Sk_by_run, out, sizes, spec, nm,
                              lambda calk: calib_done(Rk, calk))

        def calib_done(Rk, calk):
            Rk = apply_calibration(Rk, calk)
            wcsv(Rk, out / "runs" / nm / "segments_calibrated.csv")
            rk = verdict_of(Rk, d_syn, am, P)
            kG[nm] = rk[1]
            krow[nm] = dict(control=nm, verdict=rk[2]["verdict"], h_driven=rk[2].get("h_driven"),
                            h_cascade=rk[2].get("h_cascade"), skipped=False, choice=rk[3].get("choice"))
            ctl.flag(nm)                        # CF6 F5: INCOMPLETE (run_meta.json settings_incomplete, log)
            if v61m and nm == "K8_largest_out":     # A4.3: AX T1 in the K8 setting, reported beside 9.4
                axr["k8"] = known_answer_ax(Rk)
                write_ax_readings()
            prog.state(nm, "done")
            say(f"control {nm}: {rk[2]['verdict']}")
        queue_setting(pool, prog, nm, spec, cat, out, sizes, a.families, 10 + 2 * i, runs_done)

    queue_setting(pool, prog, MAIN, {}, a.catalog, out, sizes, a.families, 0, main_runs_done)
    pending = list(enumerate(names)) if with_controls else []
    try:
        while pending or pool.busy():
            while pending and pool.n_ready() < feed:
                start_control(*pending.pop(0))
                pool.fill()                     # the workers start while the next setting is built
            if pool.busy():
                pool.step(PROGRESS_EVERY)
                prog.write()
    except BaseException as e:
        ctl.abort(e)                            # CF6 F1, F2: logged at once, progress failed or stopped, no wait
    pool.close()
    prog.close()
    if not st["main_done"]:
        raise SystemExit(f"{MAIN}: the pool ended before the main setting finished")
    if not with_controls:
        return
    d, G, res, exp_cc_t1 = st["d"], st["G"], st["res"], st["exp_cc_t1"]
    inert = inert_of(v4b, MAGSRC)               # A3.8, A4.6: verdict-inert controls leave the denominator on v4B
    rows, repeat = [], []
    for nm in names:
        r = krow[nm]
        if not r["skipped"]:
            nt = sorted(set(not_testable_tests(kG[nm])) - set(not_testable_tests(G)))
            rt = seed_repeat_tests(kfp[nm][0], kfp[nm][1], main_fp(), None, None,     # N1: both runs compared
                                   dec_tests) if v61m and nm in kfp else []
            if dec_tests and rt == dec_tests:   # A4.6: a seed repeat leaves the 20 % denominator
                repeat.append(nm)
                say(f"control {nm}: SEED REPEAT (A4.6) in {';'.join(rt)}: out of the 20 % denominator")
            r = dict(control=nm, verdict=r["verdict"], h_driven=r["h_driven"], h_cascade=r["h_cascade"],
                     differs=r["verdict"] != res["verdict"], newly_not_testable=";".join(nt), skipped=False,
                     **({"verdict_inert_A3": nm in inert} if v4b else {}),
                     **({"seed_repeat_tests": ";".join(rt), "seed_repeat": nm in repeat} if v61m else {}))
        elif v61m and str(r.get("verdict", "")).startswith("SEED REPEAT"):
            repeat.append(nm)
        rows.append(r)
    Gk8 = kG.get("K8_largest_out")
    K = ctl.mark_incomplete(pd.DataFrame(rows))     # CF6 F5: column 'incomplete' only when a control is
    wcsv(K, out / "controls_verdicts.csv")
    # K8 co-primary for H-cascade (9.2), FRAGILE (10.4), permitted claim (10.5)
    if Gk8 is not None:
        res2 = D.overall(G, d, known_ok=res["known_answer_AX_T1"], G_k8=Gk8,
                         descriptive=tuple(am.get("descriptive", ())), dependent=tuple(am.get("dependent", ())))
        res2.update(D.falsified(G, d, tuple(am.get("descriptive", ()))))
        res.update(verdict_with_k8=res2["verdict"], h_cascade_with_k8=res2["h_cascade"])
        res.update({k: res2[k] for k in ("verdict", "h_driven", "h_cascade")})
    run_k = K[~K.skipped.astype(bool)] if len(K) else K
    fragile, n_den = fragile_of(run_k, inert, repeat)
    fragile_with_inert, _ = fragile_of(run_k, (), repeat)
    pair = D.transform_pair(d)
    claim = D.permitted_claim(res, fragile, pair, exp_cc_t1)
    fin = dict(res, fragile=fragile, changing_controls=list(run_k[run_k.differs].control),
               left_out_not_testable=list(run_k[run_k.newly_not_testable != ""].control),
               transform_pair=pair, exp_cascade_consistent_t1=exp_cc_t1, claim=claim)
    ctl.final_flags(fin)                        # CF6 F5: incomplete_settings
    if v4b:                                     # A3.1: no paper claim; the 10.5 row is kept under another key
        fin.update(claim="none: exploratory (v4B), RULES A3.1", would_be_claim_if_primary=claim,
                   fragile_with_inert_controls=fragile_with_inert, inert_controls_left_out=list(inert),
                   fragile_denominator=n_den)
    if v61m:                                    # A4.6: seed repeats; per decision test, the counted controls that
        den = [x for x in run_k.control if x not in MANDATORY and x not in inert and x not in repeat   # check it
               and not run_k[run_k.control == x].newly_not_testable.iloc[0]] if len(run_k) else []
        chk = {T: [x for x in den if T not in str(K[K.control == x].seed_repeat_tests.iloc[0]).split(";")]
               for T in dec_tests}
        fin.update(seed_repeat_controls=repeat, fragile_denominator_controls=den,
                   controls_checking_by_test={T: len(v) for T, v in chk.items()},
                   ax_known_answer_label=meta.get("ax_known_answer_label", ""))
    meta.update(final=fin, finished=now())
    jdump(meta, meta_f)
    say(f"final: {res['verdict']}{' FRAGILE' if fragile else ''}; claim: {fin['claim']}")


def labelled(fn):
    """A3.1: in a v4B run the message or traceback that ends a failed run carries the label too."""
    try:
        fn()
    except SystemExit as e:
        if LABEL and isinstance(e.code, str):
            raise SystemExit(f"{LABEL}: {e.code}") from None
        raise
    except BaseException:
        if not LABEL:
            raise
        for line in traceback.format_exc().splitlines():
            print(f"{LABEL}: {line}", file=sys.stderr, flush=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    labelled(ctl.guarded(main))                 # CF6: state done, failed or stopped in progress.json
