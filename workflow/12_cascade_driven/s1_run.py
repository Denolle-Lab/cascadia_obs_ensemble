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

Run: python s1_run.py --catalog CSV --md5 MD5 --out DIR [--stage all|primary|calib|controls|decide]
       [--controls K1_mc_plus,...] [--workers N] [--syn DIR] [--families CSV.GZ] [--v61 CSV] [--dry-run]
--dry-run is for fake catalogs only (s1_fake_catalog.py): Monte Carlo sizes divided by 20, 10 calibration catalogs,
no inventory count check; every output is marked DRY RUN.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import s1_common as C  # noqa: E402
import s1_decide as D  # noqa: E402
import s1_etas as E  # noqa: E402
import s1_tests as TS  # noqa: E402

HERE = Path(__file__).resolve().parent
SEED = 2026120501
SEG_INDEX = {s: i for i, s in enumerate(C.SEG_ORDER)}
TEST_INDEX = {"T1": 1, "T2": 2, "T3": 3, "T4": 4}
E0_V61 = 108707                     # RULES 3.2: E0 on v6.1 (events with a magnitude)
V61 = "/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv"
SYN = "/wd1/mdenolle_data/paper_plan/cascade_driven/s1/synthetic"
FAMILIES = "/wd1/mdenolle_data/catalog_v6/v6.1_analysis/clusters/events_zbz_v61.csv.gz"
N_CALIB, B_CALIB, CALIB_MAX = 100, 99, 0.094      # RULES 4.6

# Controls (RULES 11). Keys understood by build(): mc ("C", "s", "C+0.3", "group"), n1_min, ml_only, tiers, conv,
# err_scale, eta_shift, df, families, catalog ("v61"), k8, k9, durs, t2_windows, stic, full_fit, dscale, q, tmem,
# nomag, k17, no_gaps.
CONTROLS = {
    "K1_mc_plus": dict(mc_shift=0.3),
    "K1_group_mc": dict(group_mc=True),
    "K2_n100": dict(n1_min=100),
    "K2_n400": dict(n1_min=400),
    "K3_ml_only": dict(ml_only=True),
    "K3_s060": dict(conv=dict(s=0.60, Mt=3.0, d=0.0)),
    "K3_s075": dict(conv=dict(s=0.75, Mt=3.0, d=0.0)),
    "K3_Mt25": dict(conv=dict(s=2.0 / 3.0, Mt=2.5, d=0.0)),
    "K3_Mt40": dict(conv=dict(s=2.0 / 3.0, Mt=4.0, d=0.0)),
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
}
MANDATORY = ("K7_v61", "K8_largest_out")


# ------------------------------------------------------------------ helpers
def now():
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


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
    Path(path).write_text(json.dumps(obj, indent=1, default=conv))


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
        self.E0 = C.load_events(catalog, ml_only=spec.get("ml_only", False), tiers=spec.get("tiers", ("A", "B", "C")),
                                keep_nomag=spec.get("nomag", False))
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
        mcC = float(T.Mc_C.iloc[0]) + self.spec.get("mc_shift", 0.0)
        if run == "segment":
            return {r.seg: r.Mc_s + self.spec.get("mc_shift", 0.0) for r in T.itertuples()}
        if self.spec.get("group_mc"):
            ev = T[T.seg.isin(C.HOT_EVIDENCE + C.COLD) & T.testable_Mcs]
            mh = float(ev[ev.role == "hot"].Mc_s.max())
            mc_ = float(ev[ev.role == "cold"].Mc_s.max())
            return {r.seg: (mh if r.role in ("hot", "known") else mc_) for r in T.itertuples()}
        return {r.seg: mcC for r in T.itertuples()}

    def segments(self, run):
        """[(name, Seg)] of the segments with >= n1_min targets in this run (testable for an ETAS fit)."""
        n1 = self.spec.get("n1_min", C.N1_MIN)
        out = []
        for s, mc in self.mc_of(run).items():
            if not np.isfinite(mc):
                continue
            T0, T1 = C.window(s, self.spec.get("k9", False))
            ex = []
            if self.spec.get("k8"):
                ex += C.K8_NAMED.get(s, [])
            if self.spec.get("k17"):
                ex += k17_intervals(self.E0, s, T0, T1)
            sg = C.make_seg(self.E0, s, mc, k9=self.spec.get("k9", False), ex=ex, tmem=self.spec.get("tmem"),
                            ep_tab=self.ep_tab, gap_tab=self.gap_tab, err_scale=self.spec.get("err_scale", 1.0),
                            stic=self.spec.get("stic", True), nomag_trig=self.spec.get("nomag", False),
                            no_gaps=self.spec.get("no_gaps", False))
            if sg.n_target >= n1:
                out.append((s, sg))
        return out


# ------------------------------------------------------------------ worker: one segment, one run
def analyse(seg, spec, rng, b1, b2, n_refit2, fam_members=None):
    """T1 (refitted null, sequential stop), calm fit (or the full fit, K13), T2-T4, with the options of a setting.
    The one code path for a segment of a run and for a catalog of the calibration check (4.6)."""
    r1, st, refits = TS.t1(seg, rng, bmax=b1, hseq=TS.H_SEQ, durs=spec.get("durs", TS.DURS))
    if st is None:
        return None
    if spec.get("full_fit"):
        st2, refits2, wins = st, refits, []
    else:
        st2, refits2, wins = TS.calm_fit(seg, st, r1, rng, n_refit=n_refit2, refits1=refits)
    o2, o3, o4, info = TS.t234(seg, st2, refits2, rng, b=b2, bg_w=TS.bg_weights(seg, st2),
                               dscale=spec.get("dscale", 1.0), q=spec.get("q", TS.Q_KERNEL),
                               eta_shift=spec.get("eta_shift", 0.0), df=spec.get("df", TS.CL.DF),
                               windows=spec.get("t2_windows", TS.T2_WINDOWS),
                               conv=spec.get("conv", TS.CONV), obs_members=fam_members)
    return r1, st, st2, wins, o2, o3, o4


def task_segment(args):
    """T1-T4 for one segment of one run. Returns rows (one per test) + fit."""
    name, run, run_idx, seg_name, seg, spec, sizes, fam_members = args
    t0 = time.time()
    rng = np.random.default_rng(seed_of(run_idx, seg_name))
    base = dict(setting=name, run=run, seg=seg_name, role=C.role(seg_name), Mc=seg.Mc, n_target=seg.n_target,
                sigma_loc_med=float(np.median(seg.herr[seg.is_target])) if seg.n_target else np.nan,
                n_epochs=len(seg.edges) - 1, seed=seed_of(run_idx, seg_name))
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
def run_setting(name, spec, catalog, out, sizes, workers, families, run_idx0):
    """Both runs of one setting; cached per (setting, run, segment)."""
    rdir = Path(out) / "runs" / name
    rdir.mkdir(parents=True, exist_ok=True)
    S = Setting(catalog, spec, out, families)
    S.mct.to_csv(rdir / "mc_table.csv", index=False)
    jobs = []
    for ri, run in enumerate(("uniform", "segment")):
        for s, sg in S.segments(run):
            f = rdir / f"{run}_{s}.json"
            if f.exists():
                continue
            fm = family_members(sg, S.fam) if S.fam is not None else None
            jobs.append((f, (name, run, run_idx0 + ri, s, sg, spec, sizes, fm)))
    if jobs:
        with ProcessPoolExecutor(workers) as ex:
            futs = {ex.submit(task_segment, a): f for f, a in jobs}
            for fu in as_completed(futs):
                res, fit = fu.result()
                jdump(dict(res, fit=fit), futs[fu])
                print(f"  {name} {res['run']} {res['seg']}: {res.get('sec', '?')} s"
                      + (f" ERROR {res['error'][-200:]}" if "error" in res else ""), flush=True)
    rows = []
    for f in sorted(rdir.glob("*_*.json")):
        r = json.loads(f.read_text())
        rows += r.get("rows", [])
    return pd.DataFrame(rows), S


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


def study_cell(test, n_events, size, P, units):
    """Synthetic N cell of a segment for one test, as s1_power.plan_cells maps the planning sizes (A2): T1, T3, T4 by
    events at the run's Mc; T2 by mainshocks, the cell whose median mainshock count is nearest below (the smallest
    cell when the segment has fewer mainshocks than every cell)."""
    if test != "T2":
        return P._cell(n_events)
    c = [N for N in P.N_CELLS if np.isfinite(units["T2"][N]) and units["T2"][N] <= size]
    return max(c, key=lambda x: units["T2"][x]) if c else P.N_CELLS[0]


def study_calibrate(p, test, n_events, size, d, am, P, units=None):
    """12.4: when a test's false-positive rate was too high under a null scenario at a planning size, its p at that
    size is replaced by its rank among that scenario's replicate p-values (largest over flagged scenarios)."""
    if d is None or not am.get("calibrated"):
        return p, ""
    units = units or P.unit_medians(d)
    cell = study_cell(test, n_events, size, P, units)
    best, lab = p, ""
    for T, scen, var, N in am["calibrated"]:
        if T != test or int(N) != cell:
            continue
        ref = d[(d.scen == scen) & (d.variant == var) & (d.N == int(N)) & d[f"{T}_ok"]][f"{T}_p"].values
        if len(ref) >= 30:
            pc = (1 + np.sum(ref <= p + 1e-12)) / (len(ref) + 1)
            if pc > best:
                best, lab = float(pc), f"study-calibrated ({scen} {var} N={N})"
    return best, lab


def calibration_check(prim, S_by_run, out, sizes, workers, spec, name="primary"):
    """RULES 4.6 for every testable segment of the runs of one setting (the primary analysis or a control: section 11,
    each control reruns the full pipeline, so its p-values are calibrated by its own check, never the primary's)."""
    cdir = Path(out) / "calibration" if name == "primary" else Path(out) / "calibration_controls" / name
    cdir.mkdir(parents=True, exist_ok=True)
    fits = {}
    for f in (Path(out) / "runs" / name).glob("*.json"):
        r = json.loads(f.read_text())
        if r.get("fit"):
            fits[(r["run"], r["seg"])] = r["fit"]["st"]
    jobs = []
    for run, segs in S_by_run.items():
        for s, sg in segs:
            if (run, s) not in fits or not prim[(prim.run == run) & (prim.seg == s)].testable.astype(bool).any():
                continue
            st = fits[(run, s)]
            for k in range(sizes["N_CALIB"]):
                f = cdir / f"{run}_{s}_{k:03d}.json"
                if not f.exists():
                    jobs.append((f, (s, sg, st, k, seed_of(7, s, 0, k), sizes, spec)))
    if jobs:
        with ProcessPoolExecutor(workers) as ex:
            futs = {ex.submit(task_calib, a): f for f, a in jobs}
            for fu in as_completed(futs):
                jdump(fu.result(), futs[fu])
    rows = []
    for f in cdir.glob("*.json"):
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
            q.append(P.q95_ref(d_syn, r.test, r["size"], r.sigma_loc_med, units))
        else:
            lab.append("")
            q.append(np.nan)
    prim["study_calibrated"] = lab
    prim["q95_ref"] = q
    prim["role"] = prim.seg.map(C.role)          # hot = hot evidence; AX, MSH = known (s1_common.role)
    d = D.segment_calls(prim)
    seg_primary = tuple(T for T in D.TESTS if choice[T] == "segment")
    same = {}
    for T in seg_primary:       # sign of Delta in the uniform run (10.1 SEPARATES)
        u = R[(R.run == "uniform") & (R.test == T)].copy()
        if len(u):
            u["role"] = np.where(u.seg.isin(C.HOT_EVIDENCE), "hot", u.seg.map(C.role))
            du = D.segment_calls(u.assign(q95_ref=np.nan))
            Gu = D.group_calls(du)
            gp = D.group_calls(d)
            a = Gu[Gu.test == T].delta.iloc[0]
            b = gp[gp.test == T].delta.iloc[0]
            same[T] = bool(np.isfinite(a) and np.isfinite(b) and np.sign(a) == np.sign(b))
    G = D.group_calls(d, same_sign_uniform=same, segment_primary=seg_primary)
    # known answer (9.4): AX in the segment run, T1, within the known family
    ax = R[(R.run == "segment") & (R.test == "T1") & R.seg.isin(C.KNOWN)].copy()
    known_ok = False
    if len(ax):
        ax["role"] = "known"
        ax["testable"] = ax.testable.fillna(False).astype(bool)
        dk = D.segment_calls(ax.assign(q95_ref=np.nan))
        a = dk[dk.seg == "AX"]
        known_ok = bool(len(a) and (a.call == "DRIVEN").iloc[0])
    res = D.overall(G, d, known_ok=known_ok, descriptive=tuple(am.get("descriptive", ())),
                    dependent=tuple(am.get("dependent", ())))
    res.update(D.falsified(G, d))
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


# ------------------------------------------------------------------ main
def main():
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
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta_f = out / "run_meta.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
    gs = git_state()
    if gs["dirty"]:
        raise SystemExit(f"refusing to run: uncommitted changes in {HERE}:\n{gs['dirty']}")
    m = C.md5(a.catalog)
    if m != a.md5:
        raise SystemExit(f"refusing to run: catalog md5 {m} != {a.md5}")
    sizes = dict(B1=TS.B1_MAX, B2=TS.B2, N_REFIT2=TS.N_REFIT2, N_CALIB=N_CALIB, B_CALIB=B_CALIB)
    if a.dry_run:
        sizes = dict(B1=50, B2=50, N_REFIT2=10, N_CALIB=10, B_CALIB=20)
    meta.update(catalog=a.catalog, md5=m, git=gs, rules_md5=C.md5(HERE / "RULES_catalog_tests.md"),
                tests_md5=C.md5(HERE / "s1_tests.py"), sizes=sizes, dry_run=a.dry_run,
                note="DRY RUN on a fake catalog: not a result" if a.dry_run else "")
    meta.setdefault("started", now())
    jdump(meta, meta_f)
    print(f"[{now()}] S1 runner, catalog {a.catalog} md5 {m}, commit {gs['sha'][:8]}"
          + (" DRY RUN" if a.dry_run else ""), flush=True)

    # 1-3: known answer, inventory, epochs
    if "known_answer_etas" not in meta:
        ka = known_answer_etas()
        meta["known_answer_etas"] = ka
        jdump(meta, meta_f)
        print(f"[{now()}] ETAS known answer: {ka['ok']} {ka['fit']}", flush=True)
        if not ka["ok"]:
            raise SystemExit("ETAS known-answer recovery failed: see run_meta.json")
    inv = out / "inventory"
    if not (inv / "epochs.csv").exists():
        subprocess.run([sys.executable, str(HERE / "s1_epochs.py"), "--catalog", a.catalog, "--out", str(inv)],
                       check=True)
    E0 = C.load_events(a.catalog)
    meta["n_E0_withM"] = int(len(E0))
    if not a.dry_run and m == C.md5(a.v61) and len(E0) != E0_V61:
        raise SystemExit(f"E0 on v6.1 has {len(E0)} events, inventory {E0_V61}")
    jdump(meta, meta_f)
    d_syn, am, P = load_study(a.syn)
    meta["study"] = dict(path=a.syn, replicates=0 if d_syn is None else int(len(d_syn)), amendments=am)
    if d_syn is None:
        meta["study"]["note"] = "no synthetic study: q95_ref NaN, so no segment can be CASCADE-CONSISTENT"

    # 4: primary runs
    R, S = run_setting("primary", {}, a.catalog, out, sizes, a.workers, a.families, 0)
    R.to_csv(out / "segments_primary.csv", index=False)
    S.mct.to_csv(out / "mc_table.csv", index=False)
    if a.stage == "primary":
        return
    choice = primary_choice(R)
    # 5: calibration check on the primary runs
    S_by_run = {run: S.segments(run) for run in set(choice.values()) | {"segment"}}
    cal = calibration_check(R[R.run.isin(list(S_by_run))], S_by_run, out, sizes, a.workers, {})
    cal.to_csv(out / "calibration_pvalues.csv", index=False)
    Rc = apply_calibration(R, cal)
    Rc.to_csv(out / "segments_primary_calibrated.csv", index=False)
    if a.stage == "calib":
        return
    # 6: decision on the primary analysis
    d, G, res, ext = verdict_of(Rc, d_syn, am, P)
    d.to_csv(out / "primary_segment_calls.csv", index=False)
    G.to_csv(out / "primary_group_calls.csv", index=False)
    contrasts(d).to_csv(out / "primary_contrasts.csv", index=False)
    og = d[d.role == "outgroup"]
    exp_cc_t1 = bool(len(og[(og.seg == "EXP") & (og.test == "T1") & (og.call == "CASCADE-CONSISTENT")]))
    meta.update(primary=dict(res, **ext), finished_primary=now())
    jdump(meta, meta_f)
    print(f"[{now()}] primary verdict: {res['verdict']} (H-driven {res['h_driven']}, H-cascade {res['h_cascade']})",
          flush=True)
    if a.stage == "decide":
        return

    # 7: controls
    names = list(CONTROLS) if a.controls == "all" else a.controls.split(",")
    rows = []
    Gk8 = None
    for i, nm in enumerate(names):
        spec = dict(CONTROLS[nm])
        cat = a.v61 if spec.get("catalog") == "v61" else a.catalog
        if spec.get("catalog") == "v61" and a.dry_run:      # a dry run never reads a real catalog
            rows.append(dict(control=nm, verdict="SKIPPED IN DRY RUN (real catalog)", differs=False, skipped=True))
            continue
        if spec.get("catalog") == "v61" and C.md5(a.v61) == m:
            rows.append(dict(control=nm, verdict="SAME CATALOG (v6.1 is the primary)", differs=False, skipped=True))
            continue
        Rk, Sk = run_setting(nm, spec, cat, out, sizes, a.workers, a.families, 10 + 2 * i)
        # the control's own calibration check (4.6), as for the primary analysis
        Sk_by_run = {run: Sk.segments(run) for run in set(primary_choice(Rk).values()) | {"segment"}}
        calk = calibration_check(Rk[Rk.run.isin(list(Sk_by_run))], Sk_by_run, out, sizes, a.workers, spec, nm)
        Rk = apply_calibration(Rk, calk)
        Rk.to_csv(out / "runs" / nm / "segments_calibrated.csv", index=False)
        rk = verdict_of(Rk, d_syn, am, P)
        dk, Gk, resk = rk[0], rk[1], rk[2]
        if nm == "K8_largest_out":
            Gk8 = Gk
        nt = sorted(set(not_testable_tests(Gk)) - set(not_testable_tests(G)))
        rows.append(dict(control=nm, verdict=resk["verdict"], h_driven=resk.get("h_driven"),
                         h_cascade=resk.get("h_cascade"), differs=resk["verdict"] != res["verdict"],
                         newly_not_testable=";".join(nt), skipped=False))
        print(f"[{now()}] control {nm}: {resk['verdict']}", flush=True)
    K = pd.DataFrame(rows)
    K.to_csv(out / "controls_verdicts.csv", index=False)
    # K8 co-primary for H-cascade (9.2), FRAGILE (10.4), permitted claim (10.5)
    if Gk8 is not None:
        res2 = D.overall(G, d, known_ok=res["known_answer_AX_T1"], G_k8=Gk8,
                         descriptive=tuple(am.get("descriptive", ())), dependent=tuple(am.get("dependent", ())))
        res2.update(D.falsified(G, d))
        res.update(verdict_with_k8=res2["verdict"], h_cascade_with_k8=res2["h_cascade"])
        res.update({k: res2[k] for k in ("verdict", "h_driven", "h_cascade")})
    run_k = K[~K.skipped.astype(bool)] if len(K) else K
    mand = run_k[run_k.control.isin(MANDATORY)]
    other = run_k[~run_k.control.isin(MANDATORY) & (run_k.newly_not_testable == "")]
    fragile = bool(mand.differs.any() or (len(other) and other.differs.mean() > 0.2))
    pair = D.transform_pair(d)
    claim = D.permitted_claim(res, fragile, pair, exp_cc_t1)
    meta.update(final=dict(res, fragile=fragile, changing_controls=list(run_k[run_k.differs].control),
                           left_out_not_testable=list(run_k[run_k.newly_not_testable != ""].control),
                           transform_pair=pair, exp_cascade_consistent_t1=exp_cc_t1, claim=claim),
                finished=now())
    jdump(meta, meta_f)
    print(f"[{now()}] final: {res['verdict']}{' FRAGILE' if fragile else ''}; claim: {claim}", flush=True)


if __name__ == "__main__":
    main()
