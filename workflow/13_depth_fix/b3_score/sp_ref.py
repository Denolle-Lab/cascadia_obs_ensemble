"""SP (depth-fix, RULES_SP with DEV-SP-001): the near-OBS S-P reference at Blanco against Lange 2026 below sea level,
with per-OBS S delays removed and crustal Vp/Vs changed.

DRAFT/TEST RUN: the region config cascadia.yaml is not signed off (signed_off: null); nothing computed here is a
product. PRIVATE: the S-P times are differences of v6.3 picks (a collaborator's unpublished work); per-event output
goes to the private folder only, the run folder gets aggregates. Code only: no path, pick or count is written in this
file; every path is an argument. No relocation, no new pick, no catalog change.

Exact layered times: va04_sp_exact.py (sha256-checked by s2_sp_depths.load_va04, not edited); its first_arrival,
tsp_curve and roots are called with modified tops/vp/vs arrays. The independent exact time is
s2_sp_depths.indep_first (S2 code imported unchanged). Bootstrap: s3_score.boot_median (imported unchanged); seeds and
resample count from s1_measures (imported unchanged, sha256-checked).

Sub-commands, in the registered order (RULES_SP sections 3-6):
  curves   forward check of va04 against indep_first on every column used (Kuna, Ren, Kuna with crustal Vp/Vs r);
           then the first-arrival P and S curves of every event of the set on 0-30 km below the OBS (0.01 km), private.
  score --stage a0       the sanity check only (A0 against the S3 judge row); exit 2 if it fails.
  score --stage nodelay  A0, A2(r), the premise item and the top-layer over-correction.
  score --stage all      every arm (A1, A3(r), R1, R2 need the literature tables), measures, words, per-OBS medians,
                         the digitising cross-check, counts.

Usage:
  python -I sp_ref.py curves <run SP dir> <private dir> --va04 F --code-dir D --sp F [--nproc 4]
  python -I sp_ref.py score <run SP dir> <private dir> --stage S --rules F --va04 F --code-dir D --measures F --sp F
         --matched F --s3-judges F [--delays F --fig10 F --terms F]
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

RULES_SP_SHA = "7c84ce0d51507f55cb9aff29dafe0ca85cb3e362eac5a6a5759af99876d08fd3"  # with DEV-SP-001; checked before any measure
R_VALUES = (2.0, 2.25, 2.5)  # RULES_SP section 3 (D-B192 range)
CRUST_TOPS = (1.5, 3.3)      # the two Kuna crustal layers (1.5-7.0 km below the OBS)
MANTLE_TOP = 7.0
LANGE_FLOOR_KM = 3.0         # DEV-S3-001: Lange filed depth at the authors' grid top
WORD_MIN_EVENTS, WORD_MIN_OBS = 20, 5
CLOSE_KM = 1.0
FIG10_MAX_D_KM, FIG10_MIN_Z_KM = 4.0, 5.0   # Lange Fig. 10 selection (DEV-SP-001 item 9)
HDR = ("# DRAFT/TEST RUN: region config not signed off (signed_off: null). Agreement with a reference, not an accepted "
       "depth. Intervals only (no p-values, D-B187). RULES_SP with DEV-SP-001.\n")
AP16 = ("A1 and A3 use Lange's delays, and the Kuna column is v6.3's Blanco top (AP-16). Agreement after a change shows "
        "the two judges can be reconciled; it does not make S-P a judge that is independent of Lange or of v6.3.")

S2 = S3 = M = VA = None


def sha(path, n=64):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]


def load_code(a):
    global S2, S3, M, VA
    sys.path.insert(0, a.code_dir)
    import s2_sp_depths as _s2
    import s3_score as _s3
    S2, S3 = _s2, _s3
    S2.VA04 = Path(a.va04)
    VA = S2.load_va04()                       # stops if va04's sha256 differs
    if getattr(a, "measures", None):
        M = S3.load_measures(a.measures)      # stops if s1_measures' sha256 differs
        assert M.SEEDS == (20261211, 20261212, 20261213) and M.N_BOOT == 2000


def write(path, df, extra=""):
    with open(path, "w") as fh:
        fh.write(HDR + extra)
        df.to_csv(fh, index=False, float_format="%.4f")


# ---------------------------------------------------------------- columns
def columns(va):
    """name -> (tops, vp, vs). Kuna and Ren from va04.layers; Kuna r: crustal layers get Vs = Vp / r."""
    out = {}
    for c in ("kuna", "ren"):
        t, p, s = va.layers(c)
        out[c] = (np.asarray(t, float), np.asarray(p, float), np.asarray(s, float))
    t, p, s = out["kuna"]
    crust = np.flatnonzero((t >= CRUST_TOPS[0] - 1e-6) & (t < MANTLE_TOP - 1e-6))
    assert len(crust) == 2 and np.allclose(t[crust], CRUST_TOPS) and np.isclose(t[crust[-1] + 1], MANTLE_TOP), t
    for r in R_VALUES:
        s2 = s.copy()
        s2[crust] = p[crust] / r
        out[f"kuna_r{r:.2f}"] = (t, p, s2)
    return out


S_COLS = ("kuna", "kuna_r2.00", "kuna_r2.25", "kuna_r2.50", "ren")
P_OF = {"kuna": "kuna", "kuna_r2.00": "kuna", "kuna_r2.25": "kuna", "kuna_r2.50": "kuna", "ren": "ren"}


def forward_check(va, cols, out_csv):
    """S2 section 0 logic (s2_sp_depths.forward_check) on every column used, the new ones included."""
    rows = []
    for col, (tops, vp, vs) in cols.items():
        va.selftest(tops, vp)
        va.selftest(tops, vs)
        tl, pl, sl = list(map(float, tops)), list(map(float, vp)), list(map(float, vs))
        for h in (0.8, 2.2, 5.5, 12.0, 26.0):
            if np.any(np.abs(tops - h) < 0.05):
                raise SystemExit(f"check depth {h} on an interface of {col}")
            for d in (0.5, 3.0, 4.9):
                tp_a, ts_a = va.first_arrival(tops, vp, h, d), va.first_arrival(tops, vs, h, d)
                tp_b, ts_b = S2.indep_first(tl, pl, h, d), S2.indep_first(tl, sl, h, d)
                rows.append(dict(column=col, h_km_below_obs=h, d_km=d, tP_va04=tp_a, tP_indep=tp_b, tS_va04=ts_a,
                                 tS_indep=ts_b, dSP_ms=1000 * ((ts_a - tp_a) - (ts_b - tp_b)),
                                 max_abs_dt_ms=1000 * max(abs(tp_a - tp_b), abs(ts_a - ts_b))))
    f = pd.DataFrame(rows)
    f["pass_1ms"] = f.max_abs_dt_ms < 1.0
    write(out_csv, f)
    return f


# ---------------------------------------------------------------- curves (private)
_W = {}


def _init(va04, code_dir):
    sys.path.insert(0, code_dir)
    import s2_sp_depths as s2
    s2.VA04 = Path(va04)
    _W["va"] = s2.load_va04()
    _W["cols"] = columns(_W["va"])
    _W["hs"] = np.round(np.arange(0.0, s2.H_MAX + s2.H_STEP / 2, s2.H_STEP), 3)


def _curves(d):
    va, cols, hs = _W["va"], _W["cols"], _W["hs"]
    out = {}
    for c in ("kuna", "ren"):
        t, p, _ = cols[c]
        out[f"P_{c}"] = np.array([va.first_arrival(t, p, h, d) for h in hs])
    for c in S_COLS:
        t, _, s = cols[c]
        out[f"S_{c}"] = np.array([va.first_arrival(t, s, h, d) for h in hs])
    return out


def event_set(sp_csv):
    sp = pd.read_csv(sp_csv, dtype={"kuna_roots_km_below_obs": str, "ren_roots_km_below_obs": str})
    E = sp[sp.has_lange.astype(bool)].reset_index(drop=True)
    return sp, E


def cmd_curves(a):
    load_code(a)
    run, prv = Path(a.run_sp), Path(a.private)
    (run / "results").mkdir(parents=True, exist_ok=True)
    prv.mkdir(parents=True, exist_ok=True)
    cols = columns(VA)
    fc = forward_check(VA, cols, run / "results" / "sp_forward_check.csv")
    print(f"forward check: {int(fc.pass_1ms.sum())} of {len(fc)} within 1 ms; max {fc.max_abs_dt_ms.max():.6f} ms",
          flush=True)
    if not fc.pass_1ms.all():
        raise SystemExit("va04 forward check failed on a column: stop")
    sp, E = event_set(a.sp)
    hs = np.round(np.arange(0.0, S2.H_MAX + S2.H_STEP / 2, S2.H_STEP), 3)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.nproc, initializer=_init, initargs=(a.va04, a.code_dir)) as ex:
        res = list(ex.map(_curves, E.d_v63_km.astype(float).values, chunksize=2))
    arr = {k: np.vstack([r[k] for r in res]) for k in res[0]}
    # identity with va04.tsp_curve on the first event of each column family (tsp_curve = S - P of first_arrival)
    for c in ("kuna", "ren"):
        t, p, s = cols[c]
        f = VA.tsp_curve(t, p, s, float(E.d_v63_km.iloc[0]), hs)
        dmax = float(np.abs(f - (arr[f"S_{c}"][0] - arr[f"P_{c}"][0])).max())
        print(f"tsp_curve identity ({c}, first event): max |diff| {dmax:.3e} s", flush=True)
        if dmax != 0.0:
            raise SystemExit("curves differ from va04.tsp_curve: stop")
    np.savez(prv / "sp_curves_PRIVATE.npz", ID=E.ID.values, d=E.d_v63_km.values, hs=hs, **arr)
    print(f"curves: {len(E)} events x {len(arr)} arrays in {time.time() - t0:.0f} s wall; "
          f"rows without a Lange match not inverted: {int((~sp.has_lange.astype(bool)).sum())}", flush=True)


# ---------------------------------------------------------------- arms
def obs_key(s):
    return str(s).split(".")[0].strip().upper()


def read_delays(path):
    """Literature table: per OBS d_S - d_P (s) and its reading uncertainty (DEV-SP-001 item 5)."""
    D = pd.read_csv(path, comment="#")
    stc = next(c for c in D.columns if c.lower() in ("sta", "station", "obs", "station_code", "code"))
    D["key"] = D[stc].map(obs_key)
    D = D[D.dS_minus_dP_s.notna()]
    uc = [c for c in D.columns if c.lower().startswith(("unc_dsmp", "u_ds_minus_dp", "unc_ds_minus_dp", "ds_minus_dp_unc",
                                                        "ds_minus_dp_err", "ds_minus_dp_sigma", "sigma_ds_minus_dp",
                                                        "err_ds_minus_dp", "ds_minus_dp_s_unc", "ds_minus_dp_s_err"))]
    if uc:
        D["u"] = D[uc[0]].astype(float)
        D["u_source"] = uc[0]
    else:
        us = [c for c in D.columns if c.lower() in ("u_ds_s", "ds_unc_s", "ds_err_s", "u_ds", "ds_unc")]
        up = [c for c in D.columns if c.lower() in ("u_dp_s", "dp_unc_s", "dp_err_s", "u_dp", "dp_unc")]
        if not (us and up):
            raise SystemExit(f"no uncertainty column for d_S - d_P in {path}: columns {list(D.columns)}")
        D["u"] = np.sqrt(D[us[0]].astype(float) ** 2 + D[up[0]].astype(float) ** 2)
        D["u_source"] = f"sqrt({us[0]}^2 + {up[0]}^2)"
    return D.set_index("key")


def read_fig10(path):
    """Literature table: per OBS Fig. 10 ordinate F = (ts - tp)/tp (DEV-SP-001 item 1). vp/vs given -> F = vp/vs - 1."""
    D = pd.read_csv(path, comment="#")
    stc = next(c for c in D.columns if c.lower() in ("sta", "station", "obs", "station_code", "code"))
    D["key"] = D[stc].map(obs_key)
    fc = [c for c in D.columns if c.lower() in ("q_median", "ts_minus_tp_over_tp", "tsmtp_over_tp", "f", "ratio",
                                                "q_minus_1", "ts_tp_over_tp", "fig10_ratio", "tstp_over_tp")]
    if fc and fc[0] == "q_median":   # the table's header defines q = (ts - tp)/tp = vp/vs - 1 (Fig. 10 ordinate)
        hdr = open(path).readline()
        assert "q=(ts-tp)/tp" in hdr.replace(" ", ""), hdr
        if "vpvs_median" in D.columns:
            assert np.allclose(D.vpvs_median.dropna(), 1.0 + D.q_median[D.vpvs_median.notna()], atol=2e-3)
    vc = [c for c in D.columns if c.lower() in ("vpvs", "vp_vs", "q")]
    if fc:
        D["F"] = D[fc[0]].astype(float)
        D["F_source"] = fc[0]
    elif vc:
        D["F"] = D[vc[0]].astype(float) - 1.0
        D["F_source"] = f"{vc[0]} - 1"
    else:
        raise SystemExit(f"no Fig. 10 ratio column in {path}: columns {list(D.columns)}")
    return D[D.F.notna()].set_index("key")


def arm_table(E, C, cols, delays=None, fig10=None):
    """Per event, per arm: n roots, roots, depth bsl if unambiguous. Arms needing a literature table are skipped
    when it is missing. Returns dict arm -> DataFrame (index = event order)."""
    hs = C["hs"]
    key = E.obs.map(obs_key)
    raw = E.tSP_s.values.astype(float)
    arms = {"A0": ("kuna", raw, "Kuna as S3", "raw", "baseline")}
    for r in R_VALUES:
        arms[f"A2({r:g})"] = (f"kuna_r{r:.2f}", raw, f"Kuna, crustal Vp/Vs {r:g}", "raw", "verdict")
    if delays is not None:
        dd = key.map(delays.dS_minus_dP_s).astype(float).values
        uu = key.map(delays.u).astype(float).values
        arms["A1"] = ("kuna", raw - dd, "Kuna as S3", "delay removed", "verdict")
        arms["A1+u"] = ("kuna", raw - (dd + uu), "Kuna as S3", "delay + reading uncertainty removed", "reported")
        arms["A1-u"] = ("kuna", raw - (dd - uu), "Kuna as S3", "delay - reading uncertainty removed", "reported")
        for r in R_VALUES:
            arms[f"A3({r:g})"] = (f"kuna_r{r:.2f}", raw - dd, f"Kuna, crustal Vp/Vs {r:g}", "delay removed", "verdict")
        arms["R1"] = ("ren", raw - dd, "Ren (Lange's own column)", "delay removed", "reported")
    if fig10 is not None:
        F = key.map(fig10.F).astype(float).values
        with np.errstate(divide="ignore", invalid="ignore"):
            tp = np.where(F > 0, raw / F, np.nan)
        arms["R2"] = ("P:kuna", tp, "Kuna P column only", "tP = tSP / F (Fig. 10)", "reported")
    out = {}
    for name, (col, target, coldesc, tdesc, role) in arms.items():
        if col.startswith("P:"):
            curve = C["P_kuna"]
        else:
            curve = C[f"S_{col}"] - C[f"P_{P_OF[col]}"]
        nr, rs, z, fmin, fmax = [], [], [], [], []
        for i in range(len(E)):
            f = curve[i]
            fmin.append(float(f.min()))
            fmax.append(float(f.max()))
            if not np.isfinite(target[i]):
                nr.append(-1)
                rs.append("")
                z.append(np.nan)
                continue
            rt = VA.roots(hs, f, target[i])
            nr.append(len(rt))
            rs.append(";".join(f"{x:.3f}" for x in rt))
            z.append(rt[0] + E.sta_depth_km_bsl.iloc[i] if len(rt) == 1 else np.nan)
        out[name] = pd.DataFrame(dict(n_roots=nr, roots=rs, z_bsl=z, target_s=target, curve_min_s=fmin,
                                      curve_max_s=fmax)).assign(column=coldesc, time=tdesc, role=role)
    return out


# ---------------------------------------------------------------- measures
def summary(g, obs, ez, seeds):
    g = np.asarray(g, float)
    obs = np.asarray(obs).astype(str)
    r = dict(n_events=len(g), n_obs=int(len(set(obs))))
    if len(g) == 0:
        return r
    r.update(median_g_km=float(np.median(g)), mad_g_km=S3.mad(g),
             share_within=float(np.mean(np.abs(g) <= np.maximum(CLOSE_KM, np.asarray(ez, float)))))
    if len(g) >= 2 and len(set(obs)) >= 2:
        bm = [S3.boot_median(g, obs, s, M.N_BOOT) for s in seeds]
        for k, b in zip(("s1", "s2", "s3"), bm):
            r[f"lo_{k}"], r[f"hi_{k}"] = b[1], b[2]
        r["lo_min"], r["hi_max"] = min(b[1] for b in bm), max(b[2] for b in bm)
    return r


def word_of(med, ints, med_a0, n, nobs):
    """RULES_SP section 5 in order; interval conditions hold only when they hold for every seed (DEV-SP-001 item 2)."""
    if n < WORD_MIN_EVENTS or nobs < WORD_MIN_OBS:
        return "not computable"
    if all(lo <= 0.0 <= hi for lo, hi in ints) and abs(med) <= CLOSE_KM:
        return "closes"
    if all(lo > 0.0 for lo, _ in ints) and med > CLOSE_KM:
        return "overshoots"
    if abs(med) <= 0.5 * abs(med_a0):
        return "narrows"
    return "does not close"


def cmd_score(a):
    load_code(a)
    h = sha(a.rules)
    if h != RULES_SP_SHA:
        raise SystemExit(f"RULES_SP sha256 {h} differs from {RULES_SP_SHA}: stop")
    run, prv = Path(a.run_sp), Path(a.private)
    res = run / "results"
    res.mkdir(parents=True, exist_ok=True)
    cols = columns(VA)
    C = dict(np.load(prv / "sp_curves_PRIVATE.npz", allow_pickle=True))
    sp, E = event_set(a.sp)
    assert (C["ID"] == E.ID.values).all() and np.allclose(C["d"], E.d_v63_km.values, rtol=0, atol=0)
    m = pd.read_csv(a.matched, low_memory=False).set_index("ID").loc[E.ID]
    assert np.allclose(m.lange_z_pub.values, m.lange_z_bsl_reading.values)
    E = E.assign(zL_bsl=m.lange_z_pub.values,
                 zL_bsf=m.lange_z_pub.values - np.minimum(m.lange_surf_merged_km.values, 0.0),
                 L_ez=m.lange_ez.values, L_floor=np.isclose(m.lange_z_pub.values, LANGE_FLOOR_KM, rtol=0, atol=1e-6),
                 v_lat=m.v63_lat.values, v_lon=m.v63_lon.values, L_lat=m.lange_lat.values, L_lon=m.lange_lon.values)
    assert E.zL_bsl.notna().all()
    delays = read_delays(a.delays) if (a.stage == "all" and a.delays) else None
    fig10 = read_fig10(a.fig10) if (a.stage == "all" and a.fig10) else None
    A = arm_table(E, C, cols, delays, fig10)
    seeds = M.SEEDS

    # ---------------- sanity check (A0 against the S3 judge row), always first
    J = pd.read_csv(a.s3_judges, comment="#")
    jr = J[(J.judge_pair == "Lange - S-P (kuna column, unambiguous)") & (J.lange_reading == "Lange bsl")].iloc[0]
    a0 = A["A0"]
    u0 = a0.n_roots.values == 1
    g0 = (E.zL_bsl.values - a0.z_bsl.values)[u0]
    same_roots = int((a0.roots.values == E.kuna_roots_km_below_obs.fillna("").astype(str).values).sum())
    ok = bool(u0.sum() == int(jr.n) and abs(np.median(g0) - float(jr.median_km)) <= 0.01)
    san = pd.DataFrame([dict(check="A0 reproduces the S3 judge row 'Lange - S-P (kuna column, unambiguous)', Lange bsl",
                             s3_n=int(jr.n), a0_n=int(u0.sum()), s3_median_km=float(jr.median_km),
                             a0_median_km=float(np.median(g0)), abs_diff_km=abs(float(np.median(g0)) - float(jr.median_km)),
                             tolerance_km=0.01, a0_roots_identical_to_s3=same_roots, events_inverted=len(E),
                             result="pass" if ok else "fail")])
    write(res / "sp_sanity.csv", san)
    print(san.T.to_string(), flush=True)
    if not ok:
        raise SystemExit(2)
    if a.stage == "a0":
        return

    # ---------------- per-event private table
    P = E[["ID", "obs", "d_v63_km", "tSP_s", "sta_depth_km_bsl", "zL_bsl", "zL_bsf", "L_ez", "L_floor", "v_lat", "v_lon",
           "L_lat", "L_lon"]].copy()
    for k, D in A.items():
        P[f"{k}_n_roots"] = D.n_roots.values
        P[f"{k}_roots"] = D.roots.values
        P[f"{k}_z_bsl"] = D.z_bsl.values
        P[f"{k}_target_s"] = D.target_s.values
        P[f"{k}_g_bsl"] = E.zL_bsl.values - D.z_bsl.values
    P.to_csv(prv / f"sp_events_{a.stage}_PRIVATE.csv", index=False)

    # ---------------- measures
    word_arms = [k for k in A if A[k].role.iloc[0] == "verdict"]
    eight = ["A0", "A1"] + [f"A2({r:g})" for r in R_VALUES] + [f"A3({r:g})" for r in R_VALUES]
    have8 = all(k in A for k in eight)
    common = np.all([A[k].n_roots.values == 1 for k in eight], axis=0) if have8 else None
    rows, perobs = [], []
    med_a0 = float(np.median(g0))
    for k, D in A.items():
        u = D.n_roots.values == 1
        base = dict(arm=k, role=D.role.iloc[0], column=D.column.iloc[0], time=D.time.iloc[0])
        variants = [("verdict set (own unambiguous, floor pairs in)", "bsl", u),
                    ("without Lange floor pairs (3.0 km)", "bsl", u & ~E.L_floor.values),
                    ("bsf reading (no word)", "bsf", u)]
        if have8 and k in eight:     # the common set is defined over the 8 arms only
            variants.append(("events unambiguous in the 8 arms A0-A3(2.5)", "bsl", common))
        for vname, rd, sel in variants:
            zL = E.zL_bsl.values if rd == "bsl" else E.zL_bsf.values
            g = (zL - D.z_bsl.values)[sel]
            r = dict(base, variant=vname, lange_reading=rd, **summary(g, E.obs.values[sel], E.L_ez.values[sel], seeds))
            if vname.startswith("verdict") and D.role.iloc[0] == "verdict" and "lo_s1" in r:
                ints = [(r[f"lo_{s}"], r[f"hi_{s}"]) for s in ("s1", "s2", "s3")]
                r["word"] = word_of(r["median_g_km"], ints, med_a0, r["n_events"], r["n_obs"])
                r["seed_words"] = "/".join(word_of(r["median_g_km"], [iv], med_a0, r["n_events"], r["n_obs"])
                                           for iv in ints)
            elif vname.startswith("verdict") and D.role.iloc[0] == "verdict":
                r["word"] = word_of(r.get("median_g_km", np.nan), [(np.nan, np.nan)], med_a0, r["n_events"], r["n_obs"])
            rows.append(r)
        g = (E.zL_bsl.values - D.z_bsl.values)
        for o in sorted(set(E.obs)):
            s = u & (E.obs.values == o)
            so = E.obs.values == o
            perobs.append(dict(arm=k, obs=o, n_events_in_set=int(so.sum()), n_unambiguous=int(s.sum()),
                               n_no_root=int((so & (D.n_roots.values == 0)).sum()),
                               n_ambiguous=int((so & (D.n_roots.values >= 2)).sum()),
                               median_raw_tSP_s=float(np.median(E.tSP_s.values[so])),
                               median_g_km=float(np.median(g[s])) if s.any() else np.nan,
                               median_z_sp_bsl=float(np.median(D.z_bsl.values[s])) if s.any() else np.nan,
                               median_zL_bsl=float(np.median(E.zL_bsl.values[s])) if s.any() else np.nan,
                               target_minus_raw_s=float(np.nanmedian(D.target_s.values[E.obs.values == o]
                                                                     - E.tSP_s.values[E.obs.values == o]))
                               if k != "R2" else np.nan))
    Ms = pd.DataFrame(rows)
    write(res / "sp_measures.csv", Ms)
    write(res / "sp_per_obs.csv", pd.DataFrame(perobs))
    Wd = Ms[Ms.variant.str.startswith("verdict")].copy()
    Wd["interval_km"] = [f"[{lo:+.2f}, {hi:+.2f}]" if np.isfinite(lo) else "" for lo, hi in
                         zip(Wd.get("lo_min", pd.Series(np.nan, index=Wd.index)),
                             Wd.get("hi_max", pd.Series(np.nan, index=Wd.index)))]
    Wd["word"] = Wd.get("word", pd.Series("", index=Wd.index)).fillna("")
    Wd.loc[Wd.arm == "A0", "word"] = "baseline (sanity check)"
    Wd.loc[Wd.role == "reported", "word"] = "reported (no word)"
    Wd["shares"] = AP16
    keep = ["arm", "role", "column", "time", "n_events", "n_obs", "median_g_km", "interval_km", "lo_min", "hi_max",
            "share_within", "word", "seed_words", "shares"]
    write(res / "sp_words.csv", Wd[[c for c in keep if c in Wd.columns]])

    # ---------------- counts
    cnt = [dict(item="S3 S-P rows (within 5 km of the nearest OBS with P and S)", n=len(sp)),
           dict(item="S-P rows without a frozen Lange match (not inverted)", n=int((~sp.has_lange.astype(bool)).sum())),
           dict(item="events inverted (S-P set with a Lange match)", n=len(E)),
           dict(item="OBS of the inverted events", n=int(E.obs.nunique())),
           dict(item="Lange floor pairs (3.0 km) among them", n=int(E.L_floor.sum()))]
    for k, D in A.items():
        n = D.n_roots.values
        cnt += [dict(item=f"{k}: no time (OBS without a literature value)", n=int((n == -1).sum()),
                     note=";".join(sorted(set(E.obs[n == -1])))),
                dict(item=f"{k}: 0 roots (time outside the 0-30 km curve)", n=int((n == 0).sum())),
                dict(item=f"{k}: 0 roots, time below the curve minimum (shorter than any source 0-30 km below the OBS "
                     "at that distance allows)", n=int(((n == 0) & (D.target_s.values < D.curve_min_s.values)).sum())),
                dict(item=f"{k}: 0 roots, time above the curve maximum", n=int(((n == 0) & (D.target_s.values
                                                                                         > D.curve_max_s.values)).sum())),
                dict(item=f"{k}: time <= 0 s (impossible; counted, not used)", n=int((D.target_s.values <= 0).sum())),
                dict(item=f"{k}: 1 root (unambiguous)", n=int((n == 1).sum())),
                dict(item=f"{k}: 2+ roots (ambiguous)", n=int((n >= 2).sum())),
                dict(item=f"{k}: OBS with unambiguous events", n=int(E.obs[n == 1].nunique()))]
    if have8:
        cnt.append(dict(item="events unambiguous in the 8 arms A0-A3(2.5)", n=int(common.sum()),
                        note=f"OBS {int(E.obs[common].nunique())}"))
    write(res / "sp_counts.csv", pd.DataFrame(cnt))

    # ---------------- premise: Kuna path average (ts - tp)/tp at the A0 depths; top-layer over-correction
    t, vp, vs = cols["kuna"]
    pr = []
    zb = a0.z_bsl.values
    for i in np.flatnonzero(u0):
        hroot = float(zb[i] - E.sta_depth_km_bsl.iloc[i])
        d = float(E.d_v63_km.iloc[i])
        tp = VA.first_arrival(t, vp, hroot, d)
        ts = VA.first_arrival(t, vs, hroot, d)
        pr.append(dict(obs=E.obs.iloc[i], F_kuna=(ts - tp) / tp, F_obs=E.tSP_s.iloc[i] / tp,
                       fig10_sel=bool(d < FIG10_MAX_D_KM and E.zL_bsl.iloc[i] > FIG10_MIN_Z_KM)))
    PR = pd.DataFrame(pr)
    prem = []
    for o, G in PR.groupby("obs"):
        r = dict(item="Kuna path average (ts - tp)/tp at the A0 depths", obs=o, n=len(G),
                 median=float(G.F_kuna.median()), q25=float(G.F_kuna.quantile(.25)), q75=float(G.F_kuna.quantile(.75)),
                 n_fig10_selection=int(G.fig10_sel.sum()),
                 median_fig10_selection=float(G.F_kuna[G.fig10_sel].median()) if G.fig10_sel.any() else np.nan,
                 max_abs_model_minus_obs=float(np.abs(G.F_kuna - G.F_obs).max()))
        if fig10 is not None and obs_key(o) in fig10.index:
            r["lange_fig10_F"] = float(fig10.loc[obs_key(o), "F"])
            for c in ("q_p25", "q_p75", "n_points", "q_median_red", "primary", "vpvs_median"):
                if c in fig10.columns:
                    r[f"lange_fig10_{c}"] = fig10.loc[obs_key(o), c]
        prem.append(r)
    tr, vpr, vsr = cols["ren"]
    hK, hR = float(t[1]), float(tr[1])
    assert np.isclose(hK, hR), (hK, hR)
    dS = hK / vs[0] - hR / vsr[0]
    dP = hK / vp[0] - hR / vpr[0]
    for lab, v, conv in (("vertical S time, Kuna top minus Ren top (s)", dS, 1.0 / vs[1] - 1.0 / vp[1]),
                         ("vertical P time, Kuna top minus Ren top (s)", dP, None),
                         ("vertical S-P time, Kuna top minus Ren top (s)", dS - dP, 1.0 / vs[1] - 1.0 / vp[1])):
        r = dict(item="top-layer over-correction: " + lab, obs="all", n=np.nan, median=v,
                 note=f"top layer {hK:g} km: Kuna Vp {vp[0]:g} Vs {vs[0]:g}; Ren Vp {vpr[0]:g} Vs {vsr[0]:g}")
        if conv is not None:
            r["depth_equivalent_km_in_kuna_layer2"] = v / conv
        prem.append(r)
    write(res / "sp_premise.csv", pd.DataFrame(prem))

    # ---------------- digitising cross-check (not an arm)
    if delays is not None and a.terms:
        T = pd.read_csv(a.terms)
        T = T[T.term_set.astype(bool)]
        T["key"] = T.sta.map(obs_key)
        ts_ = T[T.phase == "S"].set_index("key").term
        tp_ = T[T.phase == "P"].set_index("key").term
        used = sorted(set(E.obs[A["A1"].n_roots.values == 1].map(obs_key)))
        allo = sorted(set(E.obs.map(obs_key)))      # OBS outside 'used' are printed beside, outside the mean
        X = pd.DataFrame(index=pd.Index(allo, name="obs"))
        X["used_in_mean"] = X.index.isin(used)
        X["lange_dS_minus_dP_s"] = delays.dS_minus_dP_s.reindex(allo).values
        X["lange_u_s"] = delays.u.reindex(allo).values
        X["lange_reading_quality"] = (delays.reading_quality.reindex(allo).values if "reading_quality" in delays.columns
                                      else "")
        X["s3_term_S_minus_P_s"] = (ts_.reindex(allo) - tp_.reindex(allo)).values
        ok_ = X.used_in_mean & X.lange_dS_minus_dP_s.notna() & X.s3_term_S_minus_P_s.notna()
        X["lange_rel_s"] = X.lange_dS_minus_dP_s - X.lange_dS_minus_dP_s[ok_].mean()
        X["s3_rel_s"] = X.s3_term_S_minus_P_s - X.s3_term_S_minus_P_s[ok_].mean()
        X["rel_diff_s"] = X.lange_rel_s - X.s3_rel_s
        X = X.reset_index()
        X.loc[len(X)] = dict(obs="summary: OBS used in the mean / median abs rel_diff over them (s)",
                             lange_dS_minus_dP_s=float(ok_.sum()),
                             rel_diff_s=float(np.nanmedian(np.abs(X.rel_diff_s[ok_.values]))))
        write(res / "sp_terms_check.csv", X, extra="# Our S3 static terms (C-250-full, network 1-D model, term_set true), "
              "S minus P, against Lange's d_S - d_P; each relative to its mean over the OBS used. A digitising check, "
              "not an arm.\n")
    print(Wd[[c for c in keep if c in Wd.columns and c != "shares"]].to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curves")
    c.add_argument("run_sp")
    c.add_argument("private")
    for k in ("--va04", "--code-dir", "--sp"):
        c.add_argument(k, required=True)
    c.add_argument("--nproc", type=int, default=4)
    s = sub.add_parser("score")
    s.add_argument("run_sp")
    s.add_argument("private")
    s.add_argument("--stage", choices=("a0", "nodelay", "all"), required=True)
    for k in ("--rules", "--va04", "--code-dir", "--measures", "--sp", "--matched", "--s3-judges"):
        s.add_argument(k, required=True)
    for k in ("--delays", "--fig10", "--terms"):
        s.add_argument(k)
    a = ap.parse_args()
    t0 = time.process_time()
    if a.cmd == "curves":
        cmd_curves(a)
    else:
        cmd_score(a)
    print(f"main-process CPU {time.process_time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
