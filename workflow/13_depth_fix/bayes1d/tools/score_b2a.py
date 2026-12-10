"""B2a stage 1 scorer: RULES_b2a.md sections 5-9 on the 36 ladders written by tools/run_b2a.py.

  python tools/score_b2a.py --chains <dir of <arm>_r<r>_run<a|b>/> --data1 <r1 dataset.npz> --data2 ... --data3 ...
      --truth <truth.json> --levels <truth_levels.json> --profile <VB1-A profile_summary.csv> --out <run folder>
      [--pooled <dir for the 4-chain symlink folders>] [--nproc 6]

Per arm and realisation: tools/analyze.py on run a, run b and the 4 chains pooled; RULES_syn50 criteria 1-5 per run
recomputed from analyze's tables with the quantities held at the truth in a control arm reported as "held" (C1: the
column criterion 4 and the column quantities' R-hat/ESS; C2: the terms criterion 3 and the R-hat/ESS of terms and term
hyper-parameters); criterion 6 between runs a and b. Per chain: likelihood band (median of the 400 T = 1 draws within
the realisation's band), share of draws below and above the band, median depth drift, acceptance per move at T = 1 and
per level, swap rates. Prior predictive (100,000 i.i.d. draws) of the vertical S time 0-10 km below the station surface
and of depth below the local seafloor beside the posteriors; VB1-A's equal-fit profile beside the A0 posterior; the
prediction of the plan card element by element; the stage-2 entry rule.
Incomplete ladders (no .DONE) are "not readable": not in band, and their run is not analysed.
Writes <out>/tables/*.csv, <out>/tables/analyze/<name>/ (analyze.py outputs), <out>/figures/*.png, <out>/scores.json.
Private: synthetic on the geometry of an unpublished pick set; outputs stay in the private run folder.
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
from analyze import exact_vertical, vertical_time  # noqa: E402
from bayes1d.diagnostics import ess, rhat  # noqa: E402
from bayes1d.model import nodes_to_layers  # noqa: E402
from run_chains import DEFAULT_CFG, build, load  # noqa: E402

ARMS = ("A0", "C1", "C2")
REALS = (1, 2, 3)
RUNS = ("a", "b")
STARTS = ("truth", "random")
QS = (2.5, 25.0, 50.0, 75.0, 97.5)
COLUMN_Q = ("k",)
COLUMN_PREFIX = ("Vp_", "Vs_", "tvert_")
TERM_PREFIX = ("term_", "sigma_", "mu_")


def held_quantity(arm, q):
    if arm == "C1":
        return q in COLUMN_Q or q.startswith(COLUMN_PREFIX)
    if arm == "C2":
        return q.startswith(TERM_PREFIX)
    return False


def held_criteria(arm):
    return {"C1": ("r4_column",), "C2": ("r3_terms",)}.get(arm, ())


def run_analyze(args):
    run, data, truth, out, label, figs = args
    cmd = [sys.executable, str(HERE / "tools" / "analyze.py"), "--run", str(run), "--data", str(data), "--truth",
           str(truth), "--out", str(out), "--label", label] + (["--figs"] if figs else [])
    p = subprocess.run(cmd, capture_output=True, text=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "analyze.log").write_text(p.stdout + "\n" + p.stderr)
    return label, p.returncode


def criteria(arm, adir):
    """RULES_syn50 criteria 1-5 from analyze.py tables, held quantities excluded (RULES_b2a section 5)."""
    cv = pd.read_csv(adir / "convergence.csv")
    ev = pd.read_csv(adir / "events.csv")
    tm = pd.read_csv(adir / "terms.csv")
    der = pd.read_csv(adir / "derived.csv").set_index("quantity")
    col = pd.read_csv(adir / "column.csv")
    scored = cv[~cv.quantity.map(lambda q: held_quantity(arm, q))]
    n_gt = int((scored.rhat > 1.10).sum())
    n_nan = int(scored.rhat.isna().sum())
    rz = cv.set_index("quantity")
    ess_parts = {"depths": float(ev.z_ess.min())}
    if arm != "C2":
        ess_parts["terms"] = float(tm.ess.min())
    if arm != "C1":
        ess_parts["tvert"] = float(min(rz.loc["tvert_P_0_10", "ess"], rz.loc["tvert_S_0_10", "ess"]))
    r1 = bool(n_gt == 0 and n_nan == 0 and min(ess_parts.values()) >= 100)
    n_cov = int(ev.z_cov.sum())
    r2 = bool(ev.z_cov.mean() >= 0.90)
    if arm == "C2":
        r3 = "held"
    else:
        r3 = bool(tm["cov"].mean() >= 0.90 and tm.loc[tm.wedge, "cov"].all())
    sel = (col.depth_km_below_station_surface <= 12.0) & ~col.near_interface.astype(bool)
    if arm == "C1":
        r4 = "held"
    else:
        r4 = bool(der.loc[["tvert_P_0_10km_s", "tvert_S_0_10km_s"], "cov"].astype(bool).all()
                  and col.loc[sel, "vp_cov"].mean() >= 0.90 and col.loc[sel, "vs_cov"].mean() >= 0.90)
    r5 = bool(der.loc[["lambda_P", "lambda_S"], "cov"].astype(bool).all())
    crit = dict(r1_convergence=r1, r2_depth=r2, r3_terms=r3, r4_column=r4, r5_noise=r5)
    scored_items = {k: v for k, v in crit.items() if v != "held"}
    deep = int((ev.z_true < ev.z_lo).sum())        # posterior deeper than the truth
    shallow = int((ev.z_true > ev.z_hi).sum())
    return dict(criteria=crit, pass_1_5=bool(all(scored_items.values())),
                failed=[k for k, v in scored_items.items() if not v],
                rhat_n_gt_1p10=n_gt, rhat_n_nan=n_nan, rhat_max=float(scored.rhat.max()),
                rhat_n_gt_1p10_all=int((cv.rhat > 1.10).sum()), n_monitored_scored=int(len(scored)),
                n_monitored=int(len(cv)), ess_min=ess_parts, depth_cov=n_cov, depth_n=int(len(ev)),
                deep_misses=deep, shallow_misses=shallow,
                term_cov=[int(tm["cov"].sum()), int(len(tm))],
                wedge_cov=[int(tm.loc[tm.wedge, "cov"].sum()), int(tm.wedge.sum())],
                tvert_cov={q: bool(der.loc[q, "cov"]) for q in ("tvert_P_0_10km_s", "tvert_S_0_10km_s")},
                column_cov_vp=float(col.loc[sel, "vp_cov"].mean()), column_cov_vs=float(col.loc[sel, "vs_cov"].mean()),
                lambda_cov={q: bool(der.loc[q, "cov"]) for q in ("lambda_P", "lambda_S")},
                depth_drift_median_km=float(ev.z_err_med.median()),
                tvertS=[float(der.loc["tvert_S_0_10km_s", c]) for c in ("lo", "med", "hi")],
                tvertS_true=float(der.loc["tvert_S_0_10km_s", "true"]))


def prior_predictive(data, n, seed):
    """i.i.d. draws from the column prior (k, node depths, Vp, Vp/Vs) and the hypocentre prior (uniform in the box
    below the local surface, by rejection) of the B1/B2a configuration."""
    d, surf, box = load(data)
    cfg = dict(DEFAULT_CFG)
    sm = build(cfg, d, surf, box, np.random.default_rng(0))
    cp, hp = sm.cp, sm.hp
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    tS = np.empty(n)
    tP = np.empty(n)
    i = 0
    while i < n:
        k = int(rng.integers(cp.kmin, cp.kmax + 1))
        z = rng.uniform(0.0, cp.zmax, k)
        lo, hi, rlo, rhi = cp.envelope.bounds(z)
        vp = rng.uniform(lo, hi)
        r = rng.uniform(rlo, rhi)
        try:
            tops, v_p, v_s = nodes_to_layers(z, vp, r)
        except ValueError:
            continue
        tS[i] = exact_vertical(tops, v_s)
        tP[i] = exact_vertical(tops, v_p)
        i += 1
    wmin = float(np.min(surf.w))
    zb = []
    while sum(a.size for a in zb) < n:
        x = rng.uniform(hp.x_lo, hp.x_hi, n)
        y = rng.uniform(hp.y_lo, hp.y_hi, n)
        z = rng.uniform(wmin + hp.min_bsf, hp.z_max, n)
        w = surf(x, y)
        ok = hp.inside(x, y, z)
        zb.append((z - w)[ok])
    bsf = np.concatenate(zb)[:n]
    return tS, tP, bsf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", required=True)
    ap.add_argument("--data1", required=True)
    ap.add_argument("--data2", required=True)
    ap.add_argument("--data3", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--levels", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pooled", default=None)
    ap.add_argument("--nproc", type=int, default=6)
    ap.add_argument("--n-prior", type=int, default=100000)
    a = ap.parse_args()
    chains, out = Path(a.chains), Path(a.out)
    tdir, fdir = out / "tables", out / "figures"
    adir_root = tdir / "analyze"
    for p in (tdir, fdir, adir_root):
        p.mkdir(parents=True, exist_ok=True)
    pooled_root = Path(a.pooled) if a.pooled else chains.parent / "pooled"
    data = {1: a.data1, 2: a.data2, 3: a.data3}
    truth = json.loads(Path(a.truth).read_text())
    levels = json.loads(Path(a.levels).read_text())
    tz = np.array(truth["ev_z"], float)

    # ---------------------------------------------------------------- completeness
    status = {}
    for arm in ARMS:
        for r in REALS:
            for run in RUNS:
                rd = chains / f"{arm}_r{r}_run{run}"
                for ci, start in enumerate(STARTS):
                    status[(arm, r, run, start)] = (rd / f"chain_{ci}.DONE").exists() and (rd / f"chain_{ci}.npz").exists()

    # ---------------------------------------------------------------- analyze.py
    jobs = []
    for arm in ARMS:
        for r in REALS:
            ok_runs = []
            for run in RUNS:
                if status[(arm, r, run, "truth")] and status[(arm, r, run, "random")]:
                    ok_runs.append(run)
                    jobs.append((chains / f"{arm}_r{r}_run{run}", data[r], a.truth, adir_root / f"{arm}_r{r}_run{run}",
                                 f"{arm}_r{r}_run{run}", False))
            if len(ok_runs) == 2:
                pd_ = pooled_root / f"{arm}_r{r}"
                pd_.mkdir(parents=True, exist_ok=True)
                for j, (run, ci) in enumerate([("a", 0), ("a", 1), ("b", 0), ("b", 1)]):
                    lk = pd_ / f"chain_{j}.npz"
                    if lk.is_symlink() or lk.exists():
                        lk.unlink()
                    lk.symlink_to(chains / f"{arm}_r{r}_run{run}" / f"chain_{ci}.npz")
                jobs.append((pd_, data[r], a.truth, adir_root / f"{arm}_r{r}_pooled", f"{arm}_r{r}_pooled", True))
    with ProcessPoolExecutor(max_workers=a.nproc) as ex:
        rcs = dict(ex.map(run_analyze, jobs))
    bad = {k: v for k, v in rcs.items() if v != 0}
    if bad:
        raise SystemExit(f"analyze.py failed: {bad}")

    # ---------------------------------------------------------------- criteria 1-6 and verdicts
    per_run, verdicts, pooled_diag = [], [], []
    crit_store = {}
    for arm in ARMS:
        for r in REALS:
            cr = {}
            for run in RUNS:
                ad = adir_root / f"{arm}_r{r}_run{run}"
                if (ad / "events.csv").exists():
                    cr[run] = criteria(arm, ad)
                    crit_store[(arm, r, run)] = cr[run]
                    row = dict(arm=arm, realisation=r, run=run, **{k: v for k, v in cr[run]["criteria"].items()},
                               pass_1_5=cr[run]["pass_1_5"], depth_cov=cr[run]["depth_cov"],
                               deep_misses=cr[run]["deep_misses"], shallow_misses=cr[run]["shallow_misses"],
                               rhat_n_gt_1p10=cr[run]["rhat_n_gt_1p10"], rhat_n_nan=cr[run]["rhat_n_nan"],
                               rhat_max=cr[run]["rhat_max"], n_scored=cr[run]["n_monitored_scored"],
                               rhat_n_gt_1p10_incl_held=cr[run]["rhat_n_gt_1p10_all"],
                               ess_min_depth=cr[run]["ess_min"]["depths"], ess_min_terms=cr[run]["ess_min"].get("terms"),
                               ess_min_tvert=cr[run]["ess_min"].get("tvert"),
                               term_cov=f"{cr[run]['term_cov'][0]}/{cr[run]['term_cov'][1]}",
                               wedge_cov=f"{cr[run]['wedge_cov'][0]}/{cr[run]['wedge_cov'][1]}",
                               tvertS_lo=cr[run]["tvertS"][0], tvertS_med=cr[run]["tvertS"][1],
                               tvertS_hi=cr[run]["tvertS"][2], tvertS_true=cr[run]["tvertS_true"],
                               column_cov_vp=cr[run]["column_cov_vp"], column_cov_vs=cr[run]["column_cov_vs"],
                               depth_drift_median_km=cr[run]["depth_drift_median_km"])
                    per_run.append(row)
                else:
                    per_run.append(dict(arm=arm, realisation=r, run=run, pass_1_5=False, note="not readable (incomplete)"))
            pad = adir_root / f"{arm}_r{r}_pooled"
            if (pad / "events.csv").exists():
                cp_ = criteria(arm, pad)
                crit_store[(arm, r, "pooled")] = cp_
                pooled_diag.append(dict(arm=arm, realisation=r, **{k: v for k, v in cp_["criteria"].items()},
                                        pass_1_5=cp_["pass_1_5"], depth_cov=cp_["depth_cov"],
                                        deep_misses=cp_["deep_misses"], shallow_misses=cp_["shallow_misses"],
                                        rhat_n_gt_1p10=cp_["rhat_n_gt_1p10"], rhat_max=cp_["rhat_max"],
                                        n_scored=cp_["n_monitored_scored"],
                                        ess_min_depth=cp_["ess_min"]["depths"],
                                        tvertS_lo=cp_["tvertS"][0], tvertS_med=cp_["tvertS"][1],
                                        tvertS_hi=cp_["tvertS"][2], tvertS_true=cp_["tvertS_true"],
                                        depth_drift_median_km=cp_["depth_drift_median_km"]))
            # criterion 6
            if len(cr) == 2:
                ea = pd.read_csv(adir_root / f"{arm}_r{r}_runa" / "events.csv")
                eb = pd.read_csv(adir_root / f"{arm}_r{r}_runb" / "events.csv")
                dz = np.abs(ea.z_med.values - eb.z_med.values)
                n_ok = int((dz <= 0.25).sum())
                same = {k: cr["a"]["criteria"][k] == cr["b"]["criteria"][k] for k in cr["a"]["criteria"]
                        if cr["a"]["criteria"][k] != "held"}
                r6 = bool(all(same.values()) and n_ok >= 0.9 * dz.size)
                failed = sorted(set(cr["a"]["failed"]) | set(cr["b"]["failed"])) + ([] if r6 else ["r6_seed_stability"])
                verdict = "PASS" if (cr["a"]["pass_1_5"] and cr["b"]["pass_1_5"] and r6) else "FAIL"
                verdicts.append(dict(arm=arm, realisation=r, verdict=verdict, failed_items=";".join(failed),
                                     held_items=";".join(held_criteria(arm)), r6_pass=r6,
                                     r6_n_median_depth_within_0p25km=n_ok, r6_n_events=int(dz.size),
                                     r6_median_abs_dz_km=float(np.median(dz)), r6_max_abs_dz_km=float(dz.max()),
                                     r6_same_verdict_items=";".join(k for k, v in same.items() if v),
                                     depth_cov_run_a=cr["a"]["depth_cov"], depth_cov_run_b=cr["b"]["depth_cov"]))
            else:
                verdicts.append(dict(arm=arm, realisation=r, verdict="FAIL", failed_items="not readable (incomplete run)",
                                     held_items=";".join(held_criteria(arm))))
    pd.DataFrame(per_run).to_csv(tdir / "criteria_per_run.csv", index=False, float_format="%.4f")
    pd.DataFrame(pooled_diag).to_csv(tdir / "criteria_pooled4_diagnostic.csv", index=False, float_format="%.4f")
    pd.DataFrame(verdicts).to_csv(tdir / "verdicts_syn50_per_arm_realisation.csv", index=False, float_format="%.4f")

    # ---------------------------------------------------------------- per chain: band, drift, acceptance, swaps
    band_rows, acc_rows, lev_rows, swap_rows = [], [], [], []
    traces = {}
    post_tS, post_bsf = {}, {}
    for arm in ARMS:
        for r in REALS:
            lv = levels[f"real{r}"]
            lo, hi = lv["band_lo"], lv["band_hi"]
            d, surf, _ = load(data[r])
            for run in RUNS:
                for ci, start in enumerate(STARTS):
                    key = (arm, r, run, start)
                    f = chains / f"{arm}_r{r}_run{run}" / f"chain_{ci}.npz"
                    if not status[key]:
                        band_rows.append(dict(arm=arm, realisation=r, run=run, start=start, readable=False,
                                              in_band=False, status="not readable", band_lo=lo, band_hi=hi))
                        continue
                    c = np.load(f, allow_pickle=False)
                    ll = c["ll"]
                    m = float(np.median(ll))
                    hz = c["hz"]
                    drift = float(np.median(np.median(hz, 0) - tz))
                    st_ = "in band" if lo <= m <= hi else ("stuck below" if m < lo else "stuck above")
                    band_rows.append(dict(arm=arm, realisation=r, run=run, start=start, readable=True,
                                          n_draws=int(ll.size), ll_median=m, ll_p10=float(np.percentile(ll, 10)),
                                          ll_p90=float(np.percentile(ll, 90)), band_lo=lo, band_hi=hi,
                                          truth_level=lv["L_star"], in_band=bool(lo <= m <= hi), status=st_,
                                          frac_draws_below_band=float((ll < lo).mean()),
                                          frac_draws_above_band=float((ll > hi).mean()),
                                          depth_drift_median_km=drift,
                                          tvertS_median=float(np.median(vertical_time(c["vs_prof"], c["depth_grid"]))),
                                          k_median=float(np.median(c["k"])),
                                          lamP_median=float(np.median(c["lam"][:, 0])),
                                          lamS_median=float(np.median(c["lam"][:, 1]))))
                    traces[key] = (c["trace__sweep"], c["trace__ll"])
                    post_tS.setdefault((arm, r), []).append(vertical_time(c["vs_prof"], c["depth_grid"]))
                    post_bsf.setdefault((arm, r), []).append((hz - surf(c["hx"], c["hy"])).ravel())
                    accd = {k[5:]: c[k] for k in c.files if k.startswith("acc__")}
                    acc_rows.append(dict(arm=arm, realisation=r, run=run, start=start,
                                         **{mv: (float(v[0] / v[1]) if v[1] else np.nan) for mv, v in accd.items()},
                                         **{f"n_{mv}": int(v[1]) for mv, v in accd.items()}))
                    for k in c.files:
                        if k.startswith("level_acc__"):
                            mv = k[len("level_acc__"):]
                            arr = c[k]
                            for j in range(arr.shape[0]):
                                lev_rows.append(dict(arm=arm, realisation=r, run=run, start=start, level=j,
                                                     beta=float(c["swap__betas"][j]), move=mv,
                                                     rate=float(arr[j, 0] / arr[j, 1]) if arr[j, 1] else np.nan,
                                                     n=int(arr[j, 1])))
                    accs, props = c["swap__accepted"], c["swap__proposed"]
                    for j in range(accs.size):
                        swap_rows.append(dict(arm=arm, realisation=r, run=run, start=start, pair=f"{j}-{j + 1}",
                                              beta_lo=float(c["swap__betas"][j + 1]), beta_hi=float(c["swap__betas"][j]),
                                              rate=float(accs[j] / max(props[j], 1)), n=int(props[j])))
    band = pd.DataFrame(band_rows)
    band.to_csv(tdir / "band_per_chain.csv", index=False, float_format="%.4f")
    pd.DataFrame(acc_rows).to_csv(tdir / "acceptance_T1_per_chain.csv", index=False, float_format="%.4f")
    pd.DataFrame(lev_rows).to_csv(tdir / "acceptance_per_level.csv", index=False, float_format="%.4f")
    pd.DataFrame(swap_rows).to_csv(tdir / "swap_rates.csv", index=False, float_format="%.4f")

    # ---------------------------------------------------------------- prior predictive beside the posteriors
    tS_pr, tP_pr, bsf_pr = prior_predictive(a.data1, a.n_prior, [20261210, 99])
    tS_true = exact_vertical(np.array(truth["tops"], float), np.array(truth["vs"], float))
    bsf_true = tz - np.array(truth["ev_w"], float)
    pp_rows = [dict(quantity="tvertS_0_10km_s", source=f"prior ({a.n_prior} i.i.d. draws)",
                    **{f"q{q:g}": float(np.percentile(tS_pr, q)) for q in QS}),
               dict(quantity="tvertS_0_10km_s", source="truth", **{f"q{q:g}": tS_true for q in QS}),
               dict(quantity="depth_bsf_km", source=f"prior ({a.n_prior} i.i.d. draws)",
                    **{f"q{q:g}": float(np.percentile(bsf_pr, q)) for q in QS}),
               dict(quantity="depth_bsf_km", source="truth (50 events)",
                    **{f"q{q:g}": float(np.percentile(bsf_true, q)) for q in QS})]
    for (arm, r), v in post_tS.items():
        x = np.concatenate(v)
        pp_rows.append(dict(quantity="tvertS_0_10km_s", source=f"posterior {arm} r{r} (readable chains pooled)",
                            **{f"q{q:g}": float(np.percentile(x, q)) for q in QS}))
    for (arm, r), v in post_bsf.items():
        x = np.concatenate(v)
        pp_rows.append(dict(quantity="depth_bsf_km", source=f"posterior {arm} r{r} (readable chains pooled)",
                            **{f"q{q:g}": float(np.percentile(x, q)) for q in QS}))
    pd.DataFrame(pp_rows).to_csv(tdir / "prior_predictive_vs_posterior.csv", index=False, float_format="%.4f")

    # ---------------------------------------------------------------- VB1-A equal-fit profile beside A0
    prof = pd.read_csv(a.profile)
    keep = prof.tag.str.startswith("path_mainA_1_140_a") & ~prof.tag.str.contains("start") | (prof.tag == "truecol")
    pr = prof.loc[keep, ["tag", "tvertS", "dz_med", "ll_max_lam1", "ll_gain_over_truth_state", "success"]].copy()
    pr["source"] = "VB1-A profile (realisation 1; column on the truth -> mainA/1/140 path, maximised)"
    pr["ll_max_minus_p_over_2"] = pr.ll_max_lam1 - 106.0
    pr = pr.sort_values("tvertS")
    rows = [pr]
    b1 = band[(band.arm == "A0") & (band.realisation == 1) & band.readable]
    if len(b1):
        rows.append(pd.DataFrame(dict(tag=[f"A0_r1_run{x.run}_{x.start}" for x in b1.itertuples()],
                                      tvertS=b1.tvertS_median.values, dz_med=b1.depth_drift_median_km.values,
                                      ll_median_T1=b1.ll_median.values,
                                      source="B2a A0 posterior (realisation 1, chain medians)")))
    pd.concat(rows, ignore_index=True).to_csv(tdir / "vb1a_profile_vs_A0.csv", index=False, float_format="%.4f")

    # ---------------------------------------------------------------- prediction, stage-2 entry
    a0 = band[band.arm == "A0"]
    a0_conv = [crit_store.get(("A0", r, run), {}).get("rhat_n_gt_1p10", None) for r in REALS for run in RUNS]
    a0_nan = [crit_store.get(("A0", r, run), {}).get("rhat_n_nan", None) for r in REALS for run in RUNS]
    p1 = bool(len(a0) == 12 and a0.in_band.all() and all(v == 0 for v in a0_conv) and all(v == 0 for v in a0_nan))
    drift = {r: crit_store.get(("A0", r, "pooled"), {}).get("depth_drift_median_km", np.nan) for r in REALS}
    p2_n = int(sum(1.0 <= v <= 2.0 for v in drift.values() if np.isfinite(v)))
    cov_fail = {r: any(crit_store.get(("A0", r, run), {}).get("depth_cov", 0) < 45 for run in RUNS) for r in REALS}
    p3_n = int(sum(cov_fail.values()))
    p4 = {f"{arm}_r{r}": crit_store.get((arm, r, "pooled"), {}).get("depth_cov", None) for arm in ("C1", "C2")
          for r in REALS}
    pred = dict(
        P1=dict(statement="A0 removes the stuck chains", true=p1,
                numbers=dict(a0_chains_in_band=int(a0.in_band.sum()), a0_chains=int(len(a0)),
                             rhat_n_gt_1p10_per_run={f"r{r}{run}": crit_store.get(("A0", r, run), {}).get("rhat_n_gt_1p10")
                                                     for r in REALS for run in RUNS})),
        P2=dict(statement="A0 keeps a median depth drift of +1 to +2 km", true=bool(p2_n >= 2),
                numbers=dict(pooled_median_drift_km={f"r{r}": v for r, v in drift.items()}, n_in_1_2=p2_n)),
        P3=dict(statement="A0 fails coverage on >= 2 of 3 realisations", true=bool(p3_n >= 2),
                numbers=dict(depth_cov_per_run={f"r{r}{run}": crit_store.get(("A0", r, run), {}).get("depth_cov")
                                                for r in REALS for run in RUNS}, n_realisations_failing=p3_n)),
        P4=dict(statement="C1 and C2 cover 45-50 of 50", true=bool(all(v is not None and 45 <= v <= 50 for v in p4.values())),
                numbers=dict(pooled_depth_cov=p4)))
    all_band = band.in_band.astype(bool)
    stage2 = dict(rule="stage 2 may be proposed only if every one of the 36 stage-1 chains is in band",
                  n_chains=int(len(band)), n_in_band=int(all_band.sum()),
                  n_stuck=int((band.status.str.startswith("stuck")).sum()),
                  n_not_readable=int((~band.readable.astype(bool)).sum()),
                  stuck=[f"{x.arm} r{x.realisation} run {x.run} {x.start} ({x.status}, median {x.ll_median:.1f} vs "
                         f"[{x.band_lo:.1f}, {x.band_hi:.1f}])" for x in band.itertuples()
                         if str(x.status).startswith("stuck")],
                  entry=bool(all_band.all() and len(band) == 36))
    scores = dict(draft_test_run="region config signed_off: null", privacy="private-unpublished",
                  verdicts=verdicts, prediction=pred, stage2_entry=stage2,
                  rhat_per_run={f"{arm}_r{r}_run{run}": dict(n_gt_1p10=crit_store[(arm, r, run)]["rhat_n_gt_1p10"],
                                                             n_nan=crit_store[(arm, r, run)]["rhat_n_nan"],
                                                             max=crit_store[(arm, r, run)]["rhat_max"],
                                                             n_scored=crit_store[(arm, r, run)]["n_monitored_scored"])
                                for arm in ARMS for r in REALS for run in RUNS if (arm, r, run) in crit_store},
                  rhat_pooled4={f"{arm}_r{r}": dict(n_gt_1p10=crit_store[(arm, r, "pooled")]["rhat_n_gt_1p10"],
                                                    max=crit_store[(arm, r, "pooled")]["rhat_max"])
                                for arm in ARMS for r in REALS if (arm, r, "pooled") in crit_store})
    (out / "scores.json").write_text(json.dumps(scores, indent=1, default=float))
    figures(fdir, band, traces, levels, post_tS, post_bsf, tS_pr, bsf_pr, tS_true, bsf_true,
            pd.DataFrame(swap_rows))
    print(json.dumps(dict(verdicts=[(v["arm"], v["realisation"], v["verdict"], v["failed_items"]) for v in verdicts],
                          prediction={k: v["true"] for k, v in pred.items()}, stage2=stage2), indent=1, default=float))


def figures(fdir, band, traces, levels, post_tS, post_bsf, tS_pr, bsf_pr, tS_true, bsf_true, swaps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"A0": "#257de0", "C1": "#f47230", "C2": "#00b894"}   # reference categorical slots 1-3 (CVD-validated all-pairs)
    marks = {"truth": "o", "random": "s"}

    # band per chain
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.6), sharey=False)
    for ax, r in zip(axs, REALS):
        lv = levels[f"real{r}"]
        ax.axhspan(lv["band_lo"], lv["band_hi"], color="0.88", lw=0)
        ax.axhline(lv["band_centre"], color="0.5", lw=0.8, ls="--")
        y0, y1 = lv["band_lo"] - 120, lv["band_hi"] + 60
        for i, arm in enumerate(ARMS):
            b = band[(band.arm == arm) & (band.realisation == r) & band.readable.astype(bool)]
            for j, x in enumerate(b.itertuples()):
                xx = i + (j - 1.5) * 0.15
                if x.ll_median < y0:        # off the zoomed axis: marker at the bottom with the value
                    ax.plot(xx, y0 + 8, "v", color=colors[arm], ms=6, mfc="white" if x.run == "b" else colors[arm])
                    ax.text(xx, y0 + 22, f"{x.ll_median:.0f}", fontsize=5.5, rotation=90, ha="center", va="bottom")
                    continue
                ax.errorbar(xx, x.ll_median, yerr=[[x.ll_median - max(x.ll_p10, y0)], [x.ll_p90 - x.ll_median]],
                            fmt=marks[x.start], color=colors[arm], ms=5, mfc="white" if x.run == "b" else colors[arm],
                            lw=1)
        ax.set_ylim(y0, y1)
        ax.set_xticks(range(3), ARMS)
        ax.set_title(f"realisation {r}", fontsize=10)
        ax.set_ylabel("log-likelihood at T = 1 (median, 10-90 %)" if r == 1 else "")
    fig.suptitle("B2a stage 1: chains against the likelihood band (grey; dashed = truth level - p/2). DRAFT/TEST\n"
                 "circle truth start, square random start; open = run b; triangle = median below the axis (value)",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(fdir / "fig_band.png", dpi=150)
    plt.close(fig)

    # traces
    fig, axs = plt.subplots(3, 3, figsize=(11, 8), sharex=True)
    for i, arm in enumerate(ARMS):
        for j, r in enumerate(REALS):
            ax = axs[i, j]
            lv = levels[f"real{r}"]
            ax.axhspan(lv["band_lo"], lv["band_hi"], color="0.88", lw=0)
            for run in RUNS:
                for start in STARTS:
                    k = (arm, r, run, start)
                    if k in traces:
                        s_, l_ = traces[k]
                        ax.plot(s_, l_, lw=0.6, ls="-" if start == "truth" else ":",
                                color=colors[arm] if run == "a" else "0.3")
            lo = min(lv["band_lo"] - 150, ax.get_ylim()[0])
            ax.set_ylim(max(lo, lv["band_lo"] - 400), lv["band_hi"] + 120)
            ax.set_title(f"{arm} realisation {r}", fontsize=9)
    for ax in axs[-1]:
        ax.set_xlabel("sweep")
    fig.suptitle("T = 1 log-likelihood traces (solid truth start, dotted random start; colour run a, grey run b); "
                 "band grey. DRAFT/TEST", fontsize=8)
    fig.tight_layout()
    fig.savefig(fdir / "fig_ll_traces.png", dpi=130)
    plt.close(fig)

    # prior predictive vs posterior
    fig, axs = plt.subplots(2, 3, figsize=(11, 6))
    for j, r in enumerate(REALS):
        ax = axs[0, j]
        ax.hist(tS_pr, bins=np.linspace(0, 12, 121), density=True, color="0.8", label="prior")
        for arm in ARMS:
            if arm == "C1":                  # column held at the truth: a spike on the truth line
                continue
            if (arm, r) in post_tS:
                ax.hist(np.concatenate(post_tS[(arm, r)]), bins=np.linspace(0, 12, 241), density=True,
                        histtype="step", color=colors[arm], label=arm)
        ax.axvline(tS_true, color="k", lw=1, label="truth (= C1, held)")
        ax.set_xlim(1.5, 8)
        ax.set_xlabel("vertical S 0-10 km below station surface (s)")
        ax.set_title(f"realisation {r}", fontsize=9)
        ax = axs[1, j]
        ax.hist(bsf_pr, bins=np.linspace(0, 40, 161), density=True, color="0.8", label="prior")
        ax.hist(bsf_true, bins=np.linspace(0, 40, 81), density=True, histtype="step", color="k", label="truth")
        for arm in ARMS:
            if (arm, r) in post_bsf:
                ax.hist(np.concatenate(post_bsf[(arm, r)]), bins=np.linspace(0, 40, 161), density=True,
                        histtype="step", color=colors[arm], label=arm)
        ax.set_xlim(0, 25)
        ax.set_xlabel("depth below the local seafloor (km)")
    axs[0, 0].legend(fontsize=7)
    axs[1, 0].legend(fontsize=7)
    fig.suptitle("Prior predictive (grey, 100,000 i.i.d. draws) beside the posteriors (readable chains pooled); "
                 "black = truth. DRAFT/TEST", fontsize=8)
    fig.tight_layout()
    fig.savefig(fdir / "fig_prior_vs_posterior.png", dpi=140)
    plt.close(fig)

    # depth drift per chain
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, arm in enumerate(ARMS):
        for j, r in enumerate(REALS):
            b = band[(band.arm == arm) & (band.realisation == r) & band.readable.astype(bool)]
            xx = i * 4 + j + np.linspace(-0.25, 0.25, max(len(b), 1))[:len(b)]
            ax.scatter(xx, b.depth_drift_median_km, color=colors[arm],
                       marker="o", s=14)
    ax.axhspan(1.0, 2.0, color="0.9", lw=0)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks([i * 4 + j for i in range(3) for j in range(3)], [f"{a_}\nr{r}" for a_ in ARMS for r in REALS],
                  fontsize=7)
    ax.set_ylabel("median depth drift (km)")
    ax.set_title("Median over events of (chain median depth - true depth); grey = P2 range. DRAFT/TEST", fontsize=8)
    fig.tight_layout()
    fig.savefig(fdir / "fig_depth_drift.png", dpi=150)
    plt.close(fig)

    # swaps
    if len(swaps):
        fig, ax = plt.subplots(figsize=(7, 3.2))
        for (arm, r, run, start), g in swaps.groupby(["arm", "realisation", "run", "start"]):
            ax.plot(np.arange(len(g)), g.rate.values, color=colors[arm], lw=0.7, alpha=0.7)
        ax.set_xlabel("adjacent pair (0 = T 1 with the next level)")
        ax.set_ylabel("swap acceptance")
        ax.set_ylim(0, 1)
        ax.set_title("Swap acceptance per adjacent pair, every chain (colour by arm). DRAFT/TEST", fontsize=8)
        fig.tight_layout()
        fig.savefig(fdir / "fig_swaps.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
