#!/usr/bin/env python3
"""Minimal design (D-B182, D-B187), stage B, ETAS part: the ETAS excess share per segment (RULES_minimal.md section 5
and the ETAS interval of section 6). Descriptive: shares with intervals; no p-value, test or verdict (D-B187).

Per segment at stage A's Mc_s (s1_common.make_seg: 365-day history, targets in W_s, gaps and the short-term
incompleteness intervals after M >= 4.5 excluded, station epochs):
 1. stationary fit (s1_etas.fit_stationary, background constant per epoch);
 2. background weight of each target w_i = mu(t_i) / lambda(t_i);
 3. mu(t) = sum_i w_i G(t - t_i; h_i), Gaussian, h_i = distance in time to the nearest other targets whose summed
    weight reaches NW = 10 (floor 1 hour), each kernel truncated to the open time and renormalised to integrate to w_i;
 4. K, alpha, c, p refitted with mu(t) fixed; back to 2 until the excess share moves by < TOL (at most MAXR rounds);
 5. mu_0(e) = median of mu(t) on a GRID-day grid over the open time of epoch e;
 6. triggered phi_i / lambda_i, constant background min(mu, mu_0) / lambda_i, excess max(0, mu - mu_0) / lambda_i;
    ETAS excess share = mean excess probability of the targets.
Interval (v6.3): NBOOT catalogs simulated from the fitted model (background times drawn from mu(t) on the open time,
offspring by s1_etas.simulate) and refitted with 1-6. Sanity check: one catalog per segment simulated from the
stationary fit (s1_tests.null_seg, space=False) through 1-6 (noise floor; it decides nothing). A fit that does not
converge is an error, never a value.

Outputs are private data (v6.3 unpublished, v4B McBrearty's): write them only under minimal/stageB_etas, never git.

  python min_etas.py run --catalog CSV --name v6.3 --label "..." --epochs E --gaps G --stagea DIR --out DIR --nboot 50
  python min_etas.py combine --root DIR --stagea DIR --s1 S1RUNDIR
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr

import s1_common as C
import s1_etas as ET
import s1_tests as TS

NW, HMIN, TOL, MAXR, GRID, TRUNC = 10.0, 1.0 / 24.0, 0.001, 20, 0.01, 8.0   # TRUNC: kernels cut at +-8 h_i
SEED0 = {"v6.3": 7630000, "v6.1": 7610000, "v4B": 7400000}   # + 1000 * SEG_ORDER index + k (boot k), + 999 (noise)
LABELS = ["background", "multiplet", "swarm", "mainshock-aftershock"]
HERE = Path(__file__).resolve().parent
SQ2PI = np.sqrt(2.0 * np.pi)


# ---------------------------------------------------------------- smoothed background
def open_iv(T0, T1, ex):
    out, a = [], T0
    for e0, e1 in sorted(ex):
        e0, e1 = max(e0, T0), min(e1, T1)
        if e1 <= e0:
            continue
        if e0 > a:
            out.append((a, e0))
        a = max(a, e1)
    if T1 > a:
        out.append((a, T1))
    return out


def is_open(t, iv):
    ok = np.zeros(len(t), bool)
    for a, b in iv:
        ok |= (t >= a) & (t < b)
    return ok


def bandwidths(t, w):
    """h_i: smallest r with sum of w_j (j != i, |t_j - t_i| <= r) >= NW, by bisection; floor HMIN. If the other
    targets hold less than NW in all, h_i = the distance to the farthest target."""
    cw = np.concatenate([[0.0], np.cumsum(w)])
    lo, hi = np.zeros(len(t)), np.full(len(t), t[-1] - t[0] + 1e-9)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        s = cw[np.searchsorted(t, t + mid, "right")] - cw[np.searchsorted(t, t - mid, "left")] - w
        ok = s >= NW
        hi, lo = np.where(ok, mid, hi), np.where(ok, lo, mid)
    short = cw[-1] - w < NW
    hi[short] = np.maximum(t[short] - t[0], t[-1] - t[short])
    return np.maximum(hi, HMIN), int(short.sum())


def kernel(t, w, iv):
    h, nshort = bandwidths(t, w)
    Z = np.zeros(len(t))
    for a, b in iv:
        Z += ndtr((b - t) / h) - ndtr((a - t) / h)
    return dict(t=t, w=w, h=h, Z=Z, a=w / (Z * h * SQ2PI), n_short=nshort)


def mu_at(q, k, chunk=4_000_000):
    """mu at sorted times q (all inside the open time)."""
    lo = np.searchsorted(q, k["t"] - TRUNC * k["h"], "left")
    cnt = np.searchsorted(q, k["t"] + TRUNC * k["h"], "right") - lo
    cs = np.cumsum(cnt)
    out, s = np.zeros(len(q)), 0
    while s < len(cnt):
        e = max(s + 1, int(np.searchsorted(cs, (cs[s - 1] if s else 0) + chunk, "right")))
        c = cnt[s:e]
        tot = int(c.sum())
        if tot:
            kid = np.repeat(np.arange(s, e), c)
            qi = np.arange(tot) - np.repeat(np.cumsum(c) - c, c) + np.repeat(lo[s:e], c)
            z = (q[qi] - k["t"][kid]) / k["h"][kid]
            out += np.bincount(qi, k["a"][kid] * np.exp(-0.5 * z * z), minlength=len(q))
        s = e
    return out


# ---------------------------------------------------------------- estimator (steps 1-6)
def refit(cat, mu_t, mu_int, par):
    b = [(np.log(ET.BOUNDS["K"][0]), np.log(ET.BOUNDS["K"][1])), ET.BOUNDS["alpha"],
         (np.log(ET.BOUNDS["c"][0]), np.log(ET.BOUNDS["c"][1])), ET.BOUNDS["p"]]
    x0 = np.clip([np.log(par["K"]), par["alpha"], np.log(par["c"]), par["p"]], [v[0] for v in b], [v[1] for v in b])

    def f(x):
        K, c = np.exp(x[0]), np.exp(x[2])
        ll, g = ET.loglik(cat, mu_t, mu_int, K, x[1], c, x[3])
        if not np.isfinite(ll):
            return 1e300, np.zeros(4)
        return -ll, -np.array([K * g[0], g[1], c * g[2], g[3]])
    r = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=b, options=dict(maxiter=400))
    return dict(K=float(np.exp(r.x[0])), alpha=float(r.x[1]), c=float(np.exp(r.x[2])), p=float(r.x[3]),
                ll=float(-r.fun), success=bool(r.success), msg=str(r.message))


def estimate(seg, keep_events=True):
    cat = seg.cat()
    st = ET.fit_stationary(cat)
    if st is None:
        return dict(status="error: fewer than 5 targets or no open time", n_target=cat.n_target)
    out = dict(st=st, n_target=cat.n_target, Mc=float(cat.Mc))
    if not st["converged"]:
        out["status"] = "error: stationary fit did not converge"
        return out
    tg = cat.is_target
    tt = cat.t[tg]
    iv = open_iv(cat.T0, cat.T1, cat.ex)
    grid = np.arange(cat.T0, cat.T1, GRID)
    grid = grid[is_open(grid, iv)]
    gep, tep = cat.epoch_of(grid), cat.epoch_of(tt)
    lam, mu_t = ET.intensity(cat, st)
    w = mu_t[tg] / lam[tg]
    par, prev, trace = dict(K=st["K"], alpha=st["alpha"], c=st["c"], p=st["p"]), None, []
    conv = False
    for rnd in range(1, MAXR + 1):
        k = kernel(tt, w, iv)
        mu_ev = np.zeros(len(cat.t))
        mu_ev[tg] = mu_at(tt, k)
        mu_int = float(w.sum())
        r = refit(cat, mu_ev, mu_int, par)
        par = {q: r[q] for q in ("K", "alpha", "c", "p")}
        _, _, lam, trig = ET.loglik(cat, mu_ev, mu_int, par["K"], par["alpha"], par["c"], par["p"], want_lam=True)
        mg = mu_at(grid, k)
        mu0 = np.array([np.median(mg[gep == e]) if (gep == e).any() else np.nan for e in range(cat.n_epoch)])
        m, L, phi, m0 = mu_ev[tg], lam[tg], trig[tg], mu0[tep]
        exc = np.maximum(0.0, m - m0) / L
        share = float(exc.mean())
        trace.append(dict(round=rnd, share=share, ll=r["ll"], refit_success=r["success"], **par))
        if prev is not None and abs(share - prev) < TOL:
            conv = True
            break
        prev = share
        w = m / L
    br = ET.branching_ratio(par["K"], par["alpha"], par["c"], par["p"], cat.m[tg], cat.tmem)
    out.update(rounds=rnd, converged=conv, refit_success=r["success"], refit_msg=r["msg"], par=par, br_tv=br,
               trace=trace, mu0=mu0.tolist(), mu_int=mu_int, n_h_short=k["n_short"],
               at_bound_tv=";".join(ET._at_bound(par)), kernel=dict(t=k["t"], w=k["w"], h=k["h"]))
    if not conv:
        out["status"] = f"error: excess share still moved by >= {TOL} after {MAXR} rounds"
    elif not r["success"]:
        out["status"] = f"error: refit did not converge ({r['msg']})"
    else:
        out.update(status="ok", excess_share=share, triggered_mean=float((phi / L).mean()),
                   const_mean=float((np.minimum(m, m0) / L).mean()))
    if keep_events:
        out["events"] = dict(t=tt, M=cat.M[tg], mu=m, lam=L, triggered=phi / L, const_bg=np.minimum(m, m0) / L,
                             excess_bg=exc, epoch=tep, h=k["h"])
    return out


# ---------------------------------------------------------------- simulated catalogs
def sim_fitted(seg, fit, rng):
    """One catalog from the fitted model: background times from mu(t) (Poisson count, kernel mixture, open time only),
    offspring by s1_etas.simulate; history kept; same open time as the fit (gaps and the real short-term
    incompleteness intervals), no new incompleteness intervals (the simulation is complete)."""
    k, par = fit["kernel"], fit["par"]
    iv = open_iv(seg.T0, seg.T1, seg.ex)
    W = k["w"].sum()
    n = rng.poisson(W)
    i = rng.choice(len(k["t"]), n, p=k["w"] / W)
    tb = rng.normal(k["t"][i], k["h"][i])
    bad, it = ~is_open(tb, iv), 0
    while bad.any():
        tb[bad] = rng.normal(k["t"][i[bad]], k["h"][i[bad]])
        bad, it = ~is_open(tb, iv), it + 1
        if it > 100000:
            raise RuntimeError("background time draw did not land in the open time")
    tg = seg.is_target
    h = seg.t < seg.T0
    sim = ET.simulate(par["K"], par["alpha"], par["c"], par["p"], seg.Mc, seg.T0, seg.T1, seg.M[tg], rng,
                      bg_times=np.sort(tb), hist_t=seg.t[h], hist_M=seg.M[h], tmem=seg.tmem,
                      max_events=TS.CAP_X * max(seg.n_target, 50))
    nn = len(sim["t"])
    z = np.zeros(h.sum() + nn)
    s = TS.Seg(name=seg.name + "_boot", t=np.concatenate([seg.t[h], sim["t"]]), M=np.concatenate([seg.M[h], sim["M"]]),
               x=z, y=z, herr=z, is_target=np.concatenate([np.zeros(h.sum(), bool), np.ones(nn, bool)]), T0=seg.T0,
               T1=seg.T1, Mc=seg.Mc, ex=list(seg.ex), tmem=seg.tmem, edges=list(seg.edges), stic=False)
    return s, bool(sim["exploded"]), n


def job(a):
    c0 = time.process_time()
    rng = np.random.default_rng(a["seed"])
    try:
        if a["kind"] == "real":
            r = estimate(a["seg"])
        elif a["kind"] == "noise":
            s = TS.null_seg(a["seg"], a["st"], rng, space=False)
            r = dict(status="exploded (cap reached)", capped=True) if s.capped else estimate(s, keep_events=False)
        else:
            s, exploded, nbg = sim_fitted(a["seg"], a["fit"], rng)
            r = dict(status="exploded (cap reached)", n_bg_drawn=nbg) if exploded else estimate(s, keep_events=False)
            r["n_bg_drawn"] = nbg
        if a["kind"] != "real":
            r.pop("kernel", None)
    except Exception as e:                       # reported as an error row, never as a value
        r = dict(status=f"error: {type(e).__name__}: {e}", tb=traceback.format_exc())
    r.update(seg=a["seg"].name.split("_")[0], kind=a["kind"], k=a["k"], seed=a["seed"],
             cpu_s=time.process_time() - c0)
    pickle.dump(r, open(a["path"], "wb"))
    return {q: r[q] for q in ("seg", "kind", "k", "status", "cpu_s")}


# ---------------------------------------------------------------- run one catalog
def git(*a):
    return subprocess.run(["git", "-C", str(HERE), *a], capture_output=True, text=True).stdout.strip()


def utc(td):
    return (C.EPOCH + pd.to_timedelta(np.asarray(td, float), unit="D")).astype(str)


def log(out, msg):
    with open(out / "run.log", "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S %Z ") + msg + "\n")


def run_pool(jobs, out, nproc, budget_s, spent):
    todo = [j for j in jobs if not Path(j["path"]).exists()]
    log(out, f"{len(todo)} of {len(jobs)} jobs to run")
    if not todo:
        return spent
    with Pool(nproc) as P:
        for r in P.imap_unordered(job, todo):
            spent += r["cpu_s"]
            log(out, f"{r['seg']} {r['kind']} {r['k']}: {r['status']}, {r['cpu_s']:.0f} cpu s; total {spent/3600:.2f} core-h")
            if spent > budget_s:
                log(out, "BUDGET reached: pool terminated, report what is done")
                P.terminate()
                break
    return spent


def run(a):
    w0 = time.time()
    out = Path(a.out)
    (out / "jobs").mkdir(parents=True, exist_ok=True)
    ep_tab, gap_tab = pd.read_csv(a.epochs), pd.read_csv(a.gaps)
    mce = pd.read_csv(Path(a.stagea) / a.name / "mc_epochs.csv")
    mcs = mce.groupby("seg").Mc_s.first()
    segs = [s for s in C.SEG_ORDER if s in mcs and np.isfinite(mcs[s])]
    E = C.load_events(a.catalog)
    S = {s: C.make_seg(E, s, float(mcs[s]), ep_tab=ep_tab, gap_tab=gap_tab) for s in segs}
    segs.sort(key=lambda s: -S[s].n_target)               # large first: better load balance
    pth = lambda s, kind, k: str(out / "jobs" / f"{s}_{kind}_{k:03d}.pkl")
    seed = lambda s, k: SEED0[a.name] + 1000 * C.SEG_ORDER.index(s) + k
    spent = sum(pickle.load(open(p, "rb"))["cpu_s"] for p in (out / "jobs").glob("*.pkl"))
    budget = a.budget_h * 3600
    spent = run_pool([dict(seg=S[s], kind="real", k=0, seed=seed(s, 0), path=pth(s, "real", 0)) for s in segs], out,
                     a.nproc, budget, spent)
    fits = {s: pickle.load(open(pth(s, "real", 0), "rb")) for s in segs if Path(pth(s, "real", 0)).exists()}
    jobs = []
    for s in segs:
        f = fits.get(s)
        if f is None or "st" not in f:
            continue
        if f["st"].get("converged"):
            jobs.append(dict(seg=S[s], kind="noise", k=999, seed=seed(s, 999), st=f["st"], path=pth(s, "noise", 999)))
        if f["status"] == "ok":
            jobs += [dict(seg=S[s], kind="boot", k=k, seed=seed(s, k), fit=dict(kernel=f["kernel"], par=f["par"]),
                          path=pth(s, "boot", k)) for k in range(1, a.nboot + 1)]
    if spent <= budget:
        spent = run_pool(jobs, out, a.nproc, budget, spent)
    # ---- tables
    stA = pd.read_parquet(Path(a.stagea) / a.name / "events_labels.parquet")
    rows, ev = [], []
    for s in segs:
        f = fits.get(s, dict(status="error: no result"))
        st = f.get("st") or {}
        d = dict(catalog=a.name, seg=s, role=C.role(s), n_target=f.get("n_target", S[s].n_target), Mc_s=float(mcs[s]),
                 n_epochs=S[s].cat().n_epoch, status=f["status"], rounds=f.get("rounds"), converged=f.get("converged"),
                 st_converged=st.get("converged"), excess_share=f.get("excess_share"),
                 triggered_mean=f.get("triggered_mean"), const_mean=f.get("const_mean"),
                 st_mu=st.get("mu"), st_K=st.get("K"), st_alpha=st.get("alpha"), st_c=st.get("c"), st_p=st.get("p"),
                 st_br=st.get("br"), st_at_bound=st.get("at_bound"), tv_br=f.get("br_tv"),
                 tv_at_bound=f.get("at_bound_tv"), n_h_short=f.get("n_h_short"),
                 **{f"tv_{q}": (f.get("par") or {}).get(q) for q in ("K", "alpha", "c", "p")})
        bp = sorted((out / "jobs").glob(f"{s}_boot_*.pkl"))
        bs = [pickle.load(open(p, "rb")) for p in bp]
        ok = np.array([b["excess_share"] for b in bs if b["status"] == "ok"])
        d.update(n_boot_run=len(bs), n_boot_ok=len(ok), n_boot_exploded=sum(b["status"].startswith("exploded") for b in bs),
                 n_boot_error=sum(b["status"].startswith("error") for b in bs),
                 boot_lo=float(np.quantile(ok, 0.025)) if len(ok) else None,
                 boot_hi=float(np.quantile(ok, 0.975)) if len(ok) else None,
                 boot_median=float(np.median(ok)) if len(ok) else None)
        npth = Path(pth(s, "noise", 999))
        nz = pickle.load(open(npth, "rb")) if npth.exists() else dict(status="not run")
        d.update(noise_status=nz["status"], noise_share=nz.get("excess_share"), noise_n_target=nz.get("n_target"),
                 noise_rounds=nz.get("rounds"))
        rows.append(d)
        if f["status"] == "ok":                         # a fit that did not converge gives no per-event value
            e = f["events"]
            ev.append(pd.DataFrame(dict(ID=S[s].ids[S[s].cat().is_target], seg=s, t=e["t"], t_utc=utc(e["t"]), M=e["M"],
                                        epoch=e["epoch"], mu=e["mu"], lam=e["lam"], h_days=e["h"],
                                        triggered=e["triggered"], const_bg=e["const_bg"], excess_bg=e["excess_bg"],
                                        status=f["status"])))
    T = pd.DataFrame(rows)
    T.to_csv(out / "segments.csv", index=False)
    ev = pd.concat(ev, ignore_index=True) if ev else pd.DataFrame()
    ev.to_parquet(out / "event_probs.parquet", index=False)
    # agreement with the stage A labels (L set); only segments whose fit is ok
    L = stA[stA.set.eq("L")][["ID", "seg", "label", "cluster_id"]]
    j = ev[ev.status.eq("ok")].merge(L, on=["ID", "seg"], how="left") if len(ev) else ev
    ag = []
    for s, g in j.groupby("seg", sort=False):
        for lab in LABELS:
            h = g[g.label.eq(lab)]
            ag.append(dict(catalog=a.name, seg=s, label=lab, n=len(h), excess_bg=h.excess_bg.mean() if len(h) else None,
                           triggered=h.triggered.mean() if len(h) else None,
                           const_bg=h.const_bg.mean() if len(h) else None))
        ag.append(dict(catalog=a.name, seg=s, label="not joined", n=int(g.label.isna().sum())))
    pd.DataFrame(ag).to_csv(out / "agreement.csv", index=False)
    cpu = sum(pickle.load(open(p, "rb"))["cpu_s"] for p in (out / "jobs").glob("*.pkl"))
    meta = dict(catalog=a.catalog, catalog_md5=C.md5(a.catalog), name=a.name, label=a.label,
                rules="workflow/12_cascade_driven/RULES_minimal.md section 5 and the ETAS interval of section 6",
                rules_md5=C.md5(HERE / "RULES_minimal.md"), code_commit=git("rev-parse", "HEAD"),
                script_md5=C.md5(__file__), script_dirty=bool(git("status", "--porcelain", "--", Path(__file__).name)),
                epochs=a.epochs, epochs_md5=C.md5(a.epochs), gaps=a.gaps, gaps_md5=C.md5(a.gaps),
                stagea_mc_epochs=str(Path(a.stagea) / a.name / "mc_epochs.csv"),
                stagea_mc_epochs_md5=C.md5(Path(a.stagea) / a.name / "mc_epochs.csv"),
                stagea_labels_md5=C.md5(Path(a.stagea) / a.name / "events_labels.parquet"), n_E0=len(E),
                settings=dict(NW=NW, HMIN_days=HMIN, TOL=TOL, MAXR=MAXR, GRID_days=GRID, TRUNC_h=TRUNC,
                              tmem=ET.TMEM, nboot=a.nboot, cap=f"{TS.CAP_X} x max(n_target, 50)"),
                seeds=f"{SEED0[a.name]} + 1000 * SEG_ORDER index + k (bootstrap k = 1..{a.nboot}), + 999 (noise floor)",
                segments=segs, nproc=a.nproc, cpu_s_jobs=cpu, wall_s_this_call=time.time() - w0,
                iteration_traces_diagnostic={s: fits[s].get("trace") for s in fits},   # not values where status != ok
                errors={p.stem: q.get("tb", q["status"]) for p in (out / "jobs").glob("*.pkl")
                        for q in [pickle.load(open(p, "rb"))] if q["status"].startswith("error")},
                written=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    log(out, f"tables written; {cpu / 3600:.2f} core-h in jobs")


# ---------------------------------------------------------------- combine
def combine(a):
    root = Path(a.root)
    T = pd.concat([pd.read_csv(root / n / "segments.csv") for n in a.names if (root / n / "segments.csv").exists()],
                  ignore_index=True)
    T.to_csv(root / "excess_all.csv", index=False)
    # stationary parameters: three catalogs, then the stopped S1 v4B run (fit -> st only; no p-value, D-B187)
    P = []
    for r in T.itertuples():
        P.append(dict(seg=r.seg, source=r.catalog, n_fits=1, n_converged=int(r.st_converged == True), Mc=r.Mc_s,
                      n_target=r.n_target, **{q: getattr(r, f"st_{q}") for q in ("mu", "K", "alpha", "c", "p", "br")}))
    s1 = []
    for f in sorted(Path(a.s1, "runs").glob("*/*.json")):
        d = json.load(open(f))
        st = (d.get("fit") or {}).get("st")
        if st:
            s1.append(dict(setting=d["setting"], run=d["run"], seg=d["seg"], Mc=d["Mc"], n_target=d["n_target"],
                           converged=bool(st["converged"]), **{q: st[q] for q in ("mu", "K", "alpha", "c", "p", "br")}))
    s1 = pd.DataFrame(s1)
    for (s, run), g in s1.groupby(["seg", "run"]):
        d = dict(seg=s, source=f"S1 v4B {run} run", n_fits=len(g), n_settings=g.setting.nunique(),
                 n_converged=int(g.converged.sum()), Mc=g.Mc.median(), Mc_min=g.Mc.min(), Mc_max=g.Mc.max(),
                 n_target=g.n_target.median())
        for q in ("mu", "K", "alpha", "c", "p", "br"):
            d[q], d[f"{q}_min"], d[f"{q}_max"] = g[q].median(), g[q].min(), g[q].max()
        P.append(d)
    P = pd.DataFrame(P)
    P["o"] = P.seg.map(C.SEG_ORDER.index)
    P.sort_values(["o", "source"]).drop(columns="o").to_csv(root / "etas_params.csv", index=False)
    # known answers
    K = []
    for n in a.names:
        p = root / n / "event_probs.parquet"
        if not p.exists():
            continue
        e = pd.read_parquet(p)
        for name, s, t0, t1 in (("AX 2015-04-24 UTC", "AX", "2015-04-24", "2015-04-25"),
                                ("GP 2014-03-10 to 2014-04-10 UTC (both days included)", "GP", "2014-03-10", "2014-04-11")):
            g = e[e.seg.eq(s) & (e.t >= C.day(t0)) & (e.t < C.day(t1))]
            st = T[(T.catalog == n) & (T.seg == s)].status
            okfit = len(st) and st.iloc[0] == "ok"
            jp = root / n / "jobs" / f"{s}_real_000.pkl"          # target count also where the fit is an error
            tt = pickle.load(open(jp, "rb")).get("events", {}).get("t", np.zeros(0)) if jp.exists() else np.zeros(0)
            nt = int(((tt >= C.day(t0)) & (tt < C.day(t1))).sum())
            K.append(dict(catalog=n, case=name, seg=s, n_target=nt, fit_status=st.iloc[0] if len(st) else "none",
                          excess_bg=g.excess_bg.mean() if okfit and len(g) else None,
                          triggered=g.triggered.mean() if okfit and len(g) else None,
                          const_bg=g.const_bg.mean() if okfit and len(g) else None))
    pd.DataFrame(K).to_csv(root / "known_answers_etas.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--catalog", required=True)
    r.add_argument("--name", required=True, choices=sorted(SEED0))
    r.add_argument("--label", required=True)
    r.add_argument("--epochs", required=True)
    r.add_argument("--gaps", required=True)
    r.add_argument("--stagea", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--nboot", type=int, default=0)
    r.add_argument("--nproc", type=int, default=19)
    r.add_argument("--budget-h", type=float, default=15.0)
    c = sp.add_parser("combine")
    c.add_argument("--root", required=True)
    c.add_argument("--s1", required=True)
    c.add_argument("--names", nargs="+", default=["v6.3", "v6.1", "v4B"])
    a = ap.parse_args()
    run(a) if a.cmd == "run" else combine(a)


if __name__ == "__main__":
    main()
