#!/usr/bin/env python3
"""S1 (D-B123): synthetic study, power and false-positive rates of T1-T4 (RULES_catalog_tests.md section 12).

Synthetic segment: 300 km straight segment, 1,340-day window (the length of W_s) split into four station epochs at
days 335, 700 and 1,065, 365-day burn-in that becomes the history. Cascade parameters from the literature (alpha 1.8,
c 0.01 day, p 1.15, branching ratio n), Gutenberg-Richter magnitudes b = 1 from Mc 2.0 to 6.5 observed with a
magnitude error of 0.2 and cut at Mc, epicentres observed with a location error h per coordinate. Scenarios in
section 12.1. Every replicate runs the exact test code of s1_tests.py on the synthetic catalog treated as one segment.

Run: python s1_synth.py [--workers 48] [--grid main|smoke|timing|p4_v61m] [--out DIR]
Outputs: DIR/replicates_partial.jsonl (one line per replicate, resumable), DIR/replicates.csv, DIR/run_meta.json.
The power table is made by s1_power.py.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import s1_etas as E
import s1_tests as TS

OUT = Path(os.environ.get("S1_SYN_OUT", "/wd1/mdenolle_data/paper_plan/cascade_driven/s1/synthetic"))
SEED = 2026120502
L_SEG, Y_SD = 300.0, 3.0
T_WIN, T_BURN = 1340.0, 365.0
EDGES = [0.0, 335.0, 700.0, 1065.0, T_WIN]
MC, MMAX, BVAL = 2.0, 6.5, 1.0
ALPHA, C, P = 1.8, 0.01, 1.15
SIGMA_M = 0.2
W_SEIS = 8.0
SCALE = 10 ** (0.5 * BVAL)
# study sizes of the simulations (12.2)
B1S, H1S, B2S = 100, 20, 200
SCEN_ID = {"S0": 0, "S1": 1, "S2": 2, "S3": 3, "S4": 4, "S5": 5, "S6": 6, "S7": 7}
# first replicate id of a grid (A5): ids, and so seeds (SEED + 1,000 x id + scenario index, pool seed + 7), of a later
# grid never meet those of the A2 grid "main" (ids 0-8,799)
ID0 = {"p4_v61m": 100_000}
# longest expected replicates first (A5; costs from the A2 seconds and the P-4 cost probes)
COST_FIRST = {"p4_v61m": [("S4", 2000), ("S7", 2000), ("S6", 2000), ("S5", 2000), ("S4", 200)]}


def gr_pool(rng, n=200000, mc=MC):
    beta = BVAL * np.log(10)
    u = rng.random(n)
    return mc - np.log(1 - u * (1 - np.exp(-beta * (MMAX - mc)))) / beta


def k_from_n(n_br, pool, alpha=ALPHA):
    return n_br / (E.omori_integral(C, P) * np.mean(np.exp(alpha * (pool - pool.min()))))


def forced_events(cfg, nf, rng):
    """Times (days) and true positions (km) of nf forced events (scenarios S1-S3)."""
    scen = cfg["scen"]
    if nf <= 0 or scen not in ("S1", "S2", "S3"):
        return np.zeros(0), np.zeros(0), np.zeros(0)
    n_ep = int(cfg.get("n_ep", 3))
    dur = float(cfg.get("dur", 3.0 if scen == "S1" else 10.0))
    parts = np.array_split(np.arange(nf), n_ep)
    ts, xs, ys = [], [], []
    for part in parts:
        m = len(part)
        if m == 0:
            continue
        x0 = rng.uniform(10, L_SEG - 10)
        y0 = rng.normal(0, Y_SD)
        t0 = rng.uniform(5, T_WIN - dur - 5)
        dt = dur * rng.random(m)
        if scen == "S1":                      # boxcar burst in a 5-km patch
            xx = x0 + rng.normal(0, 2.0, m)
            yy = y0 + rng.normal(0, 1.0, m)
        elif scen == "S2":                    # diffusive front r <= sqrt(4 pi D t)
            D = float(cfg.get("D", 1.0))
            R = np.sqrt(4 * np.pi * D * dt * 86400.0) / 1e3
            rr = R * np.sqrt(rng.random(m))
            th = 2 * np.pi * rng.random(m)
            xx, yy = x0 + rr * np.cos(th), y0 + rr * np.sin(th)
        else:                                 # S3 slip front along strike, events <= 1 km behind it
            v = float(cfg.get("v", 2.0))
            sgn = rng.choice([-1.0, 1.0])
            xx = x0 + sgn * (v * dt - rng.random(m))
            yy = y0 + rng.normal(0, 0.5, m)
        ts.append(t0 + dt)
        xs.append(xx)
        ys.append(yy)
    return np.concatenate(ts), np.concatenate(xs), np.concatenate(ys)


def generate(cfg, rng, pool):
    """One synthetic catalog as a TS.Seg (history = burn-in) and its truth."""
    scen, N, n_br, f, h = cfg["scen"], cfg["N"], cfg["n_br"], cfg["f"], cfg["h"]
    alpha = float(cfg.get("alpha", ALPHA))
    K = k_from_n(n_br, pool, alpha)
    # the simulation runs from Mc - 0.5 so that magnitude errors move events across Mc; SCALE events are simulated
    # for each event expected at or above Mc. f = forced background events / all events (offspring excluded).
    ntot = N * SCALE
    nf = int(round(f * ntot)) if scen in ("S1", "S2", "S3") else 0
    mu = max(ntot * (1 - n_br) - nf, 0.0) / T_WIN
    ft, fx, fy = forced_events(cfg, nf, rng)
    bg_mags = None
    if cfg.get("big", False) and len(ft):      # the largest event of the catalog inside a forced episode
        bg_mags = rng.choice(pool, len(ft))
        bg_mags[rng.integers(len(ft))] = 5.5
    p_choices = None
    if scen == "S4":
        ft, fx, fy = np.array([T_WIN / 2]), np.array([L_SEG / 2]), np.array([0.0])
        bg_mags = np.array([6.5])
        p_choices = [1.05, 1.4]
    sim = E.simulate(K, alpha, C, P, MC - 0.5, -T_BURN, T_WIN, pool, rng, mu=mu, bg_times=ft, bg_mags=bg_mags,
                     p_choices=p_choices, max_events=int(40 * N * SCALE))
    n = len(sim["t"])
    tx, ty = np.zeros(n), np.zeros(n)
    S, Pp, M = sim["src"], sim["parent"], sim["M"]
    reg = S == -1
    tx[reg] = rng.uniform(0, L_SEG, reg.sum())
    ty[reg] = rng.normal(0, Y_SD, reg.sum())
    fo = S >= 0
    tx[fo], ty[fo] = fx[S[fo]], fy[S[fo]]
    known = reg | fo
    while not known.all():
        todo = np.where(~known & (Pp >= 0))[0]
        todo = todo[known[Pp[todo]]]
        if len(todo) == 0:
            break
        TS._off(tx, ty, todo, tx[Pp[todo]], ty[Pp[todo]], M[Pp[todo]], rng)
        known[todo] = True
    x = tx + h * rng.standard_normal(n)
    y = ty + h * rng.standard_normal(n)
    Mo = M + SIGMA_M * rng.standard_normal(n)
    keep = Mo >= MC
    t = sim["t"]
    if scen == "S6":       # missing events: Helmstetter Mc(t) after M >= 4.5, and 120 s blind time after larger events
        miss = np.zeros(n, bool)
        big = np.where(M >= 4.5)[0]
        for i in big:
            dt = t - t[i]
            sel = (dt > 0) & (dt < 30)
            miss[sel] |= Mo[sel] < M[i] - 4.5 - 0.75 * np.log10(np.maximum(dt[sel], 1e-6))
        o = np.argsort(t)
        dtp = np.r_[np.inf, np.diff(t[o])]
        miss_o = (dtp < 120 / 86400.0) & (Mo[o] < np.r_[-9, Mo[o][:-1]])
        miss[o[miss_o]] = True
        keep &= ~miss
    if scen == "S7":       # detection steps: in epochs 2 and 4, events below Mc + 0.3 detected with probability 0.5
        ep = np.searchsorted(EDGES, t, side="right") - 1
        low = (Mo < MC + 0.3) & np.isin(ep, [1, 3])
        keep &= ~(low & (rng.random(n) < 0.5))
    seg = TS.Seg(name=scen, t=t[keep], M=Mo[keep], x=x[keep], y=y[keep], herr=np.full(keep.sum(), h),
                 is_target=t[keep] >= 0, T0=0.0, T1=T_WIN, Mc=MC, edges=list(EDGES), sigma_m=SIGMA_M, w_seis=W_SEIS)
    tg = (t >= 0) & keep
    true_forced = float(fo[tg].mean()) if tg.any() else np.nan
    return seg, dict(n_events=int(seg.n_target), true_forced=true_forced, exploded=bool(sim["exploded"]), K=K,
                     mu=mu)


def run_rep(cfg):
    t0 = time.time()
    rng = np.random.default_rng(cfg["seed"])
    pool = gr_pool(np.random.default_rng(cfg["seed"] + 7), mc=MC - 0.5)
    out = dict(cfg)
    try:
        seg, info = generate(cfg, rng, pool)
        out.update(info)
        if seg.n_target < 20:
            out["error"] = "too few events"
            return out
        r1, st, refits = TS.t1(seg, rng, bmax=cfg.get("b1", B1S), hseq=cfg.get("h1", H1S))
        if st is not None:
            st2, refits2, wins = TS.calm_fit(seg, st, r1, rng, refits1=refits)
            out["n_calm_windows"] = len(wins)
            out["calm_alpha"] = st2["alpha"]
            out["calm_br"] = st2["br"]
        r1.pop("windows", None)
        out.update({f"T1_{k}": v for k, v in r1.items()})
        if st is not None:
            o2, o3, o4, _ = TS.t234(seg, st2, refits2, rng, b=cfg.get("b2", B2S), bg_w=TS.bg_weights(seg, st2))
            for T, o in (("T2", o2), ("T3", o3), ("T4", o4)):
                out.update({f"{T}_{k}": v for k, v in o.items() if not isinstance(v, (list, dict))})
    except Exception:
        out["error"] = traceback.format_exc()[-800:]
    out["sec"] = round(time.time() - t0, 1)
    return out


def grid(kind):
    rows = []

    def add(n_rep, **kw):
        base = dict(scen="S0", N=400, n_br=0.45, f=0.0, h=1.3, variant="base")
        base.update(kw)
        for r in range(n_rep):
            rows.append(dict(base, rep=r))

    if kind == "smoke":
        for scen, f in (("S0", 0.0), ("S1", 0.2), ("S2", 0.2), ("S6", 0.0)):
            add(2, scen=scen, N=400, f=f, b1=30, b2=40)
    elif kind == "timing":
        for scen, f in (("S0", 0.0), ("S1", 0.1), ("S3", 0.2), ("S7", 0.0)):
            add(2, scen=scen, N=1000, f=f)
            add(1, scen=scen, N=2000, f=f)
    elif kind == "p4_v61m":
        # Amendment A5 (P-4; PI answer to Q7, option B, ledger EL-072): S4-S7 as 12.1 runs them at 400 and 1,000, at
        # the two cells of the v4B run with v6.1 magnitudes that A2 did not simulate. Scenarios and parameters frozen
        # at 0804c68a; only N is new. S4 at N = 200 has 200 replicates: calibrate_p needs 30 testable ones, and T1 was
        # testable in 57 of 100 S4 catalogs at N = 400.
        for N in (200, 2000):
            add(200 if N == 200 else 100, scen="S4", N=N)
            add(100, scen="S5", N=N, alpha=1.0, n_br=0.8, variant="alpha1.0")
            add(100, scen="S5", N=N, alpha=1.2, n_br=0.8, variant="alpha1.2")
            add(100, scen="S6", N=N)
            add(100, scen="S7", N=N)
    else:
        # false-positive rates
        for N in (200, 400, 700, 1000, 2000):
            add(200 if N < 2000 else 100, scen="S0", N=N)
        for N in (400, 1000):
            add(100, scen="S4", N=N)
            add(100, scen="S5", N=N, alpha=1.0, n_br=0.8, variant="alpha1.0")
            add(100, scen="S5", N=N, alpha=1.2, n_br=0.8, variant="alpha1.2")
            add(100, scen="S6", N=N)
            add(100, scen="S7", N=N)
        # power, main grid
        for scen in ("S1", "S2", "S3"):
            for f in (0.05, 0.1, 0.2, 0.4):
                for N in (200, 400, 700, 1000, 2000):
                    add(100 if N < 2000 else 50, scen=scen, N=N, f=f)
        # forcing variants at f = 0.2
        for N in (400, 1000):
            add(50, scen="S1", N=N, f=0.2, dur=1 / 24, variant="dur1h")
            add(50, scen="S1", N=N, f=0.2, dur=60.0, variant="dur60d")
            add(50, scen="S1", N=N, f=0.2, n_ep=30, dur=0.5, variant="30ep")
            add(50, scen="S1", N=N, f=0.2, big=True, variant="bigInBurst")
            add(50, scen="S2", N=N, f=0.2, D=0.1, variant="D0.1")
            add(50, scen="S2", N=N, f=0.2, D=10.0, variant="D10")
            add(50, scen="S3", N=N, f=0.2, v=0.25, variant="v0.25")
            add(50, scen="S3", N=N, f=0.2, v=20.0, variant="v20")
        # branching ratio and location error at N = 1000
        for scen, f in (("S1", 0.2), ("S2", 0.2), ("S3", 0.2)):
            for nb in (0.1, 0.7):
                add(50, scen=scen, N=1000, f=f, n_br=nb, variant=f"n{nb}")
        for scen, f in (("S0", 0.0), ("S1", 0.2), ("S2", 0.2), ("S3", 0.2)):
            for h in (0.7, 2.5):
                add(50, scen=scen, N=1000, f=f, h=h, variant=f"h{h}")
    for k, r in enumerate(rows):
        r["id"] = ID0.get(kind, 0) + k
        r["seed"] = SEED + 1000 * r["id"] + SCEN_ID[r["scen"]]
    return rows


def order_todo(todo, kind):
    """Submission order. A grid in COST_FIRST starts its longest expected replicates first (A5); the others keep the
    fixed random order of A2, so that interim tables cover every cell of the grid."""
    if kind in COST_FIRST:
        rank = {c: i for i, c in enumerate(COST_FIRST[kind])}
        return sorted(todo, key=lambda r: (rank.get((r["scen"], r["N"]), len(rank)), r["id"]))
    order = np.random.default_rng(SEED).permutation(len(todo))
    return [todo[i] for i in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--grid", default="main")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = grid(a.grid)
    done_f = out / "replicates_partial.jsonl"
    done = set()
    if done_f.exists():
        for line in done_f.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    todo = [r for r in rows if r["id"] not in done]
    todo = order_todo(todo, a.grid)
    print(f"{len(rows)} replicates, {len(todo)} to run, {a.workers} workers", flush=True)
    t0 = time.time()
    E.lib()          # compile once before forking
    with ProcessPoolExecutor(max_workers=a.workers) as ex, open(done_f, "a") as fh:
        futs = [ex.submit(run_rep, r) for r in todo]
        for k, fu in enumerate(as_completed(futs)):
            r = fu.result()
            fh.write(json.dumps({kk: (vv if not isinstance(vv, (np.floating, np.integer, np.bool_)) else vv.item())
                                 for kk, vv in r.items()}, default=str) + "\n")
            fh.flush()
            if k % 200 == 0:
                print(f"{k + 1}/{len(todo)} done, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame([json.loads(x) for x in done_f.read_text().splitlines()])
    df.to_csv(out / "replicates.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps(dict(grid=a.grid, n=len(df), seed=SEED, B1S=B1S, H1S=H1S, B2S=B2S,
                                                       sec=round(time.time() - t0), written=time.strftime(
                                                           "%Y-%m-%d %H:%M:%S %Z")), indent=1))
    print("done", len(df), flush=True)


if __name__ == "__main__":
    main()
