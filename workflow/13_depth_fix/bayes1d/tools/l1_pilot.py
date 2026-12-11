"""Stage L1 pilot reader: swap rates, CPU rate per level-sweep, and the acceptance a prior-redraw move would have at the
hottest levels (measured on the stored final states, not applied).

  python tools/l1_pilot.py --chain <dir>/pilot_<arm>_r<r>/chain_1 --n-draws 1000 --n-hot 3 --out <csv prefix>

For each of the n_hot hottest levels' final states: n_draws independent draws from the prior of (a) the column alone
and (b) the column and every hypocentre; the terms and hyper-means are integrated out at the level's beta (as in every
collapsed move), so the acceptance probability of an independence move with the prior as proposal is
min(1, exp(lm(proposal) - lm(current))) (prior and proposal densities cancel). sigma and lambda are kept.
Writes <out>_redraw.csv (one row per level and variant) and <out>_swaps.csv; prints one JSON summary.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
from bayes1d.model import nodes_to_layers  # noqa: E402
from run_chains import build, load  # noqa: E402
from run_l1 import config  # noqa: E402


def prior_column(sm, rng):
    cp = sm.cp
    while True:
        k = int(rng.integers(cp.kmin, cp.kmax + 1))
        z = rng.uniform(0.0, cp.zmax, k)
        lo, hi, rlo, rhi = cp.envelope.bounds(z)
        vp, r = rng.uniform(lo, hi), rng.uniform(rlo, rhi)
        try:
            nodes_to_layers(z, vp, r)
            return z, vp, r
        except ValueError:
            continue


def prior_hypocentres(sm, rng, n):
    hp = sm.hp
    zlo = float(np.min(hp.surface.w)) + hp.min_bsf
    out = np.empty((n, 3))
    i = 0
    while i < n:
        x, y = rng.uniform(hp.x_lo, hp.x_hi), rng.uniform(hp.y_lo, hp.y_hi)
        z = rng.uniform(zlo, hp.z_max)
        if hp.inside(np.array([x]), np.array([y]), np.array([z]))[0]:
            out[i] = (x, y, z)
            i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", required=True, help="chain stem (without .npz)")
    ap.add_argument("--n-draws", type=int, default=1000)
    ap.add_argument("--n-hot", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = json.loads(Path(a.chain + ".manifest.json").read_text())
    lv = np.load(a.chain + "_levels.npz")
    ch = np.load(a.chain + ".npz")
    betas = lv["betas"]
    nt = betas.size
    d, surf, box = load(man["data"]["path"])
    cfg = config()
    cfg["settings"].update({k: man["settings"][k] for k in ("n_temps", "t_max", "level_rng", "forward")})
    cfg["envelope"] = man["column_prior"]["envelope"]
    tp = man["term_prior"]
    cfg["informative"] = {str(k): v for k, v in tp["informative"].items()}
    rng = np.random.default_rng(a.seed)
    sm = build(cfg, d, surf, box, np.random.default_rng(0))
    rows = []
    for j in range(nt - a.n_hot, nt):
        st = {k.split("__", 1)[1]: lv[k] for k in lv.files if k.startswith(f"L{j:02d}__")}
        beta = float(betas[j])
        T = sm.predict(st["z"], st["vp"], st["r"], st["hx"], st["hy"], st["hz"])
        lm0 = sm.log_marginal_terms(st, T, beta)[0]
        ll0 = float(sm.ev_loglik(T, st["tau"], st["lam"]).sum())
        for variant in ("column", "column+hypocentres"):
            dl = np.empty(a.n_draws)
            for i in range(a.n_draws):
                z, vp, r = prior_column(sm, rng)
                hx, hy, hz = st["hx"], st["hy"], st["hz"]
                if variant != "column":
                    h = prior_hypocentres(sm, rng, d.n_ev)
                    hx, hy, hz = h[:, 0], h[:, 1], h[:, 2]
                st2 = dict(st, z=z, vp=vp, r=r, hx=hx, hy=hy, hz=hz)
                T2 = sm.predict(z, vp, r, hx, hy, hz)
                dl[i] = sm.log_marginal_terms(st2, T2, beta, col=(z, vp, r))[0] - lm0
            acc = np.exp(np.minimum(dl, 0.0))
            rows.append(dict(level=j, T=1.0 / beta, beta=beta, variant=variant, n_draws=a.n_draws, ll_current=ll0,
                             mean_accept=float(acc.mean()), max_accept=float(acc.max()),
                             n_accept_ge_1e3=int((acc >= 1e-3).sum()),
                             dlm_median=float(np.median(dl)), dlm_p99=float(np.percentile(dl, 99)),
                             dlm_max=float(dl.max())))
    red = pd.DataFrame(rows)
    red.to_csv(a.out + "_redraw.csv", index=False)
    acc_sw = ch["swap__accepted"] / np.maximum(ch["swap__proposed"], 1)
    lvl_ll = ch["trace__ll_levels"][-1]
    # swap rate after the warm stage, from the cumulative rates printed in the log (2 decimals) at the end of the
    # warm stage and at the end (each pair is proposed every other sweep)
    warm, n_sw = int(man["warm"]), int(man["timing"]["sweeps"])
    rates = {}
    for line in Path(a.chain + ".log").read_text().splitlines():
        for it in (warm, n_sw):
            if f"sweep {it}/{n_sw} " in line and " swap " in line:
                rates[it] = np.array(line.split(" swap ")[1].split(" ll_levels")[0].split(), float)
    acc_post = ((rates[n_sw] * (n_sw // 2) - rates[warm] * (warm // 2)) / ((n_sw - warm) // 2)
                if warm in rates and n_sw in rates else np.full(nt - 1, np.nan))
    sw = pd.DataFrame(dict(pair=np.arange(nt - 1), T_lo=1 / betas[:-1], T_hi=1 / betas[1:], swap_rate=acc_sw,
                           swap_rate_after_warm=acc_post, ll_lo_end=lvl_ll[:-1], ll_hi_end=lvl_ll[1:]))
    sw.to_csv(a.out + "_swaps.csv", index=False)
    tm = man["timing"]
    level_sweeps = int(tm["sweeps"]) * nt
    summ = dict(chain=a.chain, arm=man["arm"], realisation=man["realisation"], n_temps=nt, t_max=float(1 / betas[-1]),
                sweeps=int(tm["sweeps"]), warm=man["warm"], cpu_s=tm["cpu_s_process"], wall_s=tm["wall_s"],
                cpu_ms_per_level_sweep=1e3 * tm["cpu_s_process"] / level_sweeps,
                wall_ms_per_level_sweep=1e3 * tm["wall_s"] / level_sweeps,
                swap_min=float(acc_sw.min()), swap_median=float(np.median(acc_sw)),
                swap_min_after_warm=float(np.nanmin(acc_post)), swap_median_after_warm=float(np.nanmedian(acc_post)),
                round_trips=man["round_trips"],
                redraw_mean_accept_hottest={r["variant"]: r["mean_accept"] for r in rows if r["level"] == nt - 1})
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
