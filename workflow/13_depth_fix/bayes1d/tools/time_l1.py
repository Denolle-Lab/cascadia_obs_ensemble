"""Stage L1 time tests: CPU seconds per level-sweep against events, picks and terms, for the B3 cost projection.

  python tools/time_l1.py --data <dataset.npz> --truth <truth.json> --out <csv> [--sizes 1,4,10 --twins 0,1]
      [--sweeps 30] [--seed 20261211]

Builds data sets in memory (nothing is written but the table): the events of the input data set replicated m times
with jittered epicentres (+-8 km) and depths (+-1 km) inside the hypocentre prior, each copy with the station-phase set
of its original; with twins, every station gets a twin 10 km away (same surface depth and group), each pick goes to the
original or the twin at random and 20 % of the picks are copied to the other one of the pair (about 1.2 m times the
input picks and twice the terms). Times are exact from the truth column plus the true terms (a twin takes its
original's terms), an origin-time offset and Gaussian pick noise. One level at beta = 1, the L1 settings (10 plain and
5 joint column moves, 1 hypocentre move, 2 shifts, Gibbs draws, noise move), started at the true column and the jittered
hypocentres; the column is either the truth or the same profile carried by 12 nodes (more layers, same velocities).
Per row: events, picks, terms, nodes, CPU s per full sweep, forward share. Private: synthetic on the geometry of an
unpublished pick set; the table stays in the private run folder.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
from bayes1d.data import Dataset  # noqa: E402
from bayes1d.model import profile  # noqa: E402
from run_chains import build, load  # noqa: E402
from run_l1 import config  # noqa: E402


def scaled(d, surf, box, truth, m, twins, rng, sm0):
    tz = np.array(truth["nodes_z"], float), np.array(truth["nodes_vp"], float), np.array(truth["nodes_r"], float)
    ns = d.n_sta
    sx, sy, sw, sg = d.sta_x, d.sta_y, d.sta_w, d.sta_group
    names = list(d.sta_names)
    if twins:
        sx, sy = np.concatenate((sx, sx + 7.07)), np.concatenate((sy, sy + 7.07))
        sw, sg = np.concatenate((sw, sw)), np.concatenate((sg, sg))
        names = names + [f"{n}_tw" for n in names]
    ex, ey, ez, pe, ps, pp, perr = [], [], [], [], [], [], []
    hp = sm0.hp
    for rep in range(m):
        for i in range(d.n_ev):
            for _ in range(1000):
                x = truth["ev_x"][i] + (rng.uniform(-8, 8) if rep else 0.0)
                y = truth["ev_y"][i] + (rng.uniform(-8, 8) if rep else 0.0)
                z = truth["ev_z"][i] + (rng.uniform(-1, 1) if rep else 0.0)
                if hp.inside(np.array([x]), np.array([y]), np.array([z]))[0]:
                    break
            e = len(ex)
            ex.append(x)
            ey.append(y)
            ez.append(z)
            mk = np.flatnonzero(d.pk_ev == i)
            for j in mk:
                s = int(d.pk_sta[j])
                if twins:
                    s2 = s + ns if rng.uniform() < 0.5 else s
                    pe.append(e), ps.append(s2), pp.append(int(d.pk_ph[j])), perr.append(float(d.pk_err[j]))
                    if rng.uniform() < 0.2:
                        pe.append(e), ps.append(s + ns if s2 == s else s), pp.append(int(d.pk_ph[j]))
                        perr.append(float(d.pk_err[j]))
                else:
                    pe.append(e), ps.append(s), pp.append(int(d.pk_ph[j])), perr.append(float(d.pk_err[j]))
    pe, ps, pp, perr = (np.array(a) for a in (pe, ps, pp, perr))
    ex, ey, ez = np.array(ex), np.array(ey), np.array(ez)
    tau_full = np.array(truth["tau"], float)
    tau_pick = tau_full[2 * (ps % ns) + pp]
    d2 = Dataset(np.array(names), sx, sy, sw, sg, d.group_names, np.array([f"E{k}" for k in range(ex.size)]),
                 pe, ps, pp, np.zeros(pe.size), perr, d.lat0, d.lon0)
    sm = build(sm0.cfg, d2, surf, box, np.random.default_rng(0))
    T = sm.predict(*tz, ex, ey, ez)
    d2.pk_t[:] = T + tau_pick + rng.normal(0, 1.0, ex.size)[pe] + perr * rng.standard_normal(pe.size)
    return d2, (ex, ey, ez), tz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", default="1,4,10")
    ap.add_argument("--twins", default="0,1")
    ap.add_argument("--sweeps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261211)
    a = ap.parse_args()
    d, surf, box = load(a.data)
    truth = json.loads(Path(a.truth).read_text())
    cfg = config()
    cfg["settings"].update(n_temps=1, t_max=1.0, n_redraw=0)
    sm0 = build(cfg, d, surf, box, np.random.default_rng(0))
    sm0.cfg = cfg
    rows = []
    for twins in (int(t) for t in a.twins.split(",")):
        for m in (int(s) for s in a.sizes.split(",")):
            rng = np.random.default_rng([a.seed, m, twins])
            d2, (ex, ey, ez), tz = scaled(d, surf, box, truth, m, twins, rng, sm0)
            for ncol in ("truth", "12 nodes"):
                if ncol == "truth":
                    z, vp, r = tz
                else:
                    z = np.sort(np.concatenate((tz[0], np.linspace(0.3, 30.0, 8))))
                    vpp, vsp = profile(tz[0], tz[1], tz[2], z)
                    z, vp, r = z, vpp, vpp / vsp
                sm = build(cfg, d2, surf, box, np.random.default_rng(1))
                sm.cfg = cfg
                tau = np.array(truth["tau"], float)[sm.term_ids % (2 * d.n_sta)]
                st = dict(z=z.copy(), vp=vp.copy(), r=r.copy(), hx=ex.copy(), hy=ey.copy(), hz=ez.copy(), tau=tau,
                          mu=np.zeros(sm.nH), sig=np.full(sm.nH, 0.5), lam=np.ones(2))
                c0 = time.process_time()
                sm.run(3, 0, 0, 1, np.arange(0.0, 40.0001, 0.05), states0=[st])
                c_warm = time.process_time() - c0
                st2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()}
                sm.timing = {"forward_s": 0.0, "n_forward": 0}
                c0 = time.process_time()
                res = sm.run(0, a.sweeps, 0, 1, np.arange(0.0, 40.0001, 0.05), states0=[st2])
                c = time.process_time() - c0
                rows.append(dict(replicas=m, twins=bool(twins), events=int(d2.n_ev), picks=int(d2.n_pk),
                                 terms=int(sm.nT), column=ncol, nodes=int(z.size), sweeps=a.sweeps,
                                 cpu_s_per_sweep=c / a.sweeps, cpu_s_per_warm_sweep=c_warm / 3,
                                 forward_share=sm.timing["forward_s"] / c,
                                 forward_calls_per_sweep=sm.timing["n_forward"] / a.sweeps,
                                 final_k=int(res["final_state"]["z"].size)))
                print(json.dumps(rows[-1]), flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
