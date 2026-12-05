"""Diagnostic (synthetic only): why do T2-T4 reject S0 catalogs? Vary the simulation threshold (hidden events below
Mc) and the magnitude error. S0, N = 1000."""
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, "/home/mdenolle/wt_cascade/workflow/12_cascade_driven")
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
import s1_synth as SY, s1_etas as E, s1_tests as TS

def gen(dm, sig, N, seed):
    rng = np.random.default_rng(seed)
    pool = SY.gr_pool(np.random.default_rng(seed + 7), mc=SY.MC - dm)
    K = SY.k_from_n(0.45, pool, SY.ALPHA)
    ntot = N * 10 ** (dm * SY.BVAL)
    mu = ntot * 0.55 / SY.T_WIN
    sim = E.simulate(K, SY.ALPHA, SY.C, SY.P, SY.MC - dm, -SY.T_BURN, SY.T_WIN, pool, rng, mu=mu,
                     max_events=int(40 * ntot))
    n = len(sim["t"]); tx, ty = np.zeros(n), np.zeros(n)
    P, M = sim["parent"], sim["M"]
    reg = P == -1
    tx[reg] = rng.uniform(0, SY.L_SEG, reg.sum()); ty[reg] = rng.normal(0, SY.Y_SD, reg.sum())
    known = reg.copy()
    while not known.all():
        todo = np.where(~known & (P >= 0))[0]; todo = todo[known[P[todo]]]
        if len(todo) == 0: break
        TS._off(tx, ty, todo, tx[P[todo]], ty[P[todo]], M[P[todo]], rng); known[todo] = True
    h = 1.3
    x = tx + h * rng.standard_normal(n); y = ty + h * rng.standard_normal(n)
    Mo = M + sig * rng.standard_normal(n)
    keep = Mo >= SY.MC; t = sim["t"]
    seg = TS.Seg(name="S0", t=t[keep], M=Mo[keep], x=x[keep], y=y[keep], herr=np.full(keep.sum(), h),
                 is_target=t[keep] >= 0, T0=0.0, T1=SY.T_WIN, Mc=SY.MC, edges=list(SY.EDGES), sigma_m=sig,
                 w_seis=SY.W_SEIS)
    return seg, rng

def one(cfg):
    t0 = time.time()
    seg, rng = gen(cfg["dm"], cfg["sig"], cfg["N"], cfg["seed"])
    out = dict(cfg, n=int(seg.n_target))
    try:
        r1, st, refits = TS.t1(seg, rng, bmax=20, hseq=5)
        st2, refits2, wins = TS.calm_fit(seg, st, r1, rng, refits1=refits)
        o2, o3, o4, _ = TS.t234(seg, st2, refits2, rng, b=100, bg_w=TS.bg_weights(seg, st2))
        out.update(alpha=st2["alpha"], br=st2["br"], p_om=st2["p"])
        for T, o in (("T2", o2), ("T3", o3), ("T4", o4)):
            out.update({f"{T}_{k}": v for k, v in o.items() if not isinstance(v, (list, dict))})
    except Exception as e:
        out["error"] = repr(e)
    out["sec"] = round(time.time() - t0)
    return out

if __name__ == "__main__":
    E.lib()
    cfgs = []
    k = 0
    for name, dm, sig in (("A_hidden_noise", 0.5, 0.2), ("B_nohidden_noise", 0.0, 0.2),
                          ("C_nohidden_nonoise", 0.0, 0.0), ("D_hidden_nonoise", 0.5, 0.0)):
        for r in range(16):
            cfgs.append(dict(var=name, dm=dm, sig=sig, N=1000, seed=777000 + r))   # same seeds across variants
    outf = open(sys.argv[1], "a")
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for fu in as_completed([ex.submit(one, c) for c in cfgs]):
            r = fu.result()
            outf.write(json.dumps({a: (b.item() if hasattr(b, "item") else b) for a, b in r.items()}, default=str) + "\n")
            outf.flush()
    print("done")
