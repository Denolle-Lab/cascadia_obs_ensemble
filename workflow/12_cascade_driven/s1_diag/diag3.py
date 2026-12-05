"""Diagnostic 2 (synthetic only): source of the T4 (and T3) bias under S0 once the null adds no second magnitude
error. G1 study generator + null without extra error (refits); G5 same, single fit; G2-G4 generator without hidden
events or magnitude error: null with the true parameters / single fit / refits."""
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, "/home/mdenolle/wt_cascade/workflow/12_cascade_driven")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
import s1_synth as SY, s1_etas as E, s1_tests as TS
from diag_hidden import gen

def one(cfg):
    t0 = time.time()
    seg, rng = gen(cfg["dm"], cfg["sig"], cfg["N"], cfg["seed"])
    out = dict(cfg, n=int(seg.n_target))
    try:
        if cfg["null"] == "true":
            pool = SY.gr_pool(np.random.default_rng(cfg["seed"] + 7), mc=SY.MC)
            mu = cfg["N"] * 0.55 / SY.T_WIN
            st = dict(K=SY.k_from_n(0.45, pool, SY.ALPHA), alpha=SY.ALPHA, c=SY.C, p=SY.P, mu_e=[mu] * 4,
                      mu=mu, edges=list(SY.EDGES))
            refits = []
        else:
            r1, st, refits = TS.t1(seg, rng, bmax=20, hseq=5)
            st, refits, wins = TS.calm_fit(seg, st, r1, rng, refits1=refits)
            if cfg["null"] == "fit":
                refits = []
        out.update(alpha=st["alpha"], p_om=st["p"])
        nn = [TS.null_seg(seg, st, rng, space=False, mag_noise=False).n_target for _ in range(10)]
        out["null_n_ratio"] = float(np.mean(nn) / seg.n_target)
        o2, o3, o4, _ = TS.t234(seg, st, refits, rng, b=100, bg_w=TS.bg_weights(seg, st), mag_noise=False)
        for T, o in (("T2", o2), ("T3", o3), ("T4", o4)):
            out.update({f"{T}_{k}": v for k, v in o.items() if not isinstance(v, (list, dict))})
    except Exception as e:
        import traceback
        out["error"] = traceback.format_exc()[-600:]
    out["sec"] = round(time.time() - t0)
    return out

if __name__ == "__main__":
    E.lib()
    cfgs = []
    for name, dm, sig, null, N, nrep in (("H1_study_refits_1000", 0.5, 0.2, "refits", 1000, 64), ("H1b_study_refits_2000", 0.5, 0.2, "refits", 2000, 48),
                                         ("H2_clean_true", 0.0, 0.0, "true", 1000, 48),
                                         ("H3_clean_refits", 0.0, 0.0, "refits", 1000, 48)):
        for r in range(nrep):
            cfgs.append(dict(var=name, dm=dm, sig=sig, null=null, N=N, seed=999000 + r))
    outf = open(sys.argv[1], "a")
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for fu in as_completed([ex.submit(one, c) for c in cfgs]):
            r = fu.result()
            outf.write(json.dumps({a: (b.item() if hasattr(b, "item") else b) for a, b in r.items()}, default=str) + "\n")
            outf.flush()
    print("done")
