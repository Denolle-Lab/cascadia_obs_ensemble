import sys, os
sys.path.insert(0, "/home/mdenolle/wt_cascade/workflow/12_cascade_driven")
import numpy as np
import s1_synth as SY, s1_etas as E, s1_tests as TS
for seed in (11, 12, 13):
    cfg = dict(scen="S0", N=1000, n_br=0.45, f=0.0, h=1.3, variant="base")
    rng = np.random.default_rng(seed)
    pool = SY.gr_pool(np.random.default_rng(seed + 7), mc=SY.MC - 0.5)
    seg, info = SY.generate(cfg, rng, pool)
    st = E.fit_stationary(seg.cat())
    for noise in (True, False):
        n = [TS.null_seg(seg, st, rng, space=False, mag_noise=noise).n_target for _ in range(40)]
        ms = [len(TS.mainshocks(TS.null_seg(seg, st, rng, space=True, mag_noise=noise))) for _ in range(20)]
        print(seed, "obs n", seg.n_target, "obs ms", len(TS.mainshocks(seg)), "noise", noise, "null n mean",
              round(np.mean(n)), "null ms mean", round(np.mean(ms), 1), "br", round(st["br"], 3), flush=True)
