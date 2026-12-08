"""Characterization v4B: does the eta0 threshold move when the GMM is run to convergence?

v4_clusters_zbz.gmm1d stops at 500 EM iterations and returns no converged flag. For each run and
region this refits with the same EM to 50000 iterations and reports the threshold at 500 and at the
end, the iteration count, and how many analysis-set events have log_eta between the two thresholds
(the most links that could change). Exploratory (v4B), not gated. No numbers in this file.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "06_analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4_clusters_zbz as V4  # noqa: E402
from c2_characterize import RUNS, LABEL, CHK, tobool  # noqa: E402


def em(x, iters):
    x = x[np.isfinite(x)]
    mu = np.quantile(x, [0.2, 0.8]).astype(float)
    sd = np.array([x.std() / 2] * 2)
    w = np.array([0.5, 0.5])
    it, ok = iters, False
    for k in range(iters):
        p = w / (sd * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2)
        g = p / p.sum(1, keepdims=True)
        nk = g.sum(0)
        w2, mu2 = nk / len(x), (g * x[:, None]).sum(0) / nk
        sd2 = np.sqrt((g * (x[:, None] - mu2) ** 2).sum(0) / nk)
        done = np.allclose(mu2, mu, atol=1e-6) and np.allclose(sd2, sd, atol=1e-6)
        w, mu, sd = w2, mu2, sd2
        if done:
            it, ok = k + 1, True
            break
    o = np.argsort(mu)
    w, mu, sd = w[o], mu[o], sd[o]
    grid = np.linspace(mu[0], mu[1], 2001)
    f = [w[j] / sd[j] * np.exp(-0.5 * ((grid - mu[j]) / sd[j]) ** 2) for j in (0, 1)]
    thr = float(grid[np.argmin(np.abs(f[0] - f[1]))])
    D = float(np.sqrt(2) * abs(mu[1] - mu[0]) / np.sqrt(sd[0] ** 2 + sd[1] ** 2))
    return thr, D, it, ok


def main():
    rows = []
    for key, R in RUNS.items():
        p = Path(R["dir"]) / f"events_zbz_{R['tag']}.csv.gz"
        if not p.exists():
            rows.append(dict(label=LABEL, run=key, verdict="error (run output missing)"))
            continue
        zz = pd.read_csv(p, usecols=["event_id", "region", "in_analysis", "log_eta"])
        th = pd.read_csv(Path(R["dir"]) / "thresholds_zbz.csv").set_index("region")
        for r in V4.REG_ORDER:
            le = zz[tobool(zz.in_analysis) & (zz.region == r)].log_eta.values
            le = le[np.isfinite(le)]
            t500, D500, i500, ok500 = em(le, 500)
            tN, DN, iN, okN = em(le, 50000)
            lo, hi = sorted([t500, tN])
            nb = int(((le >= lo) & (le < hi)).sum())
            rows.append(dict(label=LABEL, run=key, region=r, n=len(le), log_eta0_table=float(th.log_eta0[r]),
                             log_eta0_500=t500, converged_500=ok500, log_eta0_conv=tN, iterations_conv=iN,
                             converged_conv=okN, d_log_eta0=tN - t500, ashman_D_500=D500, ashman_D_conv=DN,
                             n_events_between_thresholds=nb, pct_events_between=100 * nb / max(len(le), 1),
                             reproduces_table_4dp=bool(abs(t500 - th.log_eta0[r]) < 6e-5)))
    out = pd.DataFrame(rows)
    out.to_csv(CHK / "gmm_threshold_convergence.csv", index=False, float_format="%.6g")
    print(out.to_string())


if __name__ == "__main__":
    main()
