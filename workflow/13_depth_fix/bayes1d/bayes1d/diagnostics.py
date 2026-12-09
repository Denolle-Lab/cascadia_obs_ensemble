"""Convergence diagnostics across chains: split R-hat (Gelman et al. 2013, BDA3 sec. 11.4) with rank normalisation
(Vehtari et al. 2021) and effective sample size from autocorrelations (Geyer initial positive sequence)."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm, rankdata


def _split(x):
    """(chains, draws) -> (2 * chains, draws // 2)."""
    x = np.asarray(x, float)
    n = x.shape[1] // 2
    return np.concatenate((x[:, :n], x[:, -n:]), axis=0)


def _rhat_basic(x):
    m, n = x.shape
    if n < 2:
        return np.nan
    W = x.var(axis=1, ddof=1).mean()
    B = n * x.mean(axis=1).var(ddof=1)
    if W <= 0:
        return 1.0 if B <= 0 else np.inf
    var = (n - 1) / n * W + B / n
    return float(np.sqrt(var / W))


def rhat(x):
    """Rank-normalised split R-hat of a (chains, draws) array (max of bulk and folded)."""
    xs = _split(x)
    if not np.all(np.isfinite(xs)):
        return np.nan
    r = rankdata(xs, method="average").reshape(xs.shape)
    z = norm.ppf((r - 3 / 8) / (r.size + 1 / 4))
    med = np.median(xs)
    f = np.abs(xs - med)
    rf = rankdata(f, method="average").reshape(f.shape)
    zf = norm.ppf((rf - 3 / 8) / (rf.size + 1 / 4))
    return max(_rhat_basic(z), _rhat_basic(zf))


def ess(x):
    """Effective sample size of a (chains, draws) array (multi-chain autocorrelation, Geyer truncation)."""
    x = np.asarray(x, float)
    m, n = x.shape
    if n < 4 or not np.all(np.isfinite(x)):
        return np.nan
    xc = x - x.mean(axis=1, keepdims=True)
    f = np.fft.rfft(xc, n=2 * n, axis=1)
    ac = np.fft.irfft(f * np.conj(f), axis=1)[:, :n] / n
    var_w = x.var(axis=1, ddof=1).mean()
    B = n * x.mean(axis=1).var(ddof=1) if m > 1 else 0.0
    var_plus = (n - 1) / n * var_w + B / n
    if var_plus <= 0:
        return float(m * n)
    rho = 1.0 - (var_w - ac.mean(axis=0)) / var_plus
    rho[0] = 1.0
    s = 0.0
    t = 0
    prev = np.inf
    while t + 1 < n:
        p = rho[t] + rho[t + 1]     # Geyer pairs P_k = rho_2k + rho_2k+1, truncated at the first negative pair
        if p < 0:
            break
        p = min(p, prev)            # initial monotone sequence
        s += p
        prev = p
        t += 2
    tau = max(-1.0 + 2.0 * s, 1.0 / np.log10(m * n + 10))
    return float(m * n / tau)
