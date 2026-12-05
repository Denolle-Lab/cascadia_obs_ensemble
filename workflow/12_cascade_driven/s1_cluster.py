"""S1 (D-B123): nearest-neighbour sequences (Zaliapin & Ben-Zion 2013), RULES_catalog_tests.md section 4.4.

The same function runs on real, null and synthetic catalogs. eta_ij = t_ij r_ij^df 10^(-b M_i), t in years,
r epicentral in km with a floor of RMIN km, df = 1.6, b = 1.0. Threshold: the crossing of the two weighted Gaussians
of a two-component mixture fitted to log10 eta (same rule as gmm1d in workflow/06_analysis/v4_clusters_zbz.py).
"""
from __future__ import annotations

import numpy as np

DF = 1.6
B = 1.0
RMIN = 0.5
YR = 365.25


def nearest_neighbour(t, x, y, M, df=DF, b=B, chunk=2000):
    """For each event j (time order), the earlier event i minimising eta. Returns (parent, log10 eta); parent -1 and
    log10 eta nan for the first event."""
    n = len(t)
    par = np.full(n, -1)
    le = np.full(n, np.nan)
    if n < 2:
        return par, le
    ty = t / YR
    for j0 in range(1, n, chunk):
        j1 = min(n, j0 + chunk)
        jj = np.arange(j0, j1)
        dt = ty[jj][:, None] - ty[None, :j1]
        r = np.hypot(x[jj][:, None] - x[None, :j1], y[jj][:, None] - y[None, :j1])
        r = np.maximum(r, RMIN)
        with np.errstate(divide="ignore", invalid="ignore"):
            L = np.log10(np.where(dt > 0, dt, np.nan)) + df * np.log10(r) - b * M[None, :j1]
        mask = np.arange(j1)[None, :] >= jj[:, None]
        L[mask] = np.nan
        ok = ~np.all(np.isnan(L), axis=1)
        k = np.zeros(len(jj), int)
        k[ok] = np.nanargmin(L[ok], axis=1)
        par[jj[ok]] = k[ok]
        le[jj[ok]] = L[ok, k[ok]]
    return par, le


def gmm_threshold(v, iters=500):
    """Crossing of the two weighted Gaussians between their means (gmm1d rule); nan if it cannot be fitted."""
    x = v[np.isfinite(v)]
    if len(x) < 20:
        return np.nan
    mu = np.quantile(x, [0.2, 0.8]).astype(float)
    sd = np.array([x.std() / 2] * 2)
    if not np.all(sd > 0):
        return np.nan
    w = np.array([0.5, 0.5])
    for _ in range(iters):
        pr = w / (sd * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2)
        g = pr / np.maximum(pr.sum(1, keepdims=True), 1e-300)
        nk = g.sum(0)
        if np.any(nk <= 1e-9):
            return np.nan
        w2, mu2 = nk / len(x), (g * x[:, None]).sum(0) / nk
        sd2 = np.sqrt((g * (x[:, None] - mu2) ** 2).sum(0) / nk)
        sd2 = np.maximum(sd2, 1e-3)
        done = np.allclose(mu2, mu, atol=1e-6) and np.allclose(sd2, sd, atol=1e-6)
        w, mu, sd = w2, mu2, sd2
        if done:
            break
    o = np.argsort(mu)
    w, mu, sd = w[o], mu[o], sd[o]
    grid = np.linspace(mu[0], mu[1], 2001)
    f0 = w[0] / sd[0] * np.exp(-0.5 * ((grid - mu[0]) / sd[0]) ** 2)
    f1 = w[1] / sd[1] * np.exp(-0.5 * ((grid - mu[1]) / sd[1]) ** 2)
    return float(grid[np.argmin(np.abs(f0 - f1))])


def sequences(t, x, y, M, nmin=5, df=DF, b=B, eta_shift=0.0, thr=None):
    """Cluster labels (connected components of links with log10 eta < threshold + eta_shift) and the list of
    member index arrays of clusters with >= nmin events (time order). Returns (labels, members, threshold)."""
    n = len(t)
    if n < 3:
        return np.full(n, -1), [], np.nan
    par, le = nearest_neighbour(t, x, y, M, df=df, b=b)
    th = gmm_threshold(le) if thr is None else thr
    if not np.isfinite(th):
        return np.full(n, -1), [], th
    th = th + eta_shift
    link = np.isfinite(le) & (le < th) & (par >= 0)
    # union-find
    root = np.arange(n)

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a

    for j in np.where(link)[0]:
        ra, rb = find(j), find(par[j])
        if ra != rb:
            root[max(ra, rb)] = min(ra, rb)
    lab = np.array([find(a) for a in range(n)])
    sizes = np.bincount(lab, minlength=n)
    lab = np.where(sizes[lab] >= 2, lab, -1)
    members = [np.where(lab == r)[0] for r in np.unique(lab[lab >= 0]) if sizes[r] >= nmin]
    return lab, members, th
