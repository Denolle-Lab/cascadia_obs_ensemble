"""S1 (D-B123): temporal ETAS fit (background constant within each station epoch) and branching simulation.

RULES_catalog_tests.md sections 4.1-4.3. The likelihood and its gradient are in C (s1_etas_kernel.c, compiled on first
use into S1_BUILD, default /wd1/mdenolle_data/paper_plan/cascade_driven/s1/build).

Units: time in days, magnitudes as m = M - Mc, positions in km.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
BUILD = Path(os.environ.get("S1_BUILD", "/wd1/mdenolle_data/paper_plan/cascade_driven/s1/build"))
TMEM = 365.0                      # triggering memory (days), RULES 4.1; control K15 = 100
BOUNDS = dict(alpha=(0.2, 3.0), c=(1e-5, 0.5), p=(1.01, 2.5), K=(1e-8, 10.0), mu=(1e-7, 1e5))
STARTS = [(0.8, 1.1), (1.6, 1.1), (2.3, 1.1), (1.6, 1.3)]   # (alpha, p) starting points, RULES 4.1

_lib = None


def lib():
    global _lib
    if _lib is not None:
        return _lib
    BUILD.mkdir(parents=True, exist_ok=True)
    src = HERE / "s1_etas_kernel.c"
    so = BUILD / "s1_etas_kernel.so"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        tmp = BUILD / f"s1_etas_kernel.{os.getpid()}.so"
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-o", str(tmp), str(src), "-lm"], check=True,
                       env={k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"})
        os.replace(tmp, so)
    L = ctypes.CDLL(str(so))
    dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    L.etas_loglik.restype = ctypes.c_double
    L.etas_loglik.argtypes = [ctypes.c_int, dp, dp, ip, dp, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                              ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                              ctypes.c_int, dp, dp, dp, ctypes.c_void_p, ctypes.c_void_p]
    L.etas_phi.restype = None
    L.etas_phi.argtypes = [ctypes.c_int, dp, dp, ip, dp, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                           ctypes.c_double, ctypes.c_double, dp]
    _lib = L
    return L


@dataclass
class Cat:
    """One segment's catalog at one Mc: history + targets, sorted by time."""
    t: np.ndarray                 # days
    M: np.ndarray                 # magnitudes (>= Mc)
    Mc: float
    T0: float
    T1: float
    is_target: np.ndarray         # bool
    x: np.ndarray | None = None   # km
    y: np.ndarray | None = None
    herr: np.ndarray | None = None  # km, horizontal error length per event
    ex: list = field(default_factory=list)   # excluded intervals [(a, b)]
    tmem: float = TMEM
    edges: list | None = None     # station-epoch edges [T0, ..., T1]; background constant within an epoch

    def __post_init__(self):
        if not self.edges:
            self.edges = [self.T0, self.T1]
        self.edges = [float(e) for e in self.edges]
        o = np.argsort(self.t, kind="stable")
        for k in ("t", "M", "is_target", "x", "y", "herr"):
            v = getattr(self, k)
            if v is not None:
                setattr(self, k, np.ascontiguousarray(np.asarray(v)[o]))
        self.t = self.t.astype(np.float64)
        self.m = np.ascontiguousarray(self.M - self.Mc, dtype=np.float64)
        self.is_target = self.is_target.astype(bool)
        if self.ex:
            inex = np.zeros(len(self.t), bool)
            for a, b in self.ex:
                inex |= (self.t >= a) & (self.t < b)
            self.is_target = self.is_target & ~inex
        self.tg = np.ascontiguousarray(self.is_target.astype(np.int32))
        self.ex0 = np.ascontiguousarray([a for a, b in self.ex] or [0.0], dtype=np.float64)
        self.ex1 = np.ascontiguousarray([b for a, b in self.ex] or [0.0], dtype=np.float64)

    @property
    def n_target(self):
        return int(self.is_target.sum())

    def window_len(self):
        L = self.T1 - self.T0
        for a, b in self.ex:
            L -= max(0.0, min(b, self.T1) - max(a, self.T0))
        return L

    @property
    def n_epoch(self):
        return len(self.edges) - 1

    def epoch_of(self, t):
        return np.clip(np.searchsorted(self.edges, t, side="right") - 1, 0, self.n_epoch - 1)

    def epoch_len(self):
        """Length of each epoch outside the excluded intervals (days)."""
        out = np.zeros(self.n_epoch)
        for e in range(self.n_epoch):
            a0, a1 = self.edges[e], self.edges[e + 1]
            L = a1 - a0
            for a, b in self.ex:
                L -= max(0.0, min(b, a1) - max(a, a0))
            out[e] = max(L, 0.0)
        return out


def loglik(cat: Cat, mu_t, mu_int, K, alpha, c, p, want_lam=False):
    L = lib()
    g = np.zeros(5)
    n = len(cat.t)
    if want_lam:
        lam = np.zeros(n)
        trig = np.zeros(n)
        ll = L.etas_loglik(n, cat.t, cat.m, cat.tg, mu_t, mu_int, K, alpha, c, p, cat.tmem, cat.T0, cat.T1,
                           len(cat.ex), cat.ex0, cat.ex1, g, lam.ctypes.data, trig.ctypes.data)
        return ll, g, lam, trig
    ll = L.etas_loglik(n, cat.t, cat.m, cat.tg, mu_t, mu_int, K, alpha, c, p, cat.tmem, cat.T0, cat.T1,
                       len(cat.ex), cat.ex0, cat.ex1, g, None, None)
    return ll, g


def phi_bg(cat: Cat, mu_t, K, alpha, c, p):
    phi = np.zeros(len(cat.t))
    lib().etas_phi(len(cat.t), cat.t, cat.m, cat.tg, mu_t, K, alpha, c, p, cat.tmem, phi)
    return phi


def omori_integral(c, p, tmem=TMEM):
    return (c ** (1 - p) - (tmem + c) ** (1 - p)) / (p - 1)


def branching_ratio(K, alpha, c, p, m, tmem=TMEM):
    return float(K * omori_integral(c, p, tmem) * np.mean(np.exp(alpha * m)))


def _at_bound(par):
    fl = []
    for k in ("alpha", "c", "p"):
        lo, hi = BOUNDS[k]
        if par[k] <= lo * (1 + 1e-3) + 1e-12 or par[k] >= hi * (1 - 1e-3):
            fl.append(k)
    return fl


def mu_per_event(cat: Cat, mu_e):
    return np.ascontiguousarray(np.asarray(mu_e, float)[cat.epoch_of(cat.t)])


def fit_stationary(cat: Cat, starts=STARTS):
    """Maximum likelihood, background constant within each station epoch (RULES 4.1).
    Returns dict(mu, mu_e, K, alpha, c, p, ll, n, br, at_bound, converged); mu = time mean of the background."""
    N = cat.n_target
    W = cat.window_len()
    We = cat.epoch_len()
    if N < 5 or W <= 0:
        return None
    ne = cat.n_epoch
    ep = cat.epoch_of(cat.t)
    tg = cat.is_target
    Ne = np.array([np.sum(tg & (ep == e)) for e in range(ne)], float)
    live = We > 0
    best = None
    for a0, p0 in starts:
        c0 = 0.01
        mt = cat.m[tg]
        K0 = 0.3 / (omori_integral(c0, p0, cat.tmem) * np.mean(np.exp(a0 * mt)))
        mu0 = np.where(live, 0.6 * np.maximum(Ne, 0.5) / np.maximum(We, 1e-9), BOUNDS["mu"][0])
        x0 = np.concatenate([np.log(mu0), [np.log(K0), a0, np.log(c0), p0]])

        def f(x):
            mu_e = np.exp(x[:ne])
            K, a, c, p = np.exp(x[ne]), x[ne + 1], np.exp(x[ne + 2]), x[ne + 3]
            mu_t = mu_per_event(cat, mu_e)
            if ne == 1:
                ll, g = loglik(cat, mu_t, mu_e[0] * W, K, a, c, p)
                gmu = np.array([g[4] - W])
            else:
                ll, g, lam, _ = loglik(cat, mu_t, float(np.sum(mu_e * We)), K, a, c, p, want_lam=True)
                inv = np.where(tg, 1.0 / np.maximum(lam, 1e-300), 0.0)
                gmu = np.bincount(ep, weights=inv, minlength=ne) - We
            if not np.isfinite(ll):
                return 1e300, np.zeros(ne + 4)
            grad = np.concatenate([mu_e * gmu, [K * g[0], g[1], c * g[2], g[3]]])
            return -ll, -grad

        b = [(np.log(BOUNDS["mu"][0]), np.log(BOUNDS["mu"][1]))] * ne + [
            (np.log(BOUNDS["K"][0]), np.log(BOUNDS["K"][1])), BOUNDS["alpha"],
            (np.log(BOUNDS["c"][0]), np.log(BOUNDS["c"][1])), BOUNDS["p"]]
        r = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=b, options=dict(maxiter=400))
        if best is None or r.fun < best.fun:
            best = r
    x = best.x
    mu_e = np.exp(x[:ne])
    mu_e[~live] = np.nan
    if (~live).any():                         # an epoch with no open time takes the rate of its neighbour
        idx = np.where(live)[0]
        for e in np.where(~live)[0]:
            mu_e[e] = mu_e[idx[np.argmin(np.abs(idx - e))]]
    par = dict(mu_e=[float(v) for v in mu_e], mu=float(np.sum(mu_e * We) / W), K=float(np.exp(x[ne])),
               alpha=float(x[ne + 1]), c=float(np.exp(x[ne + 2])), p=float(x[ne + 3]), ll=float(-best.fun), n=N,
               converged=bool(best.success), edges=list(cat.edges))
    par["br"] = branching_ratio(par["K"], par["alpha"], par["c"], par["p"], cat.m[tg], cat.tmem)
    par["at_bound"] = ";".join(_at_bound(par))
    return par


def intensity(cat: Cat, par):
    """Conditional intensity lambda and background mu at every event under a fitted model."""
    mu_t = mu_per_event(cat, par["mu_e"])
    We = cat.epoch_len()
    _, _, lam, _ = loglik(cat, mu_t, float(np.sum(np.asarray(par["mu_e"]) * We)), par["K"], par["alpha"], par["c"],
                          par["p"], want_lam=True)
    return lam, mu_t


def _omori_times(n, c, p, tmem, rng):
    u = rng.random(n)
    a = c ** (1 - p)
    b = (tmem + c) ** (1 - p)
    return (a - u * (a - b)) ** (1.0 / (1 - p)) - c


def simulate(K, alpha, c, p, Mc, T0, T1, mags_pool, rng, mu=None, bg_times=None, hist_t=None, hist_M=None,
             tmem=TMEM, max_events=200000, p_choices=None, bg_mags=None, mu_e=None, edges=None):
    """Branching simulation of a temporal ETAS in [T0, T1). Background: Poisson rate mu, or the given bg_times
    (forced events of the synthetic study are passed here as extra background). History events (t < T0) trigger
    but are not returned. Returns dict(t, M, parent) with parent = -1 for background, -2 - k for the k-th history
    event, else the index of the parent among the returned events. 'exploded' is True if max_events was reached.
    src: -1 regular background, k >= 0 the k-th of bg_times (forced), -2 offspring.
    p_choices (synthetic misfit scenario S4): each parent gets an Omori exponent drawn from this list, with K
    rescaled so that every choice has the same expected number of offspring.
    bg_mags: magnitudes of the bg_times events (default: drawn from the pool).
    mu_e, edges: background rate per station epoch (overrides mu)."""
    I = omori_integral(c, p, tmem)
    ts, Ms, par, src = [], [], [], []
    if mu_e is not None:
        for e in range(len(edges) - 1):
            a0, a1 = edges[e], edges[e + 1]
            nb = rng.poisson(max(mu_e[e], 0.0) * (a1 - a0))
            ts.append(a0 + (a1 - a0) * rng.random(nb))
            Ms.append(rng.choice(mags_pool, nb))
            par.append(np.full(nb, -1))
            src.append(np.full(nb, -1))
    elif mu is not None and mu > 0:
        nb = rng.poisson(mu * (T1 - T0))
        ts.append(T0 + (T1 - T0) * rng.random(nb))
        Ms.append(rng.choice(mags_pool, nb))
        par.append(np.full(nb, -1))
        src.append(np.full(nb, -1))
    if bg_times is not None and len(bg_times):
        bt = np.asarray(bg_times, float)
        ts.append(bt)
        Ms.append(np.asarray(bg_mags, float) if bg_mags is not None else rng.choice(mags_pool, len(bt)))
        par.append(np.full(len(bt), -1))
        src.append(np.arange(len(bt)))
    t = np.concatenate(ts) if ts else np.zeros(0)
    M = np.concatenate(Ms) if Ms else np.zeros(0)
    P = np.concatenate(par).astype(int) if par else np.zeros(0, int)
    S = np.concatenate(src).astype(int) if src else np.zeros(0, int)

    def offspring(tp, Mp):
        if p_choices is None:
            nk = rng.poisson(K * np.exp(alpha * (Mp - Mc)) * I)
            return nk, _omori_times(int(nk.sum()), c, p, tmem, rng)
        pc = rng.choice(np.asarray(p_choices, float), len(tp))
        Ii = (c ** (1 - pc) - (tmem + c) ** (1 - pc)) / (pc - 1)
        nk = rng.poisson(K * np.exp(alpha * (Mp - Mc)) * I)      # same expected numbers for every p
        pr = np.repeat(pc, nk)
        u = rng.random(len(pr))
        a_ = c ** (1 - pr)
        b_ = (tmem + c) ** (1 - pr)
        return nk, (a_ - u * (a_ - b_)) ** (1.0 / (1 - pr)) - c
    # history offspring
    gen_t, gen_M, gen_idx = [], [], []
    if hist_t is not None and len(hist_t):
        ht, hM = np.asarray(hist_t, float), np.asarray(hist_M, float)
        nk, dt_ = offspring(ht, hM)
        if nk.sum():
            pt = np.repeat(ht, nk) + dt_
            pp = np.repeat(-2 - np.arange(len(ht)), nk)
            keep = (pt >= T0) & (pt < T1)
            t = np.concatenate([t, pt[keep]])
            M = np.concatenate([M, rng.choice(mags_pool, keep.sum())])
            P = np.concatenate([P, pp[keep]])
            S = np.concatenate([S, np.full(keep.sum(), -2)])
    exploded = False
    cur = np.arange(len(t))
    while len(cur):
        nk, dt_ = offspring(t[cur], M[cur])
        tot = int(nk.sum())
        if tot == 0:
            break
        pt = np.repeat(t[cur], nk) + dt_
        pp = np.repeat(cur, nk)
        keep = pt < T1
        pt, pp = pt[keep], pp[keep]
        start = len(t)
        t = np.concatenate([t, pt])
        M = np.concatenate([M, rng.choice(mags_pool, len(pt))])
        P = np.concatenate([P, pp])
        S = np.concatenate([S, np.full(len(pt), -2)])
        cur = np.arange(start, len(t))
        if len(t) > max_events:
            exploded = True
            break
    o = np.argsort(t, kind="stable")
    inv = np.empty_like(o)
    inv[o] = np.arange(len(o))
    P2 = np.where(P >= 0, inv[np.clip(P, 0, None)], P)[o]
    return dict(t=t[o], M=M[o], parent=P2, src=S[o], exploded=exploded)
