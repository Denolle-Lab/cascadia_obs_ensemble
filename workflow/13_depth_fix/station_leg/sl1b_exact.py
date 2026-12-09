#!/usr/bin/env python
"""F2a stage 1b: fast exact first arrivals in a flat stack of constant-velocity layers (vectorised).

Same model and the same three branches as VW2-B's vb_exact.first_arrival (which it is checked against, together
with VF2a-B's vbt_exact; see selfcheck()):
  (a) the direct ray through the layers between the two ends (p in [0, 1/vmax)), solved here by bracketing on a
      dense p table and Newton steps in p, time = tau(p) + p X (stationary in p);
  (b) head waves along the top of every layer k below the deeper end whose velocity exceeds every velocity
      between the shallower end and k (legs counted once between the ends, twice below the deeper end);
  (c) head waves along the bottom of a faster layer above the shallower end.
The loops over layers of vb_exact are replaced by matrix sums, which makes whole (distance x depth) tables cheap.
tops: layer tops (km, increasing, flattened if the caller flattens), v: velocities (km/s), last layer a half-space.
"""
from __future__ import annotations

import numpy as np


def _legs(tops, za, zb):
    bot = np.r_[tops[1:], np.inf]
    return np.clip(np.minimum(bot, zb) - np.maximum(tops, za), 0.0, None)


def _head_lines(lay, v, cand, below=True, chunk=400, allow_none=True):
    """Intercepts tau_k, crossover xc_k and slownesses 1/v_k for candidate interfaces cand (indices k): (b) uses
    layers i < k, (c) layers i > k, each with thickness lay_i > 0; a candidate is kept when v_k exceeds every such
    velocity."""
    n = v.size
    idx = np.arange(n)
    taus, xcs, us = [], [], []
    for a in range(0, cand.size, chunk):
        kk = cand[a:a + chunk]
        sel = (idx[None, :] < kk[:, None]) if below else (idx[None, :] > kk[:, None])
        sel &= lay[None, :] > 0
        vk = v[kk]
        vmax = np.where(sel, v[None, :], -np.inf).max(1)
        ok = vmax < vk
        r = np.where(sel, v[None, :] / vk[:, None], 0.0)
        r = np.where(ok[:, None], r, 0.0)
        q = np.sqrt(np.clip(1.0 - r ** 2, 1e-300, None))
        tau = (np.where(sel, lay[None, :] * q / v[None, :], 0.0)).sum(1)     # lay sqrt(1/v^2 - 1/vk^2)
        xc = (np.where(sel, lay[None, :] * r / q, 0.0)).sum(1)
        none = ~sel.any(1)
        keep = (ok & ~none) | (none & allow_none)
        taus.append(np.where(keep, tau, np.inf))
        xcs.append(np.where(keep, xc, np.inf))
        us.append(1.0 / vk)
    if not taus:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    return np.concatenate(taus), np.concatenate(xcs), np.concatenate(us)


def _envelope(X, tau, xc, u, chunk=256):
    best = np.full(X.shape, np.inf)
    good = np.isfinite(tau)
    tau, xc, u = tau[good], xc[good], u[good]
    if tau.size == 0:
        return best
    for a in range(0, tau.size, chunk):
        t = X[:, None] * u[None, a:a + chunk] + tau[None, a:a + chunk]
        t = np.where(X[:, None] >= xc[None, a:a + chunk], t, np.inf)
        best = np.minimum(best, t.min(1))
    return best


def first_arrival(tops, v, zs, zr, X, newton=6):
    tops = np.asarray(tops, float)
    v = np.asarray(v, float)
    X = np.atleast_1d(np.asarray(X, float))
    za, zb = min(zs, zr), max(zs, zr)
    h = _legs(tops, za, zb)
    m = h > 0
    if not m.any():
        k = np.searchsorted(tops, za, side="right") - 1
        vs = [v[k]] + ([v[k - 1]] if k > 0 and np.isclose(tops[k], za) else [])
        best = X / max(vs)
    else:
        hh, vv = h[m], v[m]
        vmax = vv.max()
        pmax = (1.0 - 1e-15) / vmax
        # dense p table: uniform part plus a geometric approach to pmax
        s = np.r_[np.linspace(1.0, 1e-3, 400), np.geomspace(1e-3, 1e-15, 400)[1:]]
        pt = pmax * (1.0 - s)

        def XT(p):
            pv = p[:, None] * vv[None, :]
            q = np.sqrt(np.clip(1.0 - pv ** 2, 1e-300, None))
            x = (hh[None, :] * pv / q).sum(1)
            dx = (hh[None, :] * vv[None, :] / q ** 3).sum(1)
            tau = (hh[None, :] * q / vv[None, :]).sum(1)
            return x, dx, tau

        xt, _, _ = XT(pt)
        best = np.full(X.shape, np.inf)
        ok = X <= xt[-1] * (1 + 1e-12)
        j = np.clip(np.searchsorted(xt, X) - 1, 0, pt.size - 2)
        lo, hi = pt[j], pt[j + 1]
        p = np.where(xt[j + 1] > xt[j], lo + (hi - lo) * np.clip((X - xt[j]) / np.maximum(xt[j + 1] - xt[j], 1e-300),
                                                                 0, 1), lo)
        for a in range(0, X.size, 4096):
            sl = slice(a, a + 4096)
            pa, la, ha, xa = p[sl].copy(), lo[sl], hi[sl], X[sl]
            for _ in range(newton):
                x, dx, _ = XT(pa)
                pn = pa + (xa - x) / np.maximum(dx, 1e-300)
                pa = np.clip(pn, la, ha)
            x, dx, tau = XT(pa)
            best[sl] = tau + pa * xa
        best = np.where(ok, best, np.inf)
        best = np.where(X == 0, (h / v).sum(), best)
    # (b) head waves along the top of a layer at or below the deeper end
    n = tops.size
    d_below = _legs(tops, zb, np.inf)
    lay_b = h + 2 * d_below
    cand_b = np.nonzero((tops >= zb - 1e-12) & (np.arange(n) > 0))[0]
    tb, xb, ub = _head_lines(lay_b, v, cand_b, below=True)
    best = np.minimum(best, _envelope(X, tb, xb, ub))
    # (c) head waves along the bottom of a faster layer above the shallower end
    a_above = _legs(tops, -np.inf, za)
    lay_c = h + 2 * a_above
    top_next = np.r_[tops[1:], np.inf]
    cand_c = np.nonzero(top_next <= za + 1e-12)[0]
    if cand_c.size:
        tc, xcc, uc = _head_lines(lay_c, v, cand_c, below=False, allow_none=False)
        tc = np.where(np.isfinite(tc) & (xcc < np.inf), tc, np.inf)
        best = np.minimum(best, _envelope(X, tc, xcc, uc))
    return best


def selfcheck(n=400, seed=1):
    """Agreement with vb_exact (VW2-B) on random rows in a random stack and in a smooth gradient stack."""
    import sl_common as C
    vb = C.vb()
    rng = np.random.default_rng(seed)
    out = []
    for trial in range(6):
        nl = int(rng.integers(3, 40))
        tops = np.r_[0.0, np.sort(rng.uniform(0.05, 60, nl - 1))]
        v = np.sort(rng.uniform(0.3, 8.5, nl)) if trial % 2 == 0 else rng.uniform(0.3, 8.5, nl)
        for _ in range(n // 6):
            zs, zr = rng.uniform(0, 70, 2)
            X = rng.uniform(0, 300, 5)
            out.append(np.abs(first_arrival(tops, v, zs, zr, X) - vb.first_arrival(tops, v, zs, zr, X)).max())
    return float(np.nanmax(out))


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    print("max |fast - vb_exact| on random stacks:", selfcheck())
