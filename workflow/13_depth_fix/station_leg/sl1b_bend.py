#!/usr/bin/env python
"""F2a stage 1b (draft/test run): independent forward code of a different family (two-point ray bending) for the
G6 check in the real 3-D v0.5.2 model (methods matrix lesson 2: eikonal against ray bending).

Own code. A ray is a polyline of n nodes with fixed ends in the Earth-flattened Lambert frame of the NLL grids
(x, y, z' = flat(z)). Its time is the trapezoid sum of segment length x mean flattened slowness u' = (Re - z) /
(Re v(x, y, z)), with the slowness read by trilinear interpolation (and its analytic gradient) from point samples of
the model on a regular grid (1 km laterally, 0.2 km in z'). The interior nodes are moved by L-BFGS-B on the summed
time of all rays (rays are independent), from several starting paths (straight, and sagging 4, 10, 20, 35 km below
the chord) with 8 segments; the best two starts of each ray are refined through 16, 32, 64 and 128 segments
(resampled at equal arc length and optimised at each level), and the time of the final path is evaluated with 4
sub-points per segment. The first arrival is the minimum over the starts. A bent path's time can only be later than the
first arrival in the sampled model (up to quadrature), so a bending time is an upper bound of the true time.
Model: the continuous v0.5.2 (sl_common.model_v; water above the merged surface) for 'real'; a station column copied
laterally (the 1-D self-check against exact times) for 'column'.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

import sl1b_common as B

C, N = B.C, B.N
RE = C.RE
FLUID = {"P": 1.5, "S": 0.4}


class Grid:
    """Flattened slowness u'(x, y, z') sampled on a regular grid; trilinear value and gradient."""

    def __init__(self, x0, y0, z0, dxy, dz, u):
        self.x0, self.y0, self.z0, self.dxy, self.dz = x0, y0, z0, dxy, dz
        self.u = u
        self.nx, self.ny, self.nz = u.shape

    def __call__(self, x, y, z, grad=False):
        fx = np.clip((x - self.x0) / self.dxy, 0, self.nx - 1.000001)
        fy = np.clip((y - self.y0) / self.dxy, 0, self.ny - 1.000001)
        fz = np.clip((z - self.z0) / self.dz, 0, self.nz - 1.000001)
        i, j, k = fx.astype(int), fy.astype(int), fz.astype(int)
        a, b, c = fx - i, fy - j, fz - k
        u = self.u
        c000, c100, c010, c110 = u[i, j, k], u[i + 1, j, k], u[i, j + 1, k], u[i + 1, j + 1, k]
        c001, c101, c011, c111 = u[i, j, k + 1], u[i + 1, j, k + 1], u[i, j + 1, k + 1], u[i + 1, j + 1, k + 1]
        c00 = c000 * (1 - a) + c100 * a
        c10 = c010 * (1 - a) + c110 * a
        c01 = c001 * (1 - a) + c101 * a
        c11 = c011 * (1 - a) + c111 * a
        c0 = c00 * (1 - b) + c10 * b
        c1 = c01 * (1 - b) + c11 * b
        val = c0 * (1 - c) + c1 * c
        if not grad:
            return val
        dz = (c1 - c0) / self.dz
        dy = ((c10 - c00) * (1 - c) + (c11 - c01) * c) / self.dxy
        d0 = (c100 - c000) * (1 - b) + (c110 - c010) * b
        d1 = (c101 - c001) * (1 - b) + (c111 - c011) * b
        dx = (d0 * (1 - c) + d1 * c) / self.dxy
        return val, dx, dy, dz


def sample_real(x0, x1, y0, y1, zf1, dxy=1.0, dz=0.2, chunk=200000):
    """v0.5.2 continuous model as flattened slowness {P, S} on [x0, x1] x [y0, y1] x [-1, zf1] (z' flattened)."""
    import v052_model as V
    xs = np.arange(x0, x1 + 1e-9, dxy)
    ys = np.arange(y0, y1 + 1e-9, dxy)
    zf = np.arange(-1.0, zf1 + 1e-9, dz)
    zt = N.unflat(zf)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    xr, yr = X.ravel(), Y.ravel()
    sf = -V.surface_km(xr, yr)
    out = {ph: np.empty((X.size, zf.size), "f8") for ph in "PS"}
    ncol = max(1, chunk // zf.size)
    for a in range(0, X.size, ncol):
        b = min(a + ncol, X.size)
        vp, vs = C.model_v(xr[a:b, None], yr[a:b, None], zt[None, :], sf=sf[a:b, None])
        for ph, v in (("P", vp), ("S", vs)):
            v = np.where(zt[None, :] < sf[a:b, None], FLUID[ph], np.asarray(v, float))
            out[ph][a:b] = (RE - zt[None, :]) / (RE * v)
    return {ph: Grid(float(xs[0]), float(ys[0]), float(zf[0]), dxy, dz, out[ph].reshape(xs.size, ys.size, zf.size))
            for ph in "PS"}


def sample_column(zb, v, x0, x1, y0, y1, zf1, dxy=5.0, dz=0.2):
    """A layered column (bounds zb, velocities v; true depths) copied laterally, as flattened slowness point samples."""
    xs = np.arange(x0, x1 + 1e-9, dxy)
    ys = np.arange(y0, y1 + 1e-9, dxy)
    zf = np.arange(-1.0, zf1 + 1e-9, dz)
    zt = N.unflat(zf)
    k = np.clip(np.searchsorted(zb, zt, side="right") - 1, 0, len(v) - 1)
    u = (RE - zt) / (RE * v[k])
    return Grid(float(xs[0]), float(ys[0]), float(zf[0]), dxy, dz,
                np.broadcast_to(u, (xs.size, ys.size, zf.size)).copy())


def _time_grad(P, g, need_grad=True):
    """P: (nr, n+1, 3) nodes. Trapezoid time per ray and its gradient on all nodes."""
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    if need_grad:
        u, ux, uy, uz = g(x, y, z, grad=True)
    else:
        u = g(x, y, z)
    d = np.diff(P, axis=1)
    L = np.sqrt((d ** 2).sum(-1)) + 1e-12
    ub = 0.5 * (u[:, 1:] + u[:, :-1])
    T = (L * ub).sum(1)
    if not need_grad:
        return T
    e = d / L[..., None]
    G = np.zeros_like(P)
    G[:, :-1] -= (ub[..., None] * e)
    G[:, 1:] += (ub[..., None] * e)
    wl = np.zeros(u.shape)
    wl[:, :-1] += 0.5 * L
    wl[:, 1:] += 0.5 * L
    G[..., 0] += wl * ux
    G[..., 1] += wl * uy
    G[..., 2] += wl * uz
    return T, G


def _optimise(P, g, zmin, zmax, maxiter=400):
    nr, n1, _ = P.shape
    inner = P[:, 1:-1].copy()
    shape = inner.shape

    def f(v):
        Q = P.copy()
        Q[:, 1:-1] = v.reshape(shape)
        T, Gr = _time_grad(Q, g)
        return T.sum(), Gr[:, 1:-1].ravel()

    lo = np.tile(np.array([-np.inf, -np.inf, zmin]), shape[0] * shape[1])
    hi = np.tile(np.array([np.inf, np.inf, zmax]), shape[0] * shape[1])
    res = minimize(f, inner.ravel(), jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                   options=dict(maxiter=maxiter, maxcor=30, gtol=1e-9, ftol=1e-13))
    Q = P.copy()
    Q[:, 1:-1] = res.x.reshape(shape)
    return Q


def _resample(P, n):
    out = np.empty((P.shape[0], n + 1, 3))
    d = np.sqrt((np.diff(P, axis=1) ** 2).sum(-1))
    s = np.concatenate([np.zeros((P.shape[0], 1)), np.cumsum(d, 1)], 1)
    for r in range(P.shape[0]):
        t = np.linspace(0, s[r, -1], n + 1)
        for c in range(3):
            out[r, :, c] = np.interp(t, s[r], P[r, :, c])
    return out


def fine_time(P, g, sub=4):
    """Time of the polyline with sub points per segment (Simpson-like refinement of the trapezoid)."""
    w = np.linspace(0, 1, sub + 1)[:-1]
    Q = (P[:, :-1, None, :] * (1 - w)[None, None, :, None] + P[:, 1:, None, :] * w[None, None, :, None])
    Q = np.concatenate([Q.reshape(P.shape[0], -1, 3), P[:, -1:, :]], axis=1)
    return _time_grad(Q, g, need_grad=False)


def first_arrival(A, Z, g, levels=(8, 16, 32, 64, 128), sags=(0.0, 4.0, 10.0, 20.0, 35.0), keep=2, zmin=0.0,
                  zmax=None, chunk=400, maxiter=400):
    """Bending times from points A (m, 3) to points Z (m, 3) (x, y, z' flattened); returns (T, best start index).
    Multigrid: every start is optimised with levels[0] segments; the best `keep` starts of each ray are refined
    through the finer levels (resample at equal arc length, optimise); the time of the final polyline is evaluated
    with 4 sub-points per segment."""
    A, Z = np.atleast_2d(A).astype(float), np.atleast_2d(Z).astype(float)
    zmax = g.z0 + g.dz * (g.nz - 1) - 0.01 if zmax is None else zmax
    m = A.shape[0]
    best = np.full(m, np.inf)
    arg = np.zeros(m, int)
    n0 = levels[0]
    t = np.linspace(0, 1, n0 + 1)
    for a in range(0, m, chunk):
        idx = np.arange(a, min(a + chunk, m))
        coarse, Tc = [], []
        for sag in sags:
            P = A[idx, None, :] * (1 - t)[None, :, None] + Z[idx, None, :] * t[None, :, None]
            P[..., 2] = np.clip(P[..., 2] + sag * 4 * t * (1 - t), zmin, zmax)
            P = _optimise(P, g, zmin, zmax, maxiter)
            coarse.append(P)
            Tc.append(fine_time(P, g))
        Tc = np.array(Tc)                                    # (n_starts, n_rays)
        order = np.argsort(Tc, axis=0)[:keep]                # best starts per ray
        for kk in range(order.shape[0]):
            P = np.stack([coarse[order[kk, r]][r] for r in range(idx.size)])
            for n in levels[1:]:
                P = _resample(P, n)
                P = _optimise(P, g, zmin, zmax, maxiter)
            T = fine_time(_resample(P, levels[-1]), g)
            better = T < best[idx]
            best[idx[better]] = T[better]
            arg[idx[better]] = order[kk][better]
    return best, arg
