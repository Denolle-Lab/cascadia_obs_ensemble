"""Exact first-arrival travel times in a flat stack of constant-velocity layers (vectorised numpy).

Model: K layers with tops b[0] < b[1] < ... < b[K-1] (km, in the depth frame of the column) and velocities v[k]
(km/s). Layer 0 extends upward without limit (rock-continued above b[0]); layer K-1 is the half-space.

A path is (distance D >= 0, depth z1, depth z2) with z1 <= z2 (source and receiver depths in any order: times are
reciprocal). The first arrival is the minimum over
  * the direct ray between z1 and z2 (exists for every D: X(p) diverges as p -> 1 / max v between z1 and z2), and
  * head waves along the top of every layer m whose top lies at or below z2 and whose velocity exceeds every velocity
    from z1 down to that top, when D is at least the critical distance.
In a stack of homogeneous layers no other ray (reflections, diving rays) arrives first, so this minimum is exact.

The direct ray is solved for t = tan(angle in the fastest traversed layer) with Newton's method started from a lower
bound of the root. X(t) is increasing and concave, so the iterates increase monotonically to the root (no overshoot).

Flat Earth: no Earth-flattening transform (as VELEST-type minimum-1D codes). See DESIGN.md for the size of the
sphericity effect and for how comparisons with Earth-flattened grids are made.
"""
from __future__ import annotations

import numpy as np

__all__ = ["first_arrival", "direct_time", "head_wave_times", "layer_index"]

_TINY = 1e-12


def layer_index(b, z):
    """Index of the layer containing depth z (a depth on an interface belongs to the layer below it)."""
    return np.clip(np.searchsorted(b, z, side="right") - 1, 0, len(b) - 1)


def _thickness_between(b, z1, z2):
    """(N, K) thickness of each layer between depths z1 <= z2."""
    K = len(b)
    top = np.concatenate(([-np.inf], b[1:]))            # layer 0 extends upward
    bot = np.concatenate((b[1:], [np.inf]))
    h = np.minimum(z2[:, None], bot[None, :]) - np.maximum(z1[:, None], top[None, :])
    return np.maximum(h, 0.0)


def direct_time(b, v, D, z1, z2, tol_km=1e-7, max_iter=60, return_iter=False):
    """Direct-ray time between depths z1 <= z2 at horizontal distance D (all arrays of length N)."""
    D = np.asarray(D, float)
    z1 = np.asarray(z1, float)
    z2 = np.asarray(z2, float)
    N = D.size
    H = _thickness_between(b, z1, z2)                    # (N, K)
    sumH = H.sum(1)
    T = np.empty(N)
    # paths with no vertical extent: horizontal ray in the layer holding z1 (on an interface: the layer below,
    # which is also what the head-wave branch gives along that interface when it is faster)
    flat = sumH < _TINY
    if flat.any():
        T[flat] = D[flat] / v[layer_index(b, z1[flat])]
    act = ~flat
    if not act.any():
        return (T, 0) if return_iter else T
    Ha = H[act]
    Da = D[act]
    vmax = np.where(Ha > 0, v[None, :], 0.0).max(1)       # fastest traversed layer
    u = v[None, :] / vmax[:, None]                       # <= 1 where Ha > 0
    one_m_u2 = np.where(Ha > 0, np.maximum(1.0 - u * u, 0.0), 0.0)
    fast = (Ha > 0) & (one_m_u2 <= 1e-14)
    Hfast = np.where(fast, Ha, 0.0).sum(1)
    Hu = (Ha * u).sum(1)
    C = np.where(fast | (Ha <= 0), 0.0, Ha * u / np.sqrt(np.where(one_m_u2 > 0, one_m_u2, 1.0))).sum(1)
    # lower bounds of the root: X(t) <= t * sum(H u) (concavity) and X(t) <= Hfast t + C
    t = Da / np.maximum(Hu, _TINY)
    t = np.maximum(t, np.where(Hfast > 0, (Da - C) / np.maximum(Hfast, _TINY), 0.0))
    t = np.maximum(t, 0.0)
    it = 0
    todo = np.ones(t.size, bool)
    while it < max_iter and todo.any():
        idx = np.flatnonzero(todo)
        tt = t[idx][:, None]
        q = 1.0 + tt * tt * one_m_u2[idx]
        sq = np.sqrt(q)
        X = (Ha[idx] * u[idx] * tt / sq).sum(1)
        dX = (Ha[idx] * u[idx] / (q * sq)).sum(1)
        err = Da[idx] - X
        t[idx] = t[idx] + err / np.maximum(dX, _TINY)
        todo[idx] = np.abs(err) > tol_km
        it += 1
    if todo.any():
        raise RuntimeError(f"direct_time: Newton did not converge for {int(todo.sum())} paths")
    tt = t[:, None]
    q = 1.0 + tt * tt * one_m_u2
    Ta = (Ha * np.sqrt(1.0 + tt * tt) / (v[None, :] * np.sqrt(q))).sum(1)
    T[act] = Ta
    return (T, it) if return_iter else T


def head_wave_times(b, v, D, z1, z2):
    """(N, K) head-wave times along the top of each layer m (inf where the head wave does not exist)."""
    D = np.asarray(D, float)
    z1 = np.asarray(z1, float)
    z2 = np.asarray(z2, float)
    K = len(b)
    N = D.size
    out = np.full((N, K), np.inf)
    if K < 2:
        return out
    b0 = min(float(b[0]), float(z1.min()) if N else 0.0) - 1.0
    tops = np.concatenate(([b0], b[1:]))                  # finite top for layer 0 (cumulative integrals only)
    thick = np.diff(np.concatenate((tops, [np.inf])))     # last = inf (half-space)
    k1 = layer_index(b, z1)
    k2 = layer_index(b, z2)
    # running max of v from layer i down to layer m-1: M[i, m] = max(v[i:m]) (m > i)
    M = np.full((K, K + 1), -np.inf)
    for i in range(K):
        M[i, i + 1:] = np.maximum.accumulate(v[i:])
    for m in range(1, K):
        vm = v[m]
        bm = b[m]
        ok = (bm >= z2) & (M[k1, m] < vm)
        if not ok.any():
            continue
        vk = v[:m]
        # traversed layers are slower than v[m] (checked by ok); a path ending exactly on the interface (z = b[m],
        # layer index m) contributes nothing below it, hence the zero appended at index m
        eta = np.append(np.where(vk < vm, np.sqrt(np.maximum(1.0 / vk ** 2 - 1.0 / vm ** 2, 0.0)), 0.0), 0.0)
        tan = np.append(np.where(vk < vm, vk / np.sqrt(np.maximum(vm * vm - vk * vk, _TINY)), 0.0), 0.0)
        cumS = np.concatenate(([0.0], np.cumsum(eta[:m] * thick[:m])))  # integral from tops[0] to tops[k]
        cumX = np.concatenate(([0.0], np.cumsum(tan[:m] * thick[:m])))
        i = np.flatnonzero(ok)
        ka, kb = k1[i], k2[i]
        S1 = cumS[ka] + (z1[i] - tops[ka]) * eta[ka]
        S2 = cumS[kb] + (z2[i] - tops[kb]) * eta[kb]
        X1 = cumX[ka] + (z1[i] - tops[ka]) * tan[ka]
        X2 = cumX[kb] + (z2[i] - tops[kb]) * tan[kb]
        Sm, Xm = cumS[m], cumX[m]
        intercept = 2.0 * Sm - S1 - S2
        xcrit = 2.0 * Xm - X1 - X2
        good = D[i] >= xcrit - 1e-9
        out[i[good], m] = D[i[good]] / vm + intercept[good]
    return out


def first_arrival(b, v, D, zs, zr, return_kind=False):
    """First-arrival time (s) for distance D (km), source depth zs and receiver depth zr (km, column frame).

    b: layer tops (K,), increasing; v: layer velocities (K,). Arrays D, zs, zr broadcast to N paths.
    return_kind: also return 0 for the direct ray, m >= 1 for a head wave along the top of layer m.
    """
    b = np.asarray(b, float)
    v = np.asarray(v, float)
    if b.ndim != 1 or b.shape != v.shape or np.any(np.diff(b) <= 0):
        raise ValueError("layer tops must be strictly increasing and match the velocities")
    if np.any(v <= 0):
        raise ValueError("velocities must be positive")
    D, zs, zr = np.broadcast_arrays(np.asarray(D, float), np.asarray(zs, float), np.asarray(zr, float))
    D = np.abs(D.ravel())
    z1 = np.minimum(zs, zr).ravel()
    z2 = np.maximum(zs, zr).ravel()
    td = direct_time(b, v, D, z1, z2)
    th = head_wave_times(b, v, D, z1, z2)
    if th.shape[1]:
        mh = th.argmin(1)
        tmin = th[np.arange(D.size), mh]
        use_h = tmin < td
        T = np.where(use_h, tmin, td)
        kind = np.where(use_h, mh, 0)
    else:
        T, kind = td, np.zeros(D.size, int)
    return (T, kind) if return_kind else T
