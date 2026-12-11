"""Seafloor-referenced 1D column as 1D Voronoi nodes, and the prior of the transdimensional model.

Depth frame of the column: km below the solid surface under the station ("bss": below the seafloor for an OBS, below
the ground for a land station). The column is hung from each station's own solid surface (see DESIGN.md).

A model is k nodes (z_i, Vp_i, r_i = Vp_i/Vs_i), z in [0, zmax]. The velocity at depth d is that of the nearest node
(1D Voronoi cells, as Ryberg & Haberland 2019 and Bodin et al. 2012), so layer boundaries are the midpoints between
consecutive nodes; the top layer is continued upward above d = 0 and the deepest cell is the half-space.

Prior (all uniform, as R&H 2019 Table 1, with depth-dependent bounds):
  k ~ U{kmin..kmax}; given k, nodes i.i.d. with z ~ U(0, zmax), Vp | z ~ U(vp_lo(z), vp_hi(z)), r | z ~ U(r_lo(z),
  r_hi(z)). The bounds are linear interpolations of a table of knots (the "envelope").
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Envelope:
    """Depth-dependent uniform bounds of Vp (km/s) and Vp/Vs; z_knots in km below the station surface."""

    z_knots: np.ndarray
    vp_lo: np.ndarray
    vp_hi: np.ndarray
    r_lo: np.ndarray
    r_hi: np.ndarray

    def __post_init__(self):
        for f in ("z_knots", "vp_lo", "vp_hi", "r_lo", "r_hi"):
            setattr(self, f, np.asarray(getattr(self, f), float))
        n = self.z_knots.size
        if any(getattr(self, f).size != n for f in ("vp_lo", "vp_hi", "r_lo", "r_hi")):
            raise ValueError("envelope arrays must have the same length")
        if np.any(np.diff(self.z_knots) <= 0):
            raise ValueError("envelope knots must increase")
        if np.any(self.vp_hi <= self.vp_lo) or np.any(self.r_hi <= self.r_lo):
            raise ValueError("envelope: hi must exceed lo")
        if np.any(self.vp_lo <= 0) or np.any(self.r_lo <= 1.0):
            raise ValueError("envelope: Vp must be positive and Vp/Vs above 1")

    def bounds(self, z):
        z = np.asarray(z, float)
        return (np.interp(z, self.z_knots, self.vp_lo), np.interp(z, self.z_knots, self.vp_hi),
                np.interp(z, self.z_knots, self.r_lo), np.interp(z, self.z_knots, self.r_hi))

    def log_density(self, z, vp, r):
        """log prior density of (Vp, r) given z for each node; -inf outside the bounds."""
        a, b, c, d = self.bounds(z)
        ok = (vp >= a) & (vp <= b) & (r >= c) & (r <= d)
        with np.errstate(divide="ignore"):
            out = -np.log(b - a) - np.log(d - c)
        return np.where(ok, out, -np.inf)

    def to_dict(self):
        return {k: getattr(self, k).tolist() for k in ("z_knots", "vp_lo", "vp_hi", "r_lo", "r_hi")}


def default_envelope():
    """Wide envelope used for B1 (DESIGN.md section 3): it holds slow marine sediment at the top (Vp down to 1.5 km/s,
    Vp/Vs up to 6) and mantle speeds at depth; no continental Vp(Vs) rule and no Vp/Vs cap below 6 at the top.
    Vp/Vs >= 1.45 everywhere (Poisson's ratio >= 0 needs Vp/Vs >= 1.414)."""
    return Envelope(z_knots=[0.0, 2.0, 5.0, 12.0, 60.0],
                    vp_lo=[1.5, 1.5, 2.5, 4.0, 4.0],
                    vp_hi=[6.5, 7.5, 8.5, 8.8, 8.8],
                    r_lo=[1.45, 1.45, 1.45, 1.45, 1.45],
                    r_hi=[6.0, 4.0, 2.5, 2.2, 2.2])


VPVS_FLOOR_PUBLISHED = 1.60


def published_envelope(r_floor=VPVS_FLOOR_PUBLISHED):
    """Envelope of stage L1 (PI decision D-B180, PQ3): the B1 envelope with the Vp/Vs floor raised from 1.45 to about
    1.6 at every knot. Published oceanic and forearc crust and mantle Vp/Vs lie above it (oceanic mantle 1.67-1.71,
    PQ3; crust about 1.75-2.0); marine sediment keeps its published high range (Vp/Vs up to 6 at the top, 4 at 2 km),
    so the floor constrains only the rock below the sediment. The top knots keep the same floor because the column
    cannot tell sediment from bare basement under a station; the floor excludes no published value there. Vp bounds
    are those of the B1 envelope."""
    b1 = default_envelope()
    return Envelope(z_knots=b1.z_knots, vp_lo=b1.vp_lo, vp_hi=b1.vp_hi,
                    r_lo=np.full(b1.z_knots.size, float(r_floor)), r_hi=b1.r_hi)


ENVELOPES = {"b1": default_envelope, "published": published_envelope}


@dataclass
class ColumnPrior:
    envelope: Envelope = field(default_factory=default_envelope)
    zmax: float = 40.0          # node depths in [0, zmax] km below the station surface
    kmin: int = 1
    kmax: int = 30

    def log_prior(self, z, vp, r):
        """log p(k) + sum log p(node); the k-dependent factors of a labelled node list cancel in every move ratio
        used by the sampler (see sampler.py), so only the node densities and the support are returned."""
        k = len(z)
        if k < self.kmin or k > self.kmax:
            return -np.inf
        if np.any(z < 0) or np.any(z > self.zmax):
            return -np.inf
        return float(np.sum(self.envelope.log_density(z, vp, r))) - k * np.log(self.zmax)

    def to_dict(self):
        return dict(envelope=self.envelope.to_dict(), zmax=self.zmax, kmin=self.kmin, kmax=self.kmax)


def nodes_to_layers(z, vp, r):
    """Sorted Voronoi nodes -> layer tops (km below the station surface, first top 0) and Vp, Vs per layer.

    Raises ValueError if two nodes coincide (a zero-thickness cell: measure zero under the prior)."""
    o = np.argsort(z, kind="stable")
    z, vp, r = z[o], vp[o], r[o]
    tops = np.empty(z.size)
    tops[0] = 0.0
    if z.size > 1:
        tops[1:] = 0.5 * (z[1:] + z[:-1])
        if np.any(np.diff(tops) <= 1e-9) or tops[1] <= 0.0:
            raise ValueError("degenerate Voronoi cells")
    return tops, vp, vp / r


def profile(z, vp, r, depths):
    """Vp and Vs at the given depths (nearest node)."""
    depths = np.asarray(depths, float)
    o = np.argsort(z)
    zs = z[o]
    if zs.size == 1:
        i = np.zeros(depths.size, int)
    else:
        mid = 0.5 * (zs[1:] + zs[:-1])
        i = np.searchsorted(mid, depths, side="right")
    return vp[o][i], (vp / r)[o][i]


def value_at(z, vals, depth):
    """Value of the nearest node at one depth (the cell holding it)."""
    return vals[np.argmin(np.abs(z - depth))]
