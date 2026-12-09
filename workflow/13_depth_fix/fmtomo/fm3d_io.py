"""Input writers and output readers for fm3d (the forward solver of FMTOMO, Rawlinson et al. 2006; de Kool et al. 2006).

Formats follow the public fm3d README_0.7 and the FMTOMO manual (iEarth, read 2026-12-08) and the reading code of
fm3d v0.7 as shipped in fmtomov1.1 (3dfmlib.f90 initialize_velocity_grids / initialize_interfaces /
initialize_propagation_grid, 3dfm_main.f90 receivers.in, frechet.f90 frechet.in). No FMTOMO code is copied here.
FMTOMO has no licence file and the iLab conditions ask users not to pass it on: never put FMTOMO sources, binaries or
example files in git, a bundle or a deposit (rule D5). This module only writes and reads data files.

Conventions (fm3d): depth in km below the sphere of radius 6371 km (negative = above); interfaces and velocity grids
hold RADIUS; grid angles are radians in vgrids.in / interfaces.in and degrees in propgrid.in; the propagation grid
origin line holds the HEIGHT (km above the sphere) of the top of the grid; velocity values are read with the
longitude index fastest, then latitude, then radius (radius ascending from the deepest node); interface values with
the longitude index fastest, interface 1 = top surface.
Cubic uniform B-splines (non-interpolating), segment i uses control values i-1..i+2 (same basis as fm3d).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

R_EARTH = 6371.0
DEG = np.pi / 180.0


# ------------------------------------------------------------------------------------------------ B-splines
def bspline_weights(u):
    u = np.asarray(u, float)
    return np.stack([(1 - u) ** 3 / 6, (4 - 6 * u ** 2 + 3 * u ** 3) / 6,
                     (1 + 3 * u + 3 * u ** 2 - 3 * u ** 3) / 6, u ** 3 / 6], -1)


def _locate(x, x0, dx, n):
    """0-based segment index i (control values i-1..i+2) and local coordinate u, as fm3d (floor((x-x0)/dx)+1 in
    Fortran). Raises when fm3d would stop (segment outside 2..n-2 in Fortran numbering)."""
    x = np.asarray(x, float)
    i = np.floor((x - x0) / dx).astype(int)
    if np.any(i < 1) or np.any(i > n - 3):
        raise ValueError(f"B-spline evaluation outside the grid interior (i in 1..{n - 3} needed): "
                         f"{int(i.min())}..{int(i.max())}")
    return i, (x - (x0 + i * dx)) / dx


def eval_bspline_1d(c, x0, dx, x):
    """Uniform cubic B-spline of control values c (n,) at x."""
    c = np.asarray(c, float)
    i, u = _locate(x, x0, dx, c.size)
    w = bspline_weights(u)
    idx = i[..., None] + np.arange(-1, 3)
    return (w * c[idx]).sum(-1)


def eval_bspline_2d(c, y0, dy, x0, dx, y, x):
    """Tensor cubic B-spline of control values c (ny, nx) at points (y, x) (same shape)."""
    c = np.asarray(c, float)
    iy, uy = _locate(y, y0, dy, c.shape[0])
    ix, ux = _locate(x, x0, dx, c.shape[1])
    wy, wx = bspline_weights(uy), bspline_weights(ux)
    out = np.zeros(np.shape(y))
    for a in range(4):
        for b in range(4):
            out = out + wy[..., a] * wx[..., b] * c[iy + a - 1, ix + b - 1]
    return out


def prefilter_1d(f, axis=0):
    """Control values whose uniform cubic B-spline interpolates f at the interior nodes 1..n-2, with linearly
    extrapolated cushion nodes (c0 = 2c1 - c2, c_{n-1} = 2c_{n-2} - c_{n-3}; then c1 = f1 and c_{n-2} = f_{n-2}).
    f: array with the node axis `axis` (cushion entries of f are ignored)."""
    from scipy.linalg import solve_banded
    f = np.moveaxis(np.asarray(f, float), axis, 0)
    n = f.shape[0]
    if n < 4:
        raise ValueError("need at least 4 nodes")
    c = np.empty_like(f)
    c[1], c[n - 2] = f[1], f[n - 2]
    m = n - 4                                    # unknowns c2..c_{n-3}
    if m > 0:
        rhs = 6.0 * f[2:n - 2].reshape(m, -1)
        rhs[0] -= c[1].reshape(-1)
        rhs[-1] -= c[n - 2].reshape(-1)
        ab = np.zeros((3, m))
        ab[0, 1:] = 1.0
        ab[1, :] = 4.0
        ab[2, :-1] = 1.0
        c[2:n - 2] = solve_banded((1, 1), ab, rhs).reshape(f[2:n - 2].shape)
    c[0] = 2 * c[1] - c[2]
    c[n - 1] = 2 * c[n - 2] - c[n - 3]
    return np.moveaxis(c, 0, axis)


# ------------------------------------------------------------------------------------------------ grids
@dataclass
class PropGrid:
    nr: int
    nlat: int
    nlon: int
    dr: float            # km
    dlat: float          # deg
    dlon: float          # deg
    top_km: float        # height of the top of the grid above the 6371 km sphere (negative = below)
    lat0: float          # deg, southern edge
    lon0: float          # deg, western edge
    refine: int = 5
    ncell: int = 5

    @property
    def r_bottom(self):
        return R_EARTH + self.top_km - (self.nr - 1) * self.dr

    @property
    def r_top(self):
        return R_EARTH + self.top_km

    @property
    def lat1(self):
        return self.lat0 + (self.nlat - 1) * self.dlat

    @property
    def lon1(self):
        return self.lon0 + (self.nlon - 1) * self.dlon

    @property
    def n_nodes(self):
        return self.nr * self.nlat * self.nlon

    def write(self, path):
        Path(path).write_text(
            f"{self.nr:d} {self.nlat:d} {self.nlon:d}\n"
            f"{self.dr:.10f} {self.dlat:.12f} {self.dlon:.12f}\n"
            f"{self.top_km:.10f} {self.lat0:.12f} {self.lon0:.12f}\n"
            f"{self.refine:d} {self.ncell:d}\n")


@dataclass
class Grid3:
    """A B-spline control grid in (radius, lat, lon); radius ascending from r0; lat0/lon0 in degrees."""
    r0: float
    dr: float
    nr: int
    lat0: float
    dlat: float
    nlat: int
    lon0: float
    dlon: float
    nlon: int

    @classmethod
    def covering(cls, pg: PropGrid, dr, dlat, dlon, pad=2):
        """Control grid whose second node layer strictly contains the propagation grid (fm3d requirement), with
        `pad` cushion nodes beyond the propagation grid on every side (pad >= 2)."""
        assert pad >= 2
        r0 = pg.r_bottom - pad * dr
        nr = int(np.ceil((pg.r_top - pg.r_bottom) / dr)) + 2 * pad + 1
        lat0 = pg.lat0 - pad * dlat
        nlat = int(np.ceil((pg.lat1 - pg.lat0) / dlat)) + 2 * pad + 1
        lon0 = pg.lon0 - pad * dlon
        nlon = int(np.ceil((pg.lon1 - pg.lon0) / dlon)) + 2 * pad + 1
        return cls(r0, dr, nr, lat0, dlat, nlat, lon0, dlon, nlon)

    def axes(self):
        return (self.r0 + self.dr * np.arange(self.nr), self.lat0 + self.dlat * np.arange(self.nlat),
                self.lon0 + self.dlon * np.arange(self.nlon))


def write_vgrids(path, grid, values):
    """values[vtype][region] = array (nr, nlat, nlon) of control velocities (km/s); grid: one Grid3 for every region
    or a list of Grid3 (one per region; fm3d reads a header per grid)."""
    nt, ng = len(values), len(values[0])
    grids = list(grid) if isinstance(grid, (list, tuple)) else [grid] * ng
    assert len(grids) == ng
    with open(path, "w") as f:
        f.write(f"{ng:d} {nt:d}\n")
        for vt in range(nt):
            assert len(values[vt]) == ng
            for g in range(ng):
                grid = grids[g]
                v = np.asarray(values[vt][g], float)
                assert v.shape == (grid.nr, grid.nlat, grid.nlon), (v.shape, grid)
                assert np.isfinite(v).all() and (v > 0).all(), "non-finite or non-positive control velocity"
                f.write(f"{grid.nr:d} {grid.nlat:d} {grid.nlon:d}\n")
                f.write(f"{grid.dr:.10f} {grid.dlat * DEG:.15e} {grid.dlon * DEG:.15e}\n")
                f.write(f"{grid.r0:.10f} {grid.lat0 * DEG:.15e} {grid.lon0 * DEG:.15e}\n")
                np.savetxt(f, v.reshape(-1), fmt="%.6f")


def write_interfaces(path, lat0, dlat, nlat, lon0, dlon, nlon, radii):
    """radii: list (top first) of arrays (nlat, nlon), km. Angles in degrees here, written in radians."""
    with open(path, "w") as f:
        f.write(f"{len(radii):d}\n{nlat:d} {nlon:d}\n{dlat * DEG:.15e} {dlon * DEG:.15e}\n"
                f"{lat0 * DEG:.15e} {lon0 * DEG:.15e}\n")
        for r in radii:
            r = np.asarray(r, float)
            assert r.shape == (nlat, nlon) and np.isfinite(r).all()
            np.savetxt(f, r.reshape(-1), fmt="%.8f")


@dataclass
class Source:
    depth: float
    lat: float
    lon: float
    paths: list = field(default_factory=list)   # [(sequence [ints], vtypes [ints]), ...]


def path_up(region, vtype):
    """Direct path from a source in `region` (between interfaces region and region+1) up to interface 1."""
    seq = [0, region] + sum(([k, k - 1] for k in range(region, 1, -1)), [])
    return seq, [vtype] * (len(seq) // 2)


def path_refracted(region, iface, vtype):
    """Path from a source in `region` down to interface `iface` (below the source), turning in region `iface` (the
    region under it), back up to interface 1. fm3d computes one branch per path: first arrivals across an interface
    below the source need this branch besides path_up (README_0.7 example 2 pattern '0 2  2 3  2 1')."""
    assert iface > region
    seq = [0, region + 1] + sum(([j, j + 1] for j in range(region + 1, iface)), []) + [iface, iface + 1]
    seq += sum(([j, j - 1] for j in range(iface, 1, -1)), [])
    return seq, [vtype] * (len(seq) // 2)


def path_down(region, vtype):
    """Path from a source in region 1 (just below the surface) down to a receiver in `region` (reciprocal geometry:
    station as the source). One time field per region on the way; the last one holds the receiver."""
    seq = [0, 2] + sum(([j, j + 1] for j in range(2, region + 1)), [])
    return seq, [vtype] * (len(seq) // 2)


def write_sources(path, sources):
    with open(path, "w") as f:
        f.write(f"{len(sources):d}\n")
        for s in sources:
            f.write("0\n")
            f.write(f"{s.depth:.8f} {s.lat:.10f} {s.lon:.10f}\n")
            f.write(f"{len(s.paths):d}\n")
            for seq, vt in s.paths:
                assert len(seq) == 2 * len(vt)
                f.write(f"{len(vt):d}\n{' '.join(map(str, seq))}\n{' '.join(map(str, vt))}\n")


def write_receivers(path, receivers):
    """receivers: list of (depth, lat, lon, [(source_id 1-based, path_id 1-based), ...])."""
    with open(path, "w") as f:
        f.write(f"{len(receivers):d}\n")
        for d, la, lo, rays in receivers:
            f.write(f"{d:.8f} {la:.10f} {lo:.10f}\n{len(rays):d}\n")
            f.write(" ".join(str(s) for s, _ in rays) + "\n")
            f.write(" ".join(str(p) for _, p in rays) + "\n")


def write_mode_set(path, save_timefields=False, save_rays=False):
    Path(path).write_text(f"F\nT\nF\nF\n{'T' if save_rays else 'F'}\n{'T' if save_timefields else 'F'}\n")


def write_frechet_off(path):
    Path(path).write_text("0\n")


def read_arrivals(path):
    """arrivals.dat: receiver, source, path, ray-in-reflection-match, time (s; -1 = invalid), diffracted, headwave."""
    rows = []
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if len(p) < 7:
            continue
        rows.append((int(p[0]), int(p[1]), int(p[2]), int(p[3]), float(p[4]), p[5] == "T", p[6] == "T"))
    return pd.DataFrame(rows, columns=["rec", "src", "path", "k", "time_s", "diffracted", "headwave"])


# ------------------------------------------------------------------------------------------------ geometry
def gc_distance_km(lat1, lon1, lat2, lon2, radius=R_EARTH):
    """Great-circle arc at the given radius (km), haversine."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * radius * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def destination(lat, lon, az_deg, dist_km, radius=R_EARTH):
    """Point at great-circle distance dist_km along azimuth az_deg (clockwise from north)."""
    d = np.asarray(dist_km, float) / radius
    p1, l1, az = np.radians(lat), np.radians(lon), np.radians(az_deg)
    p2 = np.arcsin(np.sin(p1) * np.cos(d) + np.cos(p1) * np.sin(d) * np.cos(az))
    l2 = l1 + np.arctan2(np.sin(az) * np.sin(d) * np.cos(p1), np.cos(d) - np.sin(p1) * np.sin(p2))
    return np.degrees(p2), np.degrees(l2)
