"""First-arrival P/S travel times in a flat layered (1-D) model, source and receiver at any depth (km below sea level).

Direct rays by a ray-parameter sweep, refracted (head) waves along every interface below the source; fine layering
approximates gradients and turning rays. Used only for the sandbox depth diagnosis of the ridge-axis events (no event
of the catalog is changed). Earth flattening ignored (< 0.1 km at the distances used, <= 200 km).
"""
from __future__ import annotations

import numpy as np


class Layered:
    def __init__(self, z_top, v):
        """z_top: depths of layer tops (km bsl, increasing, first = model top); v: velocity of each layer (km/s)."""
        self.zt = np.asarray(z_top, float)
        self.v = np.asarray(v, float)
        self.zb = np.r_[self.zt[1:], 1e4]

    def thick_between(self, za, zb):
        """thickness of each layer within [za, zb] (za < zb)."""
        return np.clip(np.minimum(self.zb, zb) - np.maximum(self.zt, za), 0, None)

    def table(self, zr, zs_grid, x_grid, npp=3000):
        """T[zs, x] for receiver depth zr and source depths zs_grid (>= zr) on distances x_grid."""
        T = np.full((len(zs_grid), len(x_grid)), np.inf)
        for i, zs in enumerate(zs_grid):
            h = self.thick_between(min(zr, zs), max(zr, zs))
            m = h > 0
            if not m.any():  # same depth: horizontal ray in the layer
                k = np.searchsorted(self.zt, zs, side="right") - 1
                T[i] = x_grid / self.v[k]
            else:
                hv, vv = h[m], self.v[m]
                vmax = vv.max()
                u = np.linspace(0, 1, npp)[:-1]
                p = (1 - (1 - u) ** 3) / vmax * (1 - 1e-7)  # dense near 1/vmax
                q = np.sqrt(1 - (p[:, None] * vv[None, :]) ** 2)
                X = (hv[None, :] * p[:, None] * vv[None, :] / q).sum(1)
                TT = (hv[None, :] / (vv[None, :] * q)).sum(1)
                Td = np.interp(x_grid, X, TT, right=np.inf)
                # beyond the sweep: extend with the last slope (grazing in the fastest layer)
                far = x_grid > X[-1]
                Td[far] = TT[-1] + (x_grid[far] - X[-1]) / vmax
                T[i] = Td
            # head waves along the top of every deeper layer faster than everything above it (down to the interface)
            zdeep = max(zr, zs)
            for k in range(len(self.zt)):
                ztop = self.zt[k]
                if ztop <= zdeep:
                    continue
                vk = self.v[k]
                hup = self.thick_between(zr, ztop)
                hdn = self.thick_between(zs, ztop)
                above = (hup > 0) | (hdn > 0)
                if (self.v[above] >= vk).any():
                    continue
                s = np.sqrt(np.clip(1 / self.v ** 2 - 1 / vk ** 2, 0, None))
                tan = (self.v / vk) / np.sqrt(np.clip(1 - (self.v / vk) ** 2, 1e-12, None))
                ti = ((hup + hdn) * s).sum()
                xc = ((hup + hdn) * tan).sum()
                Th = np.where(x_grid >= xc, x_grid / vk + ti, np.inf)
                T[i] = np.minimum(T[i], Th)
        return T


def from_profile(z_nodes, v_nodes, z_top, z_bot=80.0, dz=0.25):
    """Fine layered model from a piecewise-linear profile (z_nodes km bsl, v_nodes km/s), top at z_top."""
    zt = np.arange(z_top, z_bot, dz)
    v = np.interp(zt + dz / 2, z_nodes, v_nodes)
    return Layered(zt, v)
