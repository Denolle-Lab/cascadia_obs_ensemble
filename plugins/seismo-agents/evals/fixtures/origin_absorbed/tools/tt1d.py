#!/usr/bin/env python3
"""Exact first-arrival travel times in a flat layered model (direct and head waves).

Model file: CSV with columns depth_km (top of the layer, km below sea level), vp, vs (km/s).
Each layer has a constant velocity down to the next top; the last layer extends downward.
Depths are km below sea level, positive down (a station 0.4 km above sea level has depth -0.4).
Above the first top, the first layer's velocity is used.

    python3 tt1d.py MODEL.csv --phase P --source-depth 8 --receiver-depth -0.2 --distance 35

As a module: Layered.from_model(read_model(path), "P").time(zs, zr, x) -> (t, dt/dx, dt/dzs).
Standard library only (Python >= 3.6).
"""
import argparse
import csv
import math


def read_model(path):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            rows.append((float(r["depth_km"]), float(r["vp"]), float(r["vs"])))
    rows.sort()
    return rows


class Layered(object):
    def __init__(self, tops, vel):
        self.tops = list(tops)
        self.vel = list(vel)

    @classmethod
    def from_model(cls, rows, phase):
        k = 1 if phase.upper().startswith("P") else 2
        return cls([r[0] for r in rows], [r[k] for r in rows])

    def _index(self, z):
        i = 0
        while i + 1 < len(self.tops) and z >= self.tops[i + 1]:
            i += 1
        return i

    def _pieces(self, za, zb):
        """(thickness, velocity) of the layers between depths za < zb."""
        out = []
        if zb <= za:
            return out
        i = self._index(za)
        z = za
        while z < zb - 1e-12:
            bot = self.tops[i + 1] if i + 1 < len(self.tops) else float("inf")
            zz = min(bot, zb)
            out.append((zz - z, self.vel[i]))
            z = zz
            i = min(i + 1, len(self.vel) - 1)
        return out

    def velocity(self, z):
        return self.vel[self._index(z)]

    def _direct(self, zs, zr, x):
        pcs = self._pieces(min(zs, zr), max(zs, zr))
        sign = 1.0 if zs >= zr else -1.0
        if not pcs:  # same depth: a horizontal ray in the layer
            v = self.velocity(zs)
            return x / v, 1.0 / v, 0.0
        vmax = max(v for _, v in pcs)
        if x <= 0.0:
            return sum(h / v for h, v in pcs), 0.0, sign / self.velocity(zs)

        def X(q):  # q = p * vmax in [0, 1)
            p = q / vmax
            return sum(h * p * v / math.sqrt(1.0 - (p * v) ** 2) for h, v in pcs)
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if X(mid) < x:
                lo = mid
            else:
                hi = mid
        p = 0.5 * (lo + hi) / vmax
        t = sum(h / (v * math.sqrt(1.0 - (p * v) ** 2)) for h, v in pcs)
        v_src = self.velocity(zs)
        return t, p, sign * math.sqrt(max(1.0 / v_src ** 2 - p * p, 0.0))

    def _heads(self, zs, zr, x):
        best = None
        for k in range(1, len(self.tops)):
            zk = self.tops[k]
            if zk <= max(zs, zr):
                continue
            vk = self.vel[k]
            legs = self._pieces(zs, zk) + self._pieces(zr, zk)
            if any(v >= vk for _, v in legs):
                continue
            p = 1.0 / vk
            xc = sum(h * p * v / math.sqrt(1.0 - (p * v) ** 2) for h, v in legs)
            if x < xc:
                continue
            t = x * p + sum(h * math.sqrt(1.0 / v ** 2 - p * p) for h, v in legs)
            if best is None or t < best[0]:
                v_src = self.velocity(zs)
                best = (t, p, -math.sqrt(max(1.0 / v_src ** 2 - p * p, 0.0)))
        return best

    def time(self, zs, zr, x):
        """First arrival from a source at depth zs to a receiver at depth zr, distance x (km)."""
        best = self._direct(zs, zr, x)
        h = self._heads(zs, zr, x)
        if h is not None and h[0] < best[0]:
            best = h
        return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--phase", default="P")
    ap.add_argument("--source-depth", type=float, required=True)
    ap.add_argument("--receiver-depth", type=float, default=0.0)
    ap.add_argument("--distance", type=float, required=True)
    a = ap.parse_args()
    lay = Layered.from_model(read_model(a.model), a.phase)
    print("%.4f" % lay.time(a.source_depth, a.receiver_depth, a.distance)[0])


if __name__ == "__main__":
    main()
