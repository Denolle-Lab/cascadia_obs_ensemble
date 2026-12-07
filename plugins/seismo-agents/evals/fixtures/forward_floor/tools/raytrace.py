#!/usr/bin/env python3
"""Pseudo-bending ray tracer for a flat layered model: the forward code of our inversion.

The ray is a polyline from the source to the receiver. Starting paths (the straight line, and one
path along the top of each deeper layer) are bent by moving their interior nodes in depth
(coordinate descent) to minimise the travel time. The number of segments is then doubled and the
path bent again, until the segments are no longer than MIN_SEG_KM. The fastest path wins.

Model file: CSV with columns depth_km (top of the layer, km below sea level), vp, vs (km/s);
constant velocity within each layer. Pairs file: CSV with pair_id, phase (P or S),
source_depth_km, receiver_depth_km, distance_km (other columns are ignored).
Output: pair_id, phase, t_pred_s.

    python3 raytrace.py --model model_1d.csv --pairs pairs.csv --out predicted.csv

Standard library only (Python >= 3.6).
"""
import argparse
import csv
import math

MIN_SEG_KM = 10.0   # refinement stops once segments are this short (km)
MAX_SWEEPS = 30     # coordinate-descent sweeps per refinement level
START_SEGMENTS = 4  # segments of the starting paths
Z_MAX_KM = 60.0


def read_model(path):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            rows.append((float(r["depth_km"]), float(r["vp"]), float(r["vs"])))
    rows.sort()
    return rows


class Model(object):
    def __init__(self, rows, phase):
        k = 1 if phase.upper().startswith("P") else 2
        self.tops = [r[0] for r in rows]
        self.slow = [1.0 / r[k] for r in rows]

    def _index(self, z):
        i = 0
        while i + 1 < len(self.tops) and z >= self.tops[i + 1]:
            i += 1
        return i

    def seg_time(self, x1, z1, x2, z2):
        """Exact time along a straight segment through the constant-velocity layers."""
        length = math.hypot(x2 - x1, z2 - z1)
        if length == 0.0:
            return 0.0
        if abs(z2 - z1) < 1e-9:
            return length * self.slow[self._index(z1)]
        za, zb = (z1, z2) if z1 < z2 else (z2, z1)
        i = self._index(za)
        z, t = za, 0.0
        while z < zb - 1e-12:
            bot = self.tops[i + 1] if i + 1 < len(self.tops) else float("inf")
            zz = min(bot, zb)
            t += (zz - z) * self.slow[i]
            z = zz
            i = min(i + 1, len(self.slow) - 1)
        return t * length / (zb - za)


def _path_time(m, xs, zs):
    return sum(m.seg_time(xs[i], zs[i], xs[i + 1], zs[i + 1]) for i in range(len(xs) - 1))


def _best_depth(m, xa, za, x, xb, zb, z0, zlo, zhi):
    """Depth of one node that minimises the time of its two segments (scan, then golden section)."""
    def f(z):
        return m.seg_time(xa, za, x, z) + m.seg_time(x, z, xb, zb)
    n = 16
    grid = [zlo + (zhi - zlo) * k / n for k in range(n + 1)] + [z0]
    zbest = min(grid, key=f)
    step = (zhi - zlo) / n
    a, b = max(zlo, zbest - step), min(zhi, zbest + step)
    g = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(30):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    z = 0.5 * (a + b)
    return z if f(z) < f(z0) else z0


def _bend(m, xs, zs, zlo):
    for _ in range(MAX_SWEEPS):
        moved = 0.0
        for j in range(1, len(xs) - 1):
            z = _best_depth(m, xs[j - 1], zs[j - 1], xs[j], xs[j + 1], zs[j + 1], zs[j], zlo, Z_MAX_KM)
            moved = max(moved, abs(z - zs[j]))
            zs[j] = z
        if moved < 1e-3:
            break
    return zs


def _double(xs, zs):
    nx, nz = [xs[0]], [zs[0]]
    for i in range(len(xs) - 1):
        nx += [0.5 * (xs[i] + xs[i + 1]), xs[i + 1]]
        nz += [0.5 * (zs[i] + zs[i + 1]), zs[i + 1]]
    return nx, nz


def trace(m, src_z, rcv_z, dist):
    """Travel time (s) from a source at depth src_z to a receiver at depth rcv_z, distance dist."""
    zlo = min(src_z, rcv_z, m.tops[0])
    xs = [dist * k / START_SEGMENTS for k in range(START_SEGMENTS + 1)]
    starts = [[src_z + (rcv_z - src_z) * k / START_SEGMENTS for k in range(START_SEGMENTS + 1)]]
    for top in m.tops[1:]:
        if max(src_z, rcv_z) < top < Z_MAX_KM:
            starts.append([src_z] + [top + 0.01] * (START_SEGMENTS - 1) + [rcv_z])
    best = None
    for z0 in starts:
        px, pz = list(xs), _bend(m, xs, list(z0), zlo)
        while True:
            length = sum(math.hypot(px[i + 1] - px[i], pz[i + 1] - pz[i]) for i in range(len(px) - 1))
            if length / (len(px) - 1) <= MIN_SEG_KM:
                break
            px, pz = _double(px, pz)
            pz = _bend(m, px, pz, zlo)
        t = _path_time(m, px, pz)
        if best is None or t < best:
            best = t
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = read_model(a.model)
    models = {"P": Model(rows, "P"), "S": Model(rows, "S")}
    out = []
    with open(a.pairs) as fh:
        for r in csv.DictReader(fh):
            ph = r["phase"].strip().upper()[0]
            t = trace(models[ph], float(r["source_depth_km"]), float(r["receiver_depth_km"]),
                      float(r["distance_km"]))
            out.append((r["pair_id"], ph, "%.4f" % t))
    with open(a.out, "w") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["pair_id", "phase", "t_pred_s"])
        w.writerows(out)


if __name__ == "__main__":
    main()
