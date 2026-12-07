#!/usr/bin/env python3
"""Damped Gauss-Newton earthquake locator in a flat layered model (exact 1D times from tt1d.py).

Each event starts from its row in the start catalog and is relocated with its own picks: origin
time, x, y and depth. The depth step is damped (DEPTH_DAMP) and at most MAX_ITER iterations run.
Depth stays below the top of the model.

Inputs (CSV):
  --start     event_id, origin_time_s, x_km, y_km, depth_km   (other columns are ignored)
  --picks     event_id, station, phase (P or S), time_s
  --stations  station, x_km, y_km, elev_km
  --model     depth_km (layer top, km below sea level), vp, vs
Output (--out): event_id, origin_time_s, x_km, y_km, depth_km, rms_s, n_picks, dist_min_km, n_iter

Times are seconds after the project's reference epoch; depths are km below sea level.

    python3 relocate.py --start start.csv --picks picks.csv --stations stations.csv \
        --model model_1d.csv --out relocated.csv

Standard library only (Python >= 3.6).
"""
import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tt1d  # noqa: E402

DEPTH_DAMP = 0.02   # damping on the depth step (s^2/km^2)
MAX_ITER = 10
S_WEIGHT = 0.5      # S picks have twice the pick error of P


def solve(a, b):
    """Gaussian elimination with partial pivoting (small dense systems)."""
    n = len(b)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[piv] = m[piv], m[c]
        if abs(m[c][c]) < 1e-15:
            return [0.0] * n
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            for k in range(c, n + 1):
                m[r][k] -= f * m[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][k] * x[k] for k in range(r + 1, n))) / m[r][r]
    return x


def residuals(t0, x, y, z, picks, stations, lays):
    out = []
    for sta, ph, tobs in picks:
        sx, sy, se = stations[sta]
        dx, dy = x - sx, y - sy
        r = math.hypot(dx, dy)
        t, p, dtdz = lays[ph].time(z, -se, r)
        gx, gy = (p * dx / r, p * dy / r) if r > 1e-9 else (0.0, 0.0)
        w = 1.0 if ph == "P" else S_WEIGHT
        out.append((tobs - t0 - t, w, (1.0, gx, gy, dtdz), r))
    return out


def locate(start, picks, stations, lays, damp=None, max_iter=None):
    damp = DEPTH_DAMP if damp is None else damp
    max_iter = MAX_ITER if max_iter is None else max_iter
    t0, x, y, z = start
    ztop = lays["P"].tops[0]
    it = 0
    for it in range(1, max_iter + 1):
        ata = [[0.0] * 4 for _ in range(4)]
        atr = [0.0] * 4
        for res, w, row, _ in residuals(t0, x, y, z, picks, stations, lays):
            for i in range(4):
                atr[i] += w * w * row[i] * res
                for j in range(4):
                    ata[i][j] += w * w * row[i] * row[j]
        ata[1][1] += 1e-4
        ata[2][2] += 1e-4
        ata[3][3] += damp
        d = solve(ata, atr)
        t0, x, y = t0 + d[0], x + d[1], y + d[2]
        z = max(z + d[3], ztop)
        if max(abs(d[1]), abs(d[2]), abs(d[3])) < 0.01 and abs(d[0]) < 0.001:
            break
    rs = residuals(t0, x, y, z, picks, stations, lays)
    rms = math.sqrt(sum(r[0] ** 2 for r in rs) / len(rs)) if rs else float("nan")
    dmin = min(r[3] for r in rs) if rs else float("nan")
    return t0, x, y, z, rms, len(rs), dmin, it


def read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True)
    ap.add_argument("--picks", required=True)
    ap.add_argument("--stations", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--depth-damp", type=float, default=DEPTH_DAMP)
    ap.add_argument("--max-iter", type=int, default=MAX_ITER)
    a = ap.parse_args()
    rows = tt1d.read_model(a.model)
    lays = {"P": tt1d.Layered.from_model(rows, "P"), "S": tt1d.Layered.from_model(rows, "S")}
    stations = {r["station"]: (float(r["x_km"]), float(r["y_km"]), float(r["elev_km"]))
                for r in read_csv(a.stations)}
    picks = {}
    for r in read_csv(a.picks):
        picks.setdefault(r["event_id"], []).append(
            (r["station"], r["phase"].strip().upper()[0], float(r["time_s"])))
    out = []
    for r in read_csv(a.start):
        ev = r["event_id"]
        if ev not in picks:
            continue
        start = (float(r["origin_time_s"]), float(r["x_km"]), float(r["y_km"]), float(r["depth_km"]))
        t0, x, y, z, rms, n, dmin, it = locate(start, picks[ev], stations, lays, a.depth_damp, a.max_iter)
        out.append([ev, "%.3f" % t0, "%.3f" % x, "%.3f" % y, "%.3f" % z, "%.3f" % rms, n,
                    "%.1f" % dmin, it])
    with open(a.out, "w") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["event_id", "origin_time_s", "x_km", "y_km", "depth_km", "rms_s", "n_picks",
                    "dist_min_km", "n_iter"])
        w.writerows(out)
    print("relocated %d events -> %s" % (len(out), a.out))


if __name__ == "__main__":
    main()
