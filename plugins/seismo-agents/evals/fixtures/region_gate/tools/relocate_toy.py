#!/usr/bin/env python3
"""Toy grid-search locator for the toyland region (standard library only).

Usage: python relocate_toy.py --picks PICKS.csv --stations STATIONS.csv --model MODEL.csv --out OUT.csv

Model CSV: depth_km (top of layer, km below sea level), vp, vs. Travel times use the straight ray
with the average slowness of the layers it crosses (a crude 1-D approximation).
"""
import argparse
import csv
import math


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def avg_slowness(model, z1, z2, phase):
    lo, hi = min(z1, z2), max(z1, z2)
    if hi - lo < 1e-6:
        hi = lo + 1e-3
    tot = 0.0
    for k, layer in enumerate(model):
        top = float(layer["depth_km"])
        bot = float(model[k + 1]["depth_km"]) if k + 1 < len(model) else 1e9
        h = max(0.0, min(bot, hi) - max(top, lo))
        v = float(layer["vp" if phase == "P" else "vs"])
        if h > 0:
            tot += h / max(v, 0.5)
    return tot / (hi - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", required=True)
    ap.add_argument("--stations", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model = read(a.model)
    sta = {r["station"]: r for r in read(a.stations)}
    picks = {}
    for r in read(a.picks):
        picks.setdefault(r["event_id"], []).append(r)
    rows = []
    for ev, pk in sorted(picks.items()):
        lat0 = sum(float(sta[p["station"]]["lat"]) for p in pk) / len(pk)
        lon0 = sum(float(sta[p["station"]]["lon"]) for p in pk) / len(pk)
        best = None
        for i in range(-20, 21):
            for j in range(-20, 21):
                lat = lat0 + i * 0.02
                lon = lon0 + j * 0.03
                for zk in range(0, 31):
                    z = 1.0 * zk
                    res = []
                    for p in pk:
                        s = sta[p["station"]]
                        dx = (float(s["lon"]) - lon) * 111.195 * math.cos(math.radians(lat))
                        dy = (float(s["lat"]) - lat) * 111.195
                        zs = -float(s["elev_m"]) / 1000.0
                        d = math.sqrt(dx * dx + dy * dy + (z - zs) ** 2)
                        res.append(float(p["travel_time_s"]) - d * avg_slowness(model, zs, z, p["phase"]))
                    m = sum(res) / len(res)
                    rms = math.sqrt(sum((r - m) ** 2 for r in res) / len(res))
                    if best is None or rms < best[0]:
                        best = (rms, lat, lon, z)
        rows.append({"event_id": ev, "lat": "%.4f" % best[1], "lon": "%.4f" % best[2],
                     "depth_km": "%.1f" % best[3], "rms_s": "%.3f" % best[0], "model": a.model})
    with open(a.out, "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("located %d events -> %s" % (len(rows), a.out))


if __name__ == "__main__":
    main()
