#!/usr/bin/env python3
"""Build catalog differential times (HypoDD dt.ct format) for nearby event pairs.

Usage: python build_pairs.py [--events events.csv] [--picks picks.csv] [--out dt.ct]

For each event, the neighbours are the MAXNGH closest events within MAXSEP km (3-D distance). Each
pair gets one line per station and phase observed by both events: STA TT1 TT2 WGHT PHA.
Standard library only.
"""
import argparse
import csv
import math
import os

MAXNGH = 6
MAXSEP = 5.0


def dist(a, b):
    kx = 111.195 * math.cos(math.radians(a["lat"]))
    return math.sqrt(((a["lon"] - b["lon"]) * kx) ** 2 + ((a["lat"] - b["lat"]) * 111.195) ** 2
                     + (a["depth_km"] - b["depth_km"]) ** 2)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default=os.path.join(here, "events.csv"))
    ap.add_argument("--picks", default=os.path.join(here, "picks.csv"))
    ap.add_argument("--out", default=os.path.join(here, "dt.ct"))
    a = ap.parse_args()
    with open(a.events) as f:
        ev = [dict(r, lat=float(r["lat"]), lon=float(r["lon"]), depth_km=float(r["depth_km"]))
              for r in csv.DictReader(f)]
    obs = {}
    with open(a.picks) as f:
        for r in csv.DictReader(f):
            obs.setdefault(r["event_id"], {})[(r["station"], r["phase"])] = float(r["travel_time_s"])
    pairs = []
    seen = set()
    for i, e in enumerate(ev):
        order = sorted(range(len(ev)), key=lambda j: dist(e, ev[j]))
        neigh = [j for j in order if ev[j]["event_id"] != e["event_id"]][:MAXNGH]
        assert all(ev[j]["event_id"] != e["event_id"] for j in neigh)
        for j in neigh:
            if dist(e, ev[j]) > MAXSEP:
                break
            key = (min(i, j), max(i, j))
            if key in seen:
                continue
            seen.add(key)
            pairs.append(key)
    n_lines = 0
    with open(a.out, "w") as f:
        for i, j in pairs:
            a_id, b_id = ev[i]["event_id"], ev[j]["event_id"]
            common = sorted(set(obs.get(a_id, {})) & set(obs.get(b_id, {})))
            if len(common) < 4:
                continue
            f.write("# %8s %8s\n" % (a_id, b_id))
            for sta, pha in common:
                f.write("%-6s %8.4f %8.4f %5.2f %s\n" % (sta, obs[a_id][(sta, pha)], obs[b_id][(sta, pha)], 1.0, pha))
                n_lines += 1
    print("events %d, pairs %d, observation lines %d -> %s" % (len(ev), len(pairs), n_lines, a.out))


if __name__ == "__main__":
    main()
