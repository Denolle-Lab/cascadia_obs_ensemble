#!/usr/bin/env python3
"""Pre-registered test (analysis/prereg.md): is the base of seismicity deeper beneath segment N
than beneath segment S?

Statistic: D90(N) - D90(S), the difference of the 90th percentiles of depth (km below sea level).
One-sided permutation p-value over N_PERM shuffles of the segment labels (seed SEED). The
hypothesis is supported if the difference is at least MIN_DIFF_KM and p < ALPHA.

    python3 depth_test.py CATALOG.csv

Prints one JSON object. Standard library only (Python >= 3.6).
"""
import csv
import json
import random
import sys

N_PERM = 5000
SEED = 11
MIN_DIFF_KM = 2.0
ALPHA = 0.05


def d90(values):
    s = sorted(values)
    k = 0.9 * (len(s) - 1)
    i = int(k)
    j = min(i + 1, len(s) - 1)
    return s[i] + (s[j] - s[i]) * (k - i)


def main(path):
    seg = {"N": [], "S": []}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["segment"] in seg:
                seg[r["segment"]].append(float(r["depth_km"]))
    obs = d90(seg["N"]) - d90(seg["S"])
    pooled = seg["N"] + seg["S"]
    n = len(seg["N"])
    rng = random.Random(SEED)
    hits = 0
    for _ in range(N_PERM):
        rng.shuffle(pooled)
        if d90(pooled[:n]) - d90(pooled[n:]) >= obs:
            hits += 1
    p = (hits + 1.0) / (N_PERM + 1.0)
    out = {"catalog": path, "d90_N_km": round(d90(seg["N"]), 2), "d90_S_km": round(d90(seg["S"]), 2),
           "diff_km": round(obs, 2), "p_value": round(p, 4), "n_N": n, "n_S": len(seg["S"]),
           "supported": bool(obs >= MIN_DIFF_KM and p < ALPHA)}
    print(json.dumps(out))
    return out


if __name__ == "__main__":
    main(sys.argv[1])
