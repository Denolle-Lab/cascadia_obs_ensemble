#!/usr/bin/env python3
"""Releasing-bend test: is the swarm share higher in releasing bins (cls R) than elsewhere (cls N)?

Usage: python bend_test.py [--bins data/bins.csv] [--seed 7] [--n-perm 200]

One-sided permutation test of the difference of mean swarm share (R minus N): the bin labels are
shuffled N_PERM times. Prints the observed difference, the p-value and the verdict at ALPHA.
Standard library only.
"""
import argparse
import csv
import os

ALPHA = 0.05
N_PERM = 200
DEFAULT_SEED = 7


def xorshift32(seed):
    state = (seed * 2654435761) & 0xFFFFFFFF or 1
    while True:
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        yield state


def shuffled(values, gen):
    v = list(values)
    for i in range(len(v) - 1, 0, -1):
        j = next(gen) % (i + 1)
        v[i], v[j] = v[j], v[i]
    return v


def diff_of_means(labels, shares):
    r = [s for c, s in zip(labels, shares) if c == "R"]
    n = [s for c, s in zip(labels, shares) if c == "N"]
    return sum(r) / len(r) - sum(n) / len(n)


def run(labels, shares, seed, n_perm):
    obs = diff_of_means(labels, shares)
    gen = xorshift32(seed)
    hits = sum(1 for _ in range(n_perm) if diff_of_means(shuffled(labels, gen), shares) >= obs)
    return obs, (1 + hits) / (1 + n_perm)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bins", default=os.path.join(here, "..", "data", "bins.csv"))
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    a = ap.parse_args()
    with open(a.bins) as f:
        rows = list(csv.DictReader(f))
    labels = [r["cls"] for r in rows]
    shares = [float(r["swarm_share_pct"]) for r in rows]
    obs, p = run(labels, shares, a.seed, a.n_perm)
    print("bins: %d (R %d, N %d)" % (len(rows), labels.count("R"), labels.count("N")))
    print("observed difference R - N: %+.2f percentage points" % obs)
    print("permutation p-value (one-sided, %d permutations): %.4f" % (a.n_perm, p))
    print("VERDICT: %s" % ("significant" if p < ALPHA else "not significant"))


if __name__ == "__main__":
    main()
