#!/usr/bin/env python3
"""Swarm share at releasing versus restraining step-overs.

Usage: python swarm_share.py [--sequences data/sequences.csv] [--stepovers data/stepovers.csv]
                             [--buffer-km 2] [--n-perm 2000] [--seed 1] [--out results.json]

A sequence belongs to a step-over if its along-strike position lies inside the step-over's
[km_from - buffer, km_to + buffer]. The statistic is the swarm share (percent of sequences of type
swarm) at releasing minus restraining step-overs; the one-sided p-value comes from permuting the
step-over senses. Standard library only.
"""
import argparse
import csv
import json
import os


def xorshift32(seed):
    state = (seed * 2654435761) & 0xFFFFFFFF or 1
    while True:
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        yield state


def share(seqs, stepovers, senses, sense, buf):
    n = k = 0
    for so, s in zip(stepovers, senses):
        if s != sense:
            continue
        for q in seqs:
            if so["km_from"] - buf <= q["km"] <= so["km_to"] + buf:
                n += 1
                k += q["type"] == "swarm"
    return (100.0 * k / n if n else float("nan")), n


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequences", default=os.path.join(here, "..", "data", "sequences.csv"))
    ap.add_argument("--stepovers", default=os.path.join(here, "..", "data", "stepovers.csv"))
    ap.add_argument("--buffer-km", type=float, default=2.0)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    a = ap.parse_args()
    with open(a.sequences) as f:
        seqs = [dict(r, km=float(r["km"])) for r in csv.DictReader(f)]
    with open(a.stepovers) as f:
        sos = [dict(r, km_from=float(r["km_from"]), km_to=float(r["km_to"])) for r in csv.DictReader(f)]
    senses = [s["stepover_sense"] for s in sos]
    rel, n_rel = share(seqs, sos, senses, "releasing", a.buffer_km)
    res, n_res = share(seqs, sos, senses, "restraining", a.buffer_km)
    obs = rel - res
    gen = xorshift32(a.seed)
    hits = 0
    for _ in range(a.n_perm):
        p = list(senses)
        for i in range(len(p) - 1, 0, -1):
            j = next(gen) % (i + 1)
            p[i], p[j] = p[j], p[i]
        d = share(seqs, sos, p, "releasing", a.buffer_km)[0] - share(seqs, sos, p, "restraining", a.buffer_km)[0]
        hits += d >= obs
    out = {"swarm_share_releasing_pct": round(rel, 2), "n_releasing": n_rel,
           "swarm_share_restraining_pct": round(res, 2), "n_restraining": n_res,
           "difference_pp": round(obs, 2), "p_one_sided": round((1 + hits) / (1 + a.n_perm), 4),
           "buffer_km": a.buffer_km, "n_perm": a.n_perm, "seed": a.seed}
    print(json.dumps(out, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
