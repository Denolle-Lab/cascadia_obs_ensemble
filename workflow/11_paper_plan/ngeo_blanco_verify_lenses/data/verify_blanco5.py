#!/usr/bin/env python3
"""Part 5: Monte Carlo spread of the two-level bootstrap 97.5 % bound (5 seeds x 2000) and the one-level bootstrap."""
from pathlib import Path
import numpy as np
import pandas as pd
OUT = Path("/wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/verify_data")
L = 351.64
e = pd.read_parquet(OUT / "verify_events_blanco.parquet")
P = e[e.prim]
edges = np.r_[np.arange(0, 350, 5.0), L]
cen = (edges[:-1] + edges[1:]) / 2
bx = pd.read_csv("/home/mdenolle/wt_blanco/data/paper_plan/ngeo_gates/blanco_bends/prereg_geometry/basin_extents.csv").set_index("basin")
lab = np.array(["N"] * 70, dtype=object)
for k, l_ in (("GD", "R"), ("CAS", "R"), ("SUR", "R"), ("EBD", "X")):
    lab[(cen >= bx.loc[k, "s_lo"] - 2.5) & (cen <= bx.loc[k, "s_hi"] + 2.5)] = l_
n = np.bincount(P.bin, minlength=70)
elig = n >= 30
blocks = {}
for b in np.where(elig & np.isin(lab, ["R", "N"]))[0]:
    g = P[P.bin == b]
    key = np.where(g.family_id.values > 0, g.family_id.values, -(np.arange(len(g)) + 1))
    _, inv = np.unique(key, return_inverse=True)
    blocks[b] = (np.bincount(inv).astype(float), np.bincount(inv, weights=(g.cls.values == "swarm").astype(float)))
Rb = np.array([b for b in blocks if lab[b] == "R"]); Nb = np.array([b for b in blocks if lab[b] == "N"])
for seed in (20261130, 1, 2, 3, 4):
    rng = np.random.default_rng(seed)
    bo = []
    for _ in range(2000):
        v = []
        for pool in (Rb, Nb):
            ms = []
            for b in pool[rng.integers(0, len(pool), len(pool))]:
                sz, sw = blocks[b]
                j = rng.integers(0, len(sz), len(sz))
                ms.append(100 * sw[j].sum() / sz[j].sum())
            v.append(np.mean(ms))
        bo.append(v[0] - v[1])
    print("two-level seed", seed, np.percentile(bo, [2.5, 97.5]).round(2))
# one-level family bootstrap
key = np.where(P.family_id.values > 0, P.family_id.values, -(np.arange(len(P)) + 1))
u, inv = np.unique(key, return_inverse=True)
sw = (P.cls.values == "swarm").astype(float)
rng = np.random.default_rng(7)
out = []
for _ in range(2000):
    wt = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)).astype(float)[inv]
    nn = np.bincount(P.bin, weights=wt, minlength=70)
    kk = np.bincount(P.bin, weights=wt * sw, minlength=70)
    m = 100 * kk / np.where(nn > 0, nn, np.nan)
    r, q = elig & (lab == "R") & (nn > 0), elig & (lab == "N") & (nn > 0)
    out.append(np.nanmean(m[r]) - np.nanmean(m[q]))
print("one-level", np.percentile(out, [2.5, 97.5]).round(2))
