"""D-B119 (3) step 4: power from counts (synthetic only). No depth, mechanism or orientation of real events is used.

Inputs from the real events: counts per quality subset, the sig_z distribution (depth error) and the h_max distribution
(horizontal error) of each subset. Synthetic truths are drawn per hypothesis; the draft decision rules of RULES_draft.md
are applied; we report how often the rule returns the true class, the wrong class or INCONCLUSIVE.

T1 depth class: dz = z - z_interface. Layers: upper plate dz < -D, interface band |dz| <= D, slab dz > D (D = 3 km).
   Rule: bootstrap 90 % CI of the median dz entirely inside one layer -> that layer; else INCONCLUSIVE.
   Error model: per-event N(0, sig_z) (sig_z resampled from the subset), plus an interface-model error common to the
   cluster N(0, 1.5 km), plus a common depth bias b in {0, +3, +5} km (the Gorda gate's deep-bias warning).
T2 mechanism majority: n mechanisms, class share p; rule: >= 2/3 of n in one class (n >= 6) -> that class.
T3 orientation: epicentres of a line source (length L, width 1 km, azimuth 292 deg) or an isotropic disc (radius 5 km),
   plus horizontal errors (h_max resampled, isotropic Gaussian); rule: aspect ratio of the principal axes >= 2 and
   azimuth within 20 deg of 292 deg -> 'aligned'; aspect < 1.5 -> 'isotropic'; else INCONCLUSIVE.
T4 b-value: Aki sigma_b = b / sqrt(N); two-sided distinguishability of b = 0.8 vs 1.2.

Run: python -I alvin_power.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
from scipy import stats                 # noqa: E402

import alvin_common as A                # noqa: E402

D = 3.0
SEED = 2026113019
NSIM = 2000
NBOOT = 400


def subsets(z):
    ok = ~z.floor_limited.fillna(False).astype(bool) & ~z.five_phase.fillna(False).astype(bool)
    return {
        "all": z.index == z.index,
        "Q1: tier A-C, not floor/5-phase": ok & z.tier.isin(list("ABC")),
        "Q2: Q1 + sig_z <= 3 km": ok & z.tier.isin(list("ABC")) & (z.sig_z <= 3),
        "Q3: Q1 + sig_z <= 2 km": ok & z.tier.isin(list("ABC")) & (z.sig_z <= 2),
        "Q4: Q3 + S pick within 25 km": ok & z.tier.isin(list("ABC")) & (z.sig_z <= 2) & (z.nearest_S_km <= 25),
        "Q5: Q4 + OBS within 20 km": ok & z.tier.isin(list("ABC")) & (z.sig_z <= 2) & (z.nearest_S_km <= 25)
        & (z.near_obs_km <= 20),
    }


def truth_dz(h, n, rng):
    if h == "upper":
        return rng.uniform(-10, -3.5, n)          # 3.5-10 km above the interface
    if h == "interface":
        return rng.normal(0, 1.0, n)
    return rng.uniform(3.5, 10, n)                # slab


def classify_median(dz, rng):
    b = rng.choice(dz, (NBOOT, len(dz)), replace=True)
    med = np.median(b, axis=1)
    lo, hi = np.percentile(med, [5, 95])
    if hi < -D:
        return "upper"
    if lo > D:
        return "slab"
    if lo >= -D and hi <= D:
        return "interface"
    return "inconclusive"


def t1(sig, n, rng, bias):
    out = {}
    for h in ("upper", "interface", "slab"):
        res = []
        for _ in range(NSIM // 4):
            tz = truth_dz(h, n, rng)
            obs = tz + rng.normal(0, 1, n) * rng.choice(sig, n) + rng.normal(0, 1.5) + bias
            res.append(classify_median(obs, rng))
        r = pd.Series(res).value_counts(normalize=True)
        out[h] = {k: round(float(r.get(k, 0.0)), 3) for k in ("upper", "interface", "slab", "inconclusive")}
    return out


def t2():
    rows = []
    for n in (2, 4, 6, 10, 15, 20):
        for p in (0.6, 0.75, 0.9):
            k = int(np.ceil(2 * n / 3))
            pw = float(1 - stats.binom.cdf(k - 1, n, p)) if n >= 6 else 0.0
            fp = float(1 - stats.binom.cdf(k - 1, n, 1 - p)) if n >= 6 else 0.0
            rows.append(dict(n=n, true_share=p, k_needed=k, power=round(pw, 3), false_call=round(fp, 3)))
    return rows


def t3(hmax, n, rng):
    def fit(x, y):
        c = np.cov(np.c_[x, y].T)
        w, v = np.linalg.eigh(c)
        az = np.degrees(np.arctan2(v[0, 1], v[1, 1])) % 180
        return np.sqrt(w[1] / max(w[0], 1e-9)), az

    def call(asp, az):
        d = min(abs(az - 112) % 180, 180 - abs(az - 112) % 180)     # 292 deg == 112 deg (axis)
        if asp >= 2 and d <= 20:
            return "aligned"
        if asp < 1.5:
            return "isotropic"
        return "inconclusive"
    out = {}
    for truth in ("line L=10 km", "line L=20 km", "disc r=5 km"):
        res = []
        for _ in range(NSIM // 4):
            if truth.startswith("line"):
                L = float(truth.split("=")[1].split()[0])
                s = rng.uniform(-L / 2, L / 2, n)
                t = rng.normal(0, 0.5, n)
                a = np.radians(292)
                x, y = s * np.sin(a) + t * np.cos(a), s * np.cos(a) - t * np.sin(a)
            else:
                r = 5 * np.sqrt(rng.uniform(0, 1, n))
                th = rng.uniform(0, 2 * np.pi, n)
                x, y = r * np.cos(th), r * np.sin(th)
            e = rng.choice(hmax, n) / np.sqrt(2)
            x, y = x + rng.normal(0, 1, n) * e, y + rng.normal(0, 1, n) * e
            res.append(call(*fit(x, y)))
        r = pd.Series(res).value_counts(normalize=True)
        out[truth] = {k: round(float(r.get(k, 0.0)), 3) for k in ("aligned", "isotropic", "inconclusive")}
    return out


def t4(N):
    # z-score separating b = 0.8 and 1.2 with Aki errors at the midpoint b = 1.0
    sig = 1.0 / np.sqrt(N) if N > 0 else np.inf
    return dict(N=int(N), sigma_b_at_b1=round(float(sig), 3), separation_sigma=round(float(0.4 / (np.sqrt(2) * sig)), 2))


def main():
    rng = np.random.default_rng(SEED)
    z = pd.read_csv(A.BIG / "alvin_zone_events.csv.gz")
    counts, power = {}, {}
    for k in ("S", "N", "W"):
        d = z[z.zone == k]
        sub = subsets(d)
        counts[k] = {name: int(m.sum()) for name, m in sub.items()}
        counts[k]["Q3 by calendar year"] = d[sub["Q3: Q1 + sig_z <= 2 km"]].year.value_counts().sort_index().to_dict()
        counts[k]["Q3 median sig_z"] = round(float(d[sub["Q3: Q1 + sig_z <= 2 km"]].sig_z.median()), 2)
        counts[k]["Q1 median h_max"] = round(float(d[sub["Q1: tier A-C, not floor/5-phase"]].h_max.median()), 2)
    # T1 for S and N on the subsets Q3 and Q4; T3 on Q1 with its h_max and with relative-relocation errors (0.3 km)
    for k in ("S", "N"):
        d = z[z.zone == k]
        sub = subsets(d)
        power[k] = {}
        for qn in ("Q3: Q1 + sig_z <= 2 km", "Q4: Q3 + S pick within 25 km"):
            m = sub[qn]
            n = int(m.sum())
            if n < 5:
                power[k][qn] = "n < 5: not simulated"
                continue
            sig = d[m].sig_z.values
            power[k][qn] = {f"bias {b:+.0f} km": t1(sig, n, rng, b) for b in (0.0, 3.0, 5.0)}
        m = sub["Q1: tier A-C, not floor/5-phase"]
        n = int(m.sum())
        power[k]["T3 absolute locations (Q1)"] = dict(n=n, **t3(d[m].h_max.values, n, rng))
        power[k]["T3 relative relocation (errors 0.3 km)"] = dict(n=n, **t3(np.full(n, 0.3), n, rng))
        for mth in (1.5, 2.0):
            power[k][f"T4 b-value, M >= {mth}"] = t4((d.M >= mth).sum())
    res = dict(generated=pd.Timestamp.now(tz="America/Los_Angeles").strftime("%Y-%m-%d %H:%M:%S %Z"), seed=SEED,
               nsim=NSIM, D_km=D, zone_events_md5=A.md5(A.BIG / "alvin_zone_events.csv.gz"), counts=counts,
               power=power, t2_mechanisms=t2())
    (A.BIG / "power.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
