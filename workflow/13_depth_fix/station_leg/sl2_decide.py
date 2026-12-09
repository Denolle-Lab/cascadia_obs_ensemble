"""F2a stage 2 (depth-fix study, plan EL-149): the registered reading rules of F/F2a/stage2/RULES.md (sections 4-5) as
code, and the synthetic study that shows every verdict is reachable at the sizes of this tile. Draft/test run (the region
config is not signed off).

  python sl2_decide.py synth --out DIR       # synthetic study only (no real data is read)

The scorer (sl2_score.py) imports the functions below; the thresholds here are the registered ones and must not change
after registration (RULES.md section 9 logs any change).

Conventions (RULES.md section 4): dz = depth(arm A) - depth(arm B) per event, km, positive = A deeper, on events LOCATED in
both arms. Medians come with an event-level bootstrap 95 % interval (NB resamples, seed 1). The tile is one 25 km
production tile, i.e. one block at the scale of the spatial correlation used elsewhere in the study (N1a: 25 km tiles),
so the event-level interval is optimistic and is labelled as such in every table.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

NB = 2000
SMALL_KM, LARGE_KM = 1.0, 2.0     # card EL-149 prediction: < 1 km (per-station constant); > 2 km (depth-dependent part)
NMIN_PAIR = 10                    # fewer shared located events than this: NOT COMPUTABLE
NMIN_REF = 5                      # fewer matched pairs than this: listed per pair, no verdict
TERM_ABS_S, TERM_REL = 0.10, 0.25  # 'about d': |dterm - d| <= max(0.10 s, 0.25 |d|)
TERM_NMIN = 10                    # station-phase needs >= 10 term arrivals in both arms for a term verdict


def med_ci(v, seed=1, nb=NB):
    """median, event-bootstrap 95 % interval, quartiles and n of the finite values of v."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return dict(median=np.nan, lo=np.nan, hi=np.nan, q25=np.nan, q75=np.nan, n=0)
    med = float(np.median(v))
    if n >= 2:
        rng = np.random.default_rng(seed)
        m = np.median(rng.choice(v, size=(nb, n), replace=True), axis=1)
        lo, hi = (float(x) for x in np.percentile(m, [2.5, 97.5]))
    else:
        lo = hi = np.nan
    q25, q75 = (float(x) for x in np.percentile(v, [25, 75]))
    return dict(median=med, lo=lo, hi=hi, q25=q25, q75=q75, n=n)


def operator_verdict(dz, seed=1):
    """R1: size of a depth change (median of dz) against the card's thresholds.
    SMALL (|m| < 1 km), INTERMEDIATE (1-2 km), LARGE (|m| > 2 km); 'resolved' when the whole 95 % interval lies in the
    same class; NOT COMPUTABLE below NMIN_PAIR shared events."""
    s = med_ci(dz, seed)
    if s["n"] < NMIN_PAIR:
        return dict(s, verdict="NOT_COMPUTABLE", resolved=False)
    a = abs(s["median"])
    cls = "SMALL" if a < SMALL_KM else ("LARGE" if a > LARGE_KM else "INTERMEDIATE")

    def c(x):
        return "SMALL" if abs(x) < SMALL_KM else ("LARGE" if abs(x) > LARGE_KM else "INTERMEDIATE")
    # the interval is in one class only if it does not cross 0 into the other sign's classes either
    if s["lo"] < 0 < s["hi"]:
        resolved = cls == "SMALL" and abs(s["lo"]) < SMALL_KM and abs(s["hi"]) < SMALL_KM
    else:
        resolved = c(s["lo"]) == c(s["hi"]) == cls
    return dict(s, verdict=cls, resolved=bool(resolved))


def applicability(dz_pickset, dz_operator, seed=1):
    """R2: the exclusion arm (corrected-station picks only) is read as an operator effect only if the pick-set effect
    |median(C1 - C0)| is not larger than the operator effect |median(H2 - C1)| (same term state)."""
    a, b = med_ci(dz_pickset, seed), med_ci(dz_operator, seed)
    if a["n"] < NMIN_PAIR or b["n"] < NMIN_PAIR:
        return dict(verdict="NOT_COMPUTABLE", pickset=a, operator=b)
    ok = abs(a["median"]) <= abs(b["median"])
    return dict(verdict="EXCLUSION_ARM_READABLE" if ok else "EXCLUSION_ARM_NOT_AN_OPERATOR_EFFECT", pickset=a, operator=b)


def term_verdict(dterm, d, n_old, n_new):
    """R3 (rule G7): a station-phase term change dterm = term(new) - term(old) is 'about d' (F2a old minus new time)
    when |dterm - d| <= max(TERM_ABS_S, TERM_REL |d|); needs TERM_NMIN arrivals in both arms."""
    if not (np.isfinite(dterm) and np.isfinite(d)) or min(n_old, n_new) < TERM_NMIN:
        return "NOT_COMPUTABLE"
    return "ABOUT_D" if abs(dterm - d) <= max(TERM_ABS_S, TERM_REL * abs(d)) else "NOT_ABOUT_D"


def ref_verdict(off_old, off_new, seed=1):
    """R4 (catalog-build A8): per matched pair, change of the absolute offset to the reference,
    c = |new - ref| - |old - ref| (km). TOWARD if the 95 % interval of median(c) is below 0, AWAY if above 0, else
    NOT_RESOLVED; fewer than NMIN_REF pairs: NOT_COMPUTABLE (pairs listed)."""
    off_old, off_new = np.asarray(off_old, float), np.asarray(off_new, float)
    ok = np.isfinite(off_old) & np.isfinite(off_new)
    c = np.abs(off_new[ok]) - np.abs(off_old[ok])
    s = med_ci(c, seed)
    if s["n"] < NMIN_REF:
        return dict(s, verdict="NOT_COMPUTABLE")
    v = "TOWARD" if s["hi"] < 0 else ("AWAY" if s["lo"] > 0 else "NOT_RESOLVED")
    return dict(s, verdict=v)


# ------------------------------------------------------------------------------------------------ synthetic study
def _draw(rng, n, mu, sd):
    """heavy-tailed per-event depth changes: mu + sd * t(3) / sqrt(3)."""
    return mu + sd * rng.standard_t(3, size=n) / np.sqrt(3.0)


def synth(out, reps=200):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for base in (100, 900):                          # two seed bases: frequencies must agree within sampling noise
        for n in (163, 60, 20, 8):
            for mu in (0.0, 0.5, 1.5, 3.0, -3.0):
                for sd in (1.0, 3.0):
                    cnt = {}
                    for r in range(reps):
                        rng = np.random.default_rng([base, r, int(round(100 * mu)) + 1000, n, int(10 * sd)])
                        v = operator_verdict(_draw(rng, n, mu, sd), seed=r + 1)
                        k = v["verdict"] + ("" if v["verdict"] == "NOT_COMPUTABLE" else ("|resolved" if v["resolved"] else "|unresolved"))
                        cnt[k] = cnt.get(k, 0) + 1
                    for k, c in cnt.items():
                        rows.append(dict(study="R1_operator", seed_base=base, n=n, mu_km=mu, sd_km=sd, outcome=k, share=c / reps))
    # R2: pick-set effect against operator effect
    for base in (100, 900):
        for n in (163, 40, 8):
            for mp, mo in ((3.0, 0.5), (0.5, 3.0), (0.0, 0.0)):
                cnt = {}
                for r in range(reps):
                    rng = np.random.default_rng(base + 104729 * r + n)
                    v = applicability(_draw(rng, n, mp, 2.0), _draw(rng, n, mo, 2.0), seed=r + 1)["verdict"]
                    cnt[v] = cnt.get(v, 0) + 1
                for k, c in cnt.items():
                    rows.append(dict(study="R2_applicability", seed_base=base, n=n, mu_km=mp, sd_km=mo, outcome=k, share=c / reps))
    # R3: term change against d (planted: dterm = d + e; e ~ N(0, 0.05) or a 0.3 s miss)
    for base in (100, 900):
        rng = np.random.default_rng(base)
        for d in (-0.8, -0.4, -0.1, 0.05):
            for miss in (0.0, 0.3):
                for nn in (30, 5):
                    cnt = {}
                    for r in range(reps):
                        v = term_verdict(d + miss + rng.normal(0, 0.05), d, nn, nn)
                        cnt[v] = cnt.get(v, 0) + 1
                    for k, c in cnt.items():
                        rows.append(dict(study="R3_terms", seed_base=base, n=nn, mu_km=d, sd_km=miss, outcome=k, share=c / reps))
    # R4: reference direction (planted: new offsets shrink, grow or stay)
    for base in (100, 900):
        for n in (40, 11, 3):
            for shift in (-2.0, 0.0, 2.0):
                cnt = {}
                for r in range(reps):
                    rng = np.random.default_rng(base + 15485863 * r + n)
                    old = 5.0 + _draw(rng, n, 0.0, 2.0)
                    new = old + shift + rng.normal(0, 0.5, n)
                    v = ref_verdict(old, new, seed=r + 1)["verdict"]
                    cnt[v] = cnt.get(v, 0) + 1
                for k, c in cnt.items():
                    rows.append(dict(study="R4_reference", seed_base=base, n=n, mu_km=shift, sd_km=2.0, outcome=k, share=c / reps))
    t = pd.DataFrame(rows)
    t.to_csv(out / "sl2_synthetic_reachability.csv", index=False)
    # reachability at the real event count (163) and agreement between the two seed bases
    need = {"R1_operator": ["SMALL|resolved", "INTERMEDIATE|resolved", "LARGE|resolved", "NOT_COMPUTABLE"],
            "R2_applicability": ["EXCLUSION_ARM_READABLE", "EXCLUSION_ARM_NOT_AN_OPERATOR_EFFECT", "NOT_COMPUTABLE"],
            "R3_terms": ["ABOUT_D", "NOT_ABOUT_D", "NOT_COMPUTABLE"],
            "R4_reference": ["TOWARD", "AWAY", "NOT_RESOLVED", "NOT_COMPUTABLE"]}
    reach = {}
    for st, outs in need.items():
        g = t[t.study == st]
        reach[st] = {o: bool((g.outcome == o).any()) for o in outs}
    piv = t.pivot_table(index=["study", "n", "mu_km", "sd_km", "outcome"], columns="seed_base", values="share",
                        fill_value=0.0)
    seed_max_diff = float((piv[100] - piv[900]).abs().max())
    null163 = t[(t.study == "R1_operator") & (t.n == 163) & (t.mu_km == 0.0)]
    fp_large = float(null163[null163.outcome.str.startswith("LARGE")].share.sum() / 2 / 2) if len(null163) else np.nan
    res = dict(reachable=reach, all_reachable=all(all(v.values()) for v in reach.values()),
               seed_bases=[100, 900], reps=reps, max_share_difference_between_seed_bases=round(seed_max_diff, 3),
               null_n163_share_LARGE_mean_over_sd_and_seeds=fp_large,
               thresholds=dict(SMALL_KM=SMALL_KM, LARGE_KM=LARGE_KM, NMIN_PAIR=NMIN_PAIR, NMIN_REF=NMIN_REF,
                               TERM_ABS_S=TERM_ABS_S, TERM_REL=TERM_REL, TERM_NMIN=TERM_NMIN, NB=NB))
    (out / "sl2_synthetic_reachability.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("synth")
    x.add_argument("--out", required=True)
    x.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()
    synth(a.out, a.reps)
