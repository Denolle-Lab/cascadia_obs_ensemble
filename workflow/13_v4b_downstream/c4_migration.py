"""Characterization stage, step 4: swarm migration, seed spread of the permutation test (C3) and v4B-own quality.

Study 20261207-v4b-downstream (plan EL-030; rule 2 of characterize/method_card.md). Label: exploratory (v4B), not
gated. v4B is PRIVATE; outputs go to characterize/ on /wd1. No v4B number in this file.

Same function as the clustering code (v51_clusters_zbz.migration_details: tier A-C members, origin = centroid of the
first 10 %, Spearman rho >= 0.5, radial speed > 0, r90 >= 2 x median h_max, permutation p < 0.01 with 2000
permutations). The code fixes the permutation seed at 1; here every swarm with at least 10 tier A-C members is
re-tested with seeds 1-5. For v4B, tier and h_max are the v6.1 values of the same detection (method card); the
sensitivity 'v4B own' uses members with n_P + n_S >= 6 and h = spatial_sigma_km (GENIE association value).

Usage: c4_migration.py                       tables for every run that exists
       c4_migration.py --run main --seed 3 --json   one seed, prints {"n_migrating": k, ...} (seismo stats seed-spread)
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "06_analysis"))
import v51_clusters_zbz as Z  # noqa: E402
from c2_characterize import RUNS, SEGS, LABEL, tobool  # noqa: E402

C = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/characterize")
ORIG_PERM = Z.perm_p_rho


def members(key):
    R = RUNS[key]
    if R["kind"] == "v61":
        c = pd.read_csv(R["cat"], usecols=["ID", "time", "lat", "lon", "tier", "h_max", "loc_source"], low_memory=False)
        c = c[c.loc_source.ne("none")]
        sg = pd.read_csv(C / "inputs/v61_segments.csv").set_index("ID").seg
        c["seg"] = c.ID.map(sg)
    else:
        c = pd.read_csv(R["cat"], usecols=["ID", "time", "lat", "lon", "tier", "h_max", "n_P", "n_S",
                                           "spatial_sigma_km", "seg"], low_memory=False)
    c["t_yr"] = (pd.to_datetime(c.time, utc=True, format="ISO8601") - Z.T0).dt.total_seconds() / (Z.YR * 86400)
    c["tierABC"] = c.tier.isin(["A", "B", "C"])
    c["depth_good"] = False          # no depth migration here (no depth in any claim)
    c["depth"] = np.nan
    ev = pd.read_csv(Path(R["dir"]) / f"events_zbz_{R['tag']}.csv.gz", usecols=["event_id", "family_id"])
    f = pd.read_csv(Path(R["dir"]) / f"families_zbz_{R['tag']}.csv", low_memory=False)
    e = ev[ev.family_id > 0].merge(c.rename(columns={"ID": "event_id"}), on="event_id")
    f["seg"] = f.mainshock_id.map(c.set_index("ID").seg)
    return e, f


def run_seed(e, f, seed, own=False):
    Z.perm_p_rho = functools.partial(ORIG_PERM, seed=seed)
    rows = []
    sw = f[f.type == "swarm"]
    for F, g in e[e.family_id.isin(sw.family_id)].groupby("family_id"):
        g = g.sort_values("t_yr")
        if own:
            g = g.assign(tierABC=(g.n_P + g.n_S) >= 6, h_max=g.spatial_sigma_km)
        d = Z.migration_details(g[g.tierABC])
        d.update(family_id=F, seed=seed, quality="v4B own (n_P+n_S>=6, spatial_sigma)" if own else "as v6.1 (tier, h_max)")
        rows.append(d)
    Z.perm_p_rho = ORIG_PERM
    return pd.DataFrame(rows)


def summary(key, f, t):
    out = []
    for (q, s), g in t.groupby(["quality", "seed"]):
        g = g.merge(f[["family_id", "seg", "n_all"]], on="family_id")
        res = g[g.mig_resolvable.fillna(False).astype(bool)]
        mig = res[res.mig_migrating.fillna(False).astype(bool)]
        for unit, sel in [("all", np.ones(len(res), bool)), ("S1 segments", res.seg.isin(SEGS).values)]:
            out.append(dict(run=key, quality=q, seed=s, unit=unit, n_swarms_tested=int((g.mig_n >= 10).sum()),
                            n_resolvable=int(sel.sum()), n_migrating=int(mig.seg.isin(SEGS).sum()) if unit != "all"
                            else len(mig), migrating_ids=";".join(map(str, sorted(mig.family_id[mig.seg.isin(SEGS)]
                                                                                   if unit != "all" else mig.family_id)))))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.json:
        e, f = members(a.run)
        t = run_seed(e, f, a.seed)
        s = summary(a.run, f, t)
        r = s[s.unit == "all"].iloc[0]
        print(json.dumps(dict(n_migrating=int(r.n_migrating), n_resolvable=int(r.n_resolvable), seed=a.seed,
                              verdict=f"{int(r.n_migrating)} migrating")))
        return
    keys = [k for k, R in RUNS.items() if (Path(R["dir"]) / f"families_zbz_{R['tag']}.csv").exists()]
    T, S = [], []
    for key in keys:
        e, f = members(key)
        parts = [run_seed(e, f, s) for s in range(1, 6)]
        if RUNS[key]["kind"] == "v4B":
            parts.append(run_seed(e, f, 1, own=True))
        t = pd.concat(parts, ignore_index=True)
        # seed 1 must reproduce the family table of the run (same function, same seed)
        ref = f.set_index("family_id")
        t1 = t[(t.seed == 1) & t.quality.str.startswith("as v6.1")].set_index("family_id")
        both = t1.index.intersection(ref.index[ref.mig_p_perm.notna()])
        dif = np.nanmax(np.abs(t1.loc[both, "mig_p_perm"] - ref.loc[both, "mig_p_perm"])) if len(both) else np.nan
        print(key, "seed-1 reproduction max |dp|:", dif, flush=True)
        t["run"] = key
        T.append(t.merge(f[["family_id", "seg", "n_all", "start_all"]], on="family_id", how="left"))
        s = summary(key, f, t)
        s["seed1_reproduces_table_max_abs_dp"] = dif
        S.append(s)
    T, S = pd.concat(T, ignore_index=True), pd.concat(S, ignore_index=True)
    for x in (T, S):
        x.insert(0, "label", LABEL)
    T.to_csv(C / "compare/migration_swarms_by_seed_v4B_vs_v61.csv", index=False, float_format="%.5f")
    S.to_csv(C / "compare/migration_summary_by_seed_v4B_vs_v61.csv", index=False)
    print(S.to_string())


if __name__ == "__main__":
    main()
