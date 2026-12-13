"""S3 (depth-fix, RULES_S3): near-OBS S-P depths for the full relocation set of a tile, reusing S2's inversions.

DRAFT/TEST RUN: the region config cascadia.yaml is not signed off (signed_off: null). PRIVATE: the S-P times are
differences of v6.3 picks (a collaborator's unpublished work); per-event output goes to the private folder only.
Code only: no path, pick or count is written in this file; every path is an argument.

What it does (RULES_S1 section 3 as RULES_S3 reuses it; S2 code at git aeb26f0e imported unchanged):
 1. va04's forward check against S2's independent exact layered time (s2_sp_depths.forward_check: sources off every
    interface of both columns, P-DF3), written to the run's results folder.
 2. The events within 5 km of their nearest OBS with P and S (distance from the v6.3 epicentre, as S2) that S2 did not
    invert are inverted with s2_sp_depths._one (Kuna and Ren columns, roots over 0-30 km below the OBS on 0.01 km).
 3. Reuse check: --n-recheck of S2's inverted events (chosen by a fixed seed) are inverted again; their roots must
    equal S2's.
 4. Writes <private>/sp_depths_v63epi_PRIVATE.csv: S2's rows (source s2) and the new rows (source s3), same columns.

Usage: python -I s3_sp_depths.py <run S3 dir> <private out dir> --s2-code <dir of s2_sp_depths.py> --va04 <va04_sp_exact.py>
       --inputs <I1 tile dir> --s2-sp <S2 sp_depths_v63epi_PRIVATE.csv> --chain-events <R1b dataset events csv>
       [--nproc 4] [--n-recheck 20]
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_s3")
    ap.add_argument("out_private")
    for k in ("--s2-code", "--va04", "--inputs", "--s2-sp", "--chain-events"):
        ap.add_argument(k, required=True)
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--n-recheck", type=int, default=20)
    a = ap.parse_args()
    sys.path.insert(0, a.s2_code)
    import s2_sp_depths as S2
    S2.VA04 = Path(a.va04)
    va = S2.load_va04()
    run, out, INP = Path(a.run_s3), Path(a.out_private), Path(a.inputs)
    (run / "results").mkdir(parents=True, exist_ok=True)
    fc = S2.forward_check(va, run / "results" / "s3_sp_forward_check.csv")
    print(f"forward check: {int(fc.pass_1ms.sum())} of {len(fc)} within 1 ms; max {fc.max_abs_dt_ms.max():.6f} ms", flush=True)
    if not fc.pass_1ms.all():
        raise SystemExit("va04 forward check failed: stop")

    ev = pd.read_csv(a.chain_events)
    sp = pd.read_csv(INP / "sp_nearest_obs_PRIVATE.csv")
    m = pd.read_csv(INP / "references_matched_PRIVATE.csv", low_memory=False)
    st = pd.read_csv(INP / "stations_metadata_depth.csv").set_index("sta")
    sp = sp[sp.nearest_obs_PS.notna()].copy()
    sp["d_v63_km"] = S2.hav_km(sp.v63_lat.values, sp.v63_lon.values, st.loc[sp.nearest_obs_PS, "lat"].values,
                               st.loc[sp.nearest_obs_PS, "lon"].values)
    sp["sta_depth_km_bsl"] = st.loc[sp.nearest_obs_PS, "z_sensor_km_bsl"].values
    sp["chain"] = sp.ID.isin(ev.ID)
    mm = m.set_index("ID")
    sp["has_lange"] = sp.ID.map(mm.lange_z_pub).notna().values
    sp["has_ren"] = sp.ID.map(mm.ren_z_pub).notna().values
    near = sp[sp.d_v63_km <= S2.SP_KM]
    old = pd.read_csv(a.s2_sp)
    new = near[~near.ID.isin(old.ID)].reset_index(drop=True)
    rng = np.random.default_rng(20261213)
    rc = old.iloc[np.sort(rng.choice(len(old), size=min(a.n_recheck, len(old)), replace=False))]
    rc = near.set_index("ID").loc[rc.ID].reset_index()
    todo = pd.concat([new.assign(kind_="new"), rc.assign(kind_="recheck")], ignore_index=True)
    print(f"S-P rows {len(sp)}; within {S2.SP_KM} km {len(near)}; inverted in S2 {len(old)}; new {len(new)}; "
          f"recheck {len(rc)}; S2 rows not within {S2.SP_KM} km {int((~old.ID.isin(near.ID)).sum())}", flush=True)
    jobs = [(a.va04, col, float(r.d_v63_km), float(r.sp_time_nearest_obs_PS_s)) for r in todo.itertuples()
            for col in S2.COLUMNS]
    with ProcessPoolExecutor(max_workers=a.nproc) as ex:
        res = list(ex.map(S2._one, jobs, chunksize=4))
    rows = []
    for i, r in enumerate(todo.itertuples()):
        row = dict(ID=r.ID, obs=r.nearest_obs_PS, d_v63_km=r.d_v63_km, tSP_s=r.sp_time_nearest_obs_PS_s,
                   sta_depth_km_bsl=r.sta_depth_km_bsl, chain=r.chain, has_lange=r.has_lange, has_ren=r.has_ren,
                   bb200_vertical_dead=r.bb200_vertical_dead, kind_=r.kind_)
        for j, col in enumerate(S2.COLUMNS):
            rt, fmin, fmax = res[2 * i + j]
            row[f"{col}_n_roots"] = len(rt)
            row[f"{col}_roots_km_below_obs"] = ";".join(f"{x:.3f}" for x in rt)
            row[f"{col}_z_bsl_shallow"] = (rt[0] + r.sta_depth_km_bsl) if rt else np.nan
            row[f"{col}_z_bsl_deep"] = (rt[-1] + r.sta_depth_km_bsl) if rt else np.nan
            row[f"{col}_z_bsl_unamb"] = (rt[0] + r.sta_depth_km_bsl) if len(rt) == 1 else np.nan
            row[f"{col}_tsp_curve_min_s"], row[f"{col}_tsp_curve_max_s"] = fmin, fmax
        rows.append(row)
    E = pd.DataFrame(rows)
    R = E[E.kind_ == "recheck"].set_index("ID")
    O = old.set_index("ID").loc[R.index]
    same = all((R[f"{c}_roots_km_below_obs"].fillna("").astype(str) == O[f"{c}_roots_km_below_obs"].fillna("").astype(str)).all()
               for c in S2.COLUMNS)
    print(f"reuse check: {len(R)} S2 events re-inverted, roots identical: {same}", flush=True)
    if not same:
        raise SystemExit("re-inverted S2 events differ from S2's roots: stop")
    N_ = E[E.kind_ == "new"].drop(columns="kind_").assign(source="s3")
    M = pd.concat([old.assign(source="s2"), N_], ignore_index=True)[list(old.columns) + ["source"]]
    out.mkdir(parents=True, exist_ok=True)
    M.to_csv(out / "sp_depths_v63epi_PRIVATE.csv", index=False)
    cnt = []
    for lab, g in (("new (s3)", N_), ("all inverted", M)):
        for col in S2.COLUMNS:
            n = g[f"{col}_n_roots"]
            cnt.append(dict(set=lab, column=col, events=len(g), roots_0=int((n == 0).sum()), roots_1=int((n == 1).sum()),
                            roots_2plus=int((n >= 2).sum()), obs=int(g.obs.nunique())))
    cnt.append(dict(set="reuse check (S2 events re-inverted)", column="both", events=len(R), roots_0=-1, roots_1=-1,
                    roots_2plus=-1, obs=int(R.obs.nunique()), identical=bool(same)))
    with open(run / "results" / "s3_sp_root_counts.csv", "w") as fh:
        fh.write("# DRAFT/TEST RUN (region config not signed off).\n")
        pd.DataFrame(cnt).to_csv(fh, index=False)
    print(pd.DataFrame(cnt).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
