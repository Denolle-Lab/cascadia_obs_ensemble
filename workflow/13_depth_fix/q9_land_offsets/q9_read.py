"""Q9 option A step 1 reader (RULES_q9a1.md sections 5-7, registered ead2e4d2). DRAFT/TEST RUN (region config not
signed off). PRIVATE: per-event rows go only to <scr>/per_event_PRIVATE.csv; the run folder gets aggregates.

  python q9_read.py --config CFG

Reads every arm's it0 and it1 (when present), checks gates Q1, Q2/Q3 (from the pass records), Q5, Q7, computes the
section 6 statistics against base with the same term state and against the null arm N, the verdict words and the
section 7 prediction score.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import q9_common as Q

ARMS = ["base", "M3", "N", "R1", "R2", "R3", "R4", "R5"]
DRAFT = "DRAFT/TEST RUN (region config not signed off); diagnosis, not a product"


def read_pass(root, k):
    """per-event table of pass it<k> of an arm root, with the floor and seafloor heights (stage 2 rules)."""
    cfg = Q.CFG
    sys.path.insert(0, cfg["station_leg_code"])
    import sl2_common  # noqa: F401  (puts nll_terms and the production code on sys.path)
    from n1a_common import floor_height_km, parse_event_hyp, surface_km, unflatten
    rd = root / f"it{k}"
    if not (rd / "run.json").exists():
        return None
    wds = sorted(p for p in rd.iterdir() if p.is_dir() and p.name.startswith("c"))
    rows = []
    for wd in wds:
        for f in Q.event_files(wd):
            e, arr = Q.parse_hyp(f)
            e2, _ = parse_event_hyp(f)
            e.update(lat=e2.get("lat"), lon=e2.get("lon"), zflat=e2.get("zflat"), n_arr=len(arr))
            rows.append(e)
    t = pd.DataFrame(rows)
    L = t.status == "LOCATED"
    t.loc[L, "h_floor"] = floor_height_km(t.loc[L, "lat"].values, t.loc[L, "lon"].values, t.loc[L, "zflat"].values)
    t.loc[L, "bsf"] = unflatten(t.loc[L, "zflat"]) + surface_km(t.loc[L, "lat"].values, t.loc[L, "lon"].values)
    return t


def mcnemar_one_sided(bx, bn):
    """P(Binomial(b + c, 0.5) >= b), b = X beyond and N not, c = the reverse."""
    b, c = int((bx & ~bn).sum()), int((~bx & bn).sum())
    n = b + c
    if n == 0:
        return 1.0, b, c
    return float(sum(math.comb(n, i) for i in range(b, n + 1)) / 2 ** n), b, c


def sign_test(dz, thr=0.05):
    s = dz[np.abs(dz) > thr]
    kp, n = int((s > 0).sum()), len(s)
    if n == 0:
        return 1.0, 0, 0
    cdf = sum(math.comb(n, i) for i in range(0, kp + 1)) / 2 ** n
    sf = sum(math.comb(n, i) for i in range(kp, n + 1)) / 2 ** n
    return float(min(1.0, 2 * min(cdf, sf))), kp, n - kp


def stats(dz, dh):
    a = np.abs(dz)
    n = len(a)
    return dict(n=n, median_dz=float(np.median(dz)), median_abs_dz=float(np.median(a)), p95_abs_dz=float(np.percentile(a, 95)),
                max_abs_dz=float(a.max()), k_gt_0p5=int((a > 0.5).sum()), k_gt_1=int((a > 1.0).sum()),
                share_gt_0p5=float((a > 0.5).mean()), share_gt_1=float((a > 1.0).mean()),
                median_dh=float(np.median(dh)), p95_dh=float(np.percentile(dh, 95)), max_dh=float(dh.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = Q.load_config(a.config)
    scr, out = Path(cfg["scr"]), Path(cfg["out"])
    P = {}
    for arm in ARMS:
        for k in (0, 1):
            t = read_pass(scr / "arms" / arm, k)
            if t is not None:
                P[(arm, k)] = t
    allrows = pd.concat([t.assign(arm=arm, k=k) for (arm, k), t in P.items()], ignore_index=True)
    allrows.drop(columns=["file"], errors="ignore").to_csv(scr / "per_event_PRIVATE.csv", index=False)
    gates = {}
    # Q1: base it0 = VOCT 200k
    v = pd.read_csv(cfg["voct_200k_csv"])
    v["ID"] = v.event.str.split("_").str[1].astype(int)
    b0 = P[("base", 0)].set_index("ID")
    v = v.set_index("ID")
    both = b0.index.intersection(v.index)
    same_status = int((b0.loc[both, "status"] == v.loc[both, "status"]).sum())
    dmax = float(max((b0.loc[both, c] - v.loc[both, c]).abs().max() for c in ("x", "y", "z")))
    gates["Q1_base_reproduces_VOCT_200k"] = dict(events_base=len(b0), events_voct=len(v), shared=len(both),
                                                 same_status=same_status, max_abs_xyz_diff_km=dmax,
                                                 status="pass" if len(both) == 163 and same_status == 163 and dmax <= 1e-4 else "fail")
    # Q2/Q3 from pass records; Q5 from chain summaries
    q23, q5 = [], []
    for arm in ARMS:
        root = scr / "arms" / arm
        for sub in ("it0", "it1", "halo"):
            f = root / sub / "run.json"
            if f.exists():
                r = json.loads(f.read_text())
                q23.append(dict(arm=arm, pass_=sub, Q2=r["gate_Q2"], Q3=r["gate_Q3"],
                                delayed_arrivals=r["tcorr"]["delayed_arrivals"], arrivals=r["tcorr"]["arrivals"],
                                tcorr_mismatch=r["tcorr"]["tcorr_mismatch"],
                                arrivals_obs=r["accounting"]["arrivals_obs"], arrivals_read=r["accounting"]["arrivals_read"]))
        f = root / "g0" / "summary.json"
        if f.exists():
            r = json.loads(f.read_text())
            q5.append({k: r[k] for k in ("arm", "ok", "events_in", "production_events_in", "events_accepted",
                                         "corrected_grids", "kept_previous", "negative_nodes", "tcorr_zeroed_lines",
                                         "tcorr_zeroed_files", "gate_Q5")})
    gates["Q2_Q3_passes"] = dict(rows=q23, status="pass" if all(r["Q2"] and r["Q3"] for r in q23) else "fail")
    gates["Q5_chains"] = dict(rows=q5, status="pass" if q5 and all(r["gate_Q5"] for r in q5) else ("not run" if not q5 else "fail"))
    hc = out / "checks" / "halocheck.json"
    if hc.exists():
        h = json.loads(hc.read_text())
        gates["Q4_halo_runner"] = dict(h, status="pass" if h["gate_Q4"] else "fail")
    else:
        gates["Q4_halo_runner"] = dict(status="not run")
    sg = json.loads((out / "sign_test.json").read_text())
    gates["Q0_sign"] = dict(status=sg["verdict"].lower())
    # Q7 bounds
    q7 = []
    for (arm, k), t in P.items():
        L = t[t.status == "LOCATED"]
        q7.append(dict(arm=arm, k=k, located=len(L), rejected=int((t.status == "REJECTED").sum()),
                       rows=len(t), above_floor=int((L.h_floor < 0).sum()), at_or_above_seafloor=int((L.bsf <= 0).sum())))
    q7 = pd.DataFrame(q7)
    stop7 = []
    for r in q7.itertuples():
        b = q7[(q7.arm == "base") & (q7.k == r.k)].iloc[0]
        if r.above_floor > b.above_floor or r.at_or_above_seafloor > b.at_or_above_seafloor:
            stop7.append(f"{r.arm} it{r.k}")
    gates["Q7_bounds"] = dict(rows=q7.to_dict("records"), stops=stop7, status="pass" if not stop7 else "fail")
    # statistics
    rows, tests = [], {}
    for k in (0, 1):
        if ("base", k) not in P:
            continue
        B = P[("base", k)].set_index("ID")
        NN = P.get(("N", k))
        NN = NN.set_index("ID") if NN is not None else None
        for arm in ARMS[1:]:
            if (arm, k) not in P:
                continue
            X = P[(arm, k)].set_index("ID")
            ids = sorted(set(B.index[B.status == "LOCATED"]) & set(X.index[X.status == "LOCATED"]))
            allid = sorted(set(B.index) | set(X.index))
            st_change = sum((B.status.get(i, "NO_ROW") != X.status.get(i, "NO_ROW")) for i in set(allid) | set(range(0)))
            dz = (X.loc[ids, "z"] - B.loc[ids, "z"]).values
            dh = np.hypot(X.loc[ids, "x"] - B.loc[ids, "x"], X.loc[ids, "y"] - B.loc[ids, "y"]).values
            r = dict(arm=arm, term_state="it0 (no terms)" if k == 0 else "it1 (static terms)", k=k,
                     status_changes=int(st_change), events_in_tile=163, **stats(dz, dh))
            sp, kp, kn = sign_test(dz)
            r.update(sign_test_p=sp, n_deeper_gt_0p05=kp, n_shallower_gt_0p05=kn)
            if arm != "N" and NN is not None:
                ids3 = sorted(set(ids) & set(NN.index[NN.status == "LOCATED"]))
                ax = np.abs(X.loc[ids3, "z"].values - B.loc[ids3, "z"].values)
                an = np.abs(NN.loc[ids3, "z"].values - B.loc[ids3, "z"].values)
                pm, bb, cc = mcnemar_one_sided(ax > 0.5, an > 0.5)
                rng = np.random.default_rng(int(cfg["bootstrap"]["seed"]))
                n3 = len(ids3)
                dl = np.empty(int(cfg["bootstrap"]["n"]))
                for j in range(len(dl)):
                    ii = rng.integers(0, n3, n3)
                    dl[j] = np.percentile(ax[ii], 95) - np.percentile(an[ii], 95)
                lo, hi = (float(x) for x in np.percentile(dl, [2.5, 97.5]))
                k05x, k05n = int((ax > 0.5).sum()), int((an > 0.5).sum())
                if pm < 0.05 or lo > 0:
                    verdict = "ABOVE FLOOR"
                elif hi <= 0.3 and k05x - k05n <= 3:
                    verdict = "WITHIN FLOOR"
                else:
                    verdict = "NOT RESOLVED"
                r.update(n_paired_with_N=n3, p95_X_paired=float(np.percentile(ax, 95)), p95_N_paired=float(np.percentile(an, 95)),
                         delta_p95_ci_lo=lo, delta_p95_ci_hi=hi, mcnemar_b=bb, mcnemar_c=cc, mcnemar_p=pm,
                         k05_X_paired=k05x, k05_N_paired=k05n, verdict=verdict)
            elif arm == "N":
                r.update(verdict="FLOOR (null arm)")
            rows.append(r)
    S = pd.DataFrame(rows)
    # term effect on each arm (depth with and without terms, AP-05): it1 - it0 of the same arm
    te = []
    for arm in ARMS:
        if (arm, 0) in P and (arm, 1) in P:
            A0, A1 = P[(arm, 0)].set_index("ID"), P[(arm, 1)].set_index("ID")
            ids = sorted(set(A0.index[A0.status == "LOCATED"]) & set(A1.index[A1.status == "LOCATED"]))
            d = (A1.loc[ids, "z"] - A0.loc[ids, "z"]).values
            te.append(dict(arm=arm, n=len(ids), median_dz_terms=float(np.median(d)), median_abs=float(np.median(np.abs(d))),
                           p95_abs=float(np.percentile(np.abs(d), 95)), k_gt_10km=int((np.abs(d) > 10).sum())))
    TE = pd.DataFrame(te)
    # post hoc (DEV-002, descriptive, not a verdict): do the same events move in every draw? per term state, the number
    # of events by how many of the R draws (run in that state) move them by more than 1 km
    ph = []
    for k in (0, 1):
        if ("base", k) not in P:
            continue
        B = P[("base", k)].set_index("ID")
        dr = [r for r in [f"R{i}" for i in range(1, 6)] if (r, k) in P]
        if not dr:
            continue
        ids = set(B.index[B.status == "LOCATED"])
        for r in dr:
            X = P[(r, k)].set_index("ID")
            ids &= set(X.index[X.status == "LOCATED"])
        ids = sorted(ids)
        cnt = np.zeros(len(ids), int)
        for r in dr:
            X = P[(r, k)].set_index("ID")
            cnt += (np.abs(X.loc[ids, "z"].values - B.loc[ids, "z"].values) > 1.0).astype(int)
        for c in range(len(dr) + 1):
            ph.append(dict(k=k, draws=len(dr), moved_gt_1km_in_draws=c, events=int((cnt == c).sum()), n=len(ids)))
    pd.DataFrame(ph).assign(run=DRAFT, label="post hoc (DEV-002), descriptive").to_csv(
        out / "tables" / "posthoc_movers_by_draw_count.csv", index=False)
    # post hoc (DEV-003): how much of each delay the static term absorbed. With Tcorr zeroed in the Loc2ssst inputs,
    # C_arm = mean(obs - OT' - T - d), so f = (C_base - C_arm) / d is 1 when the term takes up the whole delay.
    # Loc2ssst's correction grid is constant at CharDist 9999 km (corr_min = corr_max), so corr_mean is the term.
    land, _ = None, None
    ld = json.loads((scr / "land_delays.json").read_text())
    gb = scr / "arms" / "base" / "g0" / cfg["tile"] / "loc2ssst.json"
    ab = []
    if gb.exists():
        Cb = {k: v["corr_mean"] for k, v in json.loads(gb.read_text())["grids"].items()}
        for arm in ["M3", "N"] + [f"R{i}" for i in range(1, 6)]:
            ga = scr / "arms" / arm / "g0" / cfg["tile"] / "loc2ssst.json"
            if not ga.exists():
                continue
            Ca = {k: v["corr_mean"] for k, v in json.loads(ga.read_text())["grids"].items()}
            dl = {f"{p_}.{s_}": d for k_, d in ld["delays"][arm].items() for s_, p_ in [k_.split("|")]}
            keys = sorted(set(Cb) & set(Ca))
            f = np.array([(Cb[k] - Ca[k]) / dl[k] for k in keys if abs(dl.get(k, 0.0)) >= 0.01])
            dn = np.array([abs(Ca[k] - Cb[k]) for k in keys if dl.get(k, 0.0) == 0.0])
            ab.append(dict(arm=arm, delayed_station_phases_with_terms=len(f),
                           f_median=float(np.median(f)) if len(f) else np.nan,
                           f_p10=float(np.percentile(f, 10)) if len(f) else np.nan,
                           f_p90=float(np.percentile(f, 90)) if len(f) else np.nan,
                           k_f_within_0p2_of_1=int((np.abs(f - 1) <= 0.2).sum()) if len(f) else 0,
                           undelayed_station_phases=len(dn), undelayed_abs_term_change_median_s=float(np.median(dn)),
                           undelayed_abs_term_change_p95_s=float(np.percentile(dn, 95)),
                           note="delays below 0.01 s left out of f (N: all)"))
    pd.DataFrame(ab).assign(run=DRAFT, label="post hoc (DEV-003), descriptive").to_csv(
        out / "tables" / "posthoc_term_absorption.csv", index=False, float_format="%.4f")
    # post hoc (DEV-004): do the events that move at it0 move at it1 too? counts by |dz| > 1 km in each state
    mv = []
    for arm in ["M3", "N"] + [f"R{i}" for i in range(1, 6)]:
        if all((x, k) in P for x in ("base", arm) for k in (0, 1)):
            d = {}
            for k in (0, 1):
                B, X = P[("base", k)].set_index("ID"), P[(arm, k)].set_index("ID")
                ids = set(B.index[B.status == "LOCATED"]) & set(X.index[X.status == "LOCATED"])
                d[k] = (X.loc[sorted(ids), "z"] - B.loc[sorted(ids), "z"]).abs()
            ids = sorted(set(d[0].index) & set(d[1].index))
            m0, m1 = d[0].loc[ids] > 1.0, d[1].loc[ids] > 1.0
            mv.append(dict(arm=arm, n=len(ids), moved_it0_and_it1=int((m0 & m1).sum()), moved_it0_only=int((m0 & ~m1).sum()),
                           moved_it1_only=int((~m0 & m1).sum()), moved_neither=int((~m0 & ~m1).sum())))
    pd.DataFrame(mv).assign(run=DRAFT, label="post hoc (DEV-004), descriptive; moved = |dz| > 1 km against base, same state").to_csv(
        out / "tables" / "posthoc_movers_it0_vs_it1.csv", index=False)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    S.assign(run=DRAFT).to_csv(out / "tables" / "arm_summary.csv", index=False, float_format="%.4f")
    TE.assign(run=DRAFT).to_csv(out / "tables" / "term_effect_it1_minus_it0.csv", index=False, float_format="%.4f")
    # verdicts
    def V(arm, k):
        x = S[(S.arm == arm) & (S.k == k)]
        return x.verdict.iloc[0] if len(x) else None
    R = [f"R{i}" for i in range(1, 6)]
    r0 = [V(r, 0) for r in R]
    n_above0 = sum(v == "ABOVE FLOOR" for v in r0)
    if n_above0 >= 3:
        tf = "term-free locations carry a depth change above the search floor"
    elif all(v == "WITHIN FLOOR" for v in r0):
        tf = "term-free locations stay within the search floor"
    else:
        tf = "not decided"
    chain_arms = [x for x in ["M3"] + R if V(x, 1) is not None]
    v1 = {x: V(x, 1) for x in chain_arms}
    if not chain_arms:
        st_ = "not run"
    elif all(v == "WITHIN FLOOR" for v in v1.values()):
        st_ = "static terms bring the change within the null floor"
    elif any(v == "ABOVE FLOOR" for v in v1.values()):
        st_ = "static terms do not bring the change within the null floor; D-B052 is not safe for static-term locations here"
    else:
        st_ = "not decided"
    p95 = lambda arm, k: float(S[(S.arm == arm) & (S.k == k)].p95_abs_dz.iloc[0])
    pred = {}
    pred["P1_M3_it0_p95_lt_0.3"] = dict(value=p95("M3", 0), score="MET" if p95("M3", 0) < 0.3 else "NOT MET")
    inr = [0.5 <= p95(r, 0) <= 2.0 for r in R]
    pred["P2a_R_it0_p95_in_0.5_2"] = dict(values=[p95(r, 0) for r in R], in_range=int(sum(inr)),
                                         score="MET" if sum(inr) == 5 else ("PARTLY" if sum(inr) >= 3 else "NOT MET"))
    meds = [float(S[(S.arm == r) & (S.k == 0)].median_dz.iloc[0]) for r in R]
    sps = [float(S[(S.arm == r) & (S.k == 0)].sign_test_p.iloc[0]) for r in R]
    common = (all(m > 0 for m in meds) or all(m < 0 for m in meds)) and all(p < 0.05 for p in sps)
    pred["P2b_no_common_sign"] = dict(signed_medians=meds, sign_test_p=sps, score="NOT MET" if common else "MET")
    pred["P3_static_terms_within_floor"] = dict(arms=v1, score=("MET" if chain_arms and all(v == "WITHIN FLOOR" for v in v1.values())
                                                               else ("NOT MET" if any(v == "ABOVE FLOOR" for v in v1.values())
                                                                     else ("NOT RESOLVED" if chain_arms else "not run"))))
    ratio = {x: (p95(x, 1) / p95(x, 0) if p95(x, 0) > 0 else None) for x in chain_arms}
    ver = dict(label=DRAFT, rules="RULES_q9a1.md (ead2e4d2)", per_arm={f"{r.arm} it{r.k}": r.verdict for r in S.itertuples()},
               term_free=tf, term_free_R_above=f"{n_above0} of 5", term_free_M3=V("M3", 0),
               term_free_R_p95_range=[min(p95(r, 0) for r in R), max(p95(r, 0) for r in R)],
               static_terms=st_, static_terms_arms=v1, p95_ratio_it1_over_it0=ratio, prediction=pred,
               time=time.strftime("%FT%T%z"))
    Q.json_dump(ver, out / "verdicts.json")
    Q.json_dump(dict(label=DRAFT, gates=gates, time=time.strftime("%FT%T%z")), out / "checks" / "gates.json")
    pd.set_option("display.width", 250)
    print(S[["arm", "k", "n", "status_changes", "median_dz", "median_abs_dz", "p95_abs_dz", "max_abs_dz", "k_gt_0p5",
             "k_gt_1", "median_dh", "p95_dh", "verdict"]].to_string(float_format=lambda x: f"{x:.3f}"))
    print(json.dumps({k: v for k, v in ver.items() if k != "per_arm"}, indent=1))
    print(json.dumps({k: v.get("status") for k, v in gates.items()}, indent=1))


if __name__ == "__main__":
    main()
