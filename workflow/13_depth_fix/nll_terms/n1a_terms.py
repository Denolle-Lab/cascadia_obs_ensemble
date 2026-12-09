"""N1a step 4: station terms by class and distance, shelf/slope S terms against production terms and it0 residuals
(PRIVATE; tables to TAB).

  python n1a_terms.py

Schemes: static (n1a_run.py static: every iteration; 'final' = last iteration, 'prod4' = iteration 4, the production
number of updates) and SSST (n1a_ssst.py: the accumulated correction at the events of a pass, pick mean per
station-phase, c_old_mean of ssst_terms_it<k>.csv; 'final' = the last pass, 'prod2' = it2, the production schedule
9999, 16 km). Station class (n1a_common.stations, f03 rule): land (z <= 0.1 km bsl), shelf/slope OBS (0.1-2.0 km), deep
OBS (>= 2.0 km). Distance: median event-station distance of the picks behind each term. Regression of term on distance
per set, scheme, class and phase: least-squares slope (s per 100 km) with its standard error, Pearson r and Spearman rho,
stations with n >= 10 picks. it0 residual: median Res of the station-phase over LOCATED it0 events (no terms).
Production terms: the v6.3 it0 STATIC terms, margin-wide (followup_nootka_1208/f03_terms_by_class.csv, column delay; the
relocate log calls them 'static terms from it0'; they are not the it2 SSST corrections). Production post-SSST residual:
median Res per station-phase of the production it2 hyps (weight > 0, LOCATED) for the set's events.
Per-event common S term: mean static term over the event's S arrivals with weight > 0 (final iteration).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as ss

from n1a_common import SCR, TAB, log, stations

F03 = Path("/wd1/mdenolle_data/paper_plan/cascade_driven/rebuild_mins1/gate/v6.3/followup_nootka_1208/f03_terms_by_class.csv")
# W1 (literature track, under verification): vertical S and P time that published wedge/shelf columns put below the
# seafloor minus what v0.5.2 holds, per shelf/slope OBS (dS_2, dS_5, dS_wb = to 2 km, 5 km, wedge base; *_fast = fast Vs)
W1 = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/W/s_delay_by_station.csv")
# F1 (EL-123, unverified): production NLL v0.5.2 time minus exact time, per tile-t10_45 OBS and phase (median over
# 270 source points 0.5-27 km below the seafloor, 0-150 km; rows nll1d__<sta>__T). A term that absorbs it is about -err.
F1 = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/F/f1_forward_table.csv")
# verifier B of W2 (EL-124): the same production-recipe 1D copies against an independent exact solver, per OBS and
# phase (T_minus_vb_med = production NLL time minus exact); a second estimate of the grid error next to F1
VB = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/W/W2/verify_B/tables/f1_reference_check_summary.csv")
W1_PRED = {"S": ["dS_2", "dS_5", "dS_wb", "dS_2_fast", "dS_5_fast", "dS_wb_fast"], "P": ["dP_2", "dP_5", "dP_wb"]}


def w1_regress(t, col, sname, scheme, w1):
    """fitted term (or it0 median residual) of margin shelf/slope OBS (W1 setting 'margin (forearc domain)', n >= 10
    picks) against the W1 predicted delay: slope (s/s), intercept (s), SE, r, stations."""
    rows = []
    g = t[t.n >= 10].join(w1, on="sta", how="inner")
    g = g[g.setting == "margin (forearc domain)"]
    for ph, preds in W1_PRED.items():
        for pr in preds:
            x = g[(g.phase == ph)].dropna(subset=[pr, col])
            r = dict(set=sname, scheme=scheme, phase=ph, predictor=pr, stations=len(x),
                     median_pred_s=float(x[pr].median()) if len(x) else np.nan,
                     median_term_s=float(x[col].median()) if len(x) else np.nan,
                     stations_list=" ".join(sorted(x.sta)))
            if len(x) >= 3 and x[pr].std() > 0:
                lr = ss.linregress(x[pr], x[col])
                r.update(slope=lr.slope, slope_se=lr.stderr, intercept_s=lr.intercept, pearson_r=lr.rvalue,
                         p_value=lr.pvalue)
            rows.append(r)
    return rows


def regress(t, col):
    rows = []
    for (cls, ph), g in t[t.n >= 10].groupby(["cls", "phase"]):
        g = g.dropna(subset=[col, "dist_med"])
        r = dict(cls=cls, phase=ph, stations=len(g), median_term=float(g[col].median()) if len(g) else np.nan,
                 p90_term=float(g[col].quantile(.9)) if len(g) else np.nan,
                 pick_weighted_mean=float(np.average(g[col], weights=g.n)) if len(g) else np.nan)
        if len(g) >= 4 and g.dist_med.std() > 0:
            lr = ss.linregress(g.dist_med, g[col])
            r.update(slope_s_per_100km=100 * lr.slope, slope_se=100 * lr.stderr, pearson_r=lr.rvalue,
                     spearman_rho=float(ss.spearmanr(g.dist_med, g[col]).statistic), p_value=lr.pvalue)
        rows.append(r)
    return rows


def prod_it2_arrivals(sname):
    """arrivals of the production v6.3 it2 hyps (read only) for the set's events, cached next to the prod_ssst arm.
    Production SSST corrections live in the corrected time grids, so tcorr is 0 in these hyps: only the it2
    residuals (after correction) are compared here, not the production SSST corrections themselves."""
    from n1a_common import PROD_ROOT, parse_event_hyp
    rd = SCR / "runs" / f"prod_ssst_{sname}_it2"
    f = rd / "arrivals.parquet"
    if f.exists():
        return pd.read_parquet(f)
    g = pd.read_csv(SCR / "event_sets.csv")
    g = g[g.set == sname]
    rows = []
    for job, gj in g.groupby("job"):
        for i in gj.ID:
            fs = list((PROD_ROOT / "it2" / job).glob(f"loc.*_v4_{i}.grid0.loc.hyp"))
            if len(fs) != 1:
                continue
            e, ar = parse_event_hyp(fs[0])
            if e.get("status") != "LOCATED":
                continue
            for a in ar:
                a["ID"] = e["ID"]
                rows.append(a)
    ar = pd.DataFrame(rows)
    rd.mkdir(parents=True, exist_ok=True)
    ar.to_parquet(f, index=False)
    return ar


def resid_by_distance(st):
    """raw residual (relative to the base grids, i.e. Res + applied correction) per station class, phase and
    event-station distance (< 70 km, >= 70 km; verifier B), for it0 (no terms), the last static iteration and the last
    pass of each SSST arm: arrivals, stations, median raw residual, median applied correction, median remaining Res,
    and the least-squares slope of the raw residual on distance within the bin (s per 100 km). Weight > 0 (it0, static)
    or LOCATED events (SSST inputs, all arrivals Loc2ssst saw)."""
    rows = []
    for sname in ("nootka", "blanco"):
        sets = []
        a = pd.read_parquet(SCR / "runs" / f"it0_{sname}" / "arrivals.parquet")
        e = pd.read_parquet(SCR / "runs" / f"it0_{sname}" / "events.parquet")
        a = a[a.ID.isin(e.ID[e.status == "LOCATED"]) & (a.w > 0)].assign(raw=lambda x: x.res + x.tcorr, corr=lambda x: x.tcorr)
        sets.append(("it0 (no terms)", a))
        f = SCR / "static" / sname / "static.json"
        if f.exists():
            K = json.loads(f.read_text())["iterations"]
            rd = SCR / "runs" / f"static_{sname}_it{K}"
            a = pd.read_parquet(rd / "arrivals.parquet")
            e = pd.read_parquet(rd / "events.parquet")
            a = a[a.ID.isin(e.ID[e.status == "LOCATED"]) & (a.w > 0)].assign(raw=lambda x: x.res + x.tcorr,
                                                                                corr=lambda x: x.tcorr)
            sets.append((f"static it{K}", a))
        for sd in sorted((SCR / "ssst").glob(f"{sname}*")):
            f = sd / "ssst.json"
            if not f.exists():
                continue
            kf = json.loads(f.read_text())["passes"]
            a = pd.read_parquet(sd / f"ssst_inputs_it{kf}.parquet")
            a = a[a.c_old.notna()].assign(corr=lambda x: x.c_old)
            sets.append((f"{sd.name.replace(sname, 'ssst')} it{kf}", a))
        for lab, a in sets:
            a = a[a.phase.isin(["P", "S"])].drop(columns=["cls"], errors="ignore").join(st[["cls"]], on="sta")
            a["dbin"] = np.where(a.dist < 70, "< 70 km", ">= 70 km")
            for (cls, ph, db), g in a.groupby(["cls", "phase", "dbin"]):
                r = dict(set=sname, scheme=lab, cls=cls, phase=ph, dist_bin=db, arrivals=len(g), stations=g.sta.nunique(),
                         median_raw_res_s=float(g.raw.median()), median_corr_s=float(g["corr"].median()),
                         median_res_s=float(g.res.median()), median_dist_km=float(g.dist.median()))
                if len(g) >= 10 and g.dist.std() > 0:
                    lr = ss.linregress(g.dist, g.raw)
                    r.update(slope_s_per_100km=100 * lr.slope, slope_se=100 * lr.stderr, pearson_r=lr.rvalue)
                rows.append(r)
    pd.DataFrame(rows).to_csv(TAB / "n1a_residuals_by_class_distance70.csv", index=False, float_format="%.3f")


def cap_counts(st):
    """arrivals beyond the Loc2ssst residual cap per pass, station class and phase, in events that pass the LSPHSTAT
    event selection (RMS <= 0.6, readings >= 6, gap <= 300, Len3 <= 30), for every SSST arm: production cap (P 1 s, S 2 s)
    and the arm's own cap (the widened arm: OBS S at its --obs-s-max)."""
    rows = []
    for sd in sorted((SCR / "ssst").glob("*")):
        if not (sd / "history.json").exists():
            continue
        sname = sd.name.split("_")[0]
        obs_s = float(sd.name.split("_obsS")[1]) if "_obsS" in sd.name else None
        for f in sorted(sd.glob("ssst_inputs_it*.parquet"), key=lambda q: int(q.stem.split("_it")[1])):
            k = int(f.stem.split("_it")[1])
            a = pd.read_parquet(f, columns=["ID", "sta", "phase", "res"])
            ev = pd.read_parquet(sd / f"it{k}" / "events.parquet") if (sd / f"it{k}" / "events.parquet").exists() else None
            if ev is None:
                from n1a_ssst import pass_arrivals
                ev, _ = pass_arrivals(sd, k)
            ok = ev[(ev.status == "LOCATED") & (ev.rms <= 0.6) & (ev.nphs >= 6) & (ev.gap <= 300) & (ev.len3 <= 30)].ID
            a = a[a.ID.isin(ok) & a.phase.isin(["P", "S"])].drop(columns=["cls"], errors="ignore").join(st[["cls"]], on="sta")
            pcap = a.phase.map({"P": 1.0, "S": 2.0})
            acap = pcap.copy()
            if obs_s is not None:
                acap[(a.phase == "S") & (a.cls != "land")] = obs_s
            a["beyond_prod"], a["beyond_arm"] = a.res.abs() > pcap, a.res.abs() > acap
            for (cls, ph), g in a.groupby(["cls", "phase"]):
                rows.append(dict(arm=sd.name, set=sname, pass_k=k, cls=cls, phase=ph, arrivals=len(g),
                                 beyond_production_cap=int(g.beyond_prod.sum()), share_beyond_production_cap=float(g.beyond_prod.mean()),
                                 beyond_arm_cap=int(g.beyond_arm.sum()), late_beyond_arm_cap=int((g.beyond_arm & (g.res > 0)).sum())))
    pd.DataFrame(rows).to_csv(TAB / "n1a_ssst_cap_counts.csv", index=False, float_format="%.3f")


def main():
    st = stations()
    f03 = pd.read_csv(F03).set_index(["sta", "phase"]).delay
    reg, allt, shelf, common, hist, resl, w1r, w1c, j63, f1r = [], [], [], [], [], [], [], [], [], []
    f1 = None
    if F1.exists():
        f1 = pd.read_csv(F1)
        f1 = f1[(f1.kind == "nll1d") & f1.run.str.endswith("__T")].copy()
        f1["sta"] = f1.run.str.split("__").str[1]
        # depth_trend_spread_s: spread of the grid error with source depth, which a constant station term cannot absorb
        f1 = f1.set_index(["sta", "phase"])[["median_dt", "p95_abs_dt", "depth_trend_spread_s"]].rename(
            columns={"median_dt": "f1_grid_minus_exact_s", "p95_abs_dt": "f1_p95_abs_s",
                     "depth_trend_spread_s": "f1_depth_trend_spread_s"})
        if VB.exists():
            vb = pd.read_csv(VB).set_index(["station", "phase"])[["T_minus_vb_med"]].rename(
                columns={"T_minus_vb_med": "vb_grid_minus_exact_s"})
            vb.index.names = ["sta", "phase"]
            f1 = f1.join(vb, how="left")
    w1 = pd.read_csv(W1).set_index("sta") if W1.exists() else None
    for sname in ("nootka", "blanco"):
        a0 = pd.read_parquet(SCR / "runs" / f"it0_{sname}" / "arrivals.parquet")
        e0 = pd.read_parquet(SCR / "runs" / f"it0_{sname}" / "events.parquet")
        a0 = a0[a0.ID.isin(e0.ID[e0.status == "LOCATED"]) & (a0.w > 0)]
        r0 = a0.groupby(["sta", "phase"]).agg(it0_n=("res", "size"), it0_med_res=("res", "median"))
        a2 = prod_it2_arrivals(sname)
        a2 = a2[a2.w > 0]
        r2 = a2.groupby(["sta", "phase"]).agg(prod_it2_n=("res", "size"), prod_it2_med_res=("res", "median"))
        r0 = r0.join(r2, how="left")
        sd = SCR / "static" / sname
        schemes = {}
        if (sd / "static.json").exists():
            K = json.loads((sd / "static.json").read_text())["iterations"]
            for k in range(1, K + 1):
                t = pd.read_csv(sd / f"terms_it{k}.csv")
                t["scheme"], t["it"] = "static", k
                allt.append(t)
            schemes["static final"] = pd.read_csv(sd / f"terms_it{K}.csv").rename(columns={"T": "term"})
            if K >= 4:
                schemes["static prod4"] = pd.read_csv(sd / "terms_it4.csv").rename(columns={"T": "term"})
            h = pd.read_csv(sd / "history.csv")
            h["set"] = sname
            hist.append(h)
            # per-event common S term (final static run)
            af = pd.read_parquet(SCR / "runs" / f"static_{sname}_it{K}" / "arrivals.parquet")
            af = af[(af.w > 0)]
            cs = af[af.phase == "S"].groupby("ID").tcorr.mean()
            cp = af[af.phase == "P"].groupby("ID").tcorr.mean()
            common.append(dict(set=sname, scheme="static final", events=int(cs.notna().sum()),
                               median_common_S_term=float(cs.median()), p10=float(cs.quantile(.1)), p90=float(cs.quantile(.9)),
                               median_common_P_term=float(cp.median())))
        for ssd in sorted((SCR / "ssst").glob(f"{sname}*")):
            if not (ssd / "ssst.json").exists():
                continue
            tag = ssd.name.replace(sname, "ssst")
            kf = json.loads((ssd / "ssst.json").read_text())["passes"]
            for k, lab in ((kf, f"{tag} final"), (2, f"{tag} prod2")):
                f = ssd / f"ssst_terms_it{k}.csv"
                if f.exists():
                    schemes[lab] = pd.read_csv(f).rename(columns={"c_old_mean": "term"})
        if w1 is not None:
            r0t = r0.reset_index().rename(columns={"it0_n": "n", "it0_med_res": "res_med"})
            w1r += w1_regress(r0t, "res_med", sname, "it0 median residual (no terms)", w1)
            # where a common margin-OBS delay goes under the zero-mean constraint: share of the phase's picks (it0
            # located, weight > 0) at W1 margin stations, and their pick-weighted mean predicted delay
            a0w = a0.join(w1[["setting"] + W1_PRED["S"] + W1_PRED["P"]], on="sta")
            for ph in ("P", "S"):
                x = a0w[a0w.phase == ph]
                m = x.setting.eq("margin (forearc domain)")
                rec = dict(set=sname, phase=ph, arrivals=len(x), arrivals_at_w1_margin_obs=int(m.sum()),
                           share=float(m.mean()) if len(x) else np.nan, stations_w1_margin=int(x.sta[m].nunique()))
                for pr in W1_PRED[ph]:
                    mu = float(x[pr][m].mean()) if m.any() else np.nan
                    rec[f"mean_{pr}"] = mu
                    rec[f"phase_mean_shift_{pr}"] = rec["share"] * mu if m.any() else 0.0
                w1c.append(rec)
        for lab, t in schemes.items():
            t = t.join(st[["z", "cls"]], on="sta")
            if w1 is not None:
                w1r += w1_regress(t, "term", sname, lab, w1)
            reg += [dict(set=sname, scheme=lab, **r) for r in regress(t, "term")]
            t = t.join(r0, on=["sta", "phase"])
            t["prod_v63_it0_static_term"] = [f03.get((s, p), np.nan) for s, p in zip(t.sta, t.phase)]
            t["set"], t["scheme"] = sname, lab
            if f1 is not None:
                ff = t.join(f1, on=["sta", "phase"], how="inner")
                if len(ff):
                    ff["expected_term_if_absorbed"] = -ff.f1_grid_minus_exact_s
                    f1r.append(ff[["set", "scheme", "sta", "phase", "n", "term", "it0_med_res", "prod_v63_it0_static_term",
                                   "prod_it2_med_res", "f1_grid_minus_exact_s", "f1_p95_abs_s", "f1_depth_trend_spread_s",
                                   "expected_term_if_absorbed"] + (["vb_grid_minus_exact_s"] if "vb_grid_minus_exact_s" in ff else [])])
            # co-located OBS J63A/B/C (F1, EL-123: grid forward error per station): terms side by side
            jj = t[t.sta.isin(["J63A.7D", "J63B.7D", "J63C.7D"])]
            if len(jj):
                if f1 is not None:
                    jj = jj.join(f1, on=["sta", "phase"], how="left")
                j63.append(jj[[c for c in ["set", "scheme", "sta", "phase", "n", "term", "it0_n", "it0_med_res",
                               "prod_v63_it0_static_term", "prod_it2_med_res", "f1_grid_minus_exact_s",
                               "vb_grid_minus_exact_s"] if c in jj]])
            sh = t[(t.cls == "shelf/slope OBS") & (t.phase == "S")]
            shelf.append(sh[["set", "scheme", "sta", "z", "n", "term", "it0_n", "it0_med_res", "prod_v63_it0_static_term", "prod_it2_n", "prod_it2_med_res",
                             "dist_med"]])
        # it0 residuals by class and phase, and the share beyond the production Loc2ssst limits (LSPHSTAT: P 1 s, S 2 s),
        # which production SSST never sees
        a0c = a0.drop(columns=["cls"], errors="ignore").join(st[["cls"]], on="sta")
        for (cls, ph), g in a0c[a0c.phase.isin(["P", "S"])].groupby(["cls", "phase"]):
            lim = 1.0 if ph == "P" else 2.0
            resl.append(dict(set=sname, cls=cls, phase=ph, arrivals=len(g), stations=g.sta.nunique(),
                             median_res_s=float(g.res.median()), p10_res_s=float(g.res.quantile(.1)),
                             p90_res_s=float(g.res.quantile(.9)), limit_s=lim,
                             n_beyond_limit=int((g.res.abs() > lim).sum()),
                             share_beyond_limit=float((g.res.abs() > lim).mean()),
                             n_late_beyond_limit=int((g.res > lim).sum())))
        # it0 residuals by class (no terms), for the same table
        r0c = r0.reset_index().join(st[["z", "cls"]], on="sta")
        for (cls, ph), g in r0c[r0c.it0_n >= 10].groupby(["cls", "phase"]):
            reg.append(dict(set=sname, scheme="it0 median residual (no terms)", cls=cls, phase=ph, stations=len(g),
                            median_term=float(g.it0_med_res.median()), p90_term=float(g.it0_med_res.quantile(.9)),
                            pick_weighted_mean=float(np.average(g.it0_med_res, weights=g.it0_n))))
    pd.DataFrame(reg).to_csv(TAB / "n1a_terms_by_class_distance.csv", index=False, float_format="%.3f")
    pd.DataFrame(resl).to_csv(TAB / "n1a_it0_residuals_by_class.csv", index=False, float_format="%.3f")
    if w1r:
        pd.DataFrame(w1r).to_csv(TAB / "n1a_terms_vs_w1_delay.csv", index=False, float_format="%.3f")
        pd.DataFrame(w1c).to_csv(TAB / "n1a_w1_delay_share_of_picks.csv", index=False, float_format="%.4f")
    if shelf:
        pd.concat(shelf).sort_values(["set", "scheme", "n"], ascending=[True, True, False]).to_csv(
            TAB / "n1a_shelf_slope_S_terms.csv", index=False, float_format="%.3f")
    if allt:
        pd.concat(allt).join(st[["z", "cls"]], on="sta").to_csv(SCR / "static_terms_all_iterations.csv", index=False)
    if hist:
        pd.concat(hist).to_csv(TAB / "n1a_static_history.csv", index=False, float_format="%.4f")
    if common:
        pd.DataFrame(common).to_csv(TAB / "n1a_common_event_terms.csv", index=False, float_format="%.3f")
    for sd in sorted((SCR / "ssst").glob("*")):
        f = sd / "history.json"
        if f.exists():
            h = pd.json_normalize(json.loads(f.read_text()))
            h.to_csv(TAB / f"n1a_ssst_history_{sd.name}.csv", index=False, float_format="%.4f")
    if f1r:
        F = pd.concat(f1r).sort_values(["set", "phase", "scheme", "sta"])
        F.to_csv(TAB / "n1a_terms_vs_f1_grid_error.csv", index=False, float_format="%.3f")
        rows = []
        for (sn, sc, ph), g in F.groupby(["set", "scheme", "phase"]):
            g = g[g.n >= 10]
            r = dict(set=sn, scheme=sc, phase=ph, stations=len(g))
            if len(g) >= 3:
                lr = ss.linregress(g.expected_term_if_absorbed, g.term)
                r.update(slope=lr.slope, slope_se=lr.stderr, intercept_s=lr.intercept, pearson_r=lr.rvalue,
                         station_spread_terms_s=float(g.term.max() - g.term.min()),
                         station_spread_expected_s=float(g.expected_term_if_absorbed.max() - g.expected_term_if_absorbed.min()))
            rows.append(r)
        pd.DataFrame(rows).to_csv(TAB / "n1a_terms_vs_f1_grid_error_fit.csv", index=False, float_format="%.3f")
    if j63:
        pd.concat(j63).sort_values(["set", "phase", "scheme", "sta"]).to_csv(TAB / "n1a_J63_terms.csv", index=False,
                                                                               float_format="%.3f")
    resid_by_distance(st)
    cap_counts(st)
    log(f"term tables in {TAB}")


if __name__ == "__main__":
    main()
