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
    """arrivals of the production v6.3 it2 hyps (read only) for the set's events, cached next to the prod_ssst arm."""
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


def main():
    st = stations()
    f03 = pd.read_csv(F03).set_index(["sta", "phase"]).delay
    reg, allt, shelf, common, hist, resl, w1r, w1c = [], [], [], [], [], [], [], []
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
        ssd = SCR / "ssst" / sname
        if (ssd / "ssst.json").exists():
            kf = json.loads((ssd / "ssst.json").read_text())["passes"]
            for k, lab in ((kf, "ssst final"), (2, "ssst prod2")):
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
            sh = t[(t.cls == "shelf/slope OBS") & (t.phase == "S")]
            shelf.append(sh[["set", "scheme", "sta", "z", "n", "term", "it0_n", "it0_med_res", "prod_v63_it0_static_term", "prod_it2_n", "prod_it2_med_res",
                             "dist_med"]])
        # it0 residuals by class and phase, and the share beyond the production Loc2ssst limits (LSPHSTAT: P 1 s, S 2 s),
        # which production SSST never sees
        a0c = a0.join(st[["cls"]], on="sta")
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
    for sname in ("nootka", "blanco"):
        f = SCR / "ssst" / sname / "history.json"
        if f.exists():
            h = pd.json_normalize(json.loads(f.read_text()))
            h.to_csv(TAB / f"n1a_ssst_history_{sname}.csv", index=False, float_format="%.4f")
    log(f"term tables in {TAB}")


if __name__ == "__main__":
    main()
