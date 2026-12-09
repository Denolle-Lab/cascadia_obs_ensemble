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
Production terms: v6.3 static terms margin-wide (followup_nootka_1208/f03_terms_by_class.csv, delay).
Per-event common S term: mean static term over the event's S arrivals with weight > 0 (final iteration).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as ss

from n1a_common import SCR, TAB, log, stations

F03 = Path("/wd1/mdenolle_data/paper_plan/cascade_driven/rebuild_mins1/gate/v6.3/followup_nootka_1208/f03_terms_by_class.csv")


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


def main():
    st = stations()
    f03 = pd.read_csv(F03).set_index(["sta", "phase"]).delay
    reg, allt, shelf, common, hist = [], [], [], [], []
    for sname in ("nootka", "blanco"):
        a0 = pd.read_parquet(SCR / "runs" / f"it0_{sname}" / "arrivals.parquet")
        e0 = pd.read_parquet(SCR / "runs" / f"it0_{sname}" / "events.parquet")
        a0 = a0[a0.ID.isin(e0.ID[e0.status == "LOCATED"]) & (a0.w > 0)]
        r0 = a0.groupby(["sta", "phase"]).agg(it0_n=("res", "size"), it0_med_res=("res", "median"))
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
        for lab, t in schemes.items():
            t = t.join(st[["z", "cls"]], on="sta")
            reg += [dict(set=sname, scheme=lab, **r) for r in regress(t, "term")]
            t = t.join(r0, on=["sta", "phase"])
            t["prod_v63_delay"] = [f03.get((s, p), np.nan) for s, p in zip(t.sta, t.phase)]
            t["set"], t["scheme"] = sname, lab
            sh = t[(t.cls == "shelf/slope OBS") & (t.phase == "S")]
            shelf.append(sh[["set", "scheme", "sta", "z", "n", "term", "it0_n", "it0_med_res", "prod_v63_delay",
                             "dist_med"]])
        # it0 residuals by class (no terms), for the same table
        r0c = r0.reset_index().join(st[["z", "cls"]], on="sta")
        for (cls, ph), g in r0c[r0c.it0_n >= 10].groupby(["cls", "phase"]):
            reg.append(dict(set=sname, scheme="it0 median residual (no terms)", cls=cls, phase=ph, stations=len(g),
                            median_term=float(g.it0_med_res.median()), p90_term=float(g.it0_med_res.quantile(.9)),
                            pick_weighted_mean=float(np.average(g.it0_med_res, weights=g.it0_n))))
    pd.DataFrame(reg).to_csv(TAB / "n1a_terms_by_class_distance.csv", index=False, float_format="%.3f")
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
