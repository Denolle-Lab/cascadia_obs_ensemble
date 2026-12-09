"""D1 step 7: tables for every candidate, from the d04 fits, the d05 swap and the d06 PickBlue match.

Statistic for a cell (reference group x region x station class x phase x distance bin): the median over events of the
per-event median residual, with a 95 % event-block bootstrap interval (300 draws, seed 1; events are the resampling unit,
which is coarser than the arrivals); also the plain median over arrivals (as VW1-B), n arrivals, n events, n stations.
Distance bins 0-30, 30-70, 70-150, >= 150 km (epicentral, reference epicentre to station).
Writes RES/tables/*.csv."""
import numpy as np
import pandas as pd

from common import RES, WORK

T = RES / "tables"
REGS = ["Nootka-Explorer", "WA/OR margin", "Blanco", "Gorda/Mendocino"]
BINS = [0, 30, 70, 150, 1e4]; BL = ["0-30", "30-70", "70-150", ">=150"]
rng = np.random.default_rng(1)


def cells(R, col, by, nboot=300):
    R = R[R[col].notna()]
    ev = R.groupby(by + ["key"], observed=True)[col].median().rename("em").reset_index()
    out = []
    for k, g in ev.groupby(by, observed=True):
        x = g.em.values
        b = np.median(x[rng.integers(0, len(x), (nboot, len(x)))], 1) if len(x) >= 3 else np.array([np.nan])
        out.append(dict(zip(by, k if isinstance(k, tuple) else (k,)), n_ev=len(x), med_ev=np.median(x),
                        lo=np.nanpercentile(b, 2.5), hi=np.nanpercentile(b, 97.5)))
    O = pd.DataFrame(out)
    A = R.groupby(by, observed=True).agg(n_arr=(col, "size"), n_sta=("sta", "nunique"), med_arr=(col, "median")).reset_index()
    return O.merge(A, on=by, how="left")


def main():
    T.mkdir(parents=True, exist_ok=True)
    R = pd.read_parquet(WORK / "resid.parquet")
    F = pd.read_parquet(WORK / "fits.parquet")
    R = R[R.reg.isin(REGS)].copy(); F = F[F.reg.isin(REGS)].copy()
    R["db"] = pd.cut(R.epi_km, BINS, labels=BL, right=False)
    R["refg"] = R.group
    R2 = R.copy(); R2["refg"] = "all"
    RR = pd.concat([R, R2], ignore_index=True)
    by = ["refg", "reg", "cls", "pha", "db"]
    # ---- T1 baseline and OT variants (candidate 4), and after each fit (candidates 1, 2)
    tabs = []
    for col in ["r_conv", "r_landP", "r_nonmarginP", "r_allPS", "r_obsP", "r_obsPS", "r_ref", "r_dz_all", "r_dz_P", "r_dz_nosh", "r_k_uni", "r_c_up"]:
        c = cells(RR, col, by); c.insert(0, "variant", col); tabs.append(c)
    P = pd.concat(tabs, ignore_index=True)
    P.round(3).to_csv(T / "pattern_by_cell.csv", index=False)
    # ---- compact pattern table: OBS (deep + shelf/slope) near (0-70 km) lateness and decay per variant
    rows = []
    for (v, refg, reg, pha), g in P[P.cls.isin(["deep", "shelfslope"])].groupby(["variant", "refg", "reg", "pha"]):
        for cl in ["deep", "shelfslope"]:
            q = g[g.cls == cl].set_index("db")
            get = lambda b: q.med_ev.get(b, np.nan)
            rows.append(dict(variant=v, refg=refg, reg=reg, pha=pha, cls=cl, r_0_30=get("0-30"), r_30_70=get("30-70"),
                             r_70_150=get("70-150"), r_ge150=get(">=150"), n_ev_0_70=q.n_ev.reindex(["0-30", "30-70"]).sum()))
    C = pd.DataFrame(rows); C["decay_0_30_minus_70_150"] = C.r_0_30 - C.r_70_150
    C.round(3).to_csv(T / "pattern_compact.csv", index=False)
    # ---- S/P ratio of the near lateness (station medians, OBS within 70 km, >= 3 arrivals each phase)
    sp = []
    for v in ["r_conv", "r_dz_all", "r_k_uni"]:
        q = RR[(RR.epi_km < 70) & RR.cls.isin(["deep", "shelfslope"])]
        s = q.groupby(["refg", "reg", "cls", "sta", "pha"])[v].agg(["size", "median"]).unstack("pha")
        s = s[(s[("size", "P")] >= 3) & (s[("size", "S")] >= 3)]
        for (refg, reg, cl), g in s.groupby(level=[0, 1, 2]):
            p, ss = g[("median", "P")], g[("median", "S")]
            keep = p > 0.15
            sp.append(dict(variant=v, refg=refg, reg=reg, cls=cl, n_sta=len(g), med_P=p.median(), med_S=ss.median(),
                           ratio_of_medians=ss.median() / p.median() if p.median() > 0.05 else np.nan,
                           med_station_ratio=(ss[keep] / p[keep]).median() if keep.sum() >= 3 else np.nan, n_ratio=int(keep.sum()),
                           slope_S_on_P=np.polyfit(p, ss, 1)[0] if len(g) >= 4 else np.nan))
    pd.DataFrame(sp).round(3).to_csv(T / "sp_ratio.csv", index=False)
    # ---- T2 depth-shift distribution (candidate 1) and the catalog excess depth against the same references
    cat = pd.read_csv("/wd4/mdenolle_v63_v052/run/catalog/catalog_b4_v6.3.csv", usecols=["ID", "depth", "dist_min"])
    F = F.merge(cat.rename(columns=dict(depth="v63_depth", dist_min="v63_dist_min")), on="ID", how="left")
    F["v63_excess"] = F.v63_depth - F.z_bsl
    F["it0_excess"] = F.it0_z - F.z_bsl     # grid z (flattened, < 0.1 km off at these depths)
    q = lambda s: pd.Series(dict(n=s.notna().sum(), p10=s.quantile(.1), p25=s.quantile(.25), med=s.median(), p75=s.quantile(.75), p90=s.quantile(.9)))
    D = []
    for keys, g in list(F.groupby(["reg", "group"])) + [((r, "all"), F[F.reg == r]) for r in REGS]:
        row = dict(reg=keys[0], group=keys[1])
        for c in ["dz_all", "dz_P", "dz_nosh", "v63_excess", "it0_excess", "k_uni", "c_up"]:
            s = q(g[c]); row.update({f"{c}_{k}": v for k, v in s.items()})
        row["dz_at_bound_share"] = g.dz_all_at_bound.mean(); row["dz_at_lower_bound_share"] = (g.dz_all == g.dz_lower_bound).mean()
        row["dz_minus_v63_excess_med"] = (g.dz_all - g.v63_excess).median()
        row["spearman_dz_v63excess"] = g[["dz_all", "v63_excess"]].corr("spearman").iloc[0, 1] if len(g) > 5 else np.nan
        D.append(row)
    pd.DataFrame(D).round(3).to_csv(T / "depth_shift_by_region_ref.csv", index=False)
    # datum checks: ComCat era (geoid datum from 2015-10-07) and fixed depths; Hutchinson / Morton / Lange / Ren as given
    cc = F[F.group == "ComCat"]
    pd.concat([cc.groupby(["reg", "cc_era"]).dz_all.agg(["size", "median"]).add_prefix("era_"),
               ]).round(3).to_csv(T / "depth_shift_comcat_era.csv")
    cc.groupby(["reg", "zfix"]).dz_all.agg(["size", "median"]).round(3).to_csv(T / "depth_shift_comcat_fixed.csv")
    # ---- T3 misfit comparison (same parameter count: one per event + origin time)
    G = []
    for keys, g in list(F.groupby(["reg", "group"])) + [((r, "all"), F[F.reg == r]) for r in REGS]:
        G.append(dict(reg=keys[0], group=keys[1], n=len(g), M0_med=g.M0.median(),
                      gain_dz_med=(g.M0 - g.M_dz_all).median(), gain_k_med=(g.M0 - g.M_k_uni).median(), gain_cup_med=(g.M0 - g.M_c_up).median(),
                      share_dz_beats_k=(g.M_dz_all < g.M_k_uni).mean(), share_dz_beats_cup=(g.M_dz_all < g.M_c_up).mean(),
                      sum_gain_dz=(g.M0 - g.M_dz_all).sum(), sum_gain_k=(g.M0 - g.M_k_uni).sum(), sum_gain_cup=(g.M0 - g.M_c_up).sum()))
    pd.DataFrame(G).round(3).to_csv(T / "misfit_depth_vs_velocity.csv", index=False)
    # ---- candidate 3: dx subsets and azimuthal fit
    RR["dxc"] = pd.cut(RR.dx_km, [0, 5, 10, 20.01], labels=["<=5", "5-10", "10-20"], right=True, include_lowest=True)
    c = cells(RR[RR.cls.isin(["deep", "shelfslope"])], "r_conv", ["refg", "reg", "pha", "db", "dxc"])
    c.round(3).to_csv(T / "dx_subsets.csv", index=False)
    az = []
    for (key, pha), g in R[(R.epi_km < 70) & R.cls.isin(["deep", "shelfslope"]) & R.r_conv.notna()].groupby(["key", "pha"]):
        if len(g) < 4:
            continue
        a = np.radians(g.az.values)
        if np.ptp(np.sort(a)) < np.radians(120) and (2 * np.pi - np.ptp(a)) > np.radians(240):
            continue
        X = np.c_[np.ones(len(a)), np.cos(a), np.sin(a)]
        b, *_ = np.linalg.lstsq(X, g.r_conv.values, rcond=None)
        az.append(dict(key=key, pha=pha, reg=g.reg.iloc[0], refg=g.group.iloc[0], n=len(g), mean_term=b[0], az_amp=np.hypot(b[1], b[2]),
                       az_dir=np.degrees(np.arctan2(b[2], b[1])) % 360, dx=g.dx_km.iloc[0]))
    AZ = pd.DataFrame(az); AZ.round(3).to_csv(WORK / "azimuth_fits.csv", index=False)
    AZ.groupby(["reg", "pha"]).agg(n_ev=("key", "size"), mean_term_med=("mean_term", "median"), az_amp_med=("az_amp", "median"),
                                   share_mean_gt_amp=("mean_term", lambda s: np.nan)).round(3).to_csv(T / "azimuth_summary.csv")
    s = AZ.assign(mean_gt=(AZ.mean_term > AZ.az_amp)).groupby(["reg", "pha"]).agg(n_ev=("key", "size"), mean_term_med=("mean_term", "median"),
                                                                                   az_amp_med=("az_amp", "median"), share_mean_term_gt_amp=("mean_gt", "mean"))
    s.round(3).to_csv(T / "azimuth_summary.csv")
    # ---- candidate 5: magnitude and pick-uncertainty bins (OBS within 70 km)
    q5 = RR[RR.cls.isin(["deep", "shelfslope"]) & (RR.epi_km < 70)].copy()
    q5["magb"] = pd.cut(q5.mag, [-9, 1.5, 2.5, 3.5, 9], labels=["<1.5", "1.5-2.5", "2.5-3.5", ">=3.5"])
    q5["errb"] = pd.cut(q5.err, [0, 0.06, 0.11, 0.21, 9], labels=["<=0.05", "0.1", "0.2", ">0.2"])
    cells(q5, "r_conv", ["refg", "reg", "pha", "magb"]).round(3).to_csv(T / "picker_mag_bins.csv", index=False)
    cells(q5, "r_dz_all", ["refg", "reg", "pha", "magb"]).round(3).to_csv(T / "picker_mag_bins_after_dz.csv", index=False)
    cells(q5, "r_conv", ["refg", "reg", "pha", "errb"]).round(3).to_csv(T / "picker_err_bins.csv", index=False)
    try:
        PBm = pd.read_parquet(WORK / "pickblue_match.parquet")
        X = R.merge(PBm, on=["ID", "sta", "pha"], how="inner")
        X["r_pb"] = X.r_conv + X.dt_pb
        X["db"] = pd.cut(X.epi_km, BINS, labels=BL, right=False)
        X2 = X.copy(); X2["refg"] = "all"; X["refg"] = X.group; XX = pd.concat([X, X2])
        a = XX[XX.cls != "land"].groupby(["refg", "reg", "cls", "pha", "db"], observed=True).agg(
            n_obs_arr=("r_conv", "size"), n_pb_matched=("dt_pb", lambda s: int(s.notna().sum())),
            dt_pb_med=("dt_pb", "median"), r_prod_med_matched=("r_conv", lambda s: s[XX.loc[s.index, "dt_pb"].notna()].median() if False else np.nan),
        ).reset_index()
        m = XX[(XX.cls != "land") & XX.dt_pb.notna()]
        b = m.groupby(["refg", "reg", "cls", "pha", "db"], observed=True).agg(r_prod_med=("r_conv", "median"), r_pb_med=("r_pb", "median"),
                                                                          dt_pb_p25=("dt_pb", lambda s: s.quantile(.25)), dt_pb_p75=("dt_pb", lambda s: s.quantile(.75))).reset_index()
        a.drop(columns=["r_prod_med_matched"]).merge(b, on=["refg", "reg", "cls", "pha", "db"], how="left").round(3).to_csv(T / "picker_pickblue.csv", index=False)
    except FileNotFoundError:
        print("PickBlue match not ready")
    # ---- candidate 6: clocks. Per OBS station (one deployment per station code): residual after the per-event depth
    # fit (removes the event-depth trade-off) against time; second-half minus first-half median (split at the median pick
    # time) and Theil-Sen slope per 100 days, for P and for S. A clock error is equal in P and S; a path effect is not.
    from scipy import stats as SS
    q6 = R[R.cls != "land"].copy()
    st = []
    for sta, g in q6.groupby("sta"):
        row = dict(sta=sta, cls=g.cls.iloc[0], reg=g.reg.mode().iloc[0], n=len(g), span_days=(g.t_obs.max() - g.t_obs.min()) / 86400)
        tm = g.t_obs.median()
        for ph in ("P", "S"):
            h = g[(g.pha == ph) & g.r_dz_all.notna()]
            row[f"{ph}_n"] = len(h); row[f"{ph}_med"] = h.r_dz_all.median()
            if len(h) >= 20 and row["span_days"] > 60:
                row[f"{ph}_half_step"] = h.r_dz_all[h.t_obs > tm].median() - h.r_dz_all[h.t_obs <= tm].median()
                row[f"{ph}_slope_per100d"] = SS.theilslopes(h.r_dz_all.values, (h.t_obs.values - h.t_obs.min()) / 8.64e6)[0]
        st.append(row)
    S6 = pd.DataFrame(st)
    S6.round(3).to_csv(T / "clock_station.csv", index=False)
    k = S6.dropna(subset=["P_half_step", "S_half_step"])
    summ = dict(n_sta=len(k), med_abs_P_step=k.P_half_step.abs().median(), med_abs_S_step=k.S_half_step.abs().median(),
                n_P_step_gt_0p3=int((k.P_half_step.abs() > 0.3).sum()),
                n_equal_PS_step_gt_0p3=int(((k.P_half_step.abs() > 0.3) & ((k.S_half_step - k.P_half_step).abs() < 0.15)).sum()),
                spearman_P_S_step=k[["P_half_step", "S_half_step"]].corr("spearman").iloc[0, 1])
    s2 = S6.dropna(subset=["P_med", "S_med"]); s2 = s2[(s2.P_n >= 10) & (s2.S_n >= 10)]
    summ.update(n_sta_med=len(s2), slope_Smed_on_Pmed=np.polyfit(s2.P_med, s2.S_med, 1)[0] if len(s2) > 4 else np.nan)
    pd.DataFrame([summ]).round(3).to_csv(T / "clock_summary.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
