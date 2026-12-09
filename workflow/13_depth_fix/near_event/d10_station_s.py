"""D1 step 10: is the OBS S lateness a station constant or does it change with distance? (P1 lead, EL-108; D-B020)

Same arrivals, two positions:
  ref  residual at the independent reference position, conv origin time (this study, d04 r_conv)
  it0  production it0 residual at the dependent v6.3 it0 hypocentre (VW1-B it0_arr 'res', no station terms)
Distance bins by the reference epicentre: < 50, 50-150, 150-250, >= 250 km (P1 bins).
Per station (shelf/slope and deep OBS): median S and P residual per bin, both positions; near-far contrast per station
under several binnings (P1 and VD1-B bins), per region and pooled by station across regions; absorbed = ref - it0 on
the same near picks, one value per unique station.
D-B020 check: across OBS stations, correlation of the station median S residual with the station median S-pick
distance (as D-B020 did for the v4-NLL3D terms), at the reference positions in v0.5.2.
Writes RES/tables/station_S_ref_vs_it0.csv, station_S_per_station.csv, station_S_contrast.csv, station_S_absorbed.csv,
station_S_distance_corr.csv."""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from common import RES, WORK

T = RES / "tables"
BINS = [0, 50, 150, 250, 1e4]; BL = ["<50", "50-150", "150-250", ">=250"]


def main():
    R = pd.read_parquet(WORK / "resid.parquet")
    A = pd.read_parquet(WORK / "arrivals.parquet", columns=["ID", "sta", "pha", "res"])
    A = A.groupby(["ID", "sta", "pha"], as_index=False).res.first()
    R = R[R.cls.isin(["shelfslope", "deep"])].merge(A, on=["ID", "sta", "pha"], how="left")
    R["db"] = pd.cut(R.epi_km, BINS, labels=BL, right=False)
    # one value per event and station: an event matched to two references counts once (first reference row)
    R = R.sort_values("key").drop_duplicates(["ID", "sta", "pha"])
    g = R.groupby(["cls", "reg", "sta", "pha", "db"], observed=True).agg(
        n_ev=("ID", "nunique"), ref=("r_conv", "median"), it0=("res", "median"), absorbed=("r_conv", lambda s: np.nan)).reset_index()
    R["absorbed"] = R.r_conv - R.res
    g["absorbed"] = R.groupby(["cls", "reg", "sta", "pha", "db"], observed=True).absorbed.median().values
    g.round(3).to_csv(T / "station_S_ref_vs_it0.csv", index=False)
    # near-far contrast per station (S). Revision 2026-12-09 (VD1-A, EL-119): the pooled row now pools each station's
    # arrivals across region labels (the first version took the first region's value per station via
    # pivot_table(aggfunc="first") and counted station-region rows). Binnings: P1 (< 50 vs 150-250 km, >= 5 events
    # each) and VD1-B (< 30 vs >= 70 km, >= 3 events each), plus the two mixed binnings, per region and pooled.
    # Station-bootstrap 95 % interval (2,000 draws, seed 1) for the median of the per-station difference.
    rng = np.random.default_rng(1)

    def boot(x):
        x = np.asarray(x, float); x = x[np.isfinite(x)]
        if len(x) < 3:
            return np.nan, np.nan
        b = np.median(x[rng.integers(0, len(x), (2000, len(x)))], 1)
        return np.percentile(b, 2.5), np.percentile(b, 97.5)

    BINNINGS = {"P1_lt50_vs_150-250_min5": ((0, 50), (150, 250), 5), "VB_lt30_vs_ge70_min3": ((0, 30), (70, 1e4), 3),
                "lt50_vs_ge70_min3": ((0, 50), (70, 1e4), 3), "lt30_vs_150-250_min3": ((0, 30), (150, 250), 3),
                "P1_lt50_vs_150-250_min3": ((0, 50), (150, 250), 3), "VB_lt30_vs_ge70_min5": ((0, 30), (70, 1e4), 5)}
    RS = R[R.pha == "S"].copy()
    RS2 = RS.copy(); RS2["reg"] = "all"
    RA = pd.concat([RS, RS2], ignore_index=True)
    per_sta, rows = [], []
    for name, ((n0, n1), (f0, f1), mn) in BINNINGS.items():
        for (cl, reg, sta), q in RA.groupby(["cls", "reg", "sta"]):
            n = q[(q.epi_km >= n0) & (q.epi_km < n1)]; f = q[(q.epi_km >= f0) & (q.epi_km < f1)]
            if n.ID.nunique() >= mn and f.ID.nunique() >= mn:
                per_sta.append(dict(binning=name, cls=cl, reg=reg, sta=sta, n_near=n.ID.nunique(), n_far=f.ID.nunique(),
                                    ref_near=n.r_conv.median(), ref_far=f.r_conv.median(), it0_near=n.res.median(), it0_far=f.res.median()))
    PS = pd.DataFrame(per_sta)
    PS["ref_near_minus_far"] = PS.ref_near - PS.ref_far; PS["it0_near_minus_far"] = PS.it0_near - PS.it0_far
    PS.round(3).to_csv(T / "station_S_per_station.csv", index=False)
    for (name, cl, reg), q in PS.groupby(["binning", "cls", "reg"]):
        lo, hi = boot(q.ref_near_minus_far); lo0, hi0 = boot(q.it0_near_minus_far)
        rows.append(dict(binning=name, cls=cl, reg=reg, n_sta=len(q), ref_near=q.ref_near.median(), ref_far=q.ref_far.median(),
                         ref_near_minus_far=q.ref_near_minus_far.median(), ref_nmf_lo=lo, ref_nmf_hi=hi,
                         share_ref_nmf_pos=(q.ref_near_minus_far > 0).mean(),
                         it0_near=q.it0_near.median(), it0_far=q.it0_far.median(), it0_near_minus_far=q.it0_near_minus_far.median(),
                         it0_nmf_lo=lo0, it0_nmf_hi=hi0))
    C = pd.DataFrame(rows)
    C.round(3).to_csv(T / "station_S_contrast.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(C[C.cls == "shelfslope"].round(2).to_string())
    print(C[C.cls == "deep"].round(2).to_string())
    # absorbed near S (reference minus it0 on the same near picks, < 50 km), one value per unique station
    ab = []
    for (cl, reg), q in RA[RA.epi_km < 50].groupby(["cls", "reg"]):
        s_ = q.groupby("sta").agg(n=("ID", "nunique"), d=("absorbed", "median"), ref=("r_conv", "median"), it0=("res", "median"))
        s_ = s_[s_.n >= 3]
        if len(s_):
            ab.append(dict(cls=cl, reg=reg, n_sta_unique=len(s_), ref_near=s_.ref.median(), it0_near=s_.it0.median(),
                           absorbed_med=s_.d.median(), absorbed_p25=s_.d.quantile(.25), absorbed_p75=s_.d.quantile(.75)))
    AB = pd.DataFrame(ab)
    AB.round(3).to_csv(T / "station_S_absorbed.csv", index=False)
    print(AB.round(2).to_string())
    # D-B020-style correlation: station median S residual vs station median S-pick distance (OBS with >= 10 S picks)
    out = []
    for pos, col in [("ref", "r_conv"), ("it0", "res")]:
        s = R[R.pha == "S"].groupby(["cls", "sta"]).agg(n=(col, "size"), r=(col, "median"), d=("epi_km", "median")).reset_index()
        s = s[s.n >= 10]
        for cl, q in list(s.groupby("cls")) + [("obs", s)]:
            if len(q) < 5:
                continue
            q = q.dropna()
            bins = pd.cut(q.d, [0, 50, 100, 150, 1e4], right=False).astype(str)
            out.append(dict(position=pos, cls=cl, n_sta=len(q), pearson_r=pearsonr(q.d, q.r)[0], spearman=spearmanr(q.d, q.r)[0],
                            **{f"med_r_dist{b}": q.r[bins == b].median() for b in sorted(bins.unique())},
                            **{f"n_dist{b}": int((bins == b).sum()) for b in sorted(bins.unique())}))
    D = pd.DataFrame(out)
    D.round(3).to_csv(T / "station_S_distance_corr.csv", index=False)
    print(D.round(2).T.to_string())


if __name__ == "__main__":
    main()
