"""D1 step 10: is the OBS S lateness a station constant or does it change with distance? (P1 lead, EL-108; D-B020)

Same arrivals, two positions:
  ref  residual at the independent reference position, conv origin time (this study, d04 r_conv)
  it0  production it0 residual at the dependent v6.3 it0 hypocentre (VW1-B it0_arr 'res', no station terms)
Distance bins by the reference epicentre: < 50, 50-150, 150-250, >= 250 km (P1 bins).
Per station (shelf/slope and deep OBS): median S and P residual per bin, both positions; near-far contrast for
stations with >= 5 events in both the < 50 and the 150-250 km bins; absorbed = ref - it0 on the same near picks.
D-B020 check: across OBS stations, correlation of the station median S residual with the station median S-pick
distance (as D-B020 did for the v4-NLL3D terms), at the reference positions in v0.5.2.
Writes RES/tables/station_S_ref_vs_it0.csv, station_S_contrast.csv, station_S_distance_corr.csv."""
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
    # near-far contrast per station (S), stations with >= 5 events in both bins
    rows = []
    for (cl, reg), q in list(g[g.pha == "S"].groupby(["cls", "reg"])) + [((c, "all"), g[(g.pha == "S") & (g.cls == c)]) for c in ["shelfslope", "deep"]]:
        w = q.pivot_table(index="sta", columns="db", values=["ref", "it0", "n_ev"], aggfunc="first", observed=True)
        if ("n_ev", "<50") not in w or ("n_ev", "150-250") not in w:
            continue
        k = w[(w[("n_ev", "<50")] >= 5) & (w[("n_ev", "150-250")] >= 5)]
        near = g[(g.pha == "S") & (g.cls == cl) & (g.db == "<50") & ((g.reg == reg) if reg != "all" else True) & (g.n_ev >= 3)]
        rows.append(dict(cls=cl, reg=reg, n_sta_both=len(k),
                         ref_near=k[("ref", "<50")].median(), ref_far=k[("ref", "150-250")].median(),
                         ref_far_minus_near=(k[("ref", "150-250")] - k[("ref", "<50")]).median(),
                         it0_near=k[("it0", "<50")].median(), it0_far=k[("it0", "150-250")].median(),
                         it0_far_minus_near=(k[("it0", "150-250")] - k[("it0", "<50")]).median(),
                         n_sta_near3=len(near), ref_near_all=near.ref.median(), it0_near_all=near.it0.median(),
                         absorbed_near_med=near.absorbed.median(), absorbed_near_p25=near.absorbed.quantile(.25),
                         absorbed_near_p75=near.absorbed.quantile(.75)))
    C = pd.DataFrame(rows)
    C.round(3).to_csv(T / "station_S_contrast.csv", index=False)
    print(C.round(2).to_string())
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
