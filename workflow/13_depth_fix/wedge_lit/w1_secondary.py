"""W1 revision (PRIVATE: terms derive from an unpublished association). The two secondary statistics of W1_notes.md,
computed from W/s_delay_by_station.csv (60 margin OBS) so that every number has a table (rule 9).

1. Co-located deployments: margin stations within 1 km of each other (single linkage, haversine), per site the range
   (max - min) of the it0 static S term and P term. Writes W/derived/colocated_sites.csv.
2. S/P ratio of the it0 static terms against the predicted S/P of the published columns, under several definitions
   (stations with both a P and an S term): ratio of medians, median of per-station ratios (|P| > 0.05 s), least-squares
   slope S on P through the origin and with an intercept, Theil-Sen slope. Predicted: the same definitions on
   (dS, dP) at 2 km and 5 km, central and fast Vs, 1 km field. Writes W/derived/secondary_stats.csv.
3. Spearman rank correlation of the it0 static S term with the predicted delays.
The EL-100 notes quoted three of these statistics with no script behind them; those values are superseded by this
table (private run folder)."""
import math

import numpy as np
import pandas as pd
from scipy import stats

W = "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/W"
O = pd.read_csv(f"{W}/s_delay_by_station.csv")
M = O[O.setting.str.startswith("margin")].reset_index(drop=True)


def hav(a, b):
    p1, p2 = math.radians(a.lat), math.radians(b.lat)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(b.lon - a.lon) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


# 1. co-located sites (single linkage at 1 km)
lab = list(range(len(M)))
for i in range(len(M)):
    for j in range(i + 1, len(M)):
        if hav(M.loc[i], M.loc[j]) <= 1.0:
            a, b = lab[i], lab[j]
            lab = [a if x == b else x for x in lab]
M["site"] = lab
rows = []
for s, g in M.groupby("site"):
    if len(g) < 2:
        continue
    gs = g.sort_values("S_term_s")
    rows.append(dict(stations=";".join(g.sta), n=len(g), lat=round(g.lat.mean(), 4), lon=round(g.lon.mean(), 4),
                     max_sep_km=round(max(hav(g.iloc[i], g.iloc[j]) for i in range(len(g)) for j in range(i + 1, len(g))), 3),
                     S_terms=";".join(f"{v:.2f}" for v in g.S_term_s), S_range_s=round(g.S_term_s.max() - g.S_term_s.min(), 3),
                     S_low=gs.sta.iloc[0], S_high=gs.sta.iloc[-1],
                     P_range_s=round(g.P_term_s.max() - g.P_term_s.min(), 3) if g.P_term_s.notna().sum() >= 2 else np.nan,
                     dS_2_range_s=round(g.dS_2.max() - g.dS_2.min(), 3)))
C = pd.DataFrame(rows).sort_values("S_range_s", ascending=False)
C.to_csv(f"{W}/derived/colocated_sites.csv", index=False)
out = [dict(statistic="colocated_sites_n", definition="margin OBS within 1 km of each other (single linkage), sites with >= 2 stations",
            value=len(C), n=int(C.n.sum())),
       dict(statistic="colocated_S_term_range_median", definition="median over sites of max - min it0 static S term (s)",
            value=round(C.S_range_s.median(), 3), n=len(C)),
       dict(statistic="colocated_S_term_range_max", definition=f"largest site range (s): {C.S_low.iloc[0]} to {C.S_high.iloc[0]}",
            value=round(C.S_range_s.max(), 3), n=len(C)),
       dict(statistic="colocated_P_term_range_median", definition="median over sites with >= 2 P terms of max - min P term (s)",
            value=round(C.P_range_s.median(), 3), n=int(C.P_range_s.notna().sum())),
       dict(statistic="colocated_dS_2_range_max", definition="largest site range of the predicted dS_2 (s): same column at a site",
            value=round(C.dS_2_range_s.max(), 3), n=len(C))]


# 2. S/P ratios
def ratios(s, p, tag, what):
    k = s.notna() & p.notna()
    s, p = s[k].values, p[k].values
    big = np.abs(p) > 0.05
    ls0 = float(np.sum(s * p) / np.sum(p * p))
    ls1 = float(np.polyfit(p, s, 1)[0])
    ts = float(stats.theilslopes(s, p)[0])
    return [dict(statistic=f"SP_{tag}_ratio_of_medians", definition=f"{what}: median S / median P", value=round(np.median(s) / np.median(p), 3), n=len(s)),
            dict(statistic=f"SP_{tag}_median_of_ratios", definition=f"{what}: median of per-station S/P, |P| > 0.05 s", value=round(float(np.median(s[big] / p[big])), 3), n=int(big.sum())),
            dict(statistic=f"SP_{tag}_ls_origin", definition=f"{what}: least-squares slope S on P through the origin", value=round(ls0, 3), n=len(s)),
            dict(statistic=f"SP_{tag}_ls_intercept", definition=f"{what}: least-squares slope S on P with an intercept", value=round(ls1, 3), n=len(s)),
            dict(statistic=f"SP_{tag}_theil_sen", definition=f"{what}: Theil-Sen slope S on P", value=round(ts, 3), n=len(s))]


out += ratios(M.S_term_s, M.P_term_s, "terms", "it0 static terms, stations with both phases")
both = M.P_term_s.notna()
for h in ("2", "5"):
    out += ratios(M.dS_2.where(both) if h == "2" else M.dS_5.where(both), M[f"dP_{h}"].where(both), f"pred_central_{h}km",
                  f"predicted central dS/dP to {h} km (same stations)")
    out += ratios(M[f"dS_{h}_fast"].where(both), M[f"dP_{h}"].where(both), f"pred_fast_{h}km",
                  f"predicted fast dS/dP to {h} km (same stations)")
# 3. rank correlation of the it0 static S term with the predicted delay (60 margin OBS)
for c in ("dS_2", "dS_5", "dS_wb", "dS_2_fast", "dS_2_tgrid"):
    k = M[c].notna() & M.S_term_s.notna()
    rho, pv = stats.spearmanr(M.loc[k, c], M.loc[k, "S_term_s"])
    out.append(dict(statistic=f"spearman_Sterm_{c}", definition=f"Spearman rank correlation, it0 static S term vs {c} (p = {pv:.3g})",
                    value=round(float(rho), 3), n=int(k.sum())))
T = pd.DataFrame(out)
T.to_csv(f"{W}/derived/secondary_stats.csv", index=False)
pd.set_option("display.width", 200)
print(T.to_string(index=False))
print(C[["stations", "max_sep_km", "S_terms", "S_range_s", "P_range_s"]].to_string(index=False))
