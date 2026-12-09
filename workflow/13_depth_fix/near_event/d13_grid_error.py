"""D1 revision (after F1 EL-123 and VW2-B EL-124): can the per-station forward error of the production v0.5.2 NLL grids
make the near-OBS lateness?

The production grids carry an S error at the OBS that is mostly constant per station (sediment top inside the 1 / 0.5 km
station cells, Richardson start-up at fractional cell offsets, OBS below the merged seafloor). Per-station screen:
|T0.5 - T| from VW2-B tables/t1f_t05off_all.csv (a proxy, not an error against exact times).

Deep-water OBS, Gorda/Mendocino and WA/OR; margin sources = reference solid top <= 2 km bsl, deep-water sources > 2 km
(VD1-B rule); every reference group.
 A. within-event decay (< 30 km minus 70-150 km), S and P (VD1-B statistic): every station; stations whose proxy in
    that phase is <= 0.10 s and <= 0.05 s. The origin time cancels; per-station grid constants do not, because the near
    and far legs use different stations.
 B. within-event decay of S - P at the same station and event: the origin time cancels; per-station constants do not.
 C. within-station near minus far of S - P (per station: median over near events of rS - rP minus the median over far
    events, < 30 vs >= 70 km): cancels the origin time and every per-station constant. What is left of the grid error is
    its source-depth and distance-varying part.
 D. exact 1D, no NLL grid: within-event decay with the v0.5.2 regional column hung from each station (D1 model swap,
    locate1d tables with on-interface rows corrected), on the same events, against the 3D value on those events.
 E. the proxy of the stations that carry A (near and far legs, per arrival).
Intervals: 25 km block bootstrap of reference epicentres for per-event values (A, B, D), station bootstrap for C; 500
draws, seed 1.
Writes RES/tables/grid_error_dependency.csv and grid_error_station_sets.csv."""
import numpy as np
import pandas as pd

from common import RES, WORK

T = RES / "tables"
PROXY = RES.parent / "W" / "W2" / "verify_B" / "tables" / "t1f_t05off_all.csv"
REGS = ["Gorda/Mendocino", "WA/OR margin", "Blanco"]
NB = 500
rng = np.random.default_rng(1)


def block_ci(vals, blocks):
    v = pd.Series(np.asarray(vals, float), index=np.asarray(blocks)).dropna()
    if len(v) < 5:
        return np.nan, np.nan
    groups = [g.values for _, g in v.groupby(level=0)]
    d = [np.median(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(NB)]
    return np.percentile(d, 2.5), np.percentile(d, 97.5)


def boot_ci(vals):
    x = np.asarray(vals, float); x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, np.nan
    b = np.median(x[rng.integers(0, len(x), (NB, len(x)))], 1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def decay(D, col, blk):
    """per-event median near (< 30 km) minus median far (70-150 km); returns Series by key."""
    n = D[D.epi_km < 30].groupby("key")[col].median()
    f = D[(D.epi_km >= 70) & (D.epi_km < 150)].groupby("key")[col].median()
    d = (n - f).dropna()
    return d, blk.reindex(d.index)


def main():
    R = pd.read_parquet(WORK / "resid.parquet", columns=["key", "ID", "sta", "pha", "cls", "epi_km", "r_conv", "reg", "solid_top"])
    F = pd.read_parquet(WORK / "fits.parquet", columns=["key", "rx", "ry"]).drop_duplicates("key").set_index("key")
    blk = (np.floor(F.rx / 25).astype(int).astype(str) + "_" + np.floor(F.ry / 25).astype(int).astype(str))
    P = pd.read_csv(PROXY)
    px = P.set_index(["sta", "phase"]).t05_minus_t.abs()
    R = R[R.reg.isin(REGS) & (R.cls == "deep")].copy()
    R["src"] = np.where(R.solid_top > 2, "deep-water", "margin")
    R["proxy"] = px.reindex(pd.MultiIndex.from_arrays([R.sta, R.pha])).values
    # S - P per station and event (one value per key, station)
    W = R.pivot_table(index=["key", "sta"], columns="pha", values="r_conv", aggfunc="first")
    W = W.dropna(subset=["P", "S"]).reset_index()
    W["sp"] = W.S - W.P
    meta = R.drop_duplicates(["key", "sta"]).set_index(["key", "sta"])[["epi_km", "reg", "src"]]
    W = W.join(meta, on=["key", "sta"])
    W["proxyS"] = px.reindex(pd.MultiIndex.from_arrays([W.sta, np.repeat("S", len(W))])).values
    rows, sets = [], []
    for (reg, src), g in R.groupby(["reg", "src"]):
        for pha in ("S", "P"):
            q = g[g.pha == pha]
            for lab, sel in [("every station", q.proxy.notna() | True), ("proxy <= 0.10 s", q.proxy <= 0.10), ("proxy <= 0.05 s", q.proxy <= 0.05)]:
                d, b = decay(q[sel], "r_conv", blk)
                lo, hi = block_ci(d.values, b.values)
                rows.append(dict(stat="A within-event decay", reg=reg, src=src, pha=pha, subset=lab, n=len(d), med=d.median(), lo=lo, hi=hi,
                                 n_sta_near=q[sel & (q.epi_km < 30)].sta.nunique(), n_sta_far=q[sel & (q.epi_km >= 70) & (q.epi_km < 150)].sta.nunique()))
            # E. proxy of the stations carrying the near and far legs (per arrival)
            for leg, m in [("near < 30 km", q.epi_km < 30), ("far 70-150 km", (q.epi_km >= 70) & (q.epi_km < 150))]:
                sets.append(dict(reg=reg, src=src, pha=pha, leg=leg, n_arr=int(m.sum()), n_sta=q[m].sta.nunique(),
                                 proxy_med=q[m].proxy.median(), proxy_p90=q[m].proxy.quantile(.9), share_gt_010=(q[m].proxy > 0.10).mean()))
        w = W[(W.reg == reg) & (W.src == src)]
        for lab, sel in [("every station", w.sp.notna()), ("proxy S <= 0.10 s", w.proxyS <= 0.10)]:
            d, b = decay(w[sel].rename(columns={"sp": "spv"}), "spv", blk)
            lo, hi = block_ci(d.values, b.values)
            rows.append(dict(stat="B within-event decay of S-P", reg=reg, src=src, pha="S-P", subset=lab, n=len(d), med=d.median(), lo=lo, hi=hi))
        # C. within-station near minus far of S - P
        per = []
        for sta, s in w.groupby("sta"):
            n = s[s.epi_km < 30]; f = s[s.epi_km >= 70]
            if n.key.nunique() >= 3 and f.key.nunique() >= 3:
                per.append(dict(sta=sta, d=n.sp.median() - f.sp.median(), near=n.sp.median(), far=f.sp.median(), proxyS=s.proxyS.iloc[0]))
        per = pd.DataFrame(per)
        if len(per):
            lo, hi = boot_ci(per.d)
            rows.append(dict(stat="C within-station near minus far of S-P", reg=reg, src=src, pha="S-P", subset="every station", n=len(per),
                             med=per.d.median(), lo=lo, hi=hi, share_pos=(per.d > 0).mean(), near_med=per.near.median(), far_med=per.far.median()))
    # D. exact 1D (regional v0.5.2 column hung from each station; no NLL grid), same events as 3D
    S = pd.read_parquet(WORK / "swap_resid_fixed.parquet", columns=["key", "sta", "pha", "cls", "epi_km", "model", "r0", "reg"])
    S = S[S.model.str.startswith("v052col::") & (S.cls == "deep") & S.reg.isin(REGS)]
    src = R.drop_duplicates("key").set_index("key").src
    S["src"] = src.reindex(S.key).values
    R3 = R.set_index(["key", "sta", "pha"]).r_conv
    S["r3d"] = R3.reindex(pd.MultiIndex.from_arrays([S.key, S.sta, S.pha])).values
    for (reg, sr, pha), g in S.groupby(["reg", "src", "pha"]):
        for lab, col in [("exact 1D, v0.5.2 regional column hung", "r0"), ("3D production grids, same events", "r3d")]:
            d, b = decay(g, col, blk)
            lo, hi = block_ci(d.values, b.values)
            rows.append(dict(stat="D within-event decay, exact 1D vs 3D", reg=reg, src=sr, pha=pha, subset=lab, n=len(d), med=d.median(), lo=lo, hi=hi))
    O = pd.DataFrame(rows)
    O.round(3).to_csv(T / "grid_error_dependency.csv", index=False)
    E = pd.DataFrame(sets)
    E.round(3).to_csv(T / "grid_error_station_sets.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); pd.set_option("display.max_columns", 20)
    print(O.round(2).to_string(index=False))
    print(E.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
