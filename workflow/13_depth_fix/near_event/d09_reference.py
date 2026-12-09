"""D1 step 9: the reference choice as a candidate cause (coordinator request after the shelf_regions test).

Question: does the sign and size of the near-event OBS lateness depend on which reference fixes the position, depth and
origin time? The shelf_regions test (depth_support_1208/shelf_regions, s07) pooled all distances; VW1-B split by
distance. This step reports, per reference and per origin-time rule, the residual by station class and distance bin.

Origin-time rules (residual r = t_obs - OT - T_v052 at the reference position):
  conv        land P when the event has >= 3, else every P (this study's baseline)
  nonmarginP  P at land, deep and shallow-seaward OBS (VW1-B; close to shelf_regions anchor A)
  ref         the reference's own origin time (ComCat nc and Morton times joined from shelf_regions/out/matches.csv where
              VW1-B carried none)
Also: paired events matched to both ComCat nc and Morton 2023 (same v6.3 ID): position, depth and origin-time
differences between the two references and the residual difference on the same picks; the absolute depth after the
per-event depth fit (z_ref + dz) from each reference start.
Writes RES/tables/reference_choice_*.csv."""
import numpy as np
import pandas as pd

from common import RES, SHELF, WORK, proj

T = RES / "tables"
REGS = ["Nootka-Explorer", "WA/OR margin", "Blanco", "Gorda/Mendocino"]
BINS = [0, 30, 70, 150, 1e4]; BL = ["0-30", "30-70", "70-150", ">=150"]
rng = np.random.default_rng(1)


def cell(x, nboot=300):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan, 0
    if len(x) < 3:
        return np.median(x), np.nan, np.nan, len(x)
    b = np.median(x[rng.integers(0, len(x), (nboot, len(x)))], 1)
    return np.median(x), np.percentile(b, 2.5), np.percentile(b, 97.5), len(x)


def table(R, cols, by):
    out = []
    for k, g in R.groupby(by, observed=True):
        row = dict(zip(by, k))
        for c in cols:
            em = g.groupby("key")[c].median()
            m, lo, hi, n = cell(em.values)
            row.update({f"{c}": m, f"{c}_lo": lo, f"{c}_hi": hi, f"n_ev_{c}": n})
        row["n_arr"] = len(g); row["n_sta"] = g.sta.nunique()
        out.append(row)
    return pd.DataFrame(out)


def main():
    T.mkdir(parents=True, exist_ok=True)
    R = pd.read_parquet(WORK / "resid.parquet")
    F = pd.read_parquet(WORK / "fits.parquet")
    # ---- reference origin times missing in VW1-B (ComCat): join from the shelf_regions matches (same matcher, D-B171)
    S = pd.read_csv(SHELF / "out" / "matches.csv", usecols=["ref_src", "ref_time", "ref_lat", "ref_lon", "ref_z_bsl", "ID"])
    S = S[S.ref_src.isin(["ComCat_nc", "Morton2023"])].copy()
    S["ot_s"] = pd.to_datetime(S.ref_time, utc=True, format="ISO8601").astype("int64") / 1e9
    S = S.rename(columns=dict(ref_src="src", ref_lat="lat_s", ref_lon="lon_s", ref_z_bsl="z_s"))
    J = F[["key", "ID", "src", "ref_lat", "ref_lon", "z_bsl", "ref_ot", "ot_conv"]].merge(S, on=["ID", "src"], how="left")
    J["dpos_km"] = np.hypot(*(np.array(proj()(J.ref_lon.values, J.ref_lat.values)) - np.array(proj()(J.lon_s.values, J.lat_s.values)))) / 1e3
    J = J.sort_values("dpos_km").drop_duplicates("key")
    ok = J.dpos_km < 0.5      # same reference event in both match files
    chk = J[J.src.isin(["ComCat_nc", "Morton2023"])].groupby("src").apply(
        lambda d: pd.Series(dict(n=len(d), joined=int((d.dpos_km < 0.5).sum()),
                                 dz_vw1b_minus_shelf_med=(d.z_bsl - d.z_s)[d.dpos_km < 0.5].median(),
                                 dz_abs_gt_0p5=int(((d.z_bsl - d.z_s).abs() > 0.5)[d.dpos_km < 0.5].sum()),
                                 dot_vw1b_minus_shelf_med=(d.ref_ot - d.ot_s)[d.dpos_km < 0.5].median())), include_groups=False)
    chk.round(3).to_csv(T / "reference_choice_join_check.csv")
    print(chk.to_string())
    J["ot_ref2"] = np.where(np.isfinite(J.ref_ot), J.ref_ot, np.where(ok, J.ot_s, np.nan))
    F = F.merge(J[["key", "ot_ref2"]], on="key", how="left")
    F["dOT_ref_minus_conv"] = F.ot_ref2 - F.ot_conv
    F["dOT_ref_minus_nonmarginP"] = F.ot_ref2 - F.ot_nonmarginP
    R = R.merge(F[["key", "ot_ref2", "ot_conv"]], on="key", how="left")
    R["r_ref2"] = R.r_conv + R.ot_conv - R.ot_ref2
    R = R[R.reg.isin(REGS)].copy(); F = F[F.reg.isin(REGS)].copy()
    R["db"] = pd.cut(R.epi_km, BINS, labels=BL, right=False)
    # Gorda vs Mendocino split (v6.3 region label), to compare with shelf_regions
    R["reg2"] = np.where(R.reg == "Gorda/Mendocino", R.key.map(F.set_index("key").region), R.reg)
    # ---- 1. how each reference fixes the origin time: offset against the v0.5.2 land-P and non-margin-P times
    ot = F.groupby(["reg", "src"]).agg(n=("key", "size"), n_ot=("ot_ref2", lambda s: int(s.notna().sum())),
                                        dOT_ref_minus_conv_med=("dOT_ref_minus_conv", "median"),
                                        dOT_ref_minus_conv_p25=("dOT_ref_minus_conv", lambda s: s.quantile(.25)),
                                        dOT_ref_minus_conv_p75=("dOT_ref_minus_conv", lambda s: s.quantile(.75)),
                                        dOT_ref_minus_nonmarginP_med=("dOT_ref_minus_nonmarginP", "median"),
                                        z_ref_med=("z_bsl", "median")).reset_index()
    ot.round(3).to_csv(T / "reference_choice_origin_time.csv", index=False)
    print(ot.round(2).to_string())
    # ---- 2. lateness per reference x origin-time rule x class x distance (near bins are the question)
    cols = ["r_conv", "r_nonmarginP", "r_ref2", "r_dz_all"]
    A = table(R[R.cls.isin(["shelfslope", "deep", "land"])], cols, ["reg", "src", "cls", "pha", "db"])
    A.round(3).to_csv(T / "reference_choice_by_distance.csv", index=False)
    A2 = table(R[R.cls.isin(["shelfslope", "deep", "land"]) & (R.reg == "Gorda/Mendocino")], cols, ["reg2", "src", "cls", "pha", "db"])
    A2.round(3).to_csv(T / "reference_choice_gorda_mendocino_split.csv", index=False)
    # ---- 3. pooled over distance (as shelf_regions s07), non-margin-P origin time, to show how pooling hides the trend
    Rp = R.copy(); Rp["db"] = "all"
    B = table(Rp[Rp.cls.isin(["shelfslope", "deep", "land"])], ["r_nonmarginP", "r_conv"], ["reg2", "src", "cls", "pha", "db"])
    B["share_arr_ge70"] = [((R.reg2 == a) & (R.src == b) & (R.cls == c) & (R.pha == d) & (R.epi_km >= 70)).sum() / max(n, 1)
                           for a, b, c, d, n in zip(B.reg2, B.src, B.cls, B.pha, B.n_arr)]
    B.round(3).to_csv(T / "reference_choice_pooled.csv", index=False)
    # ---- 4. paired events: same v6.3 event matched to ComCat nc and Morton 2023
    ids = F[F.src == "ComCat_nc"].ID.unique(); idm = F[F.src == "Morton2023"].ID.unique()
    both = np.intersect1d(ids, idm)
    Fc = F[(F.src == "ComCat_nc") & F.ID.isin(both)].drop_duplicates("ID").set_index("ID")
    Fm = F[(F.src == "Morton2023") & F.ID.isin(both)].drop_duplicates("ID").set_index("ID")
    Pp = pd.DataFrame(dict(reg=Fc.reg, region=Fc.region,
                           dpos_km=np.hypot(*(np.array(proj()(Fm.ref_lon.values, Fm.ref_lat.values)) -
                                              np.array(proj()(Fc.loc[Fm.index].ref_lon.values, Fc.loc[Fm.index].ref_lat.values)))) / 1e3,
                           dz_mo_minus_cc=Fm.z_bsl - Fc.z_bsl, dOT_mo_minus_cc=Fm.ot_ref2 - Fc.ot_ref2,
                           dOTconv_mo_minus_cc=Fm.ot_conv - Fc.ot_conv,
                           zfit_cc=Fc.z_bsl + Fc.dz_all, zfit_mo=Fm.z_bsl + Fm.dz_all,
                           M0_cc=Fc.M0, M0_mo=Fm.M0, Mfit_cc=Fc.M_dz_all, Mfit_mo=Fm.M_dz_all))
    Pp["dzfit_mo_minus_cc"] = Pp.zfit_mo - Pp.zfit_cc
    q = lambda s: pd.Series(dict(n=int(s.notna().sum()), p25=s.quantile(.25), med=s.median(), p75=s.quantile(.75)))
    PS = []
    for (reg, region), g in list(Pp.groupby(["reg", "region"])) + [((r, "all"), Pp[Pp.reg == r]) for r in Pp.reg.unique()]:
        for c in ["dpos_km", "dz_mo_minus_cc", "dOT_mo_minus_cc", "dOTconv_mo_minus_cc", "dzfit_mo_minus_cc", "M0_cc", "M0_mo", "Mfit_cc", "Mfit_mo"]:
            PS.append(dict(reg=reg, region=region, quantity=c, **q(Pp.loc[g.index, c] if c in Pp else g[c])))
    pd.DataFrame(PS).round(3).to_csv(T / "reference_choice_paired_positions.csv", index=False)
    # residual difference on the same picks (Morton minus ComCat), per class x phase x distance (ComCat-position distance)
    kc = Fc.key; km = Fm.key
    Rc = R[R.key.isin(kc.values)][["ID", "sta", "pha", "cls", "epi_km", "db", "r_conv", "r_nonmarginP", "r_ref2", "reg2"]]
    Rm = R[R.key.isin(km.values)][["ID", "sta", "pha", "r_conv", "r_nonmarginP", "r_ref2"]]
    Q = Rc.merge(Rm, on=["ID", "sta", "pha"], suffixes=("_cc", "_mo"))
    for c in ["r_conv", "r_nonmarginP", "r_ref2"]:
        Q[c + "_d"] = Q[c + "_mo"] - Q[c + "_cc"]
    Q["key"] = Q.ID
    D = table(Q[Q.cls.isin(["shelfslope", "deep", "land"])], ["r_conv_cc", "r_conv_mo", "r_conv_d", "r_nonmarginP_cc", "r_nonmarginP_mo",
                                                              "r_nonmarginP_d", "r_ref2_cc", "r_ref2_mo", "r_ref2_d"],
              ["reg2", "cls", "pha", "db"])
    D.round(3).to_csv(T / "reference_choice_paired_residuals.csv", index=False)
    print(D[["reg2", "cls", "pha", "db", "n_ev_r_conv_cc", "r_conv_cc", "r_conv_mo", "r_nonmarginP_cc", "r_nonmarginP_mo", "r_ref2_cc", "r_ref2_mo"]].round(2).to_string())
    print(pd.DataFrame(PS).round(2).to_string())


if __name__ == "__main__":
    main()
