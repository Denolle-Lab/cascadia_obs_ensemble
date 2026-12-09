"""D1 step 4: the residual pattern at reference positions and the per-event fits that test candidates 1-4.

Inputs: WORK/rows.parquet, WORK/tt_dz.npy (d02). Residual r = t_obs - OT - T(v0.5.2 grids).
Origin-time variants (L1 = weighted median, weights 1/sigma, sigma P 0.20 s, S 0.35 s):
  landP (primary: land P only, >= 3), nonmarginP (VW1-B: P at land, deep and shallow-seaward OBS), allPS (every
  arrival), obsP (OBS P only, >= 3), obsPS (OBS P and S), ref (reference origin time, where the reference gives one).
Fits per event, each one parameter plus a free origin time (L1 misfit sum |r| / sigma over every arrival):
  dz_all   depth shift on the reference epicentre (z_ref + dz, dz -10..+20 km in 0.5 km steps, z >= v0.5.2 solid top)
  dz_P     the same, P arrivals only (S held out: does the P-fitted shift predict the S lateness?)
  dz_nosh  the same without the shelf/slope OBS (held out: does it predict the margin lateness?)
  k_uni    uniform slowness scaling T' = k T (exact for a model scaled everywhere; k 0.80..1.25)
  c_up     slowness perturbation above the source on up-going rays only: T' = T (1 + c u), u = 1 where dT/dz > 0 at the
           source (ray leaves upward, from the d02 depth ladder), else 0 (c -0.20..+0.40)
Convention for every residual table: 'conv' = landP where the event has >= 3 land P, else every P (far-offshore
events, mostly Blanco); after-fit residuals use the same convention.
Gross outliers: arrivals with |r| > 6 s at the reference position (conv origin time) are dropped and counted.
Writes WORK/fits.parquet (per event), WORK/resid.parquet (per arrival: residuals for each OT variant and after each fit)."""
import numpy as np
import pandas as pd

from common import SIG, WORK, l1_ot

K = np.round(np.arange(0.80, 1.2501, 0.005), 4)
C = np.round(np.arange(-0.20, 0.4001, 0.005), 4)


def wmed_cols(R, w):
    """weighted median of each column of R (n x m) with weights w (n,)"""
    o = np.argsort(R, axis=0)
    Rs = np.take_along_axis(R, o, 0); ws = w[o]
    c = np.cumsum(ws, 0); half = 0.5 * c[-1]
    k = (c >= half[None, :]).argmax(0)
    return Rs[k, np.arange(R.shape[1])]


def fit_family(t, Tm, w):
    """Tm: n x m candidate predicted times; returns best index, misfit per candidate, OT per candidate"""
    R = t[:, None] - Tm
    ot = wmed_cols(R, w)
    M = (np.abs(R - ot[None, :]) * w[:, None]).sum(0)
    return int(np.nanargmin(M)), M, ot


def main():
    rows = pd.read_parquet(WORK / "rows.parquet")
    TT = np.load(WORK / "tt_dz.npy").astype("f8"); DZ = np.load(WORK / "dz.npy")
    E = pd.read_parquet(WORK / "events_d02.parquet").set_index("key")
    k0 = int(np.argmin(np.abs(DZ)))
    rows["T"] = TT[:, k0]
    rows["dTdz"] = (TT[:, k0 + 1] - TT[:, k0 - 1]) / (DZ[k0 + 1] - DZ[k0 - 1])
    rows["sig"] = rows.pha.map(SIG); rows["wt"] = 1.0 / rows.sig
    rows["obs"] = rows.cls != "land"
    rows["d"] = rows.t_obs - rows["T"]
    out_ev, keep_idx = [], []
    res = {k: np.full(len(rows), np.nan) for k in
           ["r_conv", "r_landP", "r_nonmarginP", "r_allPS", "r_obsP", "r_obsPS", "r_ref",
            "r_dz_all", "r_dz_P", "r_dz_nosh", "r_k_uni", "r_c_up"]}
    ndrop = 0
    for key, g in rows.groupby("key"):
        e = E.loc[key]
        i = g.index.values
        d = g.d.values; ph = g.pha.values; cl = g.cls.values; w = g.wt.values
        landP = (cl == "land") & (ph == "P")
        conv_land = landP.sum() >= 3
        if not conv_land:                       # Blanco and other far-offshore events: convention = every P
            landP = ph == "P"
            if landP.sum() < 3:
                continue
        ot0 = l1_ot(d[landP], w[landP])
        good = np.abs(d - ot0) <= 6.0
        ndrop += int((~good).sum())
        i = i[good]; d = d[good]; ph = ph[good]; cl = cl[good]; w = w[good]; landP = landP[good]
        if landP.sum() < 3 or not (cl != "land").any():
            continue
        
        t = g.t_obs.values[good]; T0 = g["T"].values[good]; up = (g.dTdz.values[good] > 0).astype(float)
        obs = cl != "land"
        ots = dict(landP=l1_ot(d[landP], w[landP]) if conv_land else np.nan, conv=l1_ot(d[landP], w[landP]))
        m = (ph == "P") & (cl != "shelfslope"); ots["nonmarginP"] = l1_ot(d[m], w[m]) if m.sum() >= 3 else np.nan
        ots["allPS"] = l1_ot(d, w)
        m = obs & (ph == "P"); ots["obsP"] = l1_ot(d[m], w[m]) if m.sum() >= 3 else np.nan
        m = obs; ots["obsPS"] = l1_ot(d[m], w[m]) if m.sum() >= 3 else np.nan
        ots["ref"] = e.ref_ot if np.isfinite(e.ref_ot) else np.nan
        for k, v in ots.items():
            res["r_" + k][i] = d - v
        # depth ladder restricted to z >= v0.5.2 solid top at the reference epicentre (a search bound, not a data edit)
        zz = e.z_bsl + DZ
        okz = zz >= e.solid_top
        Tz = TT[i][:, okz]
        rec = dict(key=key, n=len(i), n_obs=int(obs.sum()), n_shelf=int((cl == "shelfslope").sum()),
                   n_deep=int((cl == "deep").sum()), n_convP=int(landP.sum()), conv_land=bool(conv_land))
        for k, v in ots.items():
            rec["ot_" + k] = v
        fits = {}
        if okz.sum() >= 3 and np.isfinite(Tz).all():
            j, M, ot = fit_family(t, Tz, w)
            dzv = DZ[okz]
            rec.update(dz_all=dzv[j], M_dz_all=M[j], M0=M[np.argmin(np.abs(dzv))] if (np.abs(dzv) < 1e-9).any() else np.nan,
                       dz_all_at_bound=bool(j == 0 or j == len(dzv) - 1), dz_lower_bound=dzv[0])
            fits["dz_all"] = Tz[:, j]
            mP = ph == "P"
            if mP.sum() >= 4:
                jP, MP, _ = fit_family(t[mP], Tz[mP], w[mP])
                rec.update(dz_P=dzv[jP], dz_P_at_bound=bool(jP == 0 or jP == len(dzv) - 1)); fits["dz_P"] = Tz[:, jP]
            mN = cl != "shelfslope"
            if mN.sum() >= 4 and (cl == "shelfslope").any():
                jN, _, _ = fit_family(t[mN], Tz[mN], w[mN])
                rec.update(dz_nosh=dzv[jN]); fits["dz_nosh"] = Tz[:, jN]
        jk, Mk, _ = fit_family(t, T0[:, None] * K[None, :], w)
        rec.update(k_uni=K[jk], M_k_uni=Mk[jk], k_at_bound=bool(jk == 0 or jk == len(K) - 1))
        fits["k_uni"] = T0 * K[jk]
        jc, Mc, _ = fit_family(t, T0[:, None] * (1 + C[None, :] * up[:, None]), w)
        rec.update(c_up=C[jc], M_c_up=Mc[jc], c_at_bound=bool(jc == 0 or jc == len(C) - 1), n_up=int(up.sum()))
        fits["c_up"] = T0 * (1 + C[jc] * up)
        rec["M_ref"] = float((np.abs(d - l1_ot(d, w)) * w).sum())
        for k, Tf in fits.items():
            dd = t - Tf
            res["r_" + k][i] = dd - l1_ot(dd[landP], w[landP])     # same origin-time convention as the baseline
        out_ev.append(rec); keep_idx.append(i)
    F = pd.DataFrame(out_ev).set_index("key").join(E, how="left")
    keep = np.concatenate(keep_idx)
    R = rows.loc[keep, ["key", "ID", "sta", "pha", "cls", "err", "epi_km", "az", "sz", "t_obs", "T", "dTdz", "w"]].copy()
    for k, v in res.items():
        R[k] = v[keep]
    R = R.join(E[["group", "src", "reg", "dx_km", "mag", "zfix", "cc_era", "z_bsl", "solid_top"]], on="key")
    print("events fitted:", len(F), F.group.value_counts().to_dict(), " arrivals:", len(R), " gross outliers dropped:", ndrop)
    F.reset_index().to_parquet(WORK / "fits.parquet"); R.to_parquet(WORK / "resid.parquet")


if __name__ == "__main__":
    main()
