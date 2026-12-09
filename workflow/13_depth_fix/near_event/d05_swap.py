"""D1 step 5: model swap. The same residual test (reference positions, same picks, same origin-time convention, same
per-event depth fit) in published local 1D columns instead of the v0.5.2 3D grids.

Solver: seismo_agents.locate1d.tt_table (exact flat layered first arrivals; checked against TauP in d03, |dt| p95
0.6 ms P, 1.4 ms S). Tables T(source depth below the model top, distance) on 0.25 km x 1 km, receiver at the top,
Earth-flattening on, gradients as 0.1 km layers; bilinear lookup.
Datum: 'hung' = the column hangs from each station (model top at the station; source depth = z_src - z_station, the
Hypoinverse station-surface convention); 'bsl' = the column keeps its sea-level datum and each receiver sits at its own
depth (SeaJade start model only; receivers above its top are put at the top).
Models (literature tables in workflow/10_tomography/start_model/literature; S from the stated Vp/Vs, else 1.78, flagged):
  Nootka-Explorer: SeaJade start (Hutchinson 2023 / Spence 1985) hung and bsl; Morton 2023 SPS hung.
  Blanco: Ren 2023 (VELEST minimum 1D, also Lange 2026's location model) hung; Kuna 2020 whole-BTFZ hung.
  WA/OR margin: Morton 2023 JdF (ocean plate), Stone 2018 SWashington_Trench and Oregon_Trench, PNSN J1 (Stone 2018), hung.
  Gorda/Mendocino: NCSN MEN (ComCat nc; S = P / 1.716 + 0.557 s as the NCSN psm), Morton 2023 JdF, PNSN J1, hung.
  Every region: v0.5.2 column (median of the 1 km production field below the solid top over the region's reference
  epicentres) hung: the 1D control for the 3D grids.
Events: the d04 set (fits.parquet), at most 1,200 per region and reference group (seed 1).
Also a near-only fit (arrivals within 70 km; origin time from those P): dz_near, r_near0, r_nearfit.
Writes WORK/swap_resid.parquet (per arrival and model: r at dz 0 and after the best dz) and WORK/swap_fits.parquet."""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/mdenolle/wt_agents_v1/plugins/seismo-agents/lib")
from seismo_agents.locate1d import model_from_frame, tt_table  # noqa: E402

from common import LIT, SIG, WORK, field_columns, l1_ot  # noqa: E402

ZG = np.arange(0.0, 80.01, 0.25); XG = np.arange(0.0, 500.01, 1.0); ZR = np.arange(0.0, 4.01, 0.5)
DZ = np.arange(-10.0, 20.01, 0.5)


def lit(fn, key, contains=None):
    m = pd.read_csv(LIT / fn)
    m = m[m.paper_key == key]
    if contains:
        m = m[m.region.astype(str).str.contains(contains, regex=False)]
    z = m.layer_top_km.astype(float).values; vp = m.vp_kms.astype(float).values
    vs = pd.to_numeric(m.vs_kms, errors="coerce").values
    vpvs = pd.to_numeric(m.vpvs, errors="coerce").values
    vs = np.where(np.isfinite(vs), vs, vp / np.where(np.isfinite(vpvs), vpvs, 1.78))
    return pd.DataFrame(dict(depth_km=z, vp=vp, vs=vs)).sort_values("depth_km").reset_index(drop=True)


def models(E):
    M = {}
    sj = lit("nootka_explorer_models.csv", "hutchinson2023_seajade_start")
    sj = sj[sj.depth_km <= 80]
    M["SJ_bsl"] = dict(df=sj, interp="linear", datum="bsl", regions=["Nootka-Explorer"], s_const=0.0)
    sjh = sj.copy(); sjh["depth_km"] -= sjh.depth_km.min()
    M["SJ_hung"] = dict(df=sjh, interp="linear", datum="hung", regions=["Nootka-Explorer"], s_const=0.0)
    M["MortonSPS"] = dict(df=lit("nootka_explorer_models.csv", "morton2023_SPS"), interp="step", datum="hung", regions=["Nootka-Explorer"], s_const=0.0)
    M["Ren2023"] = dict(df=lit("blanco_models.csv", "ren2023"), interp="step", datum="hung", regions=["Blanco"], s_const=0.0)
    M["Kuna2020"] = dict(df=lit("blanco_models.csv", "kuna2020_thesis", "whole BTFZ"), interp="step", datum="hung", regions=["Blanco"], s_const=0.0)
    mj = lit("jdf_forearc_models.csv", "morton2023_JdF")
    M["MortonJdF"] = dict(df=mj, interp="step", datum="hung", regions=["WA/OR margin", "Gorda/Mendocino"], s_const=0.0)
    M["StoneSWT"] = dict(df=lit("jdf_forearc_models.csv", "stone2018", "SWashington_Trench"), interp="step", datum="hung", regions=["WA/OR margin"], s_const=0.0)
    M["StoneOT"] = dict(df=lit("jdf_forearc_models.csv", "stone2018", "Oregon_Trench"), interp="step", datum="hung", regions=["WA/OR margin", "Gorda/Mendocino"], s_const=0.0)
    M["PNSN_J1"] = dict(df=lit("jdf_forearc_models.csv", "stone2018", "PNSN_JdF"), interp="step", datum="hung", regions=["WA/OR margin", "Gorda/Mendocino"], s_const=0.0)
    men = lit("gorda_mendocino_models.csv", "NCSN_MEN_Castillo1993"); men["vs"] = men.vp / 1.716
    M["NCSN_MEN"] = dict(df=men, interp="linear", datum="hung", regions=["Gorda/Mendocino"], s_const=0.557)
    # v0.5.2 regional median column below the solid top
    for reg in ["Nootka-Explorer", "Blanco", "WA/OR margin", "Gorda/Mendocino"]:
        e = E[E.reg == reg]
        zm, vp, vs, top = field_columns(e.rx.values, e.ry.values)
        d = np.arange(0.0, 70.0, 0.5)
        P = np.array([np.interp(t + d + 0.25, zm, a) for t, a in zip(top, vp)]); S = np.array([np.interp(t + d + 0.25, zm, a) for t, a in zip(top, vs)])
        M[f"v052col::{reg}"] = dict(df=pd.DataFrame(dict(depth_km=d, vp=np.median(P, 0), vs=np.median(S, 0))), interp="step",
                                     datum="hung", regions=[reg], s_const=0.0)
    return M


def build(args):
    name, spec, ph = args
    mod = model_from_frame(spec["df"], ph, interp=spec["interp"], dz=0.1, z_bottom=90.0)
    if spec["datum"] == "hung":
        return name, ph, tt_table(mod, ZG, 0.0, XG, flatten=True)[None]
    top = spec["df"].depth_km.min()
    # bsl: model z referenced to sea level; shift so the table depth axis starts at the model top
    df = spec["df"].copy(); df["depth_km"] -= top
    mod = model_from_frame(df, ph, interp=spec["interp"], dz=0.1, z_bottom=90.0)
    return name, ph, np.stack([tt_table(mod, ZG, zr - top, XG, flatten=True) for zr in ZR])


def lookup(tab, zr, zs, x):
    """tab (nzr, nz, nx); zr, zs, x arrays (same shape); bilinear in (zs, x), linear in zr (bsl tables)."""
    zs = np.asarray(zs, float); x = np.asarray(x, float)
    bad = (zs < ZG[0]) | (zs > ZG[-1]) | (x > XG[-1])
    zs = np.clip(zs, ZG[0], ZG[-1]); x = np.clip(x, XG[0], XG[-1])
    i = np.clip(np.searchsorted(ZG, zs) - 1, 0, len(ZG) - 2); j = np.clip(np.searchsorted(XG, x) - 1, 0, len(XG) - 2)
    a = (zs - ZG[i]) / (ZG[i + 1] - ZG[i]); b = (x - XG[j]) / (XG[j + 1] - XG[j])

    def bil(k):
        return (tab[k, i, j] * (1 - a) * (1 - b) + tab[k, i + 1, j] * a * (1 - b) + tab[k, i, j + 1] * (1 - a) * b
                + tab[k, i + 1, j + 1] * a * b)
    if tab.shape[0] == 1:
        out = bil(np.zeros_like(i))
    else:
        zr = np.clip(np.asarray(zr, float), ZR[0], ZR[-1])
        k = np.clip(np.searchsorted(ZR, zr) - 1, 0, len(ZR) - 2); c = (zr - ZR[k]) / (ZR[k + 1] - ZR[k])
        out = bil(k) * (1 - c) + bil(k + 1) * c
    return np.where(bad, np.nan, out)


def main():
    F = pd.read_parquet(WORK / "fits.parquet")
    F = F[F.reg.isin(["Nootka-Explorer", "Blanco", "WA/OR margin", "Gorda/Mendocino"])]
    F = F.groupby(["reg", "group"], group_keys=False).apply(lambda g: g.sample(n=min(len(g), 1200), random_state=1))
    R = pd.read_parquet(WORK / "resid.parquet", columns=["key", "sta", "pha", "cls", "epi_km", "sz", "t_obs"])
    R = R[R.key.isin(set(F.key))]
    E = F.set_index("key")
    M = models(F)
    jobs = [(n, s, ph) for n, s in M.items() for ph in ("P", "S")]
    # SWAP_TABLES / SWAP_SUFFIX: rescore with another table folder (d11 interface-corrected tables) without overwriting
    TD = WORK / os.environ.get("SWAP_TABLES", "swap_tables"); TD.mkdir(exist_ok=True)
    suf = os.environ.get("SWAP_SUFFIX", "")
    fn = lambda n, ph: TD / f"{n.replace('::', '_').replace('/', '-')}_{ph}.npy"
    todo = [j for j in jobs if not fn(j[0], j[2]).exists()]
    if todo:
        with Pool(4) as p:
            for n, ph, t in p.imap_unordered(build, todo):
                np.save(fn(n, ph), t)
    tabs = {(n, ph): np.load(fn(n, ph)) for n, _, ph in jobs}
    print("tables built:", len(tabs), flush=True)
    swap_rows, fit_rows = [], []
    for name, spec in M.items():
        Fr = F[F.reg.isin(spec["regions"])]
        Rr = R[R.key.isin(set(Fr.key))].copy()
        zsrc = E.loc[Rr.key, "z_bsl"].values
        TT = np.full((len(Rr), len(DZ)), np.nan)
        for ph in ("P", "S"):
            m = (Rr.pha == ph).values
            z = zsrc[m][:, None] + DZ[None, :]
            if spec["datum"] == "hung":
                zs = z - Rr.sz.values[m][:, None]
                zr = np.zeros_like(zs)
            else:
                zs = z - spec["df"].depth_km.min()
                zr = np.repeat(np.maximum(Rr.sz.values[m], spec["df"].depth_km.min())[:, None], len(DZ), 1)
            t = lookup(tabs[(name, ph)], zr, np.where(zs >= 0, zs, np.nan), np.repeat(Rr.epi_km.values[m][:, None], len(DZ), 1))
            TT[m] = t + (spec["s_const"] if ph == "S" else 0.0)
        Rr = Rr.reset_index(drop=True)
        Rr["model"] = name; Rr["r0"] = np.nan; Rr["r_fit"] = np.nan; Rr["r_near0"] = np.nan; Rr["r_nearfit"] = np.nan
        k0 = int(np.argmin(np.abs(DZ)))
        for key, g in Rr.groupby("key"):
            i = g.index.values; e = E.loc[key]
            t = g.t_obs.values; w = 1.0 / g.pha.map(SIG).values
            conv = (g.cls.values == "land") & (g.pha.values == "P")
            if conv.sum() < 3:
                conv = g.pha.values == "P"
            T = TT[i]
            ok0 = np.isfinite(T[:, k0])
            if (conv & ok0).sum() < 3:
                continue
            d0 = t - T[:, k0]
            Rr.loc[i, "r0"] = d0 - l1_ot(d0[conv & ok0], w[conv & ok0])
            okz = (e.z_bsl + DZ >= e.solid_top) & np.isfinite(T).all(0)
            if okz.sum() < 3:
                fit_rows.append(dict(key=key, model=name, dz=np.nan)); continue
            Rm = t[:, None] - T[:, okz]
            ots = np.array([l1_ot(Rm[:, c], w) for c in range(Rm.shape[1])])
            Mm = (np.abs(Rm - ots[None, :]) * w[:, None]).sum(0)
            jb = int(np.argmin(Mm)); dzv = DZ[okz]
            df_ = t - T[:, okz][:, jb]
            Rr.loc[i, "r_fit"] = df_ - l1_ot(df_[conv], w[conv])
            M0 = Mm[np.argmin(np.abs(dzv))] if (np.abs(dzv) < 1e-9).any() else np.nan
            rec = dict(key=key, model=name, dz=dzv[jb], at_bound=bool(jb in (0, len(dzv) - 1)), M_fit=Mm[jb], M0=M0, n=len(i))
            # near-only fit (arrivals within 70 km, where a source-region column applies): free origin time, L1
            nr = g.epi_km.values < 70
            if nr.sum() >= 4 and (nr & (g.pha.values == "P")).sum() >= 2:
                Rn = Rm[nr]; wn = w[nr]
                otn = np.array([l1_ot(Rn[:, c], wn) for c in range(Rn.shape[1])])
                Mn = (np.abs(Rn - otn[None, :]) * wn[:, None]).sum(0)
                jn = int(np.argmin(Mn))
                rec.update(dz_near=dzv[jn], near_at_bound=bool(jn in (0, len(dzv) - 1)), n_near=int(nr.sum()))
                pn = nr & (g.pha.values == "P")
                d0n = t - T[:, k0]
                if np.isfinite(d0n[pn]).sum() >= 2:
                    Rr.loc[i[nr], "r_near0"] = (d0n - l1_ot(d0n[pn & ok0], w[pn & ok0]))[nr]
                dfn = t - T[:, okz][:, jn]
                Rr.loc[i[nr], "r_nearfit"] = (dfn - l1_ot(dfn[pn], w[pn]))[nr]
            fit_rows.append(rec)
        swap_rows.append(Rr)
        print(name, "events", Rr.key.nunique(), "arrivals", len(Rr), "rows without a time at dz 0:", int(np.isnan(TT[:, k0]).sum()), flush=True)
    S = pd.concat(swap_rows, ignore_index=True).join(E[["reg", "group", "dx_km"]], on="key")
    Fs = pd.DataFrame(fit_rows).join(E[["reg", "group", "dz_all", "M_dz_all", "M0"]].rename(columns=dict(M0="M0_3d")), on="key")
    S.to_parquet(WORK / f"swap_resid{suf}.parquet"); Fs.to_parquet(WORK / f"swap_fits{suf}.parquet")
    for n, s in M.items():
        s["df"].to_csv(WORK / f"model_{n.replace('::', '_').replace('/', '-')}.csv", index=False)


if __name__ == "__main__":
    main()
