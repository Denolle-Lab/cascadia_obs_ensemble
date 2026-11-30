"""Root-cause diagnosis of the Gorda Ridge axis depths (D-B119 study 2, second task). Read only; sandbox computations.

The Gorda gate (ED7) found Gorda Ridge axis bins with D90 of 9.9-28.0 km below the seafloor. This script collects the
evidence: station depths used by NonLinLoc, S-P at the nearest OBS, it0 (no station terms) against it2 and the catalog,
fixed-depth misfit scans on the v6.1 NonLinLoc travel-time grids with pick-set variants and a station jackknife, the
residual pattern against distance at a forced shallow depth, relocations of the same picks in 1-D models that differ
only in the uppermost-mantle velocity, the model v0.4.2 (start model, Vp(Vs) relation, resolution) under the Gorda
region, depth against nearest-station distance on every ridge segment, and the independent catalogs.
Nothing in the catalog is edited, moved, dropped or clamped.
usage: ridge_depth_diag.py [stage ...]   stages: base parse checks scan jk resid oned model segs ext (default all)
"""
from __future__ import annotations

import sys
import subprocess
import numpy as np
import pandas as pd
import xarray as xr

import ridge_common as R
import ridge_depth_parse as HP
import ridge_depth_zscan as Z

W = R.WORK / "depth"
W.mkdir(parents=True, exist_ok=True)
T = R.OUT / "tables"
T.mkdir(parents=True, exist_ok=True)
RIDGE_SEGS = ["GR", "AX", "JR", "EN", "EXR"]


def stage_base():
    c = R.load_catalog()
    c.to_parquet(W / "cat_seg.parquet")
    ids = set(c.ID[c.seg.isin(RIDGE_SEGS + ["GP", "MFZ"])].astype(int))
    out = []
    for ch in pd.read_csv(R.PICKS, skipinitialspace=True, chunksize=2_000_000, low_memory=False):
        ch.columns = [x.strip() for x in ch.columns]
        out.append(ch[ch.event_ID.isin(ids)])
    p = pd.concat(out)
    st = R.stations().drop_duplicates("sid")[["sid", "lat", "lon", "elev_m", "epoch_start", "epoch_end"]]
    p = p.merge(st, left_on="station", right_on="sid", how="left")
    ev = c.set_index("ID")
    p = p.join(ev[["lat", "lon", "depth", "seg"]].rename(columns=lambda x: "ev_" + x), on="event_ID")
    p["epi"] = R.haversine(p.ev_lat, p.ev_lon, p.lat, p.lon)
    p.to_parquet(W / "picks_ridge_geo.parquet")
    E = pd.read_parquet(R.Q2_EVENTS)
    (W / "ids_grE.txt").write_text(" ".join(map(str, E.ID[E.seg == "GR"].astype(int))))
    (W / "ids_ridge.txt").write_text(" ".join(map(str, c.ID[c.seg.isin(["GR", "EN", "EXR", "JR"])].astype(int))))
    print("base", len(c), len(p))


def stage_parse():
    c = pd.read_parquet(W / "cat_seg.parquet")
    tiles = sorted(c[c.seg.isin(["GR", "EN", "EXR", "JR"])].tile.dropna().unique())
    ids = set(int(x) for x in (W / "ids_ridge.txt").read_text().split())
    for it in ("it0", "it2"):
        files = [str(R.RUN / it / "hyp" / f"{t}.hyp") for t in tiles if (R.RUN / it / "hyp" / f"{t}.hyp").exists()]
        e, p = HP.parse(files, ids)
        e.to_parquet(W / f"hyp_{it}_ev.parquet")
        p.to_parquet(W / f"hyp_{it}_ph.parquet")
        print("parse", it, len(e), len(p))


def stage_checks():
    c = pd.read_parquet(W / "cat_seg.parquet").set_index("ID")
    st = R.stations().drop_duplicates("sid").set_index("sid")
    p2 = pd.read_parquet(W / "hyp_it2_ph.parquet")
    sz = p2.groupby("sta").sz.median().rename("sz_nll").to_frame().join(-st.elev_m / 1000.0)
    sz["diff_km"] = sz.sz_nll - sz.elev_m
    sz.rename(columns={"elev_m": "depth_station_list"}).to_csv(T / "depth_station_depths_nll_vs_list.csv")
    e0 = pd.read_parquet(W / "hyp_it0_ev.parquet").set_index("ID")
    e2 = pd.read_parquet(W / "hyp_it2_ev.parquet").set_index("ID")
    ids = [int(x) for x in (W / "ids_grE.txt").read_text().split()]
    cmp = pd.DataFrame({"z_catalog": c.depth.reindex(ids), "z_it0_no_terms": e0.depth.reindex(ids),
                        "z_it2_ssst": e2.depth.reindex(ids), "z_v4": c.v4_depth.reindex(ids),
                        "shift_z_km": c.shift_z_km.reindex(ids), "loc_pass": c.loc_pass.reindex(ids),
                        "tier": c.tier.reindex(ids), "sig_z": c.sig_z.reindex(ids), "dist_min": c.dist_min.reindex(ids),
                        "nphs": c.nphs.reindex(ids), "gap": c.gap.reindex(ids), "surface_km": c.surface_km.reindex(ids)})
    cmp.to_csv(T / "depth_grE_passes.csv")
    # S-P at stations within 10 km
    p = pd.read_parquet(W / "picks_ridge_geo.parquet")
    p = p[p.event_ID.isin(ids)]
    p["tt"] = pd.to_datetime(p.pick_datetime.str.strip().str.replace("Z", ""))
    pp = p.pivot_table(index=["event_ID", "station"], columns="phase", values="tt", aggfunc="first").dropna()
    pp["sp_s"] = (pp.S - pp.P).dt.total_seconds()
    pp = pp.reset_index().merge(p.drop_duplicates(["event_ID", "station"])[["event_ID", "station", "epi", "elev_m"]],
                                on=["event_ID", "station"])
    pp = pp.join(c[["depth"]], on="event_ID")
    pp["dz_below_station"] = pp.depth + pp.elev_m / 1000.0
    pp = pp[pp.epi < 10].drop(columns=["P", "S"])
    pp.to_csv(T / "depth_grE_sp_near.csv", index=False)
    # nearest station per event, picks per station
    nn = p.sort_values("epi").groupby("event_ID").first().station.value_counts()
    nn.rename("n_events_nearest").to_csv(T / "depth_grE_nearest_station.csv")
    print("checks", len(sz), len(cmp), len(pp))


def _ph(prefix="hyp_it0"):
    ev = pd.read_parquet(W / f"{prefix}_ev.parquet").set_index("ID")
    ph = pd.read_parquet(W / f"{prefix}_ph.parquet")
    ph["obs"] = ph.ttpred + ph.res
    return ev, ph


ZS = np.r_[np.arange(-1, 10, 0.5), np.arange(10, 41, 1.0)]


def _variant(p, v):
    q, d = p.copy(), None
    if v == "noS_near":
        sn = q.loc[q.sdist.idxmin(), "sta"]
        q = q[~((q.sta == sn) & (q.pha == "S"))]
    elif v == "Ponly":
        q = q[q.pha == "P"]
    elif v == "near30":
        q = q[q.sdist <= 30]
    elif v == "far30":
        q = q[q.sdist > 30]
    elif v.startswith("dS"):
        d = np.where(q.pha.to_numpy() == "S", float(v[2:]), 0.0)
    return q.reset_index(drop=True), d


def stage_scan(variants=("all", "noS_near", "Ponly", "near30", "far30", "dS0.3", "dS0.6")):
    ev, ph = _ph()
    ids = [int(x) for x in (W / "ids_grE.txt").read_text().split()]
    ev = ev.loc[[i for i in ids if i in ev.index]]
    box = (ev.x_nll.min() - 16, ev.x_nll.max() + 16, ev.y_nll.min() - 16, ev.y_nll.max() + 16, -5, 46)
    rows = []
    for eid, e in ev.iterrows():
        p = ph[ph.ID == eid].reset_index(drop=True)
        for v in variants:
            q, d = _variant(p, v)
            if len(q) < 4 or (q.pha == "P").sum() < 2:
                continue
            r = Z.scan(e, q, box, ZS, delays=d)
            r["ID"], r["variant"], r["near_km"], r["z_it0"] = eid, v, p.sdist.min(), e.depth
            r["nph"], r["nS"] = len(q), int((q.pha == "S").sum())
            rows.append(r)
    out = pd.concat(rows)
    out.to_parquet(W / "zscan_grE.parquet")
    _summ(out).to_csv(T / "depth_grE_zscan_summary.csv")


def _best(out):
    c = pd.read_parquet(W / "cat_seg.parquet").set_index("ID")
    rows = []
    for (v, i), g in out.groupby(["variant", "ID"]):
        m, zz = g.mis.values, g.z.values
        j = m.argmin()
        ok = m <= m[j] * 1.10
        k = (zz >= zz[j] - 5) & (zz <= zz[j] + 5)
        slope = np.polyfit(zz[k], g.ot.values[k], 1)[0] if k.sum() >= 4 else np.nan
        rows.append(dict(variant=v, ID=i, zbest=zz[j], zbest_bsf=zz[j] + c.loc[i, "surface_km"], mis=m[j],
                         zlo=zz[ok].min(), zhi=zz[ok].max(), dmis_p5=np.interp(zz[j] + 5, zz, m) - m[j],
                         dmis_m5=np.interp(zz[j] - 5, zz, m) - m[j], dOT_dz=slope, z_it0=g.z_it0.iloc[0],
                         nph=g.nph.iloc[0], nS=g.nS.iloc[0]))
    return pd.DataFrame(rows)


def _summ(out):
    b = _best(out)
    b.to_parquet(W / "zscan_grE_best.parquet")
    return b.groupby("variant").agg(n=("ID", "size"), zbest_bsl_median=("zbest", "median"),
                                    zbest_bsf_median=("zbest_bsf", "median"),
                                    zbest_bsf_p90=("zbest_bsf", lambda x: np.quantile(x, .9)),
                                    z_it0_median=("z_it0", "median"), width_10pct_median=("zhi", "median"),
                                    misfit_median_s=("mis", "median"), dmisfit_plus5km=("dmis_p5", "median"),
                                    dmisfit_minus5km=("dmis_m5", "median"), dOT_dz_s_per_km=("dOT_dz", "median"))


def stage_jk():
    ev, ph = _ph()
    ids = [int(x) for x in (W / "ids_grE.txt").read_text().split()]
    ev = ev.loc[[i for i in ids if i in ev.index]]
    box = (ev.x_nll.min() - 16, ev.x_nll.max() + 16, ev.y_nll.min() - 16, ev.y_nll.max() + 16, -5, 46)
    rows = []
    for eid, e in ev.iterrows():
        p = ph[ph.ID == eid].reset_index(drop=True)
        stas = p.groupby("sta").sdist.min().sort_values()
        for rank, (s, d) in enumerate(stas.items()):
            q = p[p.sta != s].reset_index(drop=True)
            if len(q) < 4 or (q.pha == "P").sum() < 2:
                continue
            r = Z.scan(e, q, box, ZS)
            j = r.mis.values.argmin()
            rows.append(dict(ID=eid, dropped=s, rank=rank, d_km=d, zbest=r.z.values[j], mis=r.mis.values[j],
                             z_it0=e.depth))
    J = pd.DataFrame(rows)
    J.to_parquet(W / "jk_grE.parquet")
    J.groupby("rank").agg(n=("ID", "size"), zbest_median=("zbest", "median"), d_km_median=("d_km", "median"),
                          stations=("dropped", lambda x: ",".join(x.value_counts().index[:3]))).to_csv(
        T / "depth_grE_jackknife_by_rank.csv")
    J.groupby("ID").agg(zmin=("zbest", "min"), zmax=("zbest", "max"), z_it0=("z_it0", "first")).describe().to_csv(
        T / "depth_grE_jackknife_range.csv")


def stage_resid():
    ev, ph = _ph()
    c = pd.read_parquet(W / "cat_seg.parquet").set_index("ID")
    zs = pd.read_parquet(W / "zscan_grE.parquet")
    zs = zs[zs.variant == "all"]
    ids = zs.ID.unique()
    e = ev.loc[ids]
    box = (e.x_nll.min() - 16, e.x_nll.max() + 16, e.y_nll.min() - 16, e.y_nll.max() + 16, -5, 46)
    rows = []
    for eid in ids:
        g, p = zs[zs.ID == eid], ph[ph.ID == eid]
        zb = g.z.values[g.mis.values.argmin()]
        for lab, zt in (("best", zb), ("forced 3 km bsf", -c.loc[eid, "surface_km"] + 3.0)):
            r = g.iloc[np.abs(g.z.values - zt).argmin()]
            for _, q in p.iterrows():
                gr = Z.grid(q.sta, q.pha, box)
                if gr is None:
                    continue
                t = Z.tt(gr, np.array([r.x]), np.array([r.y]), np.array([r.z]))[0]
                rows.append(dict(ID=eid, case=lab, z=r.z, sta=q.sta, pha=q.pha,
                                 epi=float(np.hypot(r.x - gr[1]["sx"], r.y - gr[1]["sy"])), res=q.obs - r.ot - t))
    Rr = pd.DataFrame(rows)
    Rr.to_parquet(W / "resid_grE.parquet")
    Rr["dist_bin"] = pd.cut(Rr.epi, [0, 10, 20, 40, 70, 100, 150, 250, 600])
    Rr.groupby(["case", "pha", "dist_bin"], observed=True).res.agg(["median", "size"]).reset_index().to_csv(
        T / "depth_grE_residual_vs_distance.csv", index=False)


def stage_oned():
    ev = pd.read_parquet(W / "hyp_it0_ev.parquet").set_index("ID")
    ids = [int(x) for x in (W / "ids_grE.txt").read_text().split()]
    e = ev.loc[[i for i in ids if i in ev.index]]
    c = pd.read_parquet(W / "cat_seg.parquet").set_index("ID")
    for lab, sel in (("N", e.lat >= 42.0), ("S", e.lat < 41.75)):
        (W / f"ids_grE_{lab}.txt").write_text(" ".join(map(str, e.index[sel])))
        zsf = -float(c.loc[e.index[sel], "surface_km"].median())
        subprocess.run([R.env_py(), str(R.Path(__file__).with_name("ridge_depth_1d.py")), str(W / "hyp_it0_ph.parquet"),
                        str(W / "hyp_it0_ev.parquet"), str(W / f"ids_grE_{lab}.txt"), str(W / f"oned_{lab}.parquet"),
                        "v042col,v042col_mantle79,ocean,ocean_slowmantle,ocean_no2A", f"{zsf:.2f}"], check=True)
    rows = []
    for lab in ("N", "S"):
        z = pd.read_parquet(W / f"oned_{lab}.parquet")
        for (m, i), g in z.groupby(["model", "ID"]):
            j = g.mis.values.argmin()
            ok = g.mis.values <= g.mis.values[j] * 1.1
            rows.append(dict(cluster=lab, model=m, ID=i, zbest=g.z.values[j], mis=g.mis.values[j],
                             width=g.z.values[ok].max() - g.z.values[ok].min(), zcat=c.loc[i, "depth"],
                             sf=-c.loc[i, "surface_km"]))
    b = pd.DataFrame(rows)
    b["zbest_bsf"] = b.zbest - b.sf
    b["zcat_bsf"] = b.zcat - b.sf
    b.to_parquet(W / "oned_best.parquet")
    b.groupby(["cluster", "model"]).agg(n=("ID", "size"), zbest_bsf_median=("zbest_bsf", "median"),
                                        zbest_bsf_p90=("zbest_bsf", lambda x: np.quantile(x, .9)),
                                        zcat_bsf_median=("zcat_bsf", "median"), misfit_median_s=("mis", "median"),
                                        width_median_km=("width", "median")).to_csv(T / "depth_grE_1d_models.csv")


def stage_model():
    ds = xr.open_dataset(R.MODEL)
    sub = ds.sel(latitude=slice(40.3, 43.5), longitude=slice(-128.6, -124.8))
    B = lambda vs: 0.9409 + 2.0947 * vs - 0.8206 * vs ** 2 + 0.2683 * vs ** 3 - 0.0251 * vs ** 4   # Brocher 2005
    rows = []
    for d in ds.depth.values:
        if d < 3 or d > 40:
            continue
        m = sub.medium.sel(depth=d).values == 0
        f = lambda v: float(np.nanmedian(sub[v].sel(depth=d).values[m]))
        rows.append(dict(depth_km=d, Vp=f("Vp"), Vs=f("Vs"), Vp_start=f("Vp_start"), Vs_start=f("Vs_start"),
                         Brocher_Vp_of_Vs_start=float(np.nanmedian(B(sub.Vs_start.sel(depth=d).values[m]))),
                         Vp_minus_start=float(np.nanmedian((sub.Vp - sub.Vp_start).sel(depth=d).values[m])),
                         dws_p=f("dws_p"), tile_weight_p=f("tile_weight_p"),
                         frac_Vp_ge_7p8=float(np.nanmean(sub.Vp.sel(depth=d).values[m] >= 7.8))))
    pd.DataFrame(rows).to_csv(T / "depth_model_v042_gorda_box.csv", index=False)


def stage_segs():
    c = pd.read_parquet(W / "cat_seg.parquet")
    c = c[c.seg.isin(RIDGE_SEGS) & c.loc_source.eq("nll3d") & c.is_eq.fillna(True)]
    c["dmin_bin"] = pd.cut(c.dist_min, [0, 5, 10, 15, 30, 60, 1000])
    g = c.groupby(["seg", "dmin_bin"], observed=True).agg(
        n=("ID", "size"), depth_bsf_median=("bsf", "median"), depth_bsf_p90=("bsf", lambda x: np.nanquantile(x, .9)),
        sig_z_median=("sig_z", "median"), tierAB=("tier", lambda x: int(x.isin(["A", "B"]).sum())))
    g.to_csv(T / "depth_ridge_depth_vs_nearest_station.csv")
    p = pd.read_parquet(W / "picks_ridge_geo.parquet")
    ax = c[c.seg == "AX"]
    pp = p[p.event_ID.isin(ax.ID)]
    far = pp[pp.epi > 20].groupby("event_ID").size().rename("n_far20")
    ax = ax.join(far, on="ID").fillna({"n_far20": 0})
    ax["far_bin"] = pd.cut(ax.n_far20, [-1, 0, 2, 5, 100])
    ax.groupby("far_bin", observed=True).agg(n=("ID", "size"), depth_bsf_median=("bsf", "median"),
                                             depth_bsf_p90=("bsf", lambda x: np.nanquantile(x, .9))).to_csv(
        T / "depth_axial_by_far_picks.csv")


def stage_ext():
    c = pd.read_parquet(W / "cat_seg.parquet")
    N = pd.read_csv(R.EXT / "pbv2_niksejel2026_offcasc/cascadia_catalog_Niksejel_Zhang_2026.csv")
    N.columns = ["date", "time", "lat", "lon", "depth", "mtype", "mag"]
    d, _ = R.dist_to_axis(N.lon.values, N.lat.values)
    N["seg"] = R.along_segment(N.lon.values, N.lat.values, d)
    G = pd.read_csv(R.EXT / "pbv2_gong2025_mtj/growclust_catalog.txt")
    dg, _ = R.dist_to_axis(G.Lon.values, G.Lat.values)
    G["seg"] = R.along_segment(G.Lon.values, G.Lat.values, dg)
    rows = []
    for name, df, z in (("Niksejel & Zhang 2026", N, "depth"), ("Gong 2025 GrowClust", G, "Depth")):
        for s in ("GR_N", "GR_S"):
            q = df[df.seg == s]
            rows.append(dict(catalog=name, segment=s, n=len(q), depth_median=float(q[z].median()) if len(q) else np.nan))
    pd.DataFrame(rows).to_csv(T / "depth_independent_on_gr_axis.csv", index=False)


STAGES = dict(base=stage_base, parse=stage_parse, checks=stage_checks, scan=stage_scan, jk=stage_jk,
              resid=stage_resid, oned=stage_oned, model=stage_model, segs=stage_segs, ext=stage_ext)



def stage_gp():
    """Flag check (not a Q2 test): the same 1-D mantle swap on the Gorda plate interior set-E events (seg GP)."""
    c = pd.read_parquet(W / "cat_seg.parquet")
    E = pd.read_parquet(R.Q2_EVENTS)
    ids = set(E.ID[E.seg == "GP"].astype(int))
    (W / "ids_gpE.txt").write_text(" ".join(map(str, sorted(ids))))
    tiles = sorted(c[c.ID.isin(ids)].tile.dropna().unique())
    files = [str(R.RUN / "it0" / "hyp" / f"{t}.hyp") for t in tiles if (R.RUN / "it0" / "hyp" / f"{t}.hyp").exists()]
    e, p = HP.parse(files, ids)
    e.to_parquet(W / "hyp_it0gp_ev.parquet")
    p.to_parquet(W / "hyp_it0gp_ph.parquet")
    zsf = -float(c.set_index("ID").loc[list(ids), "surface_km"].median())
    subprocess.run([R.env_py(), str(R.Path(__file__).with_name("ridge_depth_1d.py")), str(W / "hyp_it0gp_ph.parquet"),
                    str(W / "hyp_it0gp_ev.parquet"), str(W / "ids_gpE.txt"), str(W / "oned_GP.parquet"),
                    "v042col,v042col_mantle79,ocean,ocean_slowmantle", f"{zsf:.2f}"], check=True)
    z = pd.read_parquet(W / "oned_GP.parquet")
    cs = c.set_index("ID")
    rows = []
    for (m, i), g in z.groupby(["model", "ID"]):
        j = g.mis.values.argmin()
        rows.append(dict(model=m, ID=i, zbest=g.z.values[j], mis=g.mis.values[j], zcat=cs.loc[i, "depth"],
                         sf=-cs.loc[i, "surface_km"]))
    b = pd.DataFrame(rows)
    b.groupby("model").agg(n=("ID", "size"), zbest_bsl_median=("zbest", "median"),
                           zbest_bsl_p90=("zbest", lambda x: np.quantile(x, .9)), zcat_bsl_median=("zcat", "median"),
                           misfit_median_s=("mis", "median")).to_csv(T / "depth_gpE_1d_models_flag.csv")


STAGES["gp"] = stage_gp


if __name__ == "__main__":
    for s in (sys.argv[1:] or list(STAGES)):
        STAGES[s]()
        print("stage", s, "done", flush=True)
