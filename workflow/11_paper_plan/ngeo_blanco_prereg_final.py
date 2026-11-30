#!/usr/bin/env python3
"""Blanco bends gate (D-B118), pre-registration FINAL stage: label-free inventory for RULES.md (no cls, family, type
or swarm column of any clustering table is read; only event_id and in_analysis).

Steps: (1) class maps of RULES 4.4 and 9 per 5 km bin; (2) event counts per bin for the primary set and for every
control filter (event_id + in_analysis of the main run, the 12 variants, the uniform-Mc reclustering and v6.0);
eligible R / N bins and validity per control; (3) valid circular-shift configurations of the primary;
(4) straight-frame s against arc length along the v2 trace; (5) location check against Zhou et al. (2024) for
2012-2013 (along-strike and across-strike differences of common events); (6) published extents (B&N 2008) in s.
Outputs: data/paper_plan/ngeo_gates/blanco_bends/prereg_geometry/{class_maps.csv, eligibility_controls.csv,
counts_bins5km_controls.csv, shift_configs_primary.csv, arc_vs_s.csv, loccheck_zhou2024.csv, published_extents.csv}.
Run: LD_LIBRARY_PATH=<pixi>/lib nice -n 10 <pixi>/bin/python workflow/11_paper_plan/ngeo_blanco_prereg_final.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ngeo_blanco_common as G  # noqa: E402

OUT = G.GEOM
ZHOU = Path("/wd1/mdenolle_data/external_geo/pbv2_zhou2024_blanco/Blanco_EQ_2012to2013.csv")


def main():
    # (1) class maps
    maps = ["primary", "ebdR", "ebdN", "V2", "V3", "V4", "steplim", "edgex", "buffer0", "buffer5", "nortis",
            "lozo_GD", "lozo_CAS", "lozo_SUR", "surebd"]
    cm = pd.DataFrame(dict(bin=np.arange(70), bin_lo=G.edges()[:-1], bin_hi=G.edges()[1:], centre=G.centres()))
    for m in maps:
        cm[m] = G.class_vector_ctl(m)
    cm["zone_primary"] = G.zone_of_bin("primary")
    cm.to_csv(OUT / "class_maps.csv", index=False, float_format="%.2f")
    print(cm[maps].apply(lambda c: c.value_counts()).fillna(0).astype(int).to_string())
    for m in ("V4", "steplim"):
        print(m, {k: (round(a, 2), round(b, 2), l_) for k, (a, b, l_) in G.zones(m).items()})

    # (2) counts per control
    cat = G.load_catalog("v61")
    cat["mc_map"] = G.mc_map_values(cat.lon.values, cat.lat.values)
    base = G.event_window("v61", cat=cat)
    print("E0 events", int(base.E0.sum()), " primary", int(base.primary.sum()))
    tabs = {}
    rows = []
    for spec in G.NECESSARY + G.COUNTED:
        cid, lab_, mp, filt, src, w, nmin, minr, minn = spec
        if src == "main":
            e = base
        elif src == "mcu":
            e = G.event_window("v61", variant="mcu", cat=cat)
        elif src.startswith("var_"):
            e = G.event_window("v61", variant=src[4:], cat=cat)
        elif src == "v60":
            c0 = G.load_catalog("v60")
            e = G.event_window("v60", cat=c0)
        m = G.event_filter(e, filt)
        col = "bin" if w == 5.0 else "bin10"
        nb = len(G.centres(w))
        n = e[m].groupby(col).size().reindex(range(nb), fill_value=0).values
        lab = G.class_vector_ctl(mp, w)
        el = n >= nmin
        nr, nn = int((el & (lab == "R")).sum()), int((el & (lab == "N")).sum())
        rows.append(dict(control=cid, label=lab_, map=mp, events=filt, labels=src, bin_km=w, nmin=nmin, min_R=minr,
                         min_N=minn, n_events=int(m.sum()), n_events_R=int(n[lab == "R"].sum()),
                         n_events_N=int(n[lab == "N"].sum()), R_bins=int((lab == "R").sum()),
                         N_bins=int((lab == "N").sum()), R_eligible=nr, N_eligible=nn,
                         runnable=bool(nr >= minr and nn >= minn)))
        if w == 5.0:
            tabs[cid] = n
        print(rows[-1])
    E = pd.DataFrame(rows)
    E.to_csv(OUT / "eligibility_controls.csv", index=False)
    pc = base[base.primary].groupby("bin").size().reindex(range(70), fill_value=0)
    T = pd.DataFrame(dict(bin=np.arange(70), centre=G.centres(), cls=G.class_vector("primary"), n_primary=pc.values))
    for k, v in tabs.items():
        T[k] = v
    T.to_csv(OUT / "counts_bins5km_controls.csv", index=False)
    print("not runnable:", E[~E.runnable].control.tolist())

    # (3) valid configurations of the primary (eligibility from counts; no M1)
    lab = G.class_vector("primary")
    el = pc.values >= G.NMIN
    cfg = G.configurations(lab)
    V = pd.DataFrame([dict(config=k, n_R=int((el & (c == "R")).sum()), n_N=int((el & (c == "N")).sum()))
                      for k, c in enumerate(cfg)])
    V["overlap_R"] = G.overlap_frac(lab)
    for mr in (5, 6, 7, 8):
        print(f"configs with >= {mr} eligible R and >= 20 eligible N:", int(((V.n_R >= mr) & (V.n_N >= 20)).sum()))
    V.to_csv(OUT / "shift_configs_primary.csv", index=False)
    print("observed config eligible R/N:", V.iloc[0].to_dict(), " configs with overlap > 0.5:",
          int((V.overlap_R > 0.5).sum()))

    # (4) arc length along the v2 trace vs straight-frame s (non-step sections in s order; the two step connectors
    #     are reported separately: an arc length through them would add their across-strike length)
    ax = pd.read_csv(G.AXES)
    rows4, off = [], 0.0
    for sec in ("BL0", "BL1", "BL2", "BL3"):
        g = ax[ax.section.eq(sec)]
        xy = G.P._densify(g[["lon", "lat"]].values, 0.25)
        s, u = G.B.su(xy[:, 0], xy[:, 1])
        o = np.argsort(s)
        s, u = s[o], u[o]
        arc = np.r_[0, np.cumsum(np.hypot(np.diff(s), np.diff(u)))]
        if not rows4:
            off = s[0]
        else:
            off = rows4[-1].arc.iloc[-1] + (s[0] - rows4[-1].s.iloc[-1])   # continue across the step in s only
        rows4.append(pd.DataFrame(dict(section=sec, s=s, u=u, arc=arc + off)))
    A = pd.concat(rows4, ignore_index=True)
    A["diff"] = A.arc - A.s
    A["bin"] = G.bin_of(A.s.values)
    A.iloc[::20].to_csv(OUT / "arc_vs_s.csv", index=False, float_format="%.3f")
    steps = ax[ax.section.str.startswith("BL_step")]
    for k, g in steps.groupby("section"):
        ss, uu = G.B.su(g.lon.values, g.lat.values)
        print(f"step connector {k}: s {ss.min():.1f}-{ss.max():.1f}, length {np.hypot(np.diff(ss), np.diff(uu)).sum():.1f} km")
    print(f"arc length - s (steps crossed in s only): max {A['diff'].max():.2f} km at s {A.s[A['diff'].idxmax()]:.1f}; "
          f"min {A['diff'].min():.2f}; largest change of (arc - s) within one 5 km bin "
          f"{A.groupby('bin')['diff'].agg(lambda x: x.max() - x.min()).max():.3f} km")

    # (5) location check against Zhou et al. (2024), common events 2012-2013 (label-free)
    z = pd.read_csv(ZHOU)
    z["t"] = pd.to_datetime(z.Date + "T" + z.time, utc=True)
    z["s"], z["u"] = G.B.su(z.longitude.values, z.latitude.values)
    ours = base[base.E0 & (base.t >= z.t.min() - pd.Timedelta(seconds=5)) & (base.t <= z.t.max() + pd.Timedelta(seconds=5))]
    te = z.t.astype("int64").to_numpy() / 1e9
    o = np.argsort(te)
    te_s = te[o]
    best = np.full(len(ours), -1)
    bdt = np.full(len(ours), np.inf)
    to = ours.t.astype("int64").to_numpy() / 1e9
    i0, i1 = np.searchsorted(te_s, to - 3.0), np.searchsorted(te_s, to + 3.0)
    for k in range(int((i1 - i0).max())):
        j = np.minimum(i0 + k, len(te_s) - 1)
        okk = (i0 + k) < i1
        jj = o[j]
        d = G.P.hav(ours.lat.values, ours.lon.values, z.latitude.values[jj], z.longitude.values[jj])
        dd = np.abs(to - te_s[j])
        bt = okk & (d <= 50) & (dd < bdt)
        best[bt], bdt[bt] = jj[bt], dd[bt]
    mm = best >= 0
    M = pd.DataFrame(dict(ID=ours.ID.values[mm], s_v61=ours.s.values[mm], u_v61=ours.u.values[mm],
                          s_zhou=z.s.values[best[mm]], u_zhou=z.u.values[best[mm]], tier=ours.tier.values[mm],
                          bin=ours.bin.values[mm]))
    M["ds"], M["du"] = M.s_v61 - M.s_zhou, M.u_v61 - M.u_zhou
    M["cls_primary"] = lab[M.bin.values]
    M["cls_zhou"] = lab[G.bin_of(M.s_zhou.values)]
    M.to_csv(G.BIG / "prereg" / "loccheck_zhou2024_pairs.csv", index=False, float_format="%.3f")
    mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))  # noqa: E731
    rows = [dict(subset="all common", n=len(M), ds_median=M.ds.median(), ds_p16=M.ds.quantile(.16),
                 ds_p84=M.ds.quantile(.84), ds_p05=M.ds.quantile(.05), ds_p95=M.ds.quantile(.95), ds_rsd=mad(M.ds),
                 frac_abs_ds_gt_2p5=(M.ds.abs() > 2.5).mean(), frac_abs_ds_gt_5=(M.ds.abs() > 5).mean(),
                 du_median=M.du.median(), du_rsd=mad(M.du), same_class=(M.cls_primary == M.cls_zhou).mean(),
                 n_ours_in_period=len(ours), n_zhou=len(z))]
    for k in ("R", "N", "X"):
        g = M[M.cls_primary == k]
        rows.append(dict(subset=f"our class {k}", n=len(g), ds_median=g.ds.median(), ds_p16=g.ds.quantile(.16),
                         ds_p84=g.ds.quantile(.84), ds_p05=g.ds.quantile(.05), ds_p95=g.ds.quantile(.95),
                         ds_rsd=mad(g.ds), frac_abs_ds_gt_2p5=(g.ds.abs() > 2.5).mean(),
                         frac_abs_ds_gt_5=(g.ds.abs() > 5).mean(), du_median=g.du.median(), du_rsd=mad(g.du),
                         same_class=(g.cls_primary == g.cls_zhou).mean()))
    LC = pd.DataFrame(rows)
    LC.to_csv(OUT / "loccheck_zhou2024.csv", index=False, float_format="%.3f")
    print(LC.round(3).to_string())

    # (6) published extents in s (B&N 2008 longitudes; Ren 2023 GD length; EBD centre)
    P_ = pd.DataFrame([
        dict(feature="GD basin (B&N 2008 3.5.1: from the Gorda Ridge intersection near 126.6 W to 127.2 W)",
             s_lo=G.lon_to_s(-126.6), s_hi=G.lon_to_s(-127.2), ours=f"{G.EXTENT['GD'][0]}-{G.EXTENT['GD'][1]}"),
        dict(feature="GD proper centre (B&N 2008: near 127.1 W)", s_lo=G.lon_to_s(-127.1), s_hi=np.nan,
             ours=f"deepest {41.0}"),
        dict(feature="Cascadia-Surveyor normal-faulting segment (B&N 2008 3.5.3: 128.5-129.2 W)",
             s_lo=G.lon_to_s(-128.5), s_hi=G.lon_to_s(-129.2),
             ours=f"CAS {G.EXTENT['CAS'][0]}-{G.EXTENT['CAS'][1]}, SUR {G.EXTENT['SUR'][0]}-{G.EXTENT['SUR'][1]}"),
        dict(feature="Blanco Ridge segment west end, SE corner of CAS (B&N 2008 3.5.2: near 128.6 W)",
             s_lo=G.lon_to_s(-128.6), s_hi=np.nan, ours=f"CAS east edge {G.EXTENT['CAS'][0]}"),
        dict(feature="T-axis change CAS to SUR (B&N 2008: near 129 W)", s_lo=G.lon_to_s(-129.0), s_hi=np.nan,
             ours="between CAS and SUR zones"),
        dict(feature="EBD centre (B&N 2008 3.5.4: near 129.6 W)", s_lo=G.lon_to_s(-129.6), s_hi=np.nan,
             ours=f"EBD {G.EXTENT['EBD'][0]}-{G.EXTENT['EBD'][1]}, deepest 283.0"),
        dict(feature="West Blanco segment east end (B&N 2008: west of 129.2 W)", s_lo=G.lon_to_s(-129.2), s_hi=np.nan,
             ours="SUR west edge 230.5"),
    ])
    P_.to_csv(OUT / "published_extents.csv", index=False, float_format="%.1f")
    print(P_.to_string())


if __name__ == "__main__":
    main()
