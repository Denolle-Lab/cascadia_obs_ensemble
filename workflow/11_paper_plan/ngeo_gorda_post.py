#!/usr/bin/env python3
"""Gate test "Gorda depths" (D-B118): additions made after adversarial verification (2026-11-30, after the results
commit a641486f). Everything here is labelled post-hoc in RULES section 14 and in the report. Nothing here feeds the
decision rule of RULES section 10; the verdict is computed by ngeo_gorda_report.verdict() from the registered tables.

  python ngeo_gorda_post.py

Writes (git, data/paper_plan/ngeo_gates/gorda_depths/):
  controls_19_20.csv        registered controls 19 (clock epochs) and 20 (matched vs unmatched), computed late
  post_units.csv            per-unit D90, D90 - z800 (HSC, GDH1, HSC old side), conductive temperature at D90 and the
                            half-space age that would put 800 C / 600 C at D90; Q2 main, (b), (b-E), (c-pop), (geom)
  post_offset_subsets.csv   offsets of the primary pair sets and P_all by tier, sequence window, d_OBS class, year and
                            0.5 deg longitude band (registered offset statistic and bootstrap, RULES 8)
  post_a_strat.csv          (a-strat): Q2 main with the P_all offset of each event's dist_min class (sensitivity)
  post_niksejel_depths.csv  Niksejel GP/MFZ depth quantiles and concentration shares by d_OBS class, window, year
  post_mfz_years.csv        MFZ per year: Niksejel population size, distance to the nearest OBS, D90; offsets by year
  post_mainshocks.csv       M >= 5 mainshocks: Gardner-Knopoff and Uhrhammer windows, ComCat centroid depths, v6.1 and
                            Niksejel depths of the same event
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.special import erfinv
from scipy.stats import ks_2samp

import ngeo_gorda_common as C
import ngeo_gorda_iso as I
from ngeo_gorda_checks import load_run
from ngeo_gorda_pairs import offset_stats

Q = C.Q
UNIT_COLS = ["key", "bx", "by", "lon", "lat", "n", "D", "D_bsf", "surface_km", "age", "age_young", "age_old", "ttype",
             "HSC_800", "GDH1_800", "HSC_800_old", "Tbase_HSC", "Tbase_HSC_lo95", "Tbase_HSC_hi95", "Tbase_GDH1",
             "dist_min_med"]


def in_w(te):
    te = np.asarray(te, float)
    return (te >= C.W0s) & (te < C.W1s + 86400)


def load():
    I.setup()
    I.set_ndraw(C.K)
    c, E_all = I.main_events()
    PA = pd.read_parquet(C.BIG / "pairs_primary.parquet")
    PA = PA[~PA.spike].reset_index(drop=True)
    NP = pd.read_parquet(C.BIG / "npop.parquet")
    NP = NP[~NP.spike].reset_index(drop=True)
    meta = json.loads((C.BIG / "offset_meta.json").read_text())
    return c, E_all, PA, NP, meta


# ------------------------------------------------------------------ control 19 (clock epochs)
def control19(PA, c, E_all):
    ep = pd.read_csv(C.TIMING)
    st = C.stations()
    rows = []
    for r in ep.itertuples():
        sta, net = r.station.split(".")
        s = st[(st.station == sta) & (st.network == net)]
        t0 = C.ts([r.t_start_utc])[0]
        t1 = C.ts([r.t_end_utc])[0]
        for lab, x, lat, lon, te in (("P_all pairs (GP+MFZ)", PA, PA.lat.values, PA.lon.values, PA.te.values),):
            if len(s):
                d = P_hav(lat, lon, float(s.lat.iloc[0]), float(s.lon.iloc[0]))
            else:
                d = np.full(len(x), np.nan)
            hit = (te >= t0) & (te <= t1) & (d <= 50.0)
            rows.append(dict(control=19, item=f"pairs removed, epoch {r.epoch_id}", epoch_start=r.t_start_utc,
                             epoch_end=r.t_end_utc, epoch_in_W=bool(t0 < C.W1s + 86400 and t1 >= C.W0s),
                             station_found=bool(len(s)), set=lab, n_removed=int(hit.sum())))
    T = pd.DataFrame(rows)
    T["result"] = np.where(T.n_removed.sum() == 0, "identical to the primary (no pair removed)",
                           "pairs removed: rerun needed")
    return T


def P_hav(lat, lon, lat0, lon0):
    return C.P.hav(np.asarray(lat, float), np.asarray(lon, float), lat0, lon0)


# ------------------------------------------------------------------ control 20 (matched vs unmatched)
def control20(PA, c):
    ms = C.mainshocks()
    E = pd.read_parquet(Q.BIG / "events_q2_main.parquet")[["ID", "HSC_800_seg"]]
    sets = {"E": Q.select(c, ("A", "B"), 3.0), "abc": Q.select(c, ("A", "B", "C"), None)}
    matched_ids = set(PA.ID)
    rows = []
    for sn, x in sets.items():
        x = x[x.seg.isin(C.SEGS) & in_w(x.te.values)].merge(E, on="ID", how="left")
        x["seq_gk"] = C.in_sequence(x.te.values, x.lat.values, x.lon.values, ms, "gk")
        x["year"] = pd.to_datetime(x.te, unit="s").dt.year
        for s in C.SEGS:
            a = x[x.seg.eq(s)]
            mm = a.ID.isin(matched_ids)
            ks = ks_2samp(a.depth[mm], a.depth[~mm]) if mm.sum() >= 5 and (~mm).sum() >= 5 else None
            for flag, g in ((True, a[mm]), (False, a[~mm])):
                rel = (g.depth - g.HSC_800_seg).dropna()
                rows.append(dict(control=20, set=sn, seg=s, matched=flag, n=len(g),
                                 z_p10=C.q(g.depth, 10), z_p50=C.q(g.depth, 50), z_p90=C.q(g.depth, 90),
                                 rel800_p90=C.q(rel, 90) if len(rel) else np.nan, n_rel800=len(rel),
                                 dist_min_p50=C.q(g.dist_min, 50), share_dist_gt15=float((g.dist_min > 15).mean()),
                                 share_tierA=float(g.tier.eq("A").mean()), M_p50=C.q(g.M, 50),
                                 share_seq_gk=float(g.seq_gk.mean()), share_2014_15=float((g.year >= 2014).mean()),
                                 ks_depth_stat=ks.statistic if ks else np.nan,
                                 ks_depth_p=ks.pvalue if ks else np.nan))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ per-unit tables, temperatures, apparent ages
def unit_rows(U, label, R):
    u = U[(U.grouping == "seg") & U.key.isin(C.SEGS)]
    u = u[[k for k in UNIT_COLS if k in u.columns]].copy()
    u.insert(0, "reading", R)
    u.insert(0, "run", label)
    return u


def apparent_age(D_bsf, Tc, model="HSC"):
    """Half-space age (Myr) at which the Tc isotherm lies at D_bsf (km below the seafloor), Q2's HSC constants."""
    th = Q.THERMAL[model]
    a = np.asarray(D_bsf, float) / erfinv(Tc / th["Tm"])           # km, a = 2 sqrt(kappa t)
    return (a * 1000.0 / 2.0) ** 2 / th["kappa"] / Q.MYR


def units(ctx_c, E_all, PA, NP):
    from ngeo_gorda_runs import run_b, run_cpop

    class _Ctx:                                    # minimal stand-in for ngeo_gorda_runs.Ctx (run_b, run_cpop)
        c = ctx_c
    ctx = _Ctx()
    rows = [unit_rows(load_run("q2main_ext_K1000")["U"], "Q2 main (ours, set E)", "ours")]
    pe = PA[PA.in_E]
    for R in ("R1", "R2"):
        rows.append(unit_rows(run_b(ctx, R, PA, C.SEED["b"])["U"], "(b) Niksejel, paired P_all", R))
        rows.append(unit_rows(run_b(ctx, R, pe, 2026113101)["U"], "(b-E) Niksejel, P_E (control 1)", R))
        rows.append(unit_rows(run_cpop(ctx, R, NP, C.SEED["c_pop"])["U"], "(c-pop) Niksejel population", R))
        rows.append(unit_rows(run_cpop(ctx, R, NP[NP.d_obs <= 15], C.SEED["geom"])["U"],
                              "(geom) Niksejel, d_OBS <= 15 km", R))
    rows.append(unit_rows(I.run("main", ctx_c[ctx_c.ID.isin(set(pe.ID))], 2026113101)["U"],
                          "(b-E) ours, P_E (control 1)", "ours"))
    T = pd.concat(rows, ignore_index=True)
    T["unit"] = T.bx.astype(int).astype(str) + "_" + T.by.astype(int).astype(str)
    T["lon_w"] = -132.0 + 0.5 * T.bx
    T["b_HSC_800"] = T.D - T.HSC_800
    T["b_GDH1_800"] = T.D - T.GDH1_800
    T["b_HSC_800_old"] = T.D - T.HSC_800_old
    T["age_for_800C_Myr"] = apparent_age(T.D_bsf, 800.0)
    T["age_for_600C_Myr"] = apparent_age(T.D_bsf, 600.0)
    T["age_ref_Myr"] = np.where(T.key.eq("MFZ"), T.age_old, T.age)
    T["age_ref_kind"] = np.where(T.key.eq("MFZ"), "old side", "grid age")
    return T


# ------------------------------------------------------------------ offsets by subset
def offset_subsets(PA, meta):
    rows = []
    for s in C.SEGS:
        x = PA[PA.seg.eq(s)]
        prim = meta["primary"][s]
        sets = {prim: x[x.in_E] if prim == "P_E" else x[x.in_abc], "P_all": x}
        for sn, p in sets.items():
            dcls = pd.cut(p.d_obs_n, [-1, 15, 30, 1e9], labels=["d_OBS<=15", "d_OBS 15-30", "d_OBS>30"])
            band = pd.cut(p.lon, [-128.0, -126.0, -125.5, -125.0, -124.0],
                          labels=["lon<-126.0", "lon -126.0..-125.5", "lon -125.5..-125.0", "lon>-125.0"])
            groups = [("all", np.ones(len(p), bool))]
            groups += [(f"tier {t}", p.tier.eq(t).values) for t in ("A", "B", "C", "D")]
            groups += [("in GK window", p.seq_gk.values), ("outside GK window", ~p.seq_gk.values)]
            groups += [(str(k), (dcls == k).values) for k in dcls.cat.categories]
            groups += [(f"year {y}", p.year.eq(y).values) for y in (2012, 2013, 2014, 2015)]
            groups += [(str(k), (band == k).values) for k in band.cat.categories]
            for g, m in groups:
                if m.sum() == 0:
                    continue
                rr, _ = offset_stats(p[m], C.K, f"{sn}|{g}")
                for r in rr:
                    r.update(seg=s, pair_set=sn, subset=g, primary_set=(sn == prim),
                             z_ours_p50=C.q(p.z_ours[m], 50), zn_p50=C.q(p[f"zn_{r['reading']}"][m], 50))
                    rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ (a-strat)
def a_strat(E_all, PA):
    """Q2 main with each GP/MFZ event shifted by the P_all point offset (median) of its own dist_min class; classes
    <= 15, 15-30, > 30 km. Q2's seed and draws; the offsets are point values (no offset uncertainty)."""
    edges, labs = [-1, 15, 30, 1e9], ["<=15", "15-30", ">30"]
    rows, offs = [], []
    for R in ("R1", "R2"):
        E = E_all.copy()
        shift = np.zeros(len(E))
        for s in C.SEGS:
            x = PA[PA.seg.eq(s)]
            xc = pd.cut(x.dist_min, edges, labels=labs)
            ec = pd.cut(E.dist_min, edges, labels=labs)
            for lab in labs:
                v = x[f"d_{R}"][xc == lab]
                o = float(np.median(v)) if len(v) >= 20 else float(np.median(x[f"d_{R}"]))
                offs.append(dict(reading=R, seg=s, dist_min_class=lab, n_pairs=len(v), off=o,
                                 n_set_E=int(((E.seg == s) & (ec == lab)).sum()),
                                 note="" if len(v) >= 20 else "fewer than 20 pairs: P_all offset of the segment"))
                shift[((E.seg == s) & (ec == lab)).values] = o
        E["depth"] = E.depth - shift
        Rr = I.run("main", E, C.SEED["q2_main"])
        for s in C.SEGS:
            cat, sub, st, near = I.category(Rr, s)
            r = dict(run="(a-strat) dist_min-class offsets", reading=R, seg=s, category=cat, sublabel=sub,
                     n_units=I.size(Rr, s)[0], n_events=I.size(Rr, s)[1])
            for k in ("HSC_800", "GDH1_800", "HSC_800_old"):
                for f in ("P_far_plus", "q2_5", "med", "q97_5"):
                    r[f"{k}:{f}"] = st[k][f]
            rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(offs)


# ------------------------------------------------------------------ Niksejel depth distribution
def niksejel_depths(NP):
    band = {"GP": (26.0, 28.5), "MFZ": (12.5, 17.5)}
    rows = []
    for s in C.SEGS:
        n = NP[NP.seg.eq(s)]
        dcls = pd.cut(n.d_obs, [-1, 15, 30, 1e9], labels=["d_OBS<=15", "d_OBS 15-30", "d_OBS>30"])
        groups = [("all", np.ones(len(n), bool))]
        groups += [(str(k), (dcls == k).values) for k in dcls.cat.categories]
        groups += [("in GK window", n.seq_gk.values), ("outside GK window", ~n.seq_gk.values)]
        groups += [(f"year {y}", n.year.eq(y).values) for y in sorted(n.year.unique())]
        lo, hi = band[s]
        for g, m in groups:
            z = n.depth.values[m]
            if not len(z):
                continue
            rows.append(dict(seg=s, subset=g, n=len(z), z_p10=C.q(z, 10), z_p50=C.q(z, 50), z_p90=C.q(z, 90),
                             band=f"{lo}-{hi} km", share_in_band=float(np.mean((z >= lo) & (z < hi))),
                             d_obs_p50=C.q(n.d_obs.values[m], 50)))
    return pd.DataFrame(rows)


def mfz_years(NP, PA, c):
    rows = []
    E = Q.select(c, ("A", "B"), 3.0)
    E = E[E.seg.eq("MFZ")]
    ey = pd.to_datetime(E.te, unit="s").dt.year
    n = NP[NP.seg.eq("MFZ")]
    p = PA[PA.seg.eq("MFZ")]
    for y in (2012, 2013, 2014, 2015):
        a = n[n.year.eq(y)]
        b = p[p.year.eq(y)]
        e = E[ey.eq(y).values]
        rows.append(dict(year=y, n_niksejel=len(a), niksejel_D90_R1=C.q(a.depth, 90), niksejel_z_p50=C.q(a.depth, 50),
                         niksejel_d_obs_p50=C.q(a.d_obs, 50), niksejel_share_d_obs_le15=float((a.d_obs <= 15).mean())
                         if len(a) else np.nan, n_pairs=len(b), off_R1_median=C.q(b.d_R1, 50),
                         n_set_E=len(e), ours_D90_set_E=C.q(e.depth, 90), ours_dist_min_p50=C.q(e.dist_min, 50)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ mainshocks: windows and centroid depths
def mainshocks(PA, c):
    ms = C.mainshocks()
    L, T = C.gk_window(ms.mag.values)
    Lu, Tu = C.uh_window(ms.mag.values)
    MT = pd.read_csv(C.EXT / "ngeo_comcat_mt_gorda/mt_products.csv")
    nz = C.niksejel()
    rows = []
    for i, r in ms.iterrows():
        prods = MT[MT.event_id.eq(r.id)]
        cents = "; ".join(f"{str(q.product_source).upper()} {q.method} {q.derived_depth:g} km"
                          for q in prods.drop_duplicates(["product_source", "method", "derived_depth"]).itertuples()
                          if np.isfinite(q.derived_depth))
        m = C.match(np.array([r.te]), np.array([r.lat]), np.array([r.lon]), c.te.values, c.lat.values, c.lon.values)
        zo = float(c.depth.iloc[int(m.ib.iloc[0])]) if len(m) else np.nan
        to = str(c.tier.iloc[int(m.ib.iloc[0])]) if len(m) else ""
        mn = C.match(np.array([r.te]), np.array([r.lat]), np.array([r.lon]), nz.te.values, nz.lat.values,
                     nz.lon.values)
        zn = float(nz.depth.iloc[int(mn.ib.iloc[0])]) if len(mn) else np.nan
        rows.append(dict(id=r.id, time=r.time, mag=r.mag, magType=r.magType, seg=r.seg, lat=r.lat, lon=r.lon,
                         gk_radius_km=float(L[i]), gk_days=float(T[i]), uh_radius_km=float(Lu[i]), uh_days=float(Tu[i]),
                         comcat_centroids=cents, v61_depth_bsl=zo, v61_tier=to, niksejel_depth=zn))
    return pd.DataFrame(rows)


def region_check(c):
    """Data verifier's note: the v6.1 'region' column (from the table) against the a2_parse_hyp boxes at the current
    epicentre, and the v2 segments recomputed with the box regions (GP and MFZ moves)."""
    rb = C.region(c.lat.values, c.lon.values)
    diff = rb != c.region.values
    seg2 = C.segments_epicentre(c.lon.values, c.lat.values)[0]
    # segments_epicentre() passes depth NaN, so only the depth-independent segments (GP, MFZ, GR, MTJ, BL) are
    # comparable; count GP / MFZ membership changes only
    moved = seg2 != c.seg.values
    gm = np.isin(c.seg.values, C.SEGS) | np.isin(seg2, C.SEGS)
    rows = [dict(item="v6.1 events (located, with segments)", n=len(c)),
            dict(item="region column differs from the boxes at the epicentre", n=int(diff.sum())),
            dict(item="GP or MFZ membership changes when regions are recomputed", n=int((moved & gm).sum()))]
    for s in C.SEGS:
        for t in sorted(set(seg2[moved & (c.seg.values == s)])):
            rows.append(dict(item=f"{s} -> {t}", n=int((moved & (c.seg.values == s) & (seg2 == t)).sum())))
        rows.append(dict(item=f"into {s} from other segments", n=int((moved & (seg2 == s)).sum())))
    return pd.DataFrame(rows)


def main():
    c, E_all, PA, NP, meta = load()
    out = {}
    out["post_region_check.csv"] = region_check(c)
    print(out["post_region_check.csv"].to_string())
    c19 = control19(PA, c, E_all)
    c20 = control20(PA, c)
    pd.concat([c19, c20], ignore_index=True).to_csv(C.OUT / "controls_19_20.csv", index=False, float_format="%.4g")
    out["post_offset_subsets.csv"] = offset_subsets(PA, meta)
    out["post_niksejel_depths.csv"] = niksejel_depths(NP)
    out["post_mfz_years.csv"] = mfz_years(NP, PA, c)
    out["post_mainshocks.csv"] = mainshocks(PA, c)
    A, Ao = a_strat(E_all, PA)
    out["post_a_strat.csv"] = A
    out["post_a_strat_offsets.csv"] = Ao
    out["post_units.csv"] = units(c, E_all, PA, NP)
    for k, v in out.items():
        v.to_csv(C.OUT / k, index=False, float_format="%.4g")
        print(k, len(v))
    print(c19.to_string())
    print(c20.round(2).to_string())
    print(A.round(2).to_string())
    print(Ao.round(2).to_string())


if __name__ == "__main__":
    main()
