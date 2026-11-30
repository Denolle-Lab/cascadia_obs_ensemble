#!/usr/bin/env python3
"""Gate test "Gorda depths": matching, false-match null, spikes, paired offsets and the Blanco calibration
(RULES sections 6, 7, 8, 11). Run after ngeo_gorda_checks.py has passed.

Writes (git) false_match.csv, spikes.csv, pairs_summary.csv, offsets.csv, calibration_blanco.csv; (big) pairs_*.parquet,
npop.parquet, offset_draws_K<K>.npz, cal_pairs.parquet.

  python ngeo_gorda_pairs.py [K]        (K = 1000 registered; 10000 for a precision rerun)
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import ngeo_gorda_common as C

Q = C.Q
P = C.P


def readings(depth_ind, srf):
    """R1: as given (bsl); R2: depth - surface_km (bsf read)."""
    return {"R1": np.asarray(depth_ind, float), "R2": np.asarray(depth_ind, float) - np.asarray(srf, float)}


def build_pairs(c, n, st, ms, tol, combined=False, shift=0.0):
    m = C.match(c.te.values, c.lat.values, c.lon.values, n.te.values + shift, n.lat.values, n.lon.values,
                tol[0], tol[1], combined=combined)
    a = c.iloc[m.ia.values].reset_index(drop=True)
    b = n.iloc[m.ib.values].reset_index(drop=True)
    p = pd.DataFrame({"ID": a.ID.values, "seg": a.seg.values, "tier": a.tier.values, "M": a.M.values,
                      "dist_min": a.dist_min.values, "z_ours": a.depth.values, "sig_z": a.sig_z.values,
                      "srf_ours": a.surface_km.values, "lat": a.lat.values, "lon": a.lon.values, "te": a.te.values,
                      "is_eq": a.is_eq.values, "review_P1": a.review_P1.values,
                      "nid": b.nid.values, "nrow": m.ib.values, "z_n": b.depth.values, "lat_n": b.lat.values,
                      "lon_n": b.lon.values, "te_n": b.te.values, "mag_n": b.mag.values,
                      "dt": m.dt.values, "dx": m.dx.values, "n_cand": m.n_cand_a.values})
    p["P_all"] = p.is_eq & ~p.review_P1 & (p.te >= C.W0s) & (p.te < C.W1s + 86400)
    return p


def sets_flags(p, c):
    abc = set(Q.select(c, ("A", "B", "C"), None).ID)
    E = set(Q.select(c, ("A", "B"), 3.0).ID)
    p["in_abc"] = p.ID.isin(abc)
    p["in_E"] = p.ID.isin(E)
    return p


def add_geometry(p, st, ms):
    p["d_obs_n"] = C.nearest_station(p.te_n.values, p.lat_n.values, p.lon_n.values, st, True)
    p["d_sta_n"] = C.nearest_station(p.te_n.values, p.lat_n.values, p.lon_n.values, st, False)
    p["srf_n"] = C.surface_km(p.lon_n.values, p.lat_n.values)
    p["seq_gk"] = C.in_sequence(p.te.values, p.lat.values, p.lon.values, ms, "gk")
    p["seq_uh"] = C.in_sequence(p.te.values, p.lat.values, p.lon.values, ms, "uh")
    p["day"] = C.utc_day(p.te.values)
    p["cell"] = C.cell_id(p.lon.values, p.lat.values, p.te.values)
    p["cell0"] = C.cell_only(p.lon.values, p.lat.values)
    p["year"] = pd.to_datetime(p.te, unit="s").dt.year
    for R, z in readings(p.z_n.values, p.srf_ours.values).items():
        p[f"zn_{R}"] = z
        p[f"d_{R}"] = p.z_ours.values - z
    return p


def offset_stats(p, K, tag, stat="median"):
    """Point, spread, counts and the two block bootstraps (RULES 8); returns row dicts and the chosen draws."""
    rows, draws = [], {}
    if stat == "median":
        f_point = lambda x: np.median(x, axis=0)                   # noqa: E731
    else:                                                          # tail offset q90(ours) - q90(N)
        f_point = None
    n = len(p)
    nd, nc = p.day.nunique() if n else 0, p.cell0.nunique() if n else 0
    ok_min = (n >= 20) and (nd >= 5) and (nc >= 3)
    for R in ("R1", "R2"):
        r = dict(set=tag, reading=R, n=n, n_days=nd, n_cells=nc, meets_min=ok_min, stat=stat)
        if n == 0:
            rows.append(r)
            continue
        if stat == "median":
            v = p[f"d_{R}"].values
            r.update(off=float(np.median(v)), p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)),
                     mean=float(np.mean(v)))
        else:
            r.update(off=float(np.percentile(p.z_ours, 90) - np.percentile(p[f"zn_{R}"], 90)))
        rows.append(r)
    if n == 0:
        return rows, None
    if stat == "median":
        V = np.c_[p.d_R1.values, p.d_R2.values]
        bd = C.block_boot(V, p.day.values, K, C.SEED["off_day"])
        bc = C.block_boot(V, p.cell.values, K, C.SEED["off_cell"])
    else:
        V = np.c_[p.z_ours.values, p.zn_R1.values, p.zn_R2.values]
        fq = lambda x, axis=0: np.r_[np.percentile(x[:, 0], 90) - np.percentile(x[:, 1], 90),   # noqa: E731
                                     np.percentile(x[:, 0], 90) - np.percentile(x[:, 2], 90)]
        bd = C.block_boot(V, p.day.values, K, C.SEED["off_day"], stat=fq)
        bc = C.block_boot(V, p.cell.values, K, C.SEED["off_cell"], stat=fq)
    for j, R in enumerate(("R1", "R2")):
        r = rows[j]
        dlo, dhi = np.percentile(bd[:, j], [2.5, 97.5])
        clo, chi = np.percentile(bc[:, j], [2.5, 97.5])
        r.update(day_lo95=dlo, day_hi95=dhi, cell_lo95=clo, cell_hi95=chi)
        use_cell = (chi - clo) > (dhi - dlo)
        r["boot_used"] = "cell x deployment year" if use_cell else "UTC day"
        r["lo95"], r["hi95"] = (clo, chi) if use_cell else (dlo, dhi)
        draws[R] = (bc if use_cell else bd)[:, j]
    return rows, draws


def main(K=C.K):
    C.BIG.mkdir(parents=True, exist_ok=True)
    c, meta = C.ours()
    n = C.niksejel()
    st = C.stations()
    ms = C.mainshocks()
    log = []

    # ---------------- spikes (RULES 7.2): whole catalog and the GP+MFZ subset in W (own epicentre)
    n["seg"], n["d_otf"], n["region"] = C.segments_epicentre(n.lon.values, n.lat.values)
    inW = (n.te >= C.W0s) & (n.te < C.W1s + 86400)
    res = 0.1
    s_all = C.spike_values(n.depth.values, int(np.ceil(0.005 * len(n))), res).assign(rule="whole catalog")
    sub = n[inW & n.seg.isin(C.SEGS)]
    s_sub = C.spike_values(sub.depth.values, int(np.ceil(0.005 * len(sub))), res).assign(
        rule=f"GP+MFZ subset in W (n {len(sub)})")
    spikes = pd.concat([s_all, s_sub], ignore_index=True)
    spk = spikes.drop_duplicates("value_km")
    spikes.to_csv(C.OUT / "spikes.csv", index=False)
    n["spike"] = C.is_spike(n.depth.values, spk, res)
    log.append(dict(item="Niksejel depth resolution km", value=C.resolution(n.depth.values)))
    log.append(dict(item="spike values (union)", value=json.dumps(sorted(spk.value_km.tolist()))))
    log.append(dict(item="Niksejel events at spike values (all / GP+MFZ in W)",
                    value=f"{int(n.spike.sum())} / {int(n.spike[inW & n.seg.isin(C.SEGS)].sum())}"))

    # ---------------- matching and the false-match null (RULES 6.1, 6.4)
    def pairs_at(tol, combined=False, shift=0.0):
        return build_pairs(c, n, st, ms, tol, combined, shift)

    p5 = pairs_at(C.TOL)
    fm_rows = []
    tol_used = {}
    for tol in (C.TOL, C.TOL_SWITCH):
        pr = p5 if tol == C.TOL else pairs_at(tol)
        real = pr[pr.P_all & pr.seg.isin(C.SEGS)].seg.value_counts()
        sh = []
        for s_ in (60.0, 3600.0, 86400.0):
            ps = pairs_at(tol, shift=s_)
            sh.append(ps[ps.P_all & ps.seg.isin(C.SEGS)].seg.value_counts())
        for sgm in C.SEGS:
            fake = [float(x.get(sgm, 0)) for x in sh]
            rate = np.mean(fake) / real.get(sgm, np.nan)
            fm_rows.append(dict(tol_s=tol[0], tol_km=tol[1], seg=sgm, n_real=int(real.get(sgm, 0)),
                                n_shift60=fake[0], n_shift3600=fake[1], n_shift86400=fake[2], rate=rate))
    FM = pd.DataFrame(fm_rows)
    for sgm in C.SEGS:
        r5 = FM[(FM.tol_s == C.TOL[0]) & (FM.seg == sgm)].rate.iloc[0]
        r3 = FM[(FM.tol_s == C.TOL_SWITCH[0]) & (FM.seg == sgm)].rate.iloc[0]
        if r5 <= 0.05:
            tol_used[sgm] = dict(tol=C.TOL, rate=r5, label="", underpowered=False)
        else:
            tol_used[sgm] = dict(tol=C.TOL_SWITCH, rate=r3,
                                 label=(f"false-match rate {r3:.3f} at 3 s/20 km" if r3 > 0.05 else ""),
                                 underpowered=bool(r3 > 0.10))
    FM["used"] = [tol_used[r.seg]["tol"] == (r.tol_s, r.tol_km) for r in FM.itertuples()]
    FM.to_csv(C.OUT / "false_match.csv", index=False, float_format="%.4g")

    # ---------------- primary pair table per segment (with the switch), spikes, sets, geometry
    p3 = pairs_at(C.TOL_SWITCH)
    parts = []
    for sgm in C.SEGS:
        pp = p5 if tol_used[sgm]["tol"] == C.TOL else p3
        parts.append(pp[pp.P_all & pp.seg.eq(sgm)])
    PA = pd.concat(parts, ignore_index=True)
    PA["spike"] = n.spike.values[PA.nrow.values]
    PA = add_geometry(sets_flags(PA, c), st, ms)
    PA.to_parquet(C.BIG / "pairs_primary.parquet")
    # sensitivity pair tables (RULES 6.5): 3/20, 8/40, combined cost (5/25); ambiguous removed is a filter
    for tag, tol, comb in (("tol3_20", C.TOL_SWITCH, False), ("tol8_40", (8.0, 40.0), False),
                           ("combined", C.TOL, True)):
        pp = pairs_at(tol, comb)
        pp = pp[pp.P_all & pp.seg.isin(C.SEGS)].reset_index(drop=True)
        pp["spike"] = n.spike.values[pp.nrow.values]
        add_geometry(sets_flags(pp, c), st, ms).to_parquet(C.BIG / f"pairs_{tag}.parquet")

    # ---------------- independent population (c-pop) in W by own epicentre
    NP = n[inW & n.seg.isin(C.SEGS)].copy()
    NP["d_obs"] = C.nearest_station(NP.te.values, NP.lat.values, NP.lon.values, st, True)
    NP["d_sta"] = C.nearest_station(NP.te.values, NP.lat.values, NP.lon.values, st, False)
    NP["srf"] = C.surface_km(NP.lon.values, NP.lat.values)
    NP["seq_gk"] = C.in_sequence(NP.te.values, NP.lat.values, NP.lon.values, ms, "gk")
    NP["seq_uh"] = C.in_sequence(NP.te.values, NP.lat.values, NP.lon.values, ms, "uh")
    NP["day"] = C.utc_day(NP.te.values)
    NP["year"] = pd.to_datetime(NP.te, unit="s").dt.year
    NP.to_parquet(C.BIG / "npop.parquet")

    # ---------------- summary counts
    srows = []
    for sgm in C.SEGS:
        x = PA[PA.seg.eq(sgm)]
        for lab, m_ in (("P_all", np.ones(len(x), bool)), ("P_abc", x.in_abc.values), ("P_E", x.in_E.values)):
            y = x[m_]
            srows.append(dict(seg=sgm, set=lab, tol=str(tol_used[sgm]["tol"]), n_before_spikes=len(y),
                              n_spike=int(y.spike.sum()), n=int((~y.spike).sum()),
                              n_days=int(y[~y.spike].day.nunique()), n_cells=int(y[~y.spike].cell0.nunique()),
                              n_ambiguous=int((y[~y.spike].n_cand >= 2).sum()),
                              n_seq_gk=int(y[~y.spike].seq_gk.sum()),
                              n_d_obs_le15=int((y[~y.spike].d_obs_n <= 15).sum()),
                              dt_signed_median_s=float(np.median(y[~y.spike].dt)) if len(y) else np.nan))
        z = NP[NP.seg.eq(sgm)]
        srows.append(dict(seg=sgm, set="Niksejel population (c-pop)", tol="", n_before_spikes=len(z),
                          n_spike=int(z.spike.sum()), n=int((~z.spike).sum()), n_days=int(z[~z.spike].day.nunique()),
                          n_seq_gk=int(z[~z.spike].seq_gk.sum()), n_d_obs_le15=int((z[~z.spike].d_obs <= 15).sum())))
    pd.DataFrame(srows).to_csv(C.OUT / "pairs_summary.csv", index=False, float_format="%.4g")

    # ---------------- offsets (RULES 8)
    orows, odraws = [], {}
    P0 = PA[~PA.spike]

    def add(tag, sgm, x, stat="median", keep=False):
        rows, dr = offset_stats(x, K, tag, stat)
        for r in rows:
            r["seg"] = sgm
        orows.extend(rows)
        if keep and dr is not None:
            for R, v in dr.items():
                odraws[f"{sgm}|{tag}|{R}"] = v
        return rows
    primary = {}
    for sgm in C.SEGS:
        x = P0[P0.seg.eq(sgm)]
        rE = add("P_E", sgm, x[x.in_E], keep=True)
        rA = add("P_abc", sgm, x[x.in_abc], keep=True)
        add("P_all", sgm, x)
        src = "P_E" if rE[0]["meets_min"] else ("P_abc" if rA[0]["meets_min"] else None)
        primary[sgm] = src
        if src:
            xs = x[x.in_E] if src == "P_E" else x[x.in_abc]
            add(f"{src}|tail_q90", sgm, xs, stat="tail", keep=True)
            add(f"{src}|tierA", sgm, xs[xs.tier.eq("A")], keep=True)
            add(f"{src}|seq_free_gk", sgm, xs[~xs.seq_gk], keep=True)
            add(f"{src}|unambiguous", sgm, xs[xs.n_cand < 2], keep=True)
            add(f"{src}|spikes_kept", sgm, PA[PA.seg.eq(sgm) & (PA.in_E if src == "P_E" else PA.in_abc)], keep=True)
            for tg in ("tol3_20", "tol8_40", "combined"):
                pp = pd.read_parquet(C.BIG / f"pairs_{tg}.parquet")
                pp = pp[pp.seg.eq(sgm) & ~pp.spike & (pp.in_E if src == "P_E" else pp.in_abc)]
                add(f"{src}|{tg}", sgm, pp, keep=True)
            # (a-cal) offsets are formed in ngeo_gorda_runs.py from these pairs and beta (same draws machinery)
        for t in ("A", "B", "C"):
            add(f"P_all|tier{t}", sgm, x[x.tier.eq(t)])
        for lo, hi in ((0, 10), (10, 15), (15, 30), (30, 1e9)):
            add(f"P_all|dist_min {lo}-{hi:g}", sgm, x[(x.dist_min >= lo) & (x.dist_min < hi)])
            add(f"P_all|d_obs_n {lo}-{hi:g}", sgm, x[(x.d_obs_n >= lo) & (x.d_obs_n < hi)])
        for lo, hi in ((-9, 1.5), (1.5, 2.5), (2.5, 9)):
            add(f"P_all|M {lo}-{hi}", sgm, x[(x.M >= lo) & (x.M < hi)])
        for y in sorted(x.year.unique()):
            add(f"P_all|year {y}", sgm, x[x.year.eq(y)])
        q3n = x.zn_R1 >= np.percentile(x.zn_R1, 75) if len(x) else []
        q3o = x.z_ours >= np.percentile(x.z_ours, 75) if len(x) else []
        add("P_all|top quartile independent depth", sgm, x[q3n])
        add("P_all|top quartile our depth", sgm, x[q3o])
    O = pd.DataFrame(orows)
    O["primary"] = [(r.set == primary.get(r.seg)) for r in O.itertuples()]
    O.to_csv(C.OUT / "offsets.csv" if K == C.K else C.BIG / f"offsets_K{K}.csv", index=False, float_format="%.4g")
    np.savez_compressed(C.BIG / f"offset_draws_K{K}.npz", **{k.replace("|", "__"): v for k, v in odraws.items()})
    (C.BIG / ("offset_meta.json" if K == C.K else f"offset_meta_K{K}.json")).write_text(json.dumps(dict(primary=primary, tol_used={k: dict(v, tol=list(v["tol"]))
                                                                                       for k, v in tol_used.items()},
                                                            K=K, log=log), indent=1, default=str))

    if K == C.K:
        calibration(c, n, st, spk, res)
    print(pd.DataFrame(srows).to_string())
    print(O[O.primary].to_string())


def calibration(c, n, st, spk, res):
    """RULES 11: Niksejel vs Lange (abs; rel, Zhou reported), by d_OBS class; three-way medians."""
    L = C.lange("ABSOLUTE")
    Lr = C.lange("RELATIVE")
    Z = C.zhou()
    rows = []
    lres = C.resolution(L.depth.values)
    lsp = C.spike_values(L.depth.values, int(np.ceil(0.005 * len(L))), lres)
    L["spike"] = C.is_spike(L.depth.values, lsp, lres) if len(lsp) else False
    rows.append(dict(ref="Lange abs", item="depth resolution km / spike values",
                     value=f"{lres} / {sorted(lsp.value_km.tolist())}"))
    nb = n[(n.te >= L.te.min() - 60) & (n.te <= L.te.max() + 60)].copy()
    out = []
    for ref, R_ in (("Lange abs", L), ("Lange rel", Lr), ("Zhou 2024", Z)):
        m = C.match(nb.te.values, nb.lat.values, nb.lon.values, R_.te.values, R_.lat.values, R_.lon.values,
                    *C.TOL)
        a = nb.iloc[m.ia.values].reset_index(drop=True)
        b = R_.iloc[m.ib.values].reset_index(drop=True)
        t = pd.DataFrame({"ref": ref, "te": a.te.values, "lat_n": a.lat.values, "lon_n": a.lon.values,
                          "z_n": a.depth.values, "spike_n": a.spike.values, "z_l": b.depth.values,
                          "lat_l": b.lat.values, "lon_l": b.lon.values,
                          "spike_l": b.spike.values if "spike" in b else False, "dt": m.dt.values, "dx": m.dx.values})
        t["srf_n"] = C.surface_km(t.lon_n.values, t.lat_n.values)
        t["srf_l"] = C.surface_km(t.lon_l.values, t.lat_l.values)
        t["d_obs_n"] = C.nearest_station(t.te.values, t.lat_n.values, t.lon_n.values, st, True)
        t["day"] = C.utc_day(t.te.values)
        t["cell"] = C.cell_id(t.lon_n.values, t.lat_n.values, t.te.values)
        t["cell0"] = C.cell_only(t.lon_n.values, t.lat_n.values)
        out.append(t)
    T = pd.concat(out, ignore_index=True)
    T.to_parquet(C.BIG / "cal_pairs.parquet")
    for ref, t in T.groupby("ref", sort=False):
        t = t[~t.spike_n & ~t.spike_l.astype(bool)]
        cls = {"all": np.ones(len(t), bool), "d_obs<=15": (t.d_obs_n <= 15).values,
               "d_obs 15-30": ((t.d_obs_n > 15) & (t.d_obs_n <= 30)).values, "d_obs>30": (t.d_obs_n > 30).values}
        import q2_analysis as q2a
        for a_, b_, nm in q2a.BL_SEGS:
            cls[f"lon {nm}"] = ((t.lon_n >= a_) & (t.lon_n < b_)).values
        for cl, mk in cls.items():
            x = t[mk]
            for Rn, zn in (("R1", x.z_n.values), ("R2", x.z_n.values - x.srf_n.values)):
                for Rl, zl in (("bsl", x.z_l.values), ("bsf", x.z_l.values - x.srf_l.values)):
                    d = zn - zl
                    r = dict(ref=ref, item="beta = median(N - ref)", cls=cl, reading_N=Rn, reading_ref=Rl, n=len(x),
                             n_days=int(x.day.nunique()), n_cells=int(x.cell0.nunique()))
                    if len(x):
                        r.update(value=float(np.median(d)), p10=float(np.percentile(d, 10)),
                                 p90=float(np.percentile(d, 90)))
                        bd = C.block_boot(d, x.day.values, C.K, C.SEED["cal"])[:, 0]
                        bc = C.block_boot(d, x.cell.values, C.K, C.SEED["cal"])[:, 0]
                        dl, dh = np.percentile(bd, [2.5, 97.5])
                        cl_, ch = np.percentile(bc, [2.5, 97.5])
                        use_cell = (ch - cl_) > (dh - dl)
                        r.update(lo95=cl_ if use_cell else dl, hi95=ch if use_cell else dh,
                                 boot_used="cell x deployment year" if use_cell else "UTC day")
                    rows.append(r)
    # three-way on events matched in all three (ours-N primary pairs, ours-Lange abs, N-Lange abs)
    PA_bl = C.match(c.te.values, c.lat.values, c.lon.values, n.te.values, n.lat.values, n.lon.values, *C.TOL)
    oL = C.match(c.te.values, c.lat.values, c.lon.values, L.te.values, L.lat.values, L.lon.values, *C.TOL)
    nL = C.match(n.te.values, n.lat.values, n.lon.values, L.te.values, L.lat.values, L.lon.values, *C.TOL)
    on = dict(zip(PA_bl.ia, PA_bl.ib))
    ol = dict(zip(oL.ia, oL.ib))
    nl = dict(zip(nL.ia, nL.ib))
    trip = [(i, on[i], ol[i]) for i in on if i in ol and nl.get(on[i]) == ol[i]]
    if trip:
        tr = np.array(trip)
        zo, zn_, zl = c.depth.values[tr[:, 0]], n.depth.values[tr[:, 1]], L.depth.values[tr[:, 2]]
        ok = ~n.spike.values[tr[:, 1]] & ~L.spike.values[tr[:, 2]] & (c.seg.values[tr[:, 0]] == "BL")
        mo_n, mn_l, mo_l = np.median(zo[ok] - zn_[ok]), np.median(zn_[ok] - zl[ok]), np.median(zo[ok] - zl[ok])
        rows.append(dict(ref="three-way (ours, N, Lange abs), segment BL, R1/bsl", item="medians", cls="all",
                         n=int(ok.sum()), value=float(mo_l - mo_n - mn_l),
                         note=f"median(ours-N) {mo_n:.2f}, median(N-L) {mn_l:.2f}, median(ours-L) {mo_l:.2f} km; "
                              "value = median(ours-L) - median(ours-N) - median(N-L)"))
    pd.DataFrame(rows).to_csv(C.OUT / "calibration_blanco.csv", index=False, float_format="%.4g")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else C.K)
