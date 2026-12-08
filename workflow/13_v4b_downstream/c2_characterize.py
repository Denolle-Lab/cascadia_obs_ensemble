"""Characterization stage, step 2: per-segment and per-region tables of v4B (main run and controls) beside v6.1.

Study 20261207-v4b-downstream (plan EL-030, PI exception EL-028; rules in characterize/method_card.md section 6,
written before any v4B statistic). Label: exploratory (v4B), not gated. v4B is PRIVATE: every output goes to
characterize/ on /wd1. No v4B number in this file.

Runs (clustering folders written by workflow/06_analysis/v51_clusters_zbz.py with the v6.1 parameters):
  v61         v6.1 reference (/wd1/mdenolle_data/catalog_v6/v6.1_analysis/clusters, untouched)
  v61_shared  v6.1 on its rows whose raw_ID is in v4B (shared detections)
  main        v4B, every row (flagged rows excluded by the code's loader, kept in the table)
  ctl_noimp, ctl_noimp_union, ctl_nonew   the PI controls (EL-028)

Writes characterize/compare/ and characterize/checks/ (see the README for the list).
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "06_analysis"))
import v4_clusters_zbz as V4  # noqa: E402
import v4_mc_maps as MM  # noqa: E402

STUDY = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream")
C = STUDY / "characterize"
CMP, CHK = C / "compare", C / "checks"
V61DIR = Path("/wd1/mdenolle_data/catalog_v6/v6.1_analysis/clusters")
V61CSV = Path("/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv")
MC61 = Path("/wd1/mdenolle_data/magnitude_converged/mc_maps_v61")
SEGS = ["BL", "GR", "GP", "MFZ", "MTJ", "GS", "AX", "JR", "EXP", "MSH"]
LABEL = "exploratory (v4B), not gated"
RUNS = {
    "v61": dict(dir=V61DIR, tag="v61", cat=V61CSV, kind="v61", scale="v6.1 M (Route A ML; Mw >= 4.5)"),
    "v61_shared": dict(dir=C / "zbz/v61_shared", tag="v61", cat=C / "inputs/v61_bundle_shared.csv", kind="v61",
                       scale="v6.1 M (Route A ML; Mw >= 4.5)"),
    "main": dict(dir=C / "zbz/main", tag="v4B", cat=C / "inputs/v4B_bundle_main.csv", kind="v4B",
                 scale="v4B M (GENIE, scale not documented)"),
    "ctl_noimp": dict(dir=C / "zbz/ctl_noimp", tag="v4B", cat=C / "inputs/v4B_bundle_ctl_noimp.csv", kind="v4B",
                      scale="v4B M (GENIE, scale not documented)"),
    "ctl_noimp_union": dict(dir=C / "zbz/ctl_noimp_union", tag="v4B", cat=C / "inputs/v4B_bundle_ctl_noimp_union.csv",
                            kind="v4B", scale="v4B M (GENIE, scale not documented)"),
    "ctl_nonew": dict(dir=C / "zbz/ctl_nonew", tag="v4B", cat=C / "inputs/v4B_bundle_ctl_nonew.csv", kind="v4B",
                      scale="v4B M (GENIE, scale not documented)"),
}
NB = 2000
SEED = 20261207


def tobool(s):
    return s.astype(str).str.strip().str.lower().eq("true")


def load_run(key: str):
    """Catalog rows (with seg, flags, event-set columns) joined with the run's clustering table, and its families."""
    R = RUNS[key]
    if R["kind"] == "v61":
        c = pd.read_csv(R["cat"], usecols=["ID", "raw_ID", "time", "lat", "lon", "loc_source", "tier", "event_flag",
                                           "review_problems", "M", "surface_km"], low_memory=False)
        c = c[c.loc_source.ne("none")].copy()
        sg = pd.read_csv(C / "inputs/v61_segments.csv").set_index("ID")
        c["seg"] = c.ID.map(sg.seg)
        c["is_eq"] = c.event_flag.isna()
        c["P1"] = c.review_problems.fillna("").str.contains("P1")
        c["quality"] = c.tier.isin(["A", "B", "C"])           # Q1 event set: tier A-C
        c["offshore"] = c.surface_km < 0
        c["shared"] = True
    else:
        c = pd.read_csv(R["cat"], usecols=["ID", "raw_ID", "time", "lat", "lon", "event_flag", "M", "seg", "offshore",
                                           "v61_P1", "n_P", "n_S", "source", "tier"], low_memory=False)
        c["is_eq"] = c.event_flag.fillna("").eq("")
        c["P1"] = c.v61_P1.astype(bool)
        c["quality"] = (c.n_P + c.n_S) >= 6                    # A3 E0 quality rule (from the v6.1 tier-D definition)
        c["offshore"] = tobool(c.offshore)
        c["shared"] = c.source.eq("shared")
    c["t"] = pd.to_datetime(c.time, utc=True, format="ISO8601")
    c["year"] = c.t.dt.year
    z = pd.read_csv(Path(R["dir"]) / f"events_zbz_{R['tag']}.csv.gz",
                    usecols=["event_id", "region", "in_analysis", "M", "parent_id", "linked", "family_id",
                             "family_type", "role", "cls", "excluded"], low_memory=False)
    z = z.rename(columns={"event_id": "ID", "region": "box", "M": "M_zbz"})
    z["in_analysis"] = tobool(z.in_analysis)
    z["linked"] = tobool(z.linked)
    e = c.merge(z, on="ID", how="left", validate="1:1")
    e["in_analysis"] = e.in_analysis.fillna(False).astype(bool)
    e["event_set"] = e.is_eq & e.quality & ~e.P1 & e.in_analysis
    f = pd.read_csv(Path(R["dir"]) / f"families_zbz_{R['tag']}.csv", low_memory=False)
    seg_of = e.set_index("ID").seg
    f["seg"] = f.mainshock_id.map(seg_of)
    off = e.set_index("ID").offshore
    f["offshore_main"] = f.mainshock_id.map(off)
    return e, f


# ------------------------------------------------------------------ checks (C7 self-pairs, EXP-039 flags)
def checks_run(key, e, f):
    out = {}
    lk = e[e.linked & (e.parent_id >= 0)]
    out["n_linked"] = int(len(lk))
    out["n_self_pairs_linked"] = int((lk.parent_id == lk.ID).sum())
    nn = e[e.parent_id.fillna(-1) >= 0]
    out["n_self_pairs_any_parent"] = int((nn.parent_id == nn.ID).sum())
    fl = e[~e.is_eq]
    out["n_flagged"] = int(len(fl))
    out["n_flagged_in_analysis"] = int(fl.in_analysis.sum())
    out["n_flagged_in_family"] = int((fl.family_id.fillna(-1) > 0).sum())
    out["n_flagged_not_role_excluded"] = int(fl.role.ne("excluded").sum())
    out["n_flagged_as_parent"] = int(e.parent_id.isin(fl.ID).sum())
    out["pass_self_pairs"] = out["n_self_pairs_any_parent"] == 0
    out["pass_flags_out"] = (out["n_flagged_in_analysis"] + out["n_flagged_in_family"] + out["n_flagged_as_parent"]
                             + out["n_flagged_not_role_excluded"]) == 0
    return out


def gmm_em(x, iters):
    """The EM of v4_clusters_zbz.gmm1d run to `iters`; returns threshold, Ashman D, KDE-valley-interior flag,
    iterations and a converged flag (same KDE as gmm1d)."""
    from scipy.stats import gaussian_kde
    x = x[np.isfinite(x)]
    mu = np.quantile(x, [0.2, 0.8]).astype(float)
    sd = np.array([x.std() / 2] * 2)
    w = np.array([0.5, 0.5])
    it, ok = iters, False
    for k in range(iters):
        p = w / (sd * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2)
        g = p / p.sum(1, keepdims=True)
        nk = g.sum(0)
        w2, mu2 = nk / len(x), (g * x[:, None]).sum(0) / nk
        sd2 = np.sqrt((g * (x[:, None] - mu2) ** 2).sum(0) / nk)
        done = np.allclose(mu2, mu, atol=1e-6) and np.allclose(sd2, sd, atol=1e-6)
        w, mu, sd = w2, mu2, sd2
        if done:
            it, ok = k + 1, True
            break
    o = np.argsort(mu)
    w, mu, sd = w[o], mu[o], sd[o]
    grid = np.linspace(mu[0], mu[1], 2001)
    f = [w[j] / sd[j] * np.exp(-0.5 * ((grid - mu[j]) / sd[j]) ** 2) for j in (0, 1)]
    thr = float(grid[np.argmin(np.abs(f[0] - f[1]))])
    D = float(np.sqrt(2) * abs(mu[1] - mu[0]) / np.sqrt(sd[0] ** 2 + sd[1] ** 2))
    kde = gaussian_kde(x if len(x) < 20000 else np.random.default_rng(1).choice(x, 20000, replace=False))
    valley = float(grid[np.argmin(kde(grid))])
    interior = abs(valley - mu[0]) > 1e-6 and abs(valley - mu[1]) > 1e-6
    return thr, D, interior, it, ok


def gmm_convergence(x, iters=500):
    """The EM of v4_clusters_zbz.gmm1d with the iteration count and a converged flag (the code returns none)."""
    x = x[np.isfinite(x)]
    mu = np.quantile(x, [0.2, 0.8]).astype(float)
    sd = np.array([x.std() / 2] * 2)
    w = np.array([0.5, 0.5])
    for it in range(iters):
        p = w / (sd * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2)
        g = p / p.sum(1, keepdims=True)
        nk = g.sum(0)
        w2, mu2 = nk / len(x), (g * x[:, None]).sum(0) / nk
        sd2 = np.sqrt((g * (x[:, None] - mu2) ** 2).sum(0) / nk)
        if np.allclose(mu2, mu, atol=1e-6) and np.allclose(sd2, sd, atol=1e-6):
            return it + 1, True
        w, mu, sd = w2, mu2, sd2
    return iters, False


# ------------------------------------------------------------------ Mc and b per unit
def mc_rule(m, years, nmin_year=200):
    """Regional Mc of the clustering code: MAXC + 0.2 per year (years with >= 200 events), largest yearly value."""
    mcy = {}
    for y in np.unique(years):
        k = years == y
        if k.sum() >= nmin_year:
            v = V4.mc_maxc(m[k])
            if np.isfinite(v):
                mcy[y] = v
    return (max(mcy.values()) if mcy else V4.mc_maxc(m)), len(mcy)


def mc_methods(m, seed):
    m = m[np.isfinite(m)]
    if len(m) < 100:
        return {}
    ib = np.clip(np.round((m - MM.MLO) / MM.DM).astype(int), 0, len(MM.MBINS) - 1)
    r = MM.mc_with_bootstrap(ib, 200, seed)
    return {k: r[k] for k in ("mc_maxc", "mc_mbs", "mc_gft90", "mc_gft95", "mc_best", "sigma_boot", "b", "b_sigma",
                              "n_above")}


def seg_mc_b(key, e):
    rows, prow = [], []
    E = e[e.is_eq & e.M.notna()]
    for s in SEGS:
        g = E[E.seg == s]
        m, yrs = g.M.values, g.year.values
        r = dict(run=key, seg=s, n=len(e[e.is_eq & (e.seg == s)]), n_M=len(g))
        if len(g) >= 50:
            mc, ny = mc_rule(m, yrs)
            b, db, nb = V4.b_aki(m, mc - 1e-9)
            b3, db3, nb3 = V4.b_aki(m, mc + 0.3 - 1e-9)
            r.update(Mc_rule=round(mc, 2), years_rule=ny, b_at_Mc=b, b_err_ShiBolt=db, n_above_Mc=nb,
                     b_at_Mc03=b3, b_err_Mc03=db3, n_above_Mc03=nb3)
            mm = mc_methods(m, seed=zlib.crc32(f"{key}{s}".encode()))
            r.update({f"{k}_binned": v for k, v in mm.items()})
        rows.append(r)
        for per, (y0, y1) in MM.PERIODS.items():
            gp = g[(g.year >= y0) & (g.year <= y1)]
            pr = dict(run=key, seg=s, period=per, n_M=len(gp))
            pr.update(mc_methods(gp.M.values, seed=zlib.crc32(f"{key}{s}{per}".encode())))
            prow.append(pr)
    return pd.DataFrame(rows), pd.DataFrame(prow)


# ------------------------------------------------------------------ families per unit
def boot_share(g, rng):
    fid = g.family_id.fillna(-1).values
    cls = g.cls.fillna("background").values
    unitk = np.where(fid > 0, fid, -1 - np.arange(len(g)))
    _, inv = np.unique(unitk, return_inverse=True)
    nn = np.bincount(inv).astype(float)
    sw = np.bincount(inv, weights=(cls == "swarm").astype(float))
    k = rng.integers(0, len(nn), (NB, len(nn)))
    bs = 100 * sw[k].sum(1) / nn[k].sum(1)
    return np.percentile(bs, [2.5, 97.5])


def seg_families(key, e, f):
    rng = np.random.default_rng(SEED)
    rows, eps = [], []
    for s in SEGS + ["all S1 segments"]:
        ff = f[f.seg.isin(SEGS)] if s == "all S1 segments" else f[f.seg == s]
        g = e[e.event_set & (e.seg.isin(SEGS) if s == "all S1 segments" else e.seg.eq(s))]
        cls = g.cls.fillna("background")
        sw = ff[ff.type == "swarm"]
        mig = sw[tobool(sw.mig_resolvable.fillna(False).astype(str))] if "mig_resolvable" in sw else sw.iloc[0:0]
        r = dict(run=key, seg=s, n_event_set=len(g),
                 swarm_share_pct=100 * float((cls == "swarm").mean()) if len(g) else np.nan,
                 ma_share_pct=100 * float((cls == "mainshock-aftershock").mean()) if len(g) else np.nan,
                 multiplet_share_pct=100 * float((cls == "multiplet").mean()) if len(g) else np.nan,
                 background_pct=100 * float((cls == "background").mean()) if len(g) else np.nan,
                 n_families=len(ff), n_MA=int((ff.type == "mainshock-aftershock").sum()),
                 n_multiplet=int((ff.type == "multiplet").sum()), n_swarm=int((ff.type == "swarm").sum()),
                 n_MA_ge5=int(((ff.type == "mainshock-aftershock") & (ff.n >= 5)).sum()),
                 n_swarm_ge5=int(((ff.type == "swarm") & (ff.n >= 5)).sum()),
                 n_swarm_nall_ge20=int((sw.n_all >= 20).sum()),
                 n_swarm_resolvable=len(mig),
                 n_swarm_migrating=int(tobool(mig.mig_migrating.fillna(False).astype(str)).sum()) if len(mig) else 0)
        if len(g) >= 30:
            lo, hi = boot_share(g, rng)
            r.update(swarm_share_lo=lo, swarm_share_hi=hi)
        rows.append(r)
        if s != "all S1 segments":
            top = ff.sort_values("n_all", ascending=False).head(5)
            for k_, (_, x) in enumerate(top.iterrows(), start=1):
                eps.append(dict(run=key, seg=s, rank=k_, family_id=int(x.family_id), type=x.type, n_above_Mc=int(x.n),
                                n_all=int(x.n_all), start=str(x.start_all)[:19], Mmax=x.Mmax, M2=x.M2,
                                duration_all_days=x.duration_all_days, duration90_days=x.duration90_days,
                                extent_km=x.extent_km, mainshock_id=int(x.mainshock_id),
                                mig_resolvable=x.get("mig_resolvable"), mig_migrating=x.get("mig_migrating")))
    return pd.DataFrame(rows), pd.DataFrame(eps)


# ------------------------------------------------------------------ shuffle-control verdicts (EXP-147, rule 1)
def bimodal(D, valley):
    return bool(np.isfinite(D) and D >= 2.0 and bool(valley))


def shuffle_verdicts(key, conv=None, leta=None):
    conv = conv or {}
    leta = leta or {}
    d = Path(RUNS[key]["dir"])
    th = pd.read_csv(d / "thresholds_zbz.csv").set_index("region")
    rz = pd.read_csv(d / "regions_zbz.csv").set_index("region")
    nt = pd.read_csv(d / "null_test.csv") if (d / "null_test.csv").exists() else None
    sh = pd.read_csv(d / "shuffle_test.csv") if (d / "shuffle_test.csv").exists() else None
    rows = []
    for r in V4.REG_ORDER:
        real_v = abs(th.log_eta0_kde[r] - th.mu1[r]) > 1e-6 and abs(th.log_eta0_kde[r] - th.mu2[r]) > 1e-6
        Breal = bimodal(th.ashman_D[r], real_v)
        if nt is None or sh is None:
            rows.append(dict(run=key, region=r, verdict="error (null or shuffle step missing)"))
            continue
        x = nt[(nt.region == r) & (nt.null != "real")]
        bn = [bimodal(D, str(v).lower() == "true") for D, v in zip(x.ashman_D, x.kde_valley)]
        y = sh[sh.region == r]
        bs = [bool(D >= 2.0) for D in y.ashman_D]           # shuffle step: no KDE valley recorded -> D alone
        nb = int(sum(bn) + sum(bs))
        verdict = ("no split" if not Breal else
                   "split counts (shuffles fail the test)" if nb == 0 else
                   "split not distinguishable from shuffles")
        verdict_as_computed = verdict
        # rule 1 as declared: a real-catalog GMM that stopped at 500 EM iterations unconverged gives "error"
        pc = dict(posthoc_D_converged=np.nan, posthoc_valley_interior_converged=None, posthoc_iterations=np.nan,
                  posthoc_verdict_converged_gmm="")
        if conv.get(r) is False:
            verdict = "error (GMM not converged at 500 EM iterations)"
            # POST HOC: the same EM run to convergence (shuffled GMMs are not re-checked)
            _, Dc, vc, itc, okc = gmm_em(leta[r], 50000)
            Bc = bimodal(Dc, vc)
            pc = dict(posthoc_D_converged=Dc, posthoc_valley_interior_converged=vc, posthoc_iterations=itc,
                      posthoc_verdict_converged_gmm=("not converged at 50000" if not okc else "no split" if not Bc else
                                                     "split counts (shuffles fail the test)" if nb == 0 else
                                                     "split not distinguishable from shuffles"))
        elif r not in conv:
            verdict = "error (GMM convergence not checked)"
        # POST HOC (not in method card rule 1): Ashman D alone, real and shuffled, no KDE-valley condition
        nD = int(sum(bool(D >= 2.0) for D in list(x.ashman_D) + list(y.ashman_D)))
        Dreal = bool(np.isfinite(th.ashman_D[r]) and th.ashman_D[r] >= 2.0)
        verdict_D = ("no split (D<2)" if not Dreal else
                     "D split counts (no shuffle D>=2)" if nD == 0 else
                     "D split not distinguishable from shuffles")
        rows.append(dict(run=key, region=r, n_above_Mc=int(rz.n_analysis[r]), Mc=rz.Mc[r], real_ashman_D=th.ashman_D[r],
                         real_kde_valley_interior=real_v, real_bimodal=Breal, n_shuffled_seeds=len(bn) + len(bs),
                         n_shuffled_bimodal=nb, shuffled_D_max=float(np.nanmax(list(x.ashman_D) + list(y.ashman_D))),
                         shuffled_D_median=float(np.nanmedian(list(x.ashman_D) + list(y.ashman_D))),
                         link_ratio_null_over_real_region=float(x[x.null == "region"].frac_linked.mean()
                                                                / max(nt[(nt.region == r) & (nt.null == "real")]
                                                                      .frac_linked.iloc[0], 1e-9)),
                         gmm_converged_500=conv.get(r), verdict=verdict, verdict_ignoring_convergence=verdict_as_computed,
                         **pc, posthoc_n_shuffled_D_ge2=nD, posthoc_verdict_D_only=verdict_D,
                         shuffled_gmm_convergence="not checked (null and shuffle tables record no iteration count)"))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ quarry screen (rule 9)
def quarry_screen(key, e, f):
    loc = e.t.dt.tz_convert("America/Los_Angeles")
    hr = loc.dt.hour + loc.dt.minute / 60
    e = e.assign(wd_day=((loc.dt.dayofweek < 5) & (hr >= 8) & (hr < 17)).values)
    p0 = 45.0 / 168.0
    fo = f[(f.n_all >= 10) & f.offshore_main.eq(False)]
    rows = []
    mem = e[e.family_id.fillna(-1) > 0].groupby("family_id").wd_day.agg(["sum", "size"])
    # POST HOC (not in method card rule 9): events in a burst are not independent, so also count local days.
    # A day counts as weekday-daytime when its first family event falls on a weekday 08-17 local.
    ef = e[e.family_id.fillna(-1) > 0].assign(day=loc[e.family_id.fillna(-1) > 0].dt.date.values).sort_values("t")
    dd = ef.groupby(["family_id", "day"]).wd_day.first().groupby("family_id").agg(["sum", "size"])
    for _, x in fo.iterrows():
        k, n = mem.loc[x.family_id] if x.family_id in mem.index else (0, 0)
        p = binomtest(int(k), int(n), p0, alternative="greater").pvalue if n else np.nan
        kd, nd = dd.loc[x.family_id] if x.family_id in dd.index else (0, 0)
        pd_ = binomtest(int(kd), int(nd), p0, alternative="greater").pvalue if nd else np.nan
        rows.append(dict(run=key, family_id=int(x.family_id), seg=x.seg, type=x.type, n_all=int(n), n_weekday_day=int(k),
                         frac_weekday_day=k / n if n else np.nan, p_binom=p, start=str(x.start_all)[:19],
                         lon=x.lon, lat=x.lat, posthoc_n_days=int(nd), posthoc_n_days_first_weekday_day=int(kd),
                         posthoc_p_binom_days=pd_))
    q = pd.DataFrame(rows)
    if len(q):
        o = np.argsort(q.p_binom.values)
        m = len(q)
        bh = np.minimum.accumulate((q.p_binom.values[o] * m / np.arange(1, m + 1))[::-1])[::-1]
        qv = np.empty(m)
        qv[o] = np.minimum(bh, 1)
        q["q_BH"] = qv
        q["excess_BH05"] = q.q_BH < 0.05
        o = np.argsort(q.posthoc_p_binom_days.values)
        bh = np.minimum.accumulate((q.posthoc_p_binom_days.values[o] * m / np.arange(1, m + 1))[::-1])[::-1]
        qv = np.empty(m)
        qv[o] = np.minimum(bh, 1)
        q["posthoc_q_BH_days"] = qv
        q["posthoc_excess_BH05_days"] = q.posthoc_q_BH_days < 0.05
    # aggregate: onshore analysis-set events, in families and not
    on = e[e.is_eq & e.offshore.eq(False) & e.in_analysis]
    agg = []
    for tag, g in [("onshore families", on[on.family_id.fillna(-1) > 0]),
                   ("onshore background", on[on.cls.fillna("background").eq("background")])]:
        agg.append(dict(run=key, set=tag, n=len(g), frac_weekday_day=float(g.wd_day.mean()) if len(g) else np.nan,
                        expected=p0))
    return q, pd.DataFrame(agg)


def main():
    CMP.mkdir(parents=True, exist_ok=True)
    CHK.mkdir(parents=True, exist_ok=True)
    have = {k: R for k, R in RUNS.items() if (Path(R["dir"]) / f"families_zbz_{R['tag']}.csv").exists()}
    chk, gm, mcb, mcp, fam, eps, shv, qs, qa = {}, [], [], [], [], [], [], [], []
    for key in have:
        e, f = load_run(key)
        print(key, len(e), len(f), flush=True)
        chk[key] = checks_run(key, e, f)
        zz = pd.read_csv(Path(RUNS[key]["dir"]) / f"events_zbz_{RUNS[key]['tag']}.csv.gz",
                         usecols=["event_id", "region", "in_analysis", "log_eta"])
        conv, leta = {}, {}
        for r in V4.REG_ORDER:
            le = zz[tobool(zz.in_analysis) & (zz.region == r)].log_eta.values
            it, ok = gmm_convergence(le)
            conv[r], leta[r] = bool(ok), le
            gm.append(dict(run=key, set="main", region=r, n=int(np.isfinite(le).sum()), iterations=it, converged=ok))
        a, b = seg_mc_b(key, e)
        mcb.append(a)
        mcp.append(b)
        a, b = seg_families(key, e, f)
        fam.append(a)
        eps.append(b)
        shv.append(shuffle_verdicts(key, conv, leta))
        a, b = quarry_screen(key, e, f)
        qs.append(a)
        qa.append(b)
    pd.DataFrame(chk).T.rename_axis("run").to_csv(CHK / "integrity_selfpairs_flags.csv")
    pd.DataFrame(gm).to_csv(CHK / "gmm_convergence_main_sets.csv", index=False)
    for name, parts in [("seg_mc_b", mcb), ("seg_mc_by_period", mcp), ("seg_families", fam),
                        ("seg_largest_episodes", eps), ("shuffle_control_verdicts", shv),
                        ("quarry_screen_families", qs), ("quarry_screen_aggregate", qa)]:
        t = pd.concat(parts, ignore_index=True)
        t.insert(0, "label", LABEL)
        t["magnitude_scale"] = t.run.map({k: R["scale"] for k, R in RUNS.items()})
        t.to_csv(CMP / f"{name}_v4B_vs_v61.csv", index=False, float_format="%.4f")
    print(json.dumps(chk, indent=1, default=str))


if __name__ == "__main__":
    main()
