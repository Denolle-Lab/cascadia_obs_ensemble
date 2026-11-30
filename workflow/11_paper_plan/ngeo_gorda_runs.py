#!/usr/bin/env python3
"""Gate test "Gorda depths": decisive computations, sequence-free runs and controls (RULES sections 9, 10, 13.2).

  python ngeo_gorda_runs.py [K] [only]      K = 1000 (registered) or 10000 (precision rerun); only = comma list

Writes (git) decisive_runs.csv, controls.csv, groups_decisive.csv (evaluate() rows, for comparison with Q2);
(big) bdraws_K<K>.npz (b draws per run, segment, key).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import ngeo_gorda_common as C
import ngeo_gorda_iso as I
from ngeo_gorda_checks import load_run
from ngeo_gorda_pairs import offset_stats

Q = C.Q
DECISIVE = ["a", "a_cal", "b", "b_cal", "c_pop", "geom"]
SEQFREE = ["b_decl", "c_pop_decl"]


class Ctx:
    def __init__(self, K):
        self.K = K
        I.setup()
        I.set_ndraw(K)
        self.c, self.E_all = I.main_events()
        self.PA = pd.read_parquet(C.BIG / "pairs_primary.parquet")
        self.PA = self.PA[~self.PA.spike].reset_index(drop=True)
        self.NP = pd.read_parquet(C.BIG / "npop.parquet")
        self.NP = self.NP[~self.NP.spike].reset_index(drop=True)
        self.meta = json.loads((C.BIG / "offset_meta.json").read_text())
        self.primary = self.meta["primary"]
        self.O = pd.read_csv(C.OUT / "offsets.csv") if K == C.K else None
        self.cal = pd.read_csv(C.OUT / "calibration_blanco.csv")
        z = np.load(C.BIG / f"offset_draws_K{K}.npz")
        self.odraws = {k.replace("__", "|"): z[k] for k in z.files}
        Ofile = C.OUT / "offsets.csv" if K == C.K else C.BIG / f"offsets_K{K}.csv"
        self.O = pd.read_csv(Ofile)
        self._main = {}

    # ---------------- Q2 main (for (a)): saved K=1000 rerun, or a fresh rerun
    def main(self, variant=""):
        if variant in self._main:
            return self._main[variant]
        if variant == "" and self.K == C.K:
            R = load_run("q2main_ext_K1000")
        else:
            E = self.E_all
            if variant == "sigz0":
                E = E.assign(sig_z=0.0)
            elif variant == "seqfree":
                ms = C.mainshocks()
                E = E[~C.in_sequence(C.ts(E.time), E.lat.values, E.lon.values, ms, "gk")]
            R = I.run("main", E, C.SEED["q2_main"])
        self._main[variant] = R
        return R

    def beta(self, R, ref="Lange abs"):
        """beta_c per d_OBS class for reading R (Lange read bsl); class n < 20 -> all-pairs beta."""
        t = self.cal[(self.cal.ref == ref) & (self.cal.item == "beta = median(N - ref)") & (self.cal.reading_N == R)
                     & (self.cal.reading_ref == "bsl")].set_index("cls")
        allb = float(t.loc["all", "value"])
        out = {}
        for cl in ("d_obs<=15", "d_obs 15-30", "d_obs>30"):
            out[cl] = float(t.loc[cl, "value"]) if cl in t.index and t.loc[cl, "n"] >= 20 else allb
        out["all"] = allb
        return out

    def beta_events(self, d_obs, R, ref="Lange abs"):
        b = self.beta(R, ref)
        d = np.asarray(d_obs, float)
        cls = np.where(d <= 15, b["d_obs<=15"], np.where(d <= 30, b["d_obs 15-30"], b["d_obs>30"]))
        cls = np.where(np.isfinite(d), cls, b["all"])
        return np.maximum(cls, 0.0)


def offsets_for(ctx, s, R, setname):
    """Point offset and K draws of a pre-computed offset set (pairs stage)."""
    row = ctx.O[(ctx.O.seg == s) & (ctx.O.set == setname) & (ctx.O.reading == R)]
    if not len(row) or not bool(row.meets_min.iloc[0]) or f"{s}|{setname}|{R}" not in ctx.odraws:
        return None, None
    return float(row.off.iloc[0]), ctx.odraws[f"{s}|{setname}|{R}"]


def run_a(ctx, R, setsuffix="", variant="", cal=False):
    """(a) / (a-cal) / variants: Q2 main minus the offset of the primary pair set of each segment."""
    op, od, info = {}, {}, {}
    for s in C.SEGS:
        src = ctx.primary.get(s)
        if src is None:
            info[s] = "no pair set meets the offset minimum"
            continue
        if cal:
            x = ctx.PA[ctx.PA.seg.eq(s) & (ctx.PA.in_E if src == "P_E" else ctx.PA.in_abc)].copy()
            bb = {RR: ctx.beta_events(x.d_obs_n.values, RR) for RR in ("R1", "R2")}
            for RR in ("R1", "R2"):
                x[f"d_{RR}"] = x[f"d_{RR}"] + bb[RR]
            # same blocks and resample indices as (a): the bootstrap type that (a) used for this reading
            ra = ctx.O[(ctx.O.seg == s) & (ctx.O.set == src) & (ctx.O.reading == R)].iloc[0]
            V = np.c_[x.d_R1.values, x.d_R2.values]
            blocks = x.cell.values if ra.boot_used.startswith("cell") else x.day.values
            sd = C.SEED["off_cell"] if ra.boot_used.startswith("cell") else C.SEED["off_day"]
            bd = C.block_boot(V, blocks, ctx.K, sd)[:, 0 if R == "R1" else 1]
            op[s] = float(np.median(x[f"d_{R}"]))
            od[s] = bd
            info[s] = f"{src}+max(beta,0): off {op[s]:.2f} km, 95% {np.percentile(bd, 2.5):.2f} to " \
                      f"{np.percentile(bd, 97.5):.2f}"
        else:
            o, d = offsets_for(ctx, s, R, src + setsuffix)
            if o is None:
                info[s] = f"{src + setsuffix}: below the offset minimum"
                continue
            op[s], od[s] = o, d
            info[s] = f"{src + setsuffix}: off {o:.2f} km, 95% {np.percentile(d, 2.5):.2f} to {np.percentile(d, 97.5):.2f}"
    Rm = ctx.main(variant)
    Ra = I.transform_a(Rm, op, od)
    info["_no_offset"] = tuple(sorted(set(C.SEGS) - set(op)))
    return Ra, op, info


def run_b(ctx, R, pairs, seed, cal=False, ez=0.0, name="ngeo_ref", ref="Lange abs"):
    x = pairs
    zr = x[f"zn_{R}"].values.copy()
    if cal:
        zr = zr - ctx.beta_events(x.d_obs_n.values, R, ref)
    rows = ctx.c[ctx.c.ID.isin(set(x.ID))]
    t = pd.DataFrame({"ID": x.ID.values, "zr": zr})
    rows = rows.merge(t, on="ID", how="inner")
    Eb = I.ref_table(rows.drop(columns="zr"), rows.zr.values, ez)
    return I.run(name, Eb, seed)


def run_cpop(ctx, R, npop, seed, sigz=0.0, name="main"):
    z = npop.depth.values if R == "R1" else npop.depth.values - npop.srf.values
    E = I.pseudo_catalog(npop, z, npop.d_obs.values)
    E["sig_z"] = sigz
    return I.run(name, E, seed)


def summarise(name, R, run, kind, extra=None, min_events=40, store=None, no_offset=()):
    rows = []
    for s in C.SEGS:
        if run is None or s in no_offset:
            rows.append(dict(run=name, reading=R, seg=s, kind=kind, category="NOT COMPUTABLE",
                             sublabel=(extra or {}).get(s, "")))
            continue
        cat, sub, st, near = I.category(run, s, min_events)
        nu, ne = I.size(run, s)
        r = dict(run=name, reading=R, seg=s, kind=kind, category=cat, sublabel=sub, n_units=nu, n_events=ne,
                 near_threshold=near, old_side_below=I.old_side_below(run, s) if cat == "BELOW" else np.nan,
                 info=(extra or {}).get(s, ""))
        for k, v in st.items():
            for f in ("P_far_plus", "q2_5", "med", "q97_5", "bias_central", "share_le3", "share_le0", "n_nonfinite"):
                r[f"{k}:{f}"] = v[f]
        rows.append(r)
        if store is not None:
            for k in I.REPORT_KEYS:
                store[f"{name}|{R}|{s}|{k}"] = I.bdraws(run, s, k)
    return rows


def block_D(run, npop_or_pairs_days, seed):
    """Control 17: UTC-day block bootstrap of D90 within each seg unit (sig_z 0), preds from the run."""
    U, E = run["U"], run["E"]
    D = np.full(run["D"].shape, np.nan)
    rng = np.random.default_rng(seed)
    days = npop_or_pairs_days
    for ui, u in U.iterrows():
        if u.grouping != "seg" or u.key not in C.SEGS:
            continue
        # unit membership: recompute as run_config did (bins of 0.5 deg, seg)
        bx = np.floor((E.lon.values + 132.0) / 0.5).astype(int)
        by = np.floor((E.lat.values - 38.0) / 0.5).astype(int)
        m = (E.seg.values == u.key) & (bx == u.bx) & (by == u.by)
        z = E.depth.values[m]
        dd = days[m]
        ub = np.unique(dd)
        mem = [np.where(dd == b)[0] for b in ub]
        for k in range(D.shape[1]):
            pick = rng.integers(0, len(ub), len(ub))
            idx = np.concatenate([mem[j] for j in pick])
            D[ui, k] = np.percentile(z[idx], 90)
    return dict(U=U, D=D, preds=run["preds"], E=E)


def main(K=C.K, only=None):
    ctx = Ctx(K)
    store = {}
    dec, ctl, groups = [], [], []
    want = (lambda n: only is None or n in only)
    PA, NP = ctx.PA, ctx.NP
    for R in ("R1", "R2"):
        # ---------------- decisive
        if want("a"):
            Ra, op, info = run_a(ctx, R)
            dec += summarise("a", R, Ra, "decisive", info, store=store, no_offset=info["_no_offset"])
            g = I.groups_rows(Ra)
            groups.append(g.assign(run="a", reading=R))
        if want("a_cal"):
            Ra, op, info = run_a(ctx, R, cal=True)
            dec += summarise("a_cal", R, Ra, "decisive", info, store=store, no_offset=info["_no_offset"])
        if want("b"):
            rb = run_b(ctx, R, PA, C.SEED["b"])
            dec += summarise("b", R, rb, "decisive", store=store)
            groups.append(I.groups_rows(rb).assign(run="b", reading=R))
            if K == C.K:
                ctl += summarise("17 block-D90 (b)", R, block_D(rb, C.utc_day(C.ts(rb["E"].time.values)),
                                                                C.SEED["blockD"]), "control 17")
                ctl += pooled_p90("pooled P90 (b)", R, rb, 2026113111)
        if want("b_cal"):
            dec += summarise("b_cal", R, run_b(ctx, R, PA, C.SEED["b_cal"], cal=True), "decisive", store=store)
        if want("c_pop"):
            rc = run_cpop(ctx, R, NP, C.SEED["c_pop"])
            dec += summarise("c_pop", R, rc, "decisive", store=store)
            groups.append(I.groups_rows(rc).assign(run="c_pop", reading=R))
            if K == C.K:
                ctl += summarise("17 block-D90 (c_pop)", R, block_D(rc, C.utc_day(rc["E"].time.values),
                                                                 C.SEED["blockD"]), "control 17")
                ctl += pooled_p90("pooled P90 (c_pop)", R, rc, 2026113111)
        if want("geom"):
            dec += summarise("geom", R, run_cpop(ctx, R, NP[NP.d_obs <= 15], C.SEED["geom"]), "decisive", store=store)
        # ---------------- sequence-free
        if want("b_decl"):
            dec += summarise("b_decl", R, run_b(ctx, R, PA[~PA.seq_gk], C.SEED["b_decl"]), "sequence-free",
                             store=store)
        if want("c_pop_decl"):
            dec += summarise("c_pop_decl", R, run_cpop(ctx, R, NP[~NP.seq_gk], C.SEED["c_pop_decl"]),
                             "sequence-free", store=store)
        if K != C.K or (only is not None and "controls" not in only):
            continue
        # ---------------- controls (RULES 13.2), seed 2026113100 + j
        sj = lambda j: 2026113100 + j                                          # noqa: E731
        pe = PA[PA.in_E]
        ctl += summarise("1 (b-E) Niksejel depths", R, run_b(ctx, R, pe, sj(1)), "control 1")
        if R == "R1":
            rows = ctx.c[ctx.c.ID.isin(set(pe.ID))]
            ctl += summarise("1 (b-E) our depths", "ours", I.run("main", rows, sj(1)), "control 1")
        ctl += summarise("2 (b-geom) d_OBS<=15", R, run_b(ctx, R, PA[PA.d_obs_n <= 15], sj(2)), "control 2")
        ctl += summarise("3 (geom-any) d_sta<=15", R, run_cpop(ctx, R, NP[NP.d_sta <= 15], sj(3)), "control 3")
        ctl += summarise("4 (c-pop) ML>=1.5", R, run_cpop(ctx, R, NP[NP.mag >= 1.5], sj(4)), "control 4")
        ctl += summarise("5 (b) our M>=1.5", R, run_b(ctx, R, PA[PA.M >= 1.5], sj(5)), "control 5")
        Ra, _, info = run_a(ctx, R, setsuffix="|tierA")
        ctl += summarise("6 (a) offset P_E tier A", R, Ra, "control 6", info, no_offset=info["_no_offset"])
        ctl += summarise("7 (b) on P_abc", R, run_b(ctx, R, PA[PA.in_abc], sj(7)), "control 7")
        for lab, yrs in (("2012-13", (2012, 2013)), ("2014-15", (2014, 2015))):
            ctl += summarise(f"8 (c-pop) {lab}", R, run_cpop(ctx, R, NP[NP.year.isin(yrs)], sj(8)), "control 8")
        ctl += summarise("9 (b-decl) Uhrhammer", R, run_b(ctx, R, PA[~PA.seq_uh], sj(9)), "control 9")
        ctl += summarise("9 (c-pop-decl) Uhrhammer", R, run_cpop(ctx, R, NP[~NP.seq_uh], sj(9)), "control 9")
        ctl += summarise("10 (b) D95", R, run_b(ctx, R, PA, sj(10), name="ngeo_ref_q95"), "control 10")
        ctl += summarise("10 (c-pop) D95", R, run_cpop(ctx, R, NP, sj(10), name="ngeo_q95"), "control 10")
        for tg in ("tol3_20", "tol8_40", "combined"):
            pp = pd.read_parquet(C.BIG / f"pairs_{tg}.parquet")
            ctl += summarise(f"12 (b) {tg}", R, run_b(ctx, R, pp[~pp.spike], sj(12)), "control 12")
        ctl += summarise("12 (b) ambiguous removed", R, run_b(ctx, R, PA[PA.n_cand < 2], sj(12)), "control 12")
        ctl += summarise("14 (b) Niksejel sig_z 2 km", R, run_b(ctx, R, PA, sj(14), ez=2.0), "control 14")
        ctl += summarise("14 (c-pop) Niksejel sig_z 2 km", R, run_cpop(ctx, R, NP, sj(14), sigz=2.0), "control 14")
        ctl += summarise("15 (b-cal) Lange relative", R, run_b(ctx, R, PA, sj(15), cal=True, ref="Lange rel"),
                         "control 15")
        Ra, _, info = run_a(ctx, R, variant="sigz0")
        ctl += summarise("16 (a) sig_z 0 in Q2 main", R, Ra, "control 16", info, no_offset=info["_no_offset"])
        Ra, _, info = run_a(ctx, R, setsuffix="|tail_q90")
        ctl += summarise("18 (a-tail) q90 offset", R, Ra, "control 18", info, no_offset=info["_no_offset"])
        Ra, _, info = run_a(ctx, R, setsuffix="|seq_free_gk", variant="seqfree")
        ctl += summarise("21 (a-decl)", R, Ra, "control 21", info, no_offset=info["_no_offset"])
    D = pd.DataFrame(dec)
    tag = "" if K == C.K else f"_K{K}"
    if only is None or K != C.K:
        D.to_csv((C.OUT if K == C.K else C.BIG) / f"decisive_runs{tag}.csv", index=False, float_format="%.4g")
    if ctl:
        pd.DataFrame(ctl).to_csv(C.OUT / "controls.csv", index=False, float_format="%.4g")
    if groups:
        pd.concat(groups).to_csv((C.OUT if K == C.K else C.BIG) / f"groups_decisive{tag}.csv", index=False,
                                 float_format="%.4g")
    np.savez_compressed(C.BIG / f"bdraws_K{K}.npz", **{k.replace("|", "__"): v for k, v in store.items()})
    cols = ["run", "reading", "seg", "category", "sublabel", "n_units", "n_events", "HSC_800:med", "HSC_800:q2_5",
            "HSC_800:P_far_plus", "GDH1_800:med", "GDH1_800:P_far_plus", "near_threshold"]
    print(D[[c for c in cols if c in D]].to_string())


def pooled_p90(name, R, run, seed):
    """Control 11: event-normalised P90 of (z_i - z800_i) per segment, event bootstrap (no binning)."""
    E = run["E"]
    rng = np.random.default_rng(seed)
    out = []
    for s in C.SEGS:
        e = E[E.seg.eq(s)]
        r = dict(run=f"11 {name}", reading=R, seg=s, kind="control 11", n_events=len(e))
        for k in ("HSC_800", "GDH1_800"):
            v = (e.depth - e[f"{k}_seg"]).values
            v = v[np.isfinite(v)]
            if len(v) < 40:
                r["category"] = "NOT COMPUTABLE"
                continue
            bs = np.array([np.percentile(v[rng.integers(0, len(v), len(v))], 90) for _ in range(C.K)])
            r[f"{k}:p90"] = float(np.percentile(v, 90))
            r[f"{k}:q2_5"], r[f"{k}:q97_5"] = np.percentile(bs, [2.5, 97.5])
            r[f"{k}:P_far_plus"] = float(np.mean(bs > C.DELTA))
        out.append(r)
    return out


if __name__ == "__main__":
    K = int(sys.argv[1]) if len(sys.argv) > 1 else C.K
    only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
    main(K, only)
