#!/usr/bin/env python3
"""Blanco bends gate (D-B118): primary test, decision, controls, variants and secondaries (RULES.md sections 6-10).

Modes:
  --synthetic  (default) labels from the power simulation (delta 10, draw 0) for the main run and a family-id hash for
               the other runs; never reads the real cls or family_type column. Used to test the code before the real
               run (RULES section 14 step 3). Outputs go to BIG/synthetic/ only.
  --real       real cls labels (after the power commit and the code commit). Outputs: small tables in
               data/paper_plan/ngeo_gates/blanco_bends/, large ones in /wd1/.../blanco_bends/tables/.
Run: LD_LIBRARY_PATH=<pixi>/lib nice -n 10 <pixi>/bin/python workflow/11_paper_plan/ngeo_blanco_test.py --real
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ngeo_blanco_common as G  # noqa: E402

NBOOT = 2000
MIN_R, MIN_N = 7, 20                 # primary validity (option a)
MIN_R_B = 11                         # option (b) base map ebdR (16 R bins)
DSTAR = 10.0
ALPHA = 0.05


# ------------------------------------------------------------------ labels
class Labels:
    def __init__(self, mode, cat):
        self.mode, self.cat, self.cache = mode, cat, {}
        self.fam = {}

    def families(self, src):
        if src in self.fam:
            return self.fam[src]
        if src == "main":
            f = pd.read_csv(G.CATS["v61"]["clu"] / "families_zbz_v61.csv",
                            usecols=["family_id", "n"] + (["type"] if self.mode == "real" else []))
        else:
            f = None
        self.fam[src] = f
        return f

    def events(self, src):
        if src in self.cache:
            return self.cache[src]
        lab = True if self.mode == "real" else "struct"
        if src == "main":
            e = G.event_window("v61", labels=lab, cat=self.cat)
        elif src == "mcu":
            e = G.event_window("v61", variant="mcu", labels=lab, cat=self.cat)
        elif src.startswith("var_"):
            e = G.event_window("v61", variant=src[4:], labels=lab, cat=self.cat)
        elif src == "v60":
            e = G.event_window("v60", labels=lab)
        if self.mode == "synthetic":
            e = self._synth(e, src)
        self.cache[src] = e
        return e

    def _synth(self, e, src):
        e = e.copy()
        fid = e.family_id.values
        base = np.where(fid > 0, "mainshock-aftershock", np.where(e.linked.values, "linked_to_single", "background"))
        if src == "main":
            s = pd.read_parquet(G.BIG / "power" / "synthetic_labels.parquet")
            s = s[(s.delta == 10.0) & (s.draw == 0)].set_index("ID").cls_synth
            sw = e.ID.map(s).fillna("not_swarm").values == "swarm"
        else:
            h = (np.abs(fid.astype(np.int64)) * 2654435761 % 1000) / 1000.0
            sw = (fid > 0) & (h < 0.3)
        e["cls"] = np.where(sw, "swarm", base)
        return e


# ------------------------------------------------------------------ helpers
def m1_bins(e, mask, w=5.0):
    col = "bin" if w == 5.0 else "bin10"
    nb = len(G.centres(w))
    b = e.loc[mask, col].values
    sw = (e.loc[mask, "cls"].values == "swarm").astype(float)
    n = np.bincount(b, minlength=nb).astype(float)
    k = np.bincount(b, weights=sw, minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        m1 = 100 * k / n
    return n, k, m1


def irls(k, n, X, it=200):
    b = np.zeros(X.shape[1])
    b[0] = np.log((k.sum() + 0.5) / (n.sum() - k.sum() + 0.5))
    for _ in range(it):
        mu = 1 / (1 + np.exp(-(X @ b)))
        W = n * mu * (1 - mu) + 1e-12
        z = X @ b + (k - n * mu) / W
        bn = np.linalg.solve(X.T @ (W[:, None] * X), X.T @ (W * z))
        if np.max(np.abs(bn - b)) < 1e-10:
            b = bn
            break
        b = bn
    mu = 1 / (1 + np.exp(-(X @ b)))
    W = n * mu * (1 - mu) + 1e-12
    phi = float(np.sum((k - n * mu) ** 2 / W) / max(len(k) - X.shape[1], 1))
    cov = np.linalg.inv(X.T @ (W[:, None] * X)) * phi
    return b, np.sqrt(np.diag(cov)), mu, phi


def boot_two_level(P, elig, lab, rng, nboot=NBOOT):
    """RULES 6: bins resampled within class, then blocks (family members in the bin; singles) within bins."""
    blocks = {}
    for b in np.where(elig & np.isin(lab, ["R", "N"]))[0]:
        g = P[P.bin == b]
        key = np.where(g.family_id.values > 0, g.family_id.values, -1 - np.arange(len(g)))
        u, inv = np.unique(key, return_inverse=True)
        blocks[b] = (np.bincount(inv).astype(float), np.bincount(inv, weights=(g.cls.values == "swarm").astype(float)))
    rb = np.array([b for b in blocks if lab[b] == "R"])
    nb_ = np.array([b for b in blocks if lab[b] == "N"])
    out = np.empty(nboot)
    for i in range(nboot):
        vals = []
        for pool in (rb, nb_):
            ms = []
            for b in pool[rng.integers(0, len(pool), len(pool))]:
                sz, sw = blocks[b]
                j = rng.integers(0, len(sz), len(sz))
                ms.append(100 * sw[j].sum() / sz[j].sum())
            vals.append(np.mean(ms))
        out[i] = vals[0] - vals[1]
    return out


def boot_one_level(P, elig, lab, rng, nboot=NBOOT):
    key = np.where(P.family_id.values > 0, P.family_id.values, -1 - np.arange(len(P)))
    u, inv = np.unique(key, return_inverse=True)
    sw = (P.cls.values == "swarm").astype(float)
    nb = len(lab)
    out = np.empty(nboot)
    for i in range(nboot):
        mult = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)).astype(float)
        wt = mult[inv]
        n = np.bincount(P.bin.values, weights=wt, minlength=nb)
        k = np.bincount(P.bin.values, weights=wt * sw, minlength=nb)
        with np.errstate(invalid="ignore", divide="ignore"):
            m1 = 100 * k / n
        r, nn = elig & (lab == "R") & (n > 0), elig & (lab == "N") & (n > 0)
        out[i] = np.nanmean(m1[r]) - np.nanmean(m1[nn])
    return out


def null_ids(name):
    d = pd.read_parquet(G.Q1NUL / f"{name}_swarm_ids.parquet")
    return {s: set(g.ID.values) for s, g in d.groupby("seed")}


def m1_from_ids(P, ids, nb=70):
    sw = P.ID.isin(ids).values.astype(float)
    n = np.bincount(P.bin.values, minlength=nb).astype(float)
    k = np.bincount(P.bin.values, weights=sw, minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100 * k / n


def majority_bin(P):
    g = P[P.family_id > 0].groupby(["family_id", "bin"]).size().reset_index(name="k")
    g = g.sort_values(["family_id", "k", "bin"], ascending=[True, False, True])
    return g.drop_duplicates("family_id").set_index("family_id").bin


def mc_maxc(m, corr=0.2):
    m = m[np.isfinite(m)]
    if len(m) < 50:
        return np.nan
    h, ed = np.histogram(m, bins=np.arange(-2, 8, 0.1))
    return float(ed[np.argmax(h)] + 0.05 + corr)


def b_aki(m, mc, nmin=50):
    m = m[np.isfinite(m) & (m >= mc - 1e-9)]
    if len(m) < nmin:
        return np.nan
    return float(1.0 / (np.log(10) * (m.mean() - mc)))


# ------------------------------------------------------------------ one evaluation (option a or b)
def evaluate(L_, base, rng, POW, tsh, msh, out_rows, tag):
    e = L_.events("main")
    P = e[e.primary].copy()
    nb = 70
    lab = G.class_vector("primary", base=base)
    min_r = MIN_R if base == "primary" else MIN_R_B
    n, k, m1 = m1_bins(e, e.primary)
    elig = n >= G.NMIN
    T, res = G.shift_null(m1, elig, lab, min_r, MIN_N)
    D = res["delta"]
    # null sensitivity: drop configurations overlapping the observed R bins by > 50 % (except the observed one)
    ov = G.overlap_frac(lab)
    keep = (ov <= 0.5) | (np.arange(len(ov)) == 0)
    v = T[T.valid & T.delta.notna() & keep]
    p_sens = float((v.delta >= D - 1e-12).mean())
    # bootstraps
    b2 = boot_two_level(P, elig, lab, rng)
    b1 = boot_one_level(P, elig, lab, rng)
    LB, UB = np.percentile(b2, [2.5, 97.5])
    # rate adjustment (class-free fit over eligible bins of any label)
    el_all = elig & np.isin(lab, ["R", "N", "X"])
    X = np.column_stack([np.ones(el_all.sum()), np.log(n[el_all])])
    bfit, _, mu, phi = irls(k[el_all], n[el_all], X)
    resid = np.full(nb, np.nan)
    resid[el_all] = m1[el_all] - 100 * mu
    Tr, rr = G.shift_null(resid, el_all & np.isfinite(resid), lab, min_r, MIN_N)
    # GLM with class term over eligible R and N
    rn = elig & np.isin(lab, ["R", "N"])
    Xg = np.column_stack([np.ones(rn.sum()), (lab[rn] == "R").astype(float), np.log(n[rn])])
    bg, seg, _, phig = irls(k[rn], n[rn], Xg)
    # time shuffle
    dts = np.array([G.delta(m1_from_ids(P, ids), elig, lab)[0] for s, ids in sorted(tsh.items())])
    TS = bool(D > np.percentile(dts, 95))
    # magnitude shuffle (S2 and the class diagnostic)
    mm = np.array([m1_from_ids(P, ids) for s, ids in sorted(msh.items())])
    d_b = m1 - np.nanmean(mm, 0)
    Ts2, s2 = G.shift_null(d_b, elig & np.isfinite(d_b), lab, min_r, MIN_N)
    cR = elig & (lab == "R")
    cN = elig & (lab == "N")
    msR, msN = np.nanmean(mm[:, cR], 1), np.nanmean(mm[:, cN], 1)
    obsR, obsN = float(np.nanmean(m1[cR])), float(np.nanmean(m1[cN]))
    # necessary checks and counted controls
    ctl = []
    for spec in G.NECESSARY + G.COUNTED:
        cid, lbl, mp, filt, src, w, nmin, minr, minn = spec
        if base == "ebdR" and mp == "primary" and minr == 5:
            minr = 8                                    # same share of R bins for the 16-bin base map
        if cid == "N12" and base == "ebdR":
            minr = 2
        ee = L_.events(src)
        mask = G.event_filter(ee, filt)
        nn, kk, mm1 = m1_bins(ee, mask, w)
        el = nn >= nmin
        lb = G.class_vector_ctl(mp, w, base)
        r_, n_ = int((el & (lb == "R")).sum()), int((el & (lb == "N")).sum())
        runnable = r_ >= minr and n_ >= minn
        if cid == "C21":
            rr_, nn_ = el & (lb == "R"), el & (lb == "N")
            dd = 100 * kk[rr_].sum() / nn[rr_].sum() - 100 * kk[nn_].sum() / nn[nn_].sum()
        else:
            dd = G.delta(mm1, el, lb)[0]
        ctl.append(dict(control=cid, label=lbl, map=mp, events=filt, labels=src, bin_km=w, nmin=nmin,
                        R_eligible=r_, N_eligible=n_, runnable=runnable, delta=dd,
                        necessary=cid.startswith("N"), sign_ok=bool(runnable and dd > 0)))
    if base == "ebdR":                                   # option (b): the EBD is a zone too
        lb = G.class_vector_ctl("lozo_EBD", 5.0, base)
        dd = G.delta(m1, elig, lb)[0]
        ctl.append(dict(control="N5b", label="leave out zone EBD", map="lozo_EBD", events="primary", labels="main",
                        bin_km=5.0, nmin=G.NMIN, R_eligible=int((elig & (lb == "R")).sum()),
                        N_eligible=int((elig & (lb == "N")).sum()), runnable=True, delta=dd, necessary=True,
                        sign_ok=bool(dd > 0)))
    # leave-one-family-out: 5 largest families by primary-set members (ties: smaller family_id)
    fs = P[P.family_id > 0].groupby("family_id").size().reset_index(name="k")
    big5 = fs.sort_values(["k", "family_id"], ascending=[False, True]).head(5)
    for i, (fid, kk_) in enumerate(zip(big5.family_id, big5.k)):
        mask = e.primary & (e.family_id != fid)
        _, _, mm1 = m1_bins(e, mask)
        dd = G.delta(mm1, elig, lab)[0]
        ctl.append(dict(control=f"N{6 + i}", label=f"leave out family {fid} ({kk_} primary events)", map="primary",
                        events="primary minus family", labels="main", bin_km=5.0, nmin=G.NMIN,
                        R_eligible=int((elig & (lab == "R")).sum()), N_eligible=int((elig & (lab == "N")).sum()),
                        runnable=True, delta=dd, necessary=True, sign_ok=bool(dd > 0), family_id=int(fid),
                        family_events=int(kk_)))
    C = pd.DataFrame(ctl)
    nec = C[C.necessary]
    cnt = C[~C.necessary]
    NEC = bool(nec.sign_ok.all())
    n_sign, n_cnt = int(cnt.sign_ok.sum()), len(cnt)
    SIGN = n_sign >= int(np.ceil(0.8 * n_cnt))
    RATE = bool(rr["delta"] > 0 and rr["p_one"] <= ALPHA)
    p, p2 = res["p_one"], res["p_two"]
    nR, nN = int((elig & (lab == "R")).sum()), int((elig & (lab == "N")).sum())
    extra_b = None
    if base == "ebdR":
        lb1 = G.class_vector("ebdN")
        _, r1 = G.shift_null(m1, elig, lb1, MIN_R, MIN_N)
        extra_b = dict(delta_ebdN=r1["delta"], p_ebdN=r1["p_one"], ok=bool(r1["delta"] > 0 and r1["p_one"] <= 0.10))
    fails = []
    if not LB > 0:
        fails.append("two-level bootstrap lower bound <= 0")
    if not TS:
        fails.append("time-shuffle rule")
    if not RATE:
        fails.append("rate-adjusted residual Delta")
    if not NEC:
        fails.append("necessary checks: " + ", ".join(nec[~nec.sign_ok].control))
    if not SIGN:
        fails.append(f"sign count {n_sign} of {n_cnt}")
    if extra_b is not None and not extra_b["ok"]:
        fails.append("option (b) condition: EBD = N variant")
    if nR < min_r or nN < MIN_N or res["n_valid"] < 100:
        verdict = "NOT TESTABLE"
    elif D < 0 and p2 <= ALPHA:
        verdict = "FAIL (reversed)"
    elif D >= DSTAR and p <= ALPHA and not fails:
        verdict = "PASS"
    elif p > ALPHA and POW >= 0.80 and UB < DSTAR:
        verdict = "FAIL (equivalence)"
    elif p <= ALPHA and 0 < D < DSTAR:
        verdict = "INCONCLUSIVE, small effect"
    elif p <= ALPHA and D >= DSTAR:
        verdict = "INCONCLUSIVE, not stable"
    elif p > ALPHA and POW < 0.80:
        verdict = "INCONCLUSIVE, low power"
    elif p > ALPHA:
        verdict = "INCONCLUSIVE, effect not excluded"
    else:
        verdict = "INCONCLUSIVE, anomalous null"
    zone = G.zone_of_bin("primary")
    per_zone = {z: dict(mean_M1=float(np.nanmean(m1[elig & (zone == z)])) if (elig & (zone == z)).any() else None,
                        eligible_bins=int((elig & (zone == z)).sum()),
                        events=int(n[zone == z].sum()), swarm_events=int(k[zone == z].sum()))
                for z in ("GD", "CAS", "SUR", "EBD")}
    R = dict(option=tag, base_map=base, delta=D, p_one=p, p_lower=res["p_lower"], p_two=p2, n_valid=res["n_valid"],
             eligible_R=nR, eligible_N=nN, mean_M1_R=obsR, mean_M1_N=obsN,
             p_sensitivity_overlap50=p_sens, n_valid_sensitivity=len(v),
             boot2_lo=float(LB), boot2_hi=float(UB), boot2_median=float(np.median(b2)),
             boot1_lo=float(np.percentile(b1, 2.5)), boot1_hi=float(np.percentile(b1, 97.5)),
             resid_delta=rr["delta"], resid_p=rr["p_one"], rate_fit_slope_logn=float(bfit[1]), rate_fit_phi=phi,
             glm_class_coef=float(bg[1]), glm_class_se=float(seg[1]), glm_logn_coef=float(bg[2]), glm_phi=phig,
             tshuf_mean=float(dts.mean()), tshuf_p95=float(np.percentile(dts, 95)), tshuf_n=len(dts), TS=TS,
             RATE=RATE, NEC=NEC, SIGN=SIGN, sign_n=n_sign, sign_of=n_cnt, POW=POW, verdict=verdict, fails=fails,
             gate_corrected_p_le_0025=bool(p <= 0.025), per_zone=per_zone, extra_option_b=extra_b,
             S2=dict(stat=s2["delta"], p=s2["p_one"], R_obs=obsR, R_p05=float(np.percentile(msR, 5)),
                     R_p95=float(np.percentile(msR, 95)), R_mean=float(msR.mean()), N_obs=obsN,
                     N_p05=float(np.percentile(msN, 5)), N_p95=float(np.percentile(msN, 95)), N_mean=float(msN.mean()),
                     R_inside_band=bool(np.percentile(msR, 5) <= obsR <= np.percentile(msR, 95)),
                     N_below_p05=bool(obsN < np.percentile(msN, 5))))
    R["S2"]["wording_allowed"] = bool(R["S2"]["R_inside_band"] and R["S2"]["N_below_p05"])
    arrays = dict(n=n, k=k, m1=m1, elig=elig, lab=lab, resid=resid, d_b=d_b, mshuf_mean=np.nanmean(mm, 0),
                  tshuf_mean=np.nanmean(np.array([m1_from_ids(P, ids) for s, ids in sorted(tsh.items())]), 0))
    return R, C, T, Tr, b2, b1, dts, msR, msN, arrays, P


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--real", action="store_true")
    g.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    mode = "real" if a.real else "synthetic"
    out = G.OUT if mode == "real" else G.BIG / "synthetic"
    tab = G.BIG / ("tables" if mode == "real" else "synthetic")
    out.mkdir(parents=True, exist_ok=True)
    tab.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(G.SEED)
    POW = float(json.load(open(G.OUT / "power_info.json"))["POW_min_over_sigma_at_10pp"])
    cat = G.load_catalog("v61")
    cat["mc_map"] = G.mc_map_values(cat.lon.values, cat.lat.values)
    L_ = Labels(mode, cat)
    tsh, msh = null_ids("tshuf"), null_ids("mshuf")
    if mode == "synthetic":
        tsh = dict(list(tsh.items())[:10])
        msh = dict(list(msh.items())[:10])
    Ra, Ca, Ta, Tra, b2a, b1a, dts, msR, msN, arr, P = evaluate(L_, "primary", rng, POW, tsh, msh, [], "a (binding)")
    Rb, Cb, Tb, *_ = evaluate(L_, "ebdR", np.random.default_rng(G.SEED + 1), POW, tsh, msh, [], "b (reported)")
    e = L_.events("main")
    # class variants and the wording-rule contrast
    var = []
    n, k, m1, elig = arr["n"], arr["k"], arr["m1"], arr["elig"]
    for mp in ("ebdR", "ebdN", "V2", "V3", "V4", "surebd"):
        lb = G.class_vector(mp)
        nr = int((lb == "R").sum())
        minr = 5 if mp == "surebd" else MIN_R_B if mp == "ebdR" else int(np.ceil(0.7 * nr))
        Tv, rv = G.shift_null(m1, elig, lb, minr, MIN_N)
        var.append(dict(map=mp, R_bins=nr, R_eligible=int((elig & (lb == "R")).sum()),
                        N_eligible=int((elig & (lb == "N")).sum()), min_R=minr, delta=rv["delta"], p_one=rv["p_one"],
                        p_two=rv["p_two"], n_valid=rv["n_valid"]))
    V = pd.DataFrame(var)
    sb = V.set_index("map").loc["surebd"]
    wording_clamp = bool(Ra["verdict"] == "PASS" and sb.delta > 0)
    # ---- secondaries
    sec = {}
    lab = arr["lab"]
    # S1 ComCat class check
    mt = pd.read_csv(G.GEOM / "comcat_mt_blanco.csv")
    mt = mt[(mt.s >= 0) & (mt.s <= G.L)].copy()
    mt["cls"] = lab[G.bin_of(mt.s.values)]
    for nm, sub in (("all", mt), ("pre2010", mt[mt.year < 2010])):
        a_ = sub[sub.cls == "R"]
        b_ = sub[sub.cls == "N"]
        tbl = [[int((a_.frohlich == "normal").sum()), int((a_.frohlich != "normal").sum())],
               [int((b_.frohlich == "normal").sum()), int((b_.frohlich != "normal").sum())]]
        pf = stats.fisher_exact(tbl)[1] if min(sum(tbl[0]), sum(tbl[1])) > 0 else np.nan
        sec[f"S1_{nm}"] = dict(R_normal=tbl[0][0], R_total=sum(tbl[0]), N_normal=tbl[1][0], N_total=sum(tbl[1]),
                               share_R=tbl[0][0] / max(sum(tbl[0]), 1), share_N=tbl[1][0] / max(sum(tbl[1]), 1),
                               p_fisher_two=float(pf))
    # S3 families
    fam = L_.families("main")
    mb = majority_bin(P)
    F = pd.DataFrame(dict(family_id=mb.index, bin=mb.values))
    if mode == "real":
        F = F.merge(fam, on="family_id", how="left")
    else:
        ty = P[P.family_id > 0].groupby("family_id").cls.agg(lambda s: "swarm" if (s == "swarm").any() else "mainshock-aftershock")
        F = F.merge(fam[["family_id", "n"]], on="family_id", how="left")
        F["type"] = F.family_id.map(ty)
    F = F[(F.n >= 5) & F.type.isin(["swarm", "mainshock-aftershock"])]
    F = F[elig[F.bin.values]]
    s3 = []
    for kcfg, cfg in enumerate(G.configurations(lab)):
        c = cfg[F.bin.values]
        r_, n_ = F[c == "R"], F[c == "N"]
        if len(r_) and len(n_):
            s3.append((kcfg, (r_.type == "swarm").mean() - (n_.type == "swarm").mean(), len(r_), len(n_)))
        else:
            s3.append((kcfg, np.nan, len(r_), len(n_)))
    S3 = pd.DataFrame(s3, columns=["config", "diff", "nR", "nN"])
    valid_cfg = Ta.valid.values
    o3 = S3.iloc[0]
    v3 = S3[valid_cfg & S3["diff"].notna()]
    sec["S3"] = dict(diff=float(o3["diff"]), n_fam_R=int(o3.nR), n_fam_N=int(o3.nN),
                     testable=bool(o3.nR >= 10 and o3.nN >= 10),
                     p_one=float((v3["diff"] >= o3["diff"] - 1e-12).mean()),
                     frac_R=float((F[lab[F.bin.values] == "R"].type == "swarm").mean()),
                     frac_N=float((F[lab[F.bin.values] == "N"].type == "swarm").mean()))
    sec["S3"]["event_weighted_only"] = bool(np.sign(sec["S3"]["diff"]) != np.sign(Ra["delta"]))
    # S4 distance decay
    cen = G.centres()
    s4 = []
    for kcfg, cfg in enumerate(G.configurations(lab)):
        rp = cen[cfg == "R"]
        dist = np.min(np.abs(cen[:, None] - rp[None, :]), 1) if len(rp) else np.full(70, np.nan)
        use = elig & np.isin(cfg, ["R", "N"])
        s4.append(stats.spearmanr(m1[use], dist[use])[0])
    s4 = np.array(s4)
    vv = valid_cfg & np.isfinite(s4)
    sec["S4"] = dict(rho=float(s4[0]), p_one=float((s4[vv] <= s4[0] + 1e-12).mean()))
    # S5 Blanco Ridge
    br = elig & (lab == "N") & (cen >= 89.8) & (cen <= 185.5)
    on = elig & (lab == "N") & ~br
    sec["S5"] = dict(BR_mean_M1=float(np.nanmean(m1[br])), BR_bins=int(br.sum()), other_N_mean_M1=float(np.nanmean(m1[on])),
                     other_N_bins=int(on.sum()))
    # S6 b and productivity
    reg = pd.read_csv(G.CATS["v61"]["clu"] / "regions_zbz.csv").set_index("region").Mc.to_dict()
    eb = e[e.is_eq & e.abc & ~e.review_P1 & e.M.notna() & (e.d_bl <= G.D_AXIS) & e.inside & e.obs]
    eb_cls = lab[eb.bin.values]
    mR, mN = eb.M.values[eb_cls == "R"], eb.M.values[eb_cls == "N"]
    bR, bN = b_aki(mR, mc_maxc(mR)), b_aki(mN, mc_maxc(mN))
    bd = []
    for _ in range(500):
        x, y = rng.choice(mR, len(mR)), rng.choice(mN, len(mN))
        qx, qy = mc_maxc(x), mc_maxc(y)
        bd.append(b_aki(x, qx) - b_aki(y, qy))
    bd = np.array(bd)
    ch = e[e.in_analysis & e.linked & (e.parent_id >= 0)].groupby("parent_id").size() if "parent_id" in e else pd.Series(dtype=float)
    dm = P.M_zbz.values - P.zbz_region.map(reg).values
    par = P[(dm >= 1.0) & (dm < 2.0)].copy()
    par["off"] = par.ID.map(ch).fillna(0).values
    par["cls"] = lab[par.bin.values]
    pr, pn = par[par.cls == "R"].off.values, par[par.cls == "N"].off.values
    pdiff = np.array([rng.choice(pr, len(pr)).mean() - rng.choice(pn, len(pn)).mean() for _ in range(500)]) \
        if len(pr) and len(pn) else np.array([np.nan])
    sec["S6"] = dict(b_R=bR, b_N=bN, Mc_R=mc_maxc(mR), Mc_N=mc_maxc(mN), n_R=len(mR), n_N=len(mN),
                     b_diff_lo=float(np.nanpercentile(bd, 2.5)), b_diff_hi=float(np.nanpercentile(bd, 97.5)),
                     p_b=float(np.nanmean(bd <= 0)), prod_R=float(pr.mean()) if len(pr) else np.nan,
                     prod_N=float(pn.mean()) if len(pn) else np.nan, parents_R=len(pr), parents_N=len(pn),
                     p_prod=float(np.nanmean(pdiff >= 0)))
    # S7 depth (X9 window, depth_good)
    x9 = e.E0 & G.in_window(e, G.T_X9) & e.depth_good
    bsf = e.depth + e.surface_km
    s7 = {}
    for cut in (5.0, 6.0, 7.0):
        for layer, mk in (("crust", bsf <= cut), ("mantle", bsf > cut)):
            nn, kk, mm1 = m1_bins(e, x9 & mk)
            el = nn >= 15
            s7[f"{layer}_{cut:g}"] = dict(delta=G.delta(mm1, el, lab)[0], R_eligible=int((el & (lab == "R")).sum()),
                                          N_eligible=int((el & (lab == "N")).sum()), events=int((x9 & mk).sum()))
    sec["S7"] = s7
    # S8 Mendocino transform (descriptive; real labels only)
    if mode == "real":
        q = pd.read_parquet(G.WD1 / "paper_plan/q1_slip_style/tables/events_q1_v61.parquet",
                            columns=["ID", "seg", "event_set", "cls", "lon", "lat", "t"])
        q = q[(q.seg == "MFZ") & q.event_set & (q.t >= pd.Timestamp(G.T_OBS[0], tz="UTC")) &
              (q.t < pd.Timestamp(G.T_OBS[1], tz="UTC"))].copy()
        S = G.C.SECTIONS["MFZ"]
        q["s"], q["u"] = S.su(q.lon.values, q.lat.values)
        q["b10"] = np.floor(q.s / 10).astype(int)
        g8 = q.groupby("b10").agg(n=("ID", "size"), swarm=("cls", lambda c: int((c == "swarm").sum())))
        g8["M1"] = 100 * g8.swarm / g8.n
        g8 = g8[g8.n >= 30].reset_index()
        g8["s_centre_km"] = g8.b10 * 10 + 5
        g8.to_csv(out / "S8_mfz_bins10km.csv", index=False, float_format="%.2f")
        sec["S8"] = dict(events=len(q), bins_ge30=len(g8), swarm_share_all=float(100 * (q.cls == "swarm").mean()) if len(q) else np.nan,
                         M1_min=float(g8.M1.min()) if len(g8) else np.nan, M1_max=float(g8.M1.max()) if len(g8) else np.nan)
    # E1 strand obliquity
    st = pd.read_csv(G.GEOM / "mapridges_blanco_strands_su.csv")
    d = np.c_[st.s2 - st.s1, st.u2 - st.u1]
    d = d * np.sign(d[:, :1])
    ln = np.hypot(d[:, 0], d[:, 1])
    du = d / ln[:, None]
    vbar = (du * ln[:, None]).sum(0)
    vbar /= np.hypot(*vbar)
    nsouth = np.c_[du[:, 1], -du[:, 0]]
    nsouth = nsouth * np.where(nsouth[:, 1] < 0, 1, -1)[:, None]
    st["opening"] = nsouth @ vbar
    st["az_dev_deg"] = np.degrees(np.arctan2(du[:, 1], du[:, 0]) - np.arctan2(vbar[1], vbar[0]))
    st["M1"] = [100 * (P[(P.s >= a_) & (P.s <= b_)].cls == "swarm").mean() for a_, b_ in zip(st.s_lo, st.s_hi)]
    st["n"] = [int(((P.s >= a_) & (P.s <= b_)).sum()) for a_, b_ in zip(st.s_lo, st.s_hi)]
    sec["E1"] = dict(rho=float(stats.spearmanr(st.opening, st.M1)[0]))
    st.to_csv(out / "E1_strands.csv", index=False, float_format="%.4f")
    # BH over S2, S3, S4, S6 (b and productivity)
    ps = {"S2": Ra["S2"]["p"], "S3": sec["S3"]["p_one"], "S4": sec["S4"]["p_one"], "S6_b": sec["S6"]["p_b"],
          "S6_prod": sec["S6"]["p_prod"]}
    keys = [kk for kk in ps if np.isfinite(ps[kk])]
    pv = np.array([ps[kk] for kk in keys])
    o = np.argsort(pv)
    adj = np.empty(len(pv))
    adj[o] = np.minimum.accumulate((pv[o] * len(pv) / (np.arange(len(pv)) + 1))[::-1])[::-1]
    sec["BH"] = {kk: dict(p=float(pv[i]), q=float(min(adj[i], 1))) for i, kk in enumerate(keys)}
    # ---- write
    bins = pd.DataFrame(dict(bin=np.arange(70), bin_lo=G.edges()[:-1], bin_hi=G.edges()[1:], centre=cen, cls=lab,
                             zone=G.zone_of_bin("primary"), n=n.astype(int), n_swarm=k.astype(int), M1=m1,
                             eligible=elig, resid=arr["resid"], mshuf_mean_M1=arr["mshuf_mean"],
                             tshuf_mean_M1=arr["tshuf_mean"], d_mshuf=arr["d_b"]))
    bins.to_csv(out / "bins_primary.csv", index=False, float_format="%.4f")
    Ca.to_csv(out / "controls_option_a.csv", index=False, float_format="%.4f")
    Cb.to_csv(out / "controls_option_b.csv", index=False, float_format="%.4f")
    V.to_csv(out / "variants.csv", index=False, float_format="%.4f")
    Ta.to_csv(out / "shift_null_primary.csv", index=False, float_format="%.4f")
    Tra.to_csv(tab / "shift_null_residual.csv", index=False, float_format="%.4f")
    np.savez_compressed(tab / "draws.npz", boot2=b2a, boot1=b1a, tshuf=dts, mshuf_R=msR, mshuf_N=msN)
    res = dict(mode=mode, option_a=Ra, option_b=Rb, wording=dict(surebd_delta=float(sb.delta), surebd_p=float(sb.p_one),
               clamping_wording_allowed=wording_clamp, magnitude_ordering_wording_allowed=Ra["S2"]["wording_allowed"]),
               secondary=sec, n_tshuf=len(tsh), n_mshuf=len(msh))
    json.dump(res, open(out / "result.json", "w"), indent=1, default=float)
    print(json.dumps(dict(verdict_a=Ra["verdict"], fails_a=Ra["fails"], delta=Ra["delta"], p=Ra["p_one"],
                          verdict_b=Rb["verdict"]), indent=1, default=float))


if __name__ == "__main__":
    main()
