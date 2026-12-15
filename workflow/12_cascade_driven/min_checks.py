#!/usr/bin/env python3
"""Minimal design (D-B182, D-B187), stage B, label part: location-jitter intervals (RULES_minimal 6), checks 7c-7j,
known answers 7k and b-values (section 3), on the stage A labels of min_labels.py. No p-value, test or verdict: shares
with intervals only. Outputs are private data (v6.3 unpublished, v4B McBrearty's): never into git.

  python min_checks.py --stagea DIR --out DIR [--nproc 12]
  D-B205 (v4B places + v4B M primary for the swarm share):
  python min_checks.py --stagea DIR --out DIR --catalogs v4B_v4BM --checks-on v4B_v4BM --b-on none \
      --shares-all shares_all_4arms.csv
  Defaults reproduce the 2026-12-12 run (three catalogs, checks 7c-7j and b on v6.3, stage A shares_all.csv).
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import min_labels as L
import s1_common as C
import s1_cluster as K

V4B_INV = "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/s1_v4b/run_v4B_s1_input/inventory"
CATS = {"v6.3": ("/wd1/mdenolle_data/catalog_v6/v6.3_staging/catalog_b4_v6.3.csv", "v6.3/inventory"),
        "v6.1": ("/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv", "v6.1/inventory"),
        "v4B": ("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/s1_v4b/input/"
                "v4B_s1_input.csv", V4B_INV),
        # D-B205: v4B places + v4B M (s1_v4b_input.py --magnitude v4BM); same v4B inventory (no magnitude in it)
        "v4B_v4BM": ("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/s1_v4b/"
                     "input_v4BM/v4B_s1_input.csv", V4B_INV)}
KUNA = "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/literature/derived/kuna2019_si_table2.csv"
NJIT, NDEG = 100, 20
SEEDJ = {"v6.3": 7300000, "v6.1": 7100000, "v4B": 5000000,   # jitter seed = SEEDJ + 1000 * seg index + 100 * scale + k
         "v4B_v4BM": 5200000}
SEEDH = 8300000                                                 # degradation draw k: SEEDH + 1000 * seg index + k
LOG10E = np.log10(np.e)
SHARES = L.LABELS + ["clustered"]


def sigma(g):
    """1-sigma epicentral error per coordinate (km): sigma_loc(h_max, h_min); v4B: sigma_loc_Mcs, else sigma_loc_McC.
    Missing values take the segment median (as s1_common.make_seg)."""
    if "sigma_loc_Mcs" in g:
        s = np.where(np.isfinite(g.sigma_loc_Mcs.values), g.sigma_loc_Mcs.values, g.sigma_loc_McC.values)
    else:
        s = C.sigma_loc(g.h_max.values, g.h_min.values)
    return np.where(np.isfinite(s), s, np.nanmedian(s)), int((~np.isfinite(s)).sum())


def build(E, ep, gp, segs=C.SEG_ORDER, **opt):
    S = {}
    for s in segs:
        g, tab = L.prep(E, s, ep, gp, **opt)
        if g.inL.any():
            S[s] = (g, tab)
    return S


def _nnd(a):
    return a["seg"], *L.nnd(a["t"], a["x"], a["y"], a["M"], a["df"])


def arrays(g):
    return dict(t=g.tday.values, x=g.x.values, y=g.y.values, M=g.M.values.astype(float), inL=g.inL.values)


def variant(name, check, S, P, thr=None, df=K.DF, shift=0.0, rule=1):
    """Labels on every segment of S; thr None = pooled GMM threshold refitted (all segments of S except MSH)."""
    NN = {s: (par, le) for s, par, le in P.imap_unordered(_nnd, [dict(seg=s, df=df, **arrays(g)) for s, (g, _) in
                                                                   S.items()])}
    if thr is None:
        thr = K.gmm_threshold(np.concatenate([NN[s][1][S[s][0].inL.values] for s in S if s != "MSH"]))
    rows, labs = [], {}
    for s in [x for x in C.SEG_ORDER if x in S]:
        g, tab = S[s]
        a = arrays(g)
        cid, ctype, crole, cl, _, _ = L.label(a["t"], a["x"], a["y"], a["M"], a["inL"], thr + shift, *NN[s], rule=rule)
        rng = np.random.default_rng(L.SEED0[name] + 1000 * C.SEG_ORDER.index(s))
        rows.append(dict(check=check, catalog=name, seg=s, role=C.role(s), n_L=int(a["inL"].sum()),
                         Mc_s=float(tab.Mc_s.iloc[0]), n_epochs=len(tab), threshold=thr + shift, df=df, rule=rule,
                         n_M_filled=int((g.M_filled.values & a["inL"]).sum()), **L.shares(ctype, a["inL"]),
                         **L.boot(cid, ctype, a["inL"], rng),
                         n_swarm_clusters=sum(r["type"] == "swarm" and r["n_L"] > 0 for r in cl)))
        labs[s] = (g, cid, ctype, pd.DataFrame(cl))
    return rows, labs, thr


def jitter_job(a):
    rng = np.random.default_rng(a["seed"])
    x = a["x"] + rng.normal(0.0, 1.0, len(a["x"])) * a["sd"]
    y = a["y"] + rng.normal(0.0, 1.0, len(a["y"])) * a["sd"]
    cid, ctype, _, _, _, _ = L.label(a["t"], x, y, a["M"], a["inL"], a["thr"])
    return dict(catalog=a["name"], check=a["check"], seg=a["seg"], scale=a["scale"], draw=a["k"], seed=a["seed"],
                **L.shares(ctype, a["inL"]))


def summary(D, by, lo, hi):
    """lo/median/hi of every share over the draws, one row per group and label."""
    rows = []
    for key, d in D.groupby(by):
        for k in SHARES:
            v = d[f"share_{k}"].values
            rows.append(dict(zip(by, key), label=k, n_draws=len(v), lo=float(lo(v)), median=float(np.median(v)),
                             hi=float(hi(v))))
    return pd.DataFrame(rows)


def b_unit(M, Mc, units, rng, nboot=L.NBOOT):
    """Aki-Utsu b (continuous M) and its cluster-bootstrap 2.5-97.5 %; units: cluster or single event of each value."""
    if len(M) < 2:
        return dict(n=len(M), b=np.nan, lo=np.nan, hi=np.nan)
    u, inv = np.unique(units, return_inverse=True)
    sm, cn = np.bincount(inv, weights=M - Mc), np.bincount(inv).astype(float)
    idx = rng.integers(0, len(u), size=(nboot, len(u)))
    with np.errstate(divide="ignore", invalid="ignore"):
        bb = LOG10E / (sm[idx].sum(1) / cn[idx].sum(1))
    return dict(n=len(M), b=float(LOG10E / np.mean(M - Mc)), lo=float(np.nanquantile(bb, 0.025)),
                hi=float(np.nanquantile(bb, 0.975)))


def b_values(name, labs, out):
    rows = []
    for s, (g, cid, ctype, _) in labs.items():
        inL = g.inL.values
        M, Mc, t = g.M.values[inL], g.Mc_e.values[inL], g.tday.values[inL]
        unit = np.where(cid[inL] >= 0, cid[inL], -1 - np.arange(inL.sum()))
        lab = ctype[inL]
        for k in ["all", "swarm", "mainshock-aftershock", "background"]:
            m = np.ones(len(M), bool) if k == "all" else lab == k
            rng = np.random.default_rng(9300000 + 1000 * C.SEG_ORDER.index(s) + len(rows))
            au = b_unit(M[m], Mc[m], unit[m], rng)
            o = np.argsort(t[m], kind="stable")
            d = np.diff(M[m][o])
            keep = d >= 0.2
            bp = b_unit(d[keep], 0.2, unit[m][o][1:][keep], rng)      # a difference belongs to its later event's unit
            rows.append(dict(catalog=name, seg=s, role=C.role(s), label=k, n_aki=au["n"], b_aki=au["b"],
                             b_aki_lo=au["lo"], b_aki_hi=au["hi"], n_bpos=bp["n"], b_pos=bp["b"], b_pos_lo=bp["lo"],
                             b_pos_hi=bp["hi"]))
    pd.DataFrame(rows).to_csv(out / "b_values.csv", index=False)


def utcday(td):
    return L.utc(td).str.slice(0, 10)


def known(name, rule, labs, kuna, ep, gp):
    """7k: Axial 2015-04-24, the Gorda plate 2014-03-10 Mw 6.8 sequence, Kuna et al. (2019) recall."""
    rows = []
    g, cid, ctype, cl = labs["AX"]
    m = g.inL.values & (utcday(g.tday.values) == "2015-04-24")
    cc = pd.Series(cid[m]).value_counts()
    rows.append(dict(catalog=name, rule=rule, case="AX 2015-04-24 UTC", n_L=int(m.sum()),
                     **{f"n_{k}": int((ctype[m] == k).sum()) for k in L.LABELS},
                     clusters=";".join(f"{c}:{cl.type[c] if c >= 0 else 'single'}:{cl.n_members[c] if c >= 0 else 1}"
                                       f":{n}" for c, n in cc.items())))
    g, cid, ctype, cl = labs["GP"]
    m = np.where(g.inL.values & (utcday(g.tday.values) == "2014-03-10"))[0]
    i = m[np.argmax(g.M.values[m])]
    c = cid[i]
    rows.append(dict(catalog=name, rule=rule, case="GP 2014-03-10 largest event", n_L=int(cl.n_L[c]) if c >= 0 else 1,
                     largest_M_day=float(g.M.values[i]), largest_ID=g.ID.values[i],
                     cluster_type=cl.type[c] if c >= 0 else "background (single)",
                     n_members=int(cl.n_members[c]) if c >= 0 else 1, Mmax=float(cl.Mmax[c]) if c >= 0 else np.nan,
                     dM=float(cl.dM[c]) if c >= 0 else np.nan, frac_before=float(cl.get("frac_before", [np.nan])[c])
                     if c >= 0 else np.nan, mean_leaf_depth=float(cl.get("mean_leaf_depth", [np.nan])[c])
                     if c >= 0 else np.nan))
    g, cid, ctype, cl = labs["BL"]
    tb, lb = g.tday.values[g.inL.values], ctype[g.inL.values]
    ex, _ = C.epochs_and_gaps("BL", ep, gp)
    per = []
    for r in kuna.itertuples():
        t0 = C.day(" ".join(str(r.first_event_utc).replace("/", "-").split()))
        near = np.abs(tb - t0) <= 1.0 / 24
        per.append(dict(catalog=name, rule=rule, kuna_id=r.id, first_event_utc=r.first_event_utc,
                        n_events_kuna=r.n_events, n_BL_1h=int(near.sum()), n_swarm_1h=int((lb[near] == "swarm").sum()),
                        n_clustered_1h=int((lb[near] != "background").sum()),
                        in_gap=any(a <= t0 < b for a, b in ex), in_window=C.window("BL")[0] <= t0 < C.window("BL")[1]))
    per = pd.DataFrame(per)
    rec = dict(catalog=name, rule=rule, n_listed=len(per), n_found_swarm=int((per.n_swarm_1h > 0).sum()),
               n_found_clustered=int((per.n_clustered_1h > 0).sum()), n_no_BL_event_1h=int((per.n_BL_1h == 0).sum()),
               n_in_gap=int(per.in_gap.sum()), n_outside_window=int((~per.in_window).sum()))
    rec["recall_swarm"] = rec["n_found_swarm"] / rec["n_listed"]
    rec["recall_clustered"] = rec["n_found_clustered"] / rec["n_listed"]
    return rows, rec, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stagea", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nproc", type=int, default=12)
    ap.add_argument("--catalogs", nargs="+", default=["v6.3", "v6.1", "v4B"], choices=sorted(CATS))
    ap.add_argument("--checks-on", default="v6.3", help="catalog of checks 7c-7j (RULES_minimal 7; D-B205: the "
                    "primary arm v4B_v4BM)")
    ap.add_argument("--b-on", default="v6.3", help="catalog of the b-values, or none")
    ap.add_argument("--shares-all", default="shares_all.csv", help="stage A table under --stagea for the sanity "
                    "check (its rows of --catalogs)")
    a = ap.parse_args()
    if a.checks_on not in a.catalogs:
        raise SystemExit(f"--checks-on {a.checks_on} is not among --catalogs {a.catalogs}")
    w0, root, out = time.time(), Path(a.stagea), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kuna = pd.read_csv(KUNA)
    checks, jit, ka, kr, kp, timing, nfilled = [], [], [], [], [], {}, {}
    mc_t = sig_t = mcc = dsum = None
    cats = {n: CATS[n] for n in a.catalogs}
    with Pool(a.nproc) as P:
        for name, (csv, inv) in cats.items():
            inv = Path(inv) if inv.startswith("/") else root / inv
            ep, gp = pd.read_csv(inv / "epochs.csv"), pd.read_csv(inv / "gaps.csv")
            E = C.load_events(csv)
            S = build(E, ep, gp)
            base, labs, thr = variant(name, "base", S, P)
            checks += base
            r2, labs2, _ = variant(name, "7e second typing rule", S, P, thr=thr, rule=2)
            checks += r2
            for rule, lb in ((1, labs), (2, labs2)):
                rows, rec, per = known(name, rule, lb, kuna, ep, gp)
                ka += rows
                kr.append(rec)
                kp.append(per)
            if name == a.b_on:
                b_values(name, labs, out)
            # location jitter, x1 (interval) and x2 (check); history jittered too; threshold fixed
            jobs = []
            for s, (g, _) in S.items():
                sd, nfill = sigma(g)
                nfilled[f"{name} {s}"] = nfill
                for scale in (1, 2):
                    for k in range(NJIT):
                        jobs.append(dict(name=name, check="jitter", seg=s, scale=scale, k=k, thr=thr, sd=scale * sd,
                                         seed=SEEDJ[name] + 1000 * C.SEG_ORDER.index(s) + 100 * scale + k, **arrays(g)))
            jit += list(P.imap_unordered(jitter_job, jobs, chunksize=4))
            timing[f"{name}_done_s"] = time.time() - w0
            if name != a.checks_on:
                continue
            # 7c Mc + 0.3; 7d df and threshold; 7f events without M; 7g common Mc; threshold fixed unless refitted
            checks += variant(name, "7c Mc+0.3", build(E, ep, gp, mc_shift=0.3), P, thr=thr)[0]
            for df in (1.3, 2.0):
                checks += variant(name, f"7d df {df} (threshold refitted)", S, P, df=df)[0]
            for sh in (-0.5, 0.5):
                checks += variant(name, f"7d threshold {sh:+.1f}", S, P, thr=thr, shift=sh)[0]
            En = C.load_events(csv, keep_nomag=True)
            checks += variant(name, "7f events without M at Mc(s,e)", build(En, ep, gp), P, thr=thr)[0]
            mcc = float(C.mc_table(E, ep_tab=ep, gap_tab=gp).Mc_C.iloc[0])
            checks += variant(name, f"7g common Mc_C {mcc:.2f}", build(E, ep, gp, mc_fix=mcc), P, thr=thr)[0]
            # 7h matched degradation: AX, BL, MTJ, GS thinned to the largest Mc_s of GR, GP, MFZ and jittered up to
            # their largest median sigma_loc; 20 draws; threshold fixed
            ref = ["GR", "GP", "MFZ"]
            mc_t = max(float(S[s][1].Mc_s.iloc[0]) for s in ref)
            sig_t = max(float(np.median(sigma(S[s][0])[0][S[s][0].inL.values])) for s in ref)
            jobs = []
            for s, (g, _) in build(E, ep, gp, segs=["AX", "BL", "MTJ", "GS"], mc_floor=mc_t).items():
                own = sigma(g)[0]
                extra = np.sqrt(np.maximum(sig_t ** 2 - own ** 2, 0.0))
                jobs += [dict(name=name, check=f"7h degraded to Mc {mc_t:.2f}, sigma {sig_t:.2f} km", seg=s, scale=1,
                              k=k, thr=thr, sd=extra, seed=SEEDH + 1000 * C.SEG_ORDER.index(s) + k, **arrays(g))
                         for k in range(NDEG)]
            deg = pd.DataFrame(list(P.imap_unordered(jitter_job, jobs)))
            deg.to_csv(out / "degradation_draws.csv", index=False)
            dsum = summary(deg, ["catalog", "check", "seg"], np.min, np.max)
            # 7i permanent-station subset (threshold refitted on it); 7j GS without region "Other onshore"
            checks += variant(name, "7i permanent subset M>=2.6 (threshold refitted)",
                              build(E, ep, gp, segs=["AX", "BL", "MTJ", "GS"], mc_floor=2.6), P)[0]
            Ej = E[~(E.seg.eq("GS") & E.region.eq("Other onshore"))]
            checks += variant(name, "7j GS without Other onshore", build(Ej, ep, gp, segs=["GS"]), P, thr=thr)[0]
            timing[f"{name}_checks_done_s"] = time.time() - w0
    ck = pd.DataFrame(checks)
    ck.to_csv(out / "checks.csv", index=False)
    if dsum is not None:
        dsum.to_csv(out / "degradation.csv", index=False)
    J = pd.DataFrame(jit).sort_values(["catalog", "seg", "scale", "draw"])
    J.to_csv(out / "jitter_draws.csv", index=False)
    js = summary(J, ["catalog", "seg", "scale"], lambda v: np.quantile(v, 0.025), lambda v: np.quantile(v, 0.975))
    js = js.pivot_table(index=["catalog", "seg", "label"], columns="scale", values=["lo", "median", "hi"])
    js.columns = [f"x{s}_{q}" for q, s in js.columns]
    js = js.reset_index()[["catalog", "seg", "label"] + [f"x{s}_{q}" for s in (1, 2) for q in ("lo", "median", "hi")]]
    js.to_csv(out / "jitter.csv", index=False)
    pd.DataFrame(ka).to_csv(out / "known_answers.csv", index=False)
    pd.DataFrame(kr).to_csv(out / "kuna_recall.csv", index=False)
    pd.concat(kp).to_csv(out / "kuna_per_swarm.csv", index=False)
    # the one sanity check: with every check off, the share and bootstrap columns of stage A shares_all.csv
    A = pd.read_csv(root / a.shares_all)
    A = A[A.catalog.isin(a.catalogs)]
    B = pd.read_csv(out / "checks.csv")
    B = B[B.check.eq("base")]
    cols = [c for c in A.columns if not c.startswith("shuf_")]
    m = A[cols].merge(B[cols], on=["catalog", "seg"], how="outer", suffixes=("_A", "_B"), indicator=True)
    bad = [c for c in cols if c not in ("catalog", "seg") and not m[f"{c}_A"].equals(m[f"{c}_B"])]
    same = bool(m._merge.eq("both").all() and not bad)
    meta = dict(stagea=str(root), out=str(out), code_commit=L.git("rev-parse", "HEAD"),
                script_md5=L.md5(__file__), min_labels_md5=L.md5(L.__file__),
                script_dirty=bool(L.git("status", "--porcelain", "--", Path(__file__).name, Path(L.__file__).name)),
                rules_md5=L.md5(L.HERE / "RULES_minimal.md"), kuna=KUNA, kuna_md5=L.md5(KUNA),
                catalogs={n: dict(path=c, md5=L.md5(c)) for n, (c, _) in cats.items()},
                checks_on=a.checks_on, b_on=a.b_on, shares_all=str(root / a.shares_all),
                sanity=dict(reproduces_stageA_shares_all=same, columns_compared=cols, columns_differing=bad,
                            rows=int(len(m))),
                seeds=dict(bootstrap="stage A seeds (SEED0 + 1000 * SEG_ORDER index)", jitter=SEEDJ,
                           jitter_rule="SEEDJ + 1000 * seg index + 100 * scale + draw", degradation=SEEDH,
                           b_bootstrap="9300000 + 1000 * seg index + row count"),
                h_target=dict(mc=mc_t, sigma_km=sig_t), mc_C=mcc, sigma_loc_filled_with_segment_median=nfilled,
                nproc=a.nproc, timing=timing,
                wall_s=time.time() - w0, written=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps(dict(sanity=same, bad=bad, wall_s=meta["wall_s"])))


if __name__ == "__main__":
    main()
