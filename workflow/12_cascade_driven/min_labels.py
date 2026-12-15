#!/usr/bin/env python3
"""Minimal design (D-B182), stage A: nearest-neighbour event labels and swarm share per segment
(RULES_minimal.md sections 3-4 and the label bootstrap of section 6, revision after D-B187; no b-values, no ETAS
side, no location jitter, no checks of section 7).

One catalog per call of `run`; `combine` writes shares_all.csv over the catalog folders. Outputs are private data
(v6.3 unpublished, v4B McBrearty's): write them only under the study's minimal/ folder, never into git.

  python min_labels.py run --catalog CSV --name v6.3 --label "..." --epochs epochs.csv --gaps gaps.csv --out DIR
  D-B206 variants (RULES_minimal 10): add --thr-mode segment and/or --rmax-km 10 to run
  D-B207 (RULES_minimal 10): add --rmax-rupture to --rmax-km 10: a link is kept up to max(10 km, L(M_parent))
  python min_labels.py combine --root DIR [--names ...] [--out-name shares_all.csv] [--crossref-name db183_crossref.csv]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import s1_common as C
import s1_cluster as K

NBOOT, NSHUF, NPROC = 1000, 20, 24
SEED0 = {"v6.3": 6300000, "v6.1": 6100000, "v4B": 4000000,   # seed = SEED0 + 1000 * segment index (+ 1 + k: shuffle k)
         "v4B_v4BM": 4200000}   # D-B205: v4B places + v4B M (the "v4B" name stays v4B places + v6.1 M)
LABELS = ["background", "multiplet", "swarm", "mainshock-aftershock"]
HERE = Path(__file__).resolve().parent


# Copied from workflow/06_analysis/v4_clusters_zbz.py (git blob e29dda89b471b96df69589632baad9b93ce6499f, lines 368-409);
# not imported because that module reads mag_paths at import time. classify keeps only its n >= 5 branch: clusters of
# 2-4 members are multiplets whatever dM is (RULES_minimal 4).
def tree_metrics(members, parent, linked, m):
    pos = {g: k for k, g in enumerate(members)}
    n = len(members)
    depth, nchild, par_local = np.zeros(n, int), np.zeros(n, int), np.full(n, -1)
    for k, g in enumerate(members):
        p = parent[g]
        if linked[g] and p in pos:
            par_local[k] = pos[p]
            depth[k] = depth[pos[p]] + 1
            nchild[pos[p]] += 1
    leaves = nchild == 0
    imax = int(np.nanargmax(m[members]))
    return dict(mean_leaf_depth=float(depth[leaves].mean()) if leaves.any() else 0.0,
                main_offspring_frac=float((par_local == imax).sum() / max(n - 1, 1)), imax_local=imax)


def classify(dM, frac_before, tm):
    s1, s2 = dM < 0.5, frac_before >= 0.2
    s3 = (tm["mean_leaf_depth"] >= 2.0) and (tm["main_offspring_frac"] < 0.5)
    return ("swarm" if (s1 + s2 + s3) >= 2 else "mainshock-aftershock"), (s1, s2, s3)


def prep(E, seg, ep_tab, gap_tab, mc_shift=0.0, mc_fix=None, mc_floor=None):
    """History + L_s of one segment, time order; Mc per epoch (RULES_minimal 3). Stage B checks (all off by default):
    mc_shift adds to every epoch Mc (7c), mc_fix sets one Mc for every epoch (7g), mc_floor raises each epoch Mc to at
    least that value (7h, 7i). Events without M (E from load_events(keep_nomag=True), 7f) enter at Mc(s, e), history
    ones at the history Mc."""
    T0, T1 = C.window(seg)
    ex, edges = C.epochs_and_gaps(seg, ep_tab, gap_tab)
    g = E[(E.seg == seg) & (E.tday >= T0 - C.HIST_DAYS) & (E.tday < T1)]
    t, M = g.tday.values, g.M.values.astype(float)
    ingap = np.zeros(len(g), bool)
    for a, b in ex:
        ingap |= (t >= a) & (t < b)
    inw = (t >= T0) & ~ingap
    ep = np.where(t >= T0, np.searchsorted(edges, t, side="right") - 1, -1)
    ne = len(edges) - 1
    raw = np.array([C.mc_maxc(M[inw & (ep == e)]) for e in range(ne)])
    mcs = float(np.nanmax(raw)) if np.isfinite(raw).any() else np.nan
    used = np.where(np.isfinite(raw), raw, mcs)
    if mc_fix is not None:
        used = np.full(ne, float(mc_fix))
    if mc_floor is not None:
        used = np.maximum(used, float(mc_floor))
    used = used + mc_shift
    mch = float(np.nanmax(used)) if np.isfinite(used).any() else np.nan     # history Mc; equals Mc_s by default
    mce = np.where(ep >= 0, used[np.maximum(ep, 0)], np.nan)
    nomag = ~np.isfinite(M)
    M = np.where(nomag, np.where(t >= T0, mce, mch), M)
    inL = inw & (M >= mce - 1e-9)
    hist = (t < T0) & (M >= mch - 1e-9)       # no gap table covers the history year (s1_epochs: gaps inside W_s only)
    k = inL | hist
    s = g[k].assign(epoch=ep[k], Mc_e=mce[k], inL=inL[k], M=M[k], M_filled=nomag[k])
    s = s.sort_values("tday", kind="stable").reset_index(drop=True)
    tab = pd.DataFrame(dict(seg=seg, epoch=np.arange(ne), t0=edges[:-1], t1=edges[1:],
                            open_days=[e1 - e0 - sum(max(0.0, min(b, e1) - max(a, e0)) for a, b in ex)
                                       for e0, e1 in zip(edges[:-1], edges[1:])],
                            n_with_M=[int((inw & (ep == e)).sum()) for e in range(ne)], Mc_e_own=raw, Mc_e_used=used,
                            n_L=[int((inL & (ep == e)).sum()) for e in range(ne)], Mc_s=mch,
                            Mc_s_segment_mc=C.segment_mc(E, seg, ep_tab=ep_tab, gap_tab=gap_tab)))
    if s.inL.any():
        s["x"], s["y"] = C.project(s.lon.values, s.lat.values, s.lon[s.inL].median(), s.lat[s.inL].median())
    else:
        s["x"], s["y"] = 0.0, 0.0
    return s, tab


def nnd(t, x, y, M, df=K.DF):
    return K.nearest_neighbour(t, x, y, M, df=df, chunk=500)        # chunk only sets memory, not the result


def link_km(x, y, par):
    """Epicentral parent-child distance (km) of each event's nearest-neighbour link, before the RMIN floor of the NND
    (the same projected x, y); NaN where there is no parent."""
    d = np.full(len(par), np.nan)
    j = np.where(par >= 0)[0]
    d[j] = np.hypot(x[j] - x[par[j]], y[j] - y[par[j]])
    return d


def rup_km(M):
    """D-B207: subsurface rupture length (km) of Wells and Coppersmith (1994), all mechanisms,
    log10 L = -2.44 + 0.59 M (doi:10.1785/BSSA0840040974); about 6.4 km at M 5.5, 10 km at M 5.83, 37 km at M 6.8."""
    return 10.0 ** (-2.44 + 0.59 * np.asarray(M, float))


def cut_km(M, par, rmax, rup=False):
    """Largest kept parent-child distance of each event's link: rmax (D-B206, a scalar), or with rup (D-B207)
    max(rmax, L(M_parent)) per event, M_parent the arm's own magnitude of the parent (history parents included);
    NaN where there is no parent."""
    if rmax is None or not rup:
        return rmax
    c = np.full(len(par), np.nan)
    j = np.where(par >= 0)[0]
    c[j] = np.maximum(float(rmax), rup_km(M[par[j]]))
    return c


def label(t, x, y, M, inL, thr, par=None, le=None, rule=1, df=K.DF, rmax=None, rup=False):
    """NND (unless given), links below thr, components, typing. Returns per-event (cluster id, type, role), cluster
    rows, par, le. rule 1: the 2-of-3 rule (classify); rule 2 (check 7e): swarm when the mean leaf depth is >= 5.
    rmax (D-B206, RULES_minimal 10): links whose parent-child epicentral distance exceeds rmax km are removed before
    the components are formed, whatever their eta; the child then roots its own cluster with the links below it, or is
    a single event. The tree metrics use the kept links only. None: no cut (the stage A rule). rup (D-B207): the cut
    of each link is max(rmax, L(M_parent)) (cut_km) instead of rmax."""
    n = len(t)
    if par is None:
        par, le = nnd(t, x, y, M, df)
    link = np.isfinite(le) & (le < thr) & (par >= 0)
    if rmax is not None:
        link &= link_km(x, y, par) <= cut_km(M, par, rmax, rup)
    ii = np.where(link)[0]
    _, comp = connected_components(coo_matrix((np.ones(len(ii)), (ii, par[ii])), shape=(n, n)), directed=False)
    size = np.bincount(comp, minlength=n)
    cid, ctype, crole = np.full(n, -1), np.full(n, "background", dtype=object), np.full(n, "background", dtype=object)
    rows = []
    for k, c in enumerate(sorted(set(comp[size[comp] >= 2]), key=lambda c: np.argmax(comp == c))):
        mem = np.where(comp == c)[0]
        ms = np.sort(M[mem])[::-1]
        dM = float(ms[0] - ms[1])
        row = dict(cluster_id=k, n_members=len(mem), n_L=int(inL[mem].sum()), dM=dM, Mmax=float(ms[0]),
                   t_first=t[mem[0]], t_last=t[mem[-1]])
        if len(mem) <= 4:
            typ, rl = "multiplet", np.full(len(mem), "multiplet", dtype=object)
        else:
            tm = tree_metrics(mem, par, link, M)
            j = tm["imax_local"]
            typ, fl = classify(dM, j / len(mem), tm)
            if rule == 2:
                typ = "swarm" if tm["mean_leaf_depth"] >= 5.0 else "mainshock-aftershock"
            rl = np.full(len(mem), typ, dtype=object)
            if typ == "mainshock-aftershock":
                rl[:j], rl[j], rl[j + 1:] = "foreshock", "mainshock", "aftershock"
            row.update(frac_before=j / len(mem), mean_leaf_depth=tm["mean_leaf_depth"],
                       main_offspring_frac=tm["main_offspring_frac"], S1=fl[0], S2=fl[1], S3=fl[2], i_largest=mem[j])
        row["type"] = typ
        cid[mem], ctype[mem], crole[mem] = k, typ, rl
        rows.append(row)
    return cid, ctype, crole, rows, par, le


def shares(ctype, inL):
    lab = ctype[inL]
    n = max(len(lab), 1)
    d = {f"share_{k}": float((lab == k).sum() / n) for k in LABELS}
    d["share_clustered"] = 1.0 - d["share_background"]
    return d


def boot(cid, ctype, inL, rng):
    """2.5 and 97.5 % of NBOOT draws; units: clusters restricted to their L_s events, and single L_s events."""
    c, ty = cid[inL], ctype[inL]
    keys = np.where(c >= 0, c, -1 - np.arange(len(c)))          # singles get their own unit
    u, inv = np.unique(keys, return_inverse=True)
    w = np.bincount(inv).astype(float)
    lab = np.array([LABELS.index(x) for x in pd.Series(ty).groupby(inv).first().values])
    idx = rng.integers(0, len(u), size=(NBOOT, len(u)))
    tot = w[idx].sum(1)
    out = {}
    for k, name in enumerate(LABELS):
        q = np.quantile((w * (lab == k))[idx].sum(1) / tot, [0.025, 0.975])
        out[f"share_{name}_lo"], out[f"share_{name}_hi"] = float(q[0]), float(q[1])
    q = np.quantile(1 - (w * (lab == 0))[idx].sum(1) / tot, [0.025, 0.975])
    out["share_clustered_lo"], out["share_clustered_hi"] = float(q[0]), float(q[1])
    return out


def nnd_job(a):
    c0 = time.process_time()
    par, le = nnd(a["t"], a["x"], a["y"], a["M"])
    return a["seg"], par, le, time.process_time() - c0


def shuffle_job(a):
    """Times of L_s events permuted within each epoch; places, magnitudes and history unchanged; real threshold."""
    c0 = time.process_time()
    rng = np.random.default_rng(a["seed"])
    t = a["t"].copy()
    for e in np.unique(a["epoch"][a["inL"]]):
        i = np.where(a["inL"] & (a["epoch"] == e))[0]
        t[i] = t[rng.permutation(i)]
    o = np.argsort(t, kind="stable")
    cid, ctype, _, rows, par, le = label(t[o], a["x"][o], a["y"][o], a["M"][o], a["inL"][o], a["thr"],
                                         rmax=a.get("rmax"), rup=a.get("rup", False))   # D-B207: shuffled parent's M
    d = dict(seg=a["seg"], shuffle=a["k"], seed=a["seed"], **shares(ctype, a["inL"][o]),
             n_swarm_clusters=sum(r["type"] == "swarm" and r["n_L"] > 0 for r in rows))
    if a.get("rule2"):                          # D-B206 variants: the second typing rule on the same clusters
        _, ct2, _, rows2, _, _ = label(t[o], a["x"][o], a["y"][o], a["M"][o], a["inL"][o], a["thr"], par, le,
                                       rule=2, rmax=a.get("rmax"), rup=a.get("rup", False))
        d.update({f"{k}_r2": v for k, v in shares(ct2, a["inL"][o]).items()},
                 n_swarm_clusters_r2=sum(r["type"] == "swarm" and r["n_L"] > 0 for r in rows2))
    d["cpu_s"] = time.process_time() - c0
    return d


def md5(p):
    return C.md5(p)


def git(*a):
    return subprocess.run(["git", "-C", str(HERE), *a], capture_output=True, text=True).stdout.strip()


def utc(td):
    return (C.EPOCH + pd.to_timedelta(np.asarray(td, float), unit="D")).astype(str)


def run(a):
    w0, c0 = time.time(), time.process_time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ep_tab, gap_tab = pd.read_csv(a.epochs), pd.read_csv(a.gaps)
    E = C.load_events(a.catalog)
    if "magnitude_source" in pd.read_csv(a.catalog, nrows=0).columns:
        E = E.merge(pd.read_csv(a.catalog, usecols=["ID", "magnitude_source"]), on="ID", how="left")
    S, tabs = {}, []
    for s in C.SEG_ORDER:
        S[s], tb = prep(E, s, ep_tab, gap_tab)
        tabs.append(tb)
    mct = pd.concat(tabs, ignore_index=True)
    mct.to_csv(out / "mc_epochs.csv", index=False)
    segs = sorted([s for s in C.SEG_ORDER if S[s].inL.any()], key=lambda s: -len(S[s]))
    jobs = [dict(seg=s, t=S[s].tday.values, x=S[s].x.values, y=S[s].y.values, M=S[s].M.values.astype(float))
            for s in segs]
    cpu = 0.0
    with Pool(a.nproc) as P:
        for s, par, le, c in P.imap_unordered(nnd_job, jobs):
            S[s]["nn_par"], S[s]["nn_le"], cpu = par, le, cpu + c
    pool = np.concatenate([S[s].nn_le.values[S[s].inL.values] for s in segs if s != "MSH"])
    thr = K.gmm_threshold(pool)
    if not np.isfinite(thr):
        raise SystemExit("pooled GMM threshold could not be fitted: stop and trace")
    # D-B206 (RULES_minimal 10): --thr-mode segment uses each segment's own GMM threshold on its L_s log10 eta (the
    # thr_segment of shares.csv); --rmax-km cuts longer links. Both off by default: the stage A rule.
    variant = a.thr_mode == "segment" or a.rmax_km is not None
    rup = bool(a.rmax_rupture)                  # D-B207: cut = max(rmax_km, L(M_parent)); off by default
    if rup and a.rmax_km is None:
        raise SystemExit("--rmax-rupture needs --rmax-km (the floor of the cut, 10 km under D-B207)")
    lk, lp = [], []                             # D-B207 side tables: kept links over rmax_km, parents with L > rmax_km
    thr_use, errors = {}, []
    for s in segs:
        thr_use[s] = (K.gmm_threshold(S[s].nn_le.values[S[s].inL.values]) if a.thr_mode == "segment" else thr)
        if not np.isfinite(thr_use[s]):
            errors.append(dict(seg=s, n_L=int(S[s].inL.sum()), error="segment GMM threshold could not be fitted "
                               "(s1_cluster.gmm_threshold returned NaN: fewer than 20 finite log10 eta, zero spread or "
                               "an empty component); segment not labelled, no value substituted"))
    segs = [s for s in segs if np.isfinite(thr_use[s])]
    ev, cl, sh, top, sane = [], [], [], [], []
    for s in segs:
        g = S[s]
        inL = g.inL.values
        Mf = g.M.values.astype(float)
        cid, ctype, crole, rows, par, le = label(g.tday.values, g.x.values, g.y.values, Mf, inL,
                                                 thr_use[s], g.nn_par.values, g.nn_le.values, rmax=a.rmax_km, rup=rup)
        si = C.SEG_ORDER.index(s)
        seed = SEED0[a.name] + 1000 * si
        d = dict(seg=s, role=C.role(s), n_L=int(inL.sum()), n_hist=int((~inL).sum()),
                 Mc_s=float(mct[mct.seg == s].Mc_s.iloc[0]),
                 Mc_s_segment_mc=float(mct[mct.seg == s].Mc_s_segment_mc.iloc[0]),
                 n_epochs=int((mct.seg == s).sum()), n_epochs_own_Mc=int(np.isfinite(mct[mct.seg == s].Mc_e_own).sum()),
                 thr_segment=K.gmm_threshold(le[inL]), boot_seed=seed, **shares(ctype, inL),
                 **boot(cid, ctype, inL, np.random.default_rng(seed)))
        for k in ("swarm", "mainshock-aftershock", "multiplet"):
            d[f"n_{k}_clusters"] = sum(r["type"] == k and r["n_L"] > 0 for r in rows)
        if "magnitude_source" in g:
            d["n_L_M_v41_converged"] = int((g.magnitude_source.values[inL] == "v4.1_converged").sum())
        if variant:                             # D-B206: threshold used, the cut, rule 2 on the same clusters
            dk = link_km(g.x.values, g.y.values, par)
            cutv = cut_km(Mf, par, a.rmax_km, rup)
            below = np.isfinite(le) & (le < thr_use[s]) & (par >= 0)
            kept = below & ((dk <= cutv) if a.rmax_km is not None else True)
            _, ctype2, crole2, rows2, _, _ = label(g.tday.values, g.x.values, g.y.values, Mf,
                                                   inL, thr_use[s], par, le, rule=2, rmax=a.rmax_km, rup=rup)
            if [r["n_members"] for r in rows2] != [r["n_members"] for r in rows]:
                raise SystemExit(f"{s}: rule 2 formed other clusters than rule 1 (computation error)")
            d.update(threshold_mode=a.thr_mode, threshold_used=thr_use[s], threshold_pooled=thr,
                     rmax_km=a.rmax_km if a.rmax_km is not None else np.nan, flag_unstable=bool(inL.sum() < 100),
                     n_links_below_thr=int(below.sum()), n_links_cut=int((below & ~kept).sum()),
                     max_kept_link_km=float(np.nanmax(dk[kept])) if kept.any() else np.nan,
                     **{f"{k}_r2": v for k, v in shares(ctype2, inL).items()},
                     **{f"{k}_r2": v for k, v in boot(cid, ctype2, inL, np.random.default_rng(seed)).items()})
            for k in ("swarm", "mainshock-aftershock"):
                d[f"n_{k}_clusters_r2"] = sum(r["type"] == k and r["n_L"] > 0 for r in rows2)
            if rup:                             # D-B207: links kept beyond the 10 km floor, and the largest distance/cut
                Lev = rup_km(Mf)
                over = kept & (dk > a.rmax_km)
                d.update(cut_rule="max(rmax_km, L(M_parent))", n_links_kept_over_rmax=int(over.sum()),
                         n_parents_L_over_rmax=int((Lev > a.rmax_km).sum()),
                         max_kept_ratio_to_cut=float(np.nanmax(dk[kept] / cutv[kept])) if kept.any() else np.nan)
        sh.append(d)
        lab = np.where(inL, ctype, "")
        cnt = {k: int((lab == k).sum()) for k in LABELS}
        sane.append(dict(seg=s, n_L=int(inL.sum()), label_sum=sum(cnt.values()),
                         self_parent=int((par == np.arange(len(par))).sum()),
                         parent_not_earlier=int(((par >= 0) & (par >= np.arange(len(par)))).sum())))
        if variant and a.rmax_km is not None:   # D-B206: no kept link longer than the cut, from the cluster labels
            same = (par >= 0) & (cid >= 0) & (cid == cid[np.maximum(par, 0)])
            sane[-1]["n_same_cluster_links_over_rmax"] = int((same & (link_km(g.x.values, g.y.values, par)
                                                                      > cut_km(Mf, par, a.rmax_km, rup))).sum())
        e = pd.DataFrame(dict(ID=g.ID.values, seg=s, set=np.where(inL, "L", "history"), epoch=g.epoch.values,
                              Mc_e=g.Mc_e.values, M=g.M.values, tday=g.tday.values,
                              label=np.where(inL, ctype, None), role=np.where(inL, crole, None),
                              cluster_id=np.where(cid >= 0, [f"{s}-{k}" for k in cid], None), cluster_type=ctype,
                              parent_ID=np.where(par >= 0, g.ID.values[np.maximum(par, 0)], None), log10_eta=le))
        if variant:
            e["link_km"], e["link_kept"] = dk, kept
            e["label_r2"], e["role_r2"] = np.where(inL, ctype2, None), np.where(inL, crole2, None)
            e["cluster_type_r2"] = ctype2
            for r, r2 in zip(rows, rows2):
                r["type_r2"] = r2["type"]
        if rup:                                 # D-B207: the parent's M, its L and the cut of each link
            Mp = np.where(par >= 0, Mf[np.maximum(par, 0)], np.nan)
            e["M_parent"], e["L_parent_km"], e["cut_km"] = Mp, rup_km(Mp), cutv
            ids, utcs = g.ID.values, utc(g.tday.values)
            for i in np.where(kept & (dk > a.rmax_km))[0]:
                lk.append(dict(seg=s, child_ID=ids[i], child_set="L" if inL[i] else "history", child_utc=utcs[i],
                               child_M=Mf[i], parent_ID=ids[par[i]], parent_set="L" if inL[par[i]] else "history",
                               parent_utc=utcs[par[i]], M_parent=Mp[i], L_parent_km=float(rup_km(Mp[i])),
                               cut_km=cutv[i], link_km=dk[i], ratio_to_cut=dk[i] / cutv[i], log10_eta=le[i],
                               threshold_used=thr_use[s], cluster_id=f"{s}-{cid[i]}", cluster_type=ctype[i],
                               cluster_type_r2=ctype2[i]))
            Lev = rup_km(Mf)
            for i in np.where(Lev > a.rmax_km)[0]:
                ch = par == i
                lp.append(dict(seg=s, ID=ids[i], set="L" if inL[i] else "history", utc=utcs[i], M=Mf[i],
                               L_km=float(Lev[i]), lon=float(g.lon.values[i]), lat=float(g.lat.values[i]),
                               cluster_id=f"{s}-{cid[i]}" if cid[i] >= 0 else None,
                               cluster_type=ctype[i], cluster_type_r2=ctype2[i],
                               n_children=int(ch.sum()), n_children_below_thr=int((ch & below).sum()),
                               n_children_kept=int((ch & kept).sum()),
                               n_children_kept_over_rmax=int((ch & kept & (dk > a.rmax_km)).sum()),
                               n_children_cut=int((ch & below & ~kept).sum()),
                               max_kept_child_link_km=float(dk[ch & kept].max()) if (ch & kept).any() else np.nan))
            for r in rows:                      # the largest-M member of every cluster, its L and its cut
                mem = np.where(cid == r["cluster_id"])[0]
                i = mem[np.argmax(Mf[mem])]
                r.update(ID_Mmax=g.ID.values[i], L_Mmax_km=float(rup_km(Mf[i])),
                         cut_Mmax_km=float(max(a.rmax_km, rup_km(Mf[i]))))
        ev.append(e)
        for r in rows:
            r.update(seg=s, cluster_id=f"{s}-{r['cluster_id']}", t_first_utc=utc([r["t_first"]])[0],
                     t_last_utc=utc([r["t_last"]])[0], duration_days=r["t_last"] - r["t_first"])
            if r["n_L"]:
                tl = g.tday.values[(cid == int(r["cluster_id"].split("-")[-1])) & inL]
                r["t_first_L_utc"] = utc([tl.min()])[0]
            if "i_largest" in r:
                r["ID_largest"] = g.ID.values[r.pop("i_largest")]
            cl.append(r)
    ev = pd.concat(ev, ignore_index=True)
    ev.to_parquet(out / "events_labels.parquet", index=False)
    cl = pd.DataFrame(cl)
    cl.to_csv(out / "clusters.csv", index=False)
    if rup:
        pd.DataFrame(lk, columns=["seg", "child_ID", "child_set", "child_utc", "child_M", "parent_ID", "parent_set",
                                  "parent_utc", "M_parent", "L_parent_km", "cut_km", "link_km", "ratio_to_cut",
                                  "log10_eta", "threshold_used", "cluster_id", "cluster_type", "cluster_type_r2"]
                     ).to_csv(out / "long_links.csv", index=False)
        pd.DataFrame(lp).to_csv(out / "rup_parents.csv", index=False)
    # shuffles (real threshold)
    sj = [dict(seg=s, k=k, seed=SEED0[a.name] + 1000 * C.SEG_ORDER.index(s) + 1 + k, thr=thr_use[s],
               t=S[s].tday.values, x=S[s].x.values, y=S[s].y.values, M=S[s].M.values.astype(float),
               inL=S[s].inL.values, epoch=S[s].epoch.values, rmax=a.rmax_km, rule2=variant, rup=rup)
          for s in segs for k in range(NSHUF)]
    with Pool(a.nproc) as P:
        shf = pd.DataFrame(list(P.imap_unordered(shuffle_job, sj)))
    cpu += shf.cpu_s.sum()
    shf = shf.sort_values(["seg", "shuffle"])
    shf.to_csv(out / "shuffles.csv", index=False)
    sh = pd.DataFrame(sh)
    # shuffles are a descriptive reference level only (PI D-B187: no tests, no flag): median and 2.5-97.5 % range
    q = shf.groupby("seg").agg(**{f"shuf_{k}_{n}": (f"share_{k}", f) for k in ("swarm", "clustered") for n, f in (
        ("median", "median"), ("lo", lambda v: np.quantile(v, 0.025)), ("hi", lambda v: np.quantile(v, 0.975)))})
    if variant:
        q = q.join(shf.groupby("seg").agg(**{f"shuf_{k}_r2_{n}": (f"share_{k}_r2", f) for k in ("swarm", "clustered")
                                             for n, f in (("median", "median"),
                                                          ("lo", lambda v: np.quantile(v, 0.025)),
                                                          ("hi", lambda v: np.quantile(v, 0.975)))}))
    sh = sh.merge(q, left_on="seg", right_index=True, how="left")
    sh.insert(0, "catalog", a.name)
    sh.to_csv(out / "shares.csv", index=False)
    # largest swarm clusters (top 3 per segment by size in L_s), cross-referenced with the D-B183 swarm list
    sw = pd.read_csv(a.swarms)
    sw["t0"] = (pd.to_datetime(sw.start_utc, utc=True) - C.EPOCH).dt.total_seconds() / 86400
    sw["t1"] = (pd.to_datetime(sw.end_utc, utc=True) - C.EPOCH).dt.total_seconds() / 86400
    tp = cl[(cl.type == "swarm") & (cl.n_L > 0)].sort_values(["seg", "n_L"], ascending=[True, False])
    tp = tp.groupby("seg").head(3).copy()
    tp["db183_overlap"] = [";".join(sw[(sw.segment == r.seg) & (sw.t0 <= r.t_last) & (sw.t1 >= r.t_first)].swarm_id)
                           for r in tp.itertuples()]
    tp[["seg", "cluster_id", "t_first_utc", "t_first_L_utc", "t_last_utc", "duration_days", "n_members", "n_L", "Mmax",
        "db183_overlap"]].to_csv(out / "largest_swarms.csv", index=False)
    sane = pd.DataFrame(sane)
    ok = bool((sane.n_L == sane.label_sum).all() and (sane.self_parent == 0).all()
              and (sane.parent_not_earlier == 0).all())
    if "n_same_cluster_links_over_rmax" in sane:
        ok = ok and bool((sane.n_same_cluster_links_over_rmax == 0).all())
    ax = ev[(ev.seg == "AX") & (ev.set == "L") & (utc(ev.tday.values).str.slice(0, 10) == "2015-04-24")]
    meta = dict(catalog=a.catalog, catalog_md5=md5(a.catalog), name=a.name, label=a.label,
                rules="workflow/12_cascade_driven/RULES_minimal.md sections 2-4 and the label bootstrap of section 6 (revision of D-B187)",
                rules_md5=md5(HERE / "RULES_minimal.md"), code_commit=git("rev-parse", "HEAD"),
                script_md5=md5(__file__), script_dirty=bool(git("status", "--porcelain", "--", Path(__file__).name)),
                epochs=a.epochs, epochs_md5=md5(a.epochs), gaps=a.gaps, gaps_md5=md5(a.gaps),
                mag_source=C.mag_source(a.catalog) if C.catalog_kind(a.catalog) == C.V4B_KIND else None,
                swarms=a.swarms, swarms_md5=md5(a.swarms), n_E0=len(E), threshold_log10_eta=thr,
                threshold_pool="L_s log10 eta, all segments with L_s except MSH",
                n_pool=int(np.isfinite(pool).sum()), segments_without_L=[s for s in C.SEG_ORDER if s not in segs],
                nnd=dict(df=K.DF, b=K.B, rmin_km=K.RMIN), hist_days=C.HIST_DAYS, nboot=NBOOT, nshuffles=NSHUF,
                seeds=f"bootstrap: {SEED0[a.name]} + 1000 * SEG_ORDER index; shuffle k: that + 1 + k "
                      "(numpy default_rng)",
                sanity=dict(ok=ok, per_segment=sane.to_dict("records"),
                            axial_2015_04_24=dict(n_L=len(ax), n_swarm=int((ax.label == "swarm").sum()),
                                                  share_swarm=float((ax.label == "swarm").mean()) if len(ax) else None,
                                                  n_by_label=ax.label.value_counts().to_dict())),
                history_gaps="no gap table covers the 365-day history (s1_epochs.py computes gaps inside W_s only); "
                             "history events are not gap-filtered",
                nproc=a.nproc, wall_s=time.time() - w0, cpu_s=cpu + time.process_time() - c0,
                written=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    if variant:
        meta.update(variant=dict(decision="D-B206", rules="RULES_minimal.md section 10", threshold_mode=a.thr_mode,
                                 rmax_km=a.rmax_km, thresholds_used=thr_use, errors=errors,
                                 cut_rule="a link whose parent-child epicentral distance (projected x, y, before the "
                                          "RMIN floor) exceeds rmax_km is removed before the components; the child "
                                          "roots its own cluster with the links below it, or is a single event",
                                 rupture=(dict(decision="D-B207", cut="max(rmax_km, L(M_parent)) km",
                                               L="10**(-2.44 + 0.59 * M_parent) km, Wells and Coppersmith (1994) "
                                                 "subsurface rupture length, all mechanisms, doi:10.1785/BSSA0840040974",
                                               M="the arm's own magnitude of the parent, history parents included; in "
                                                 "the shuffles the shuffled parent's own M") if rup else None),
                                 rule2="the second typing rule (mean leaf depth >= 5) on the same clusters; bootstrap "
                                       "with the rule 1 seed; shuffles carry both rules"))
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps(dict(name=a.name, threshold=thr, sanity_ok=ok, wall_s=meta["wall_s"], cpu_s=meta["cpu_s"])))


def combine(a):
    root = Path(a.root)
    cols = ["catalog", "seg", "role", "n_L", "Mc_s", "n_epochs"]
    for k in LABELS + ["clustered"]:
        cols += [f"share_{k}", f"share_{k}_lo", f"share_{k}_hi"]
    cols += [f"shuf_{k}_{n}" for k in ("swarm", "clustered") for n in ("median", "lo", "hi")] + ["n_swarm_clusters"]
    T = pd.concat([pd.read_csv(root / n / "shares.csv") for n in a.names], ignore_index=True)
    T[cols].to_csv(root / a.out_name, index=False)
    # labels of the L_s events inside each D-B183 swarm interval (same segment), per catalog
    sw = pd.read_csv(a.swarms)
    rows = []
    for n in a.names:
        e = pd.read_parquet(root / n / "events_labels.parquet")
        e = e[e.set.eq("L")]
        for r in sw.itertuples():
            t0, t1 = C.day(r.start_utc), C.day(r.end_utc)          # swarms.csv times are UTC without a zone
            g = e[e.seg.eq(r.segment) & (e.tday >= t0) & (e.tday <= t1)]
            rows.append(dict(catalog=n, swarm_id=r.swarm_id, seg=r.segment, n_L=len(g),
                             **{f"n_{k}": int(g.label.eq(k).sum()) for k in LABELS},
                             clusters=";".join(f"{c}:{k}" for c, k in g.groupby("cluster_id").size().items())))
    pd.DataFrame(rows).to_csv(root / a.crossref_name, index=False)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--catalog", required=True)
    r.add_argument("--name", required=True, choices=sorted(SEED0))
    r.add_argument("--label", required=True)
    r.add_argument("--epochs", required=True)
    r.add_argument("--gaps", required=True)
    r.add_argument("--swarms", default="/wd1/mdenolle_data/paper_plan/swarm_reloc_plan_1211/swarms.csv")
    r.add_argument("--out", required=True)
    r.add_argument("--nproc", type=int, default=NPROC)
    r.add_argument("--thr-mode", choices=["pooled", "segment"], default="pooled",
                   help="D-B206: 'segment' = each segment's own GMM threshold on its L_s log10 eta")
    r.add_argument("--rmax-km", type=float, default=None, help="D-B206: maximum parent-child link length (km)")
    r.add_argument("--rmax-rupture", action="store_true",
                   help="D-B207: keep a link up to max(--rmax-km, L(M_parent)), L = 10**(-2.44 + 0.59 M) km "
                        "(Wells and Coppersmith 1994, subsurface rupture length, all mechanisms)")
    c = sp.add_parser("combine")
    c.add_argument("--root", required=True)
    c.add_argument("--names", nargs="+", default=["v6.3", "v6.1", "v4B"])
    c.add_argument("--swarms", default="/wd1/mdenolle_data/paper_plan/swarm_reloc_plan_1211/swarms.csv")
    c.add_argument("--out-name", default="shares_all.csv", help="file under --root (D-B205: a new name, so the "
                   "three-arm shares_all.csv is not overwritten)")
    c.add_argument("--crossref-name", default="db183_crossref.csv")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else combine(a)


if __name__ == "__main__":
    main()
