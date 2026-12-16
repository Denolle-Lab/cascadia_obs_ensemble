#!/usr/bin/env python3
"""D-B212 (3): swarm share (D-B210 labels, both typing rules) against depth-free geology (plan EL-334,
DB212/PLAN_DB212_3.md, committed 17f01f7e before any covariate was sampled at a v4B epicentre).

  python db212_swarm_geology.py [--out DIR]

- Labels: minimal/FINAL_DB210/<arm>/events_labels.parquet, set L, classes from cluster_type (rule 1) and
  cluster_type_r2 (rule 2) as in min_final_db210 (checked equal to label / label_r2 on L). Bootstrap units: D-B210
  (D-B208 cluster ids, box events one unit PS_UNIT, singles their own unit), 1,000 draws.
- Covariates per event at each arm's epicentre with the D-B114 definitions (eg_build.py, eg_common.py, eg_bathy.py of
  branch analysis/external-geo, imported unchanged with git show into a temporary folder): age_myr, hf_smooth (+ hf_n20,
  hf_neff), full_rate_mmyr, rough10 (NaN where landfrac20 > 0.05 or outside the 500 m grid), sed_thk_m, water depth.
  Boundary type per segment from segments_external_geo_v61.csv. A unit value = median over its L events with a value,
  only when >= 50 % of them have one.
- Measure 1, per segment, all arms: shares and intervals read from FINAL_DB210/final_shares.csv and recomputed here
  (must agree); Spearman across segments with n_L >= 100 (GS with the unit; GS_noFortuna not used), segment-block
  bootstrap (2,000 draws, seed 20261215; check seed 20261216), combined segment-block + cluster draws, leave-one-out
  range. Boundary-type pooled shares with units resampled within segments.
- Measure 2, per 25 km cell (primary arm): LAEA centred 44.5 N 127.5 W, cells >= 50 L events, offshore when >= 50 % of
  their L events lie below sea level; cluster bootstrap within the cell (seed 20261215 + cell index); Spearman across
  cells with a segment-block bootstrap, with and without Axial cells.
- Measure 3, Blanco (primary arm): D-B118 classes (bins5km_classes_primary.csv), frame s on the BL straight line,
  events within 15 km of the v2 trace and 0 <= s <= 351.64 km; window [2012-09-01, 2015-10-01) primary, all years
  beside; paired cluster bootstrap over the Blanco set (R, N, X and R - N from the same draws).
Descriptive (D-B187): values and intervals, no p-value. Outputs private (/wd1 only); code only in git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import min_final as MF  # noqa: E402
import min_final_db210 as F10  # noqa: E402
import min_labels as L  # noqa: E402
import s1_common as C  # noqa: E402

RUN = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream")
LAB = RUN / "minimal/FINAL_DB210"
OUT0 = RUN / "FINAL_DB212/swarm_geology"
EXT = Path("/wd1/mdenolle_data/external_geo")
SEGTAB = EXT / "derived/segments_external_geo_v61.csv"
BLC = Path("/wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/prereg/bins5km_classes_primary.csv")   # = ebdR draft
BLC_GIT = ("science/ngeo-blanco-bends", "data/paper_plan/ngeo_gates/blanco_bends/prereg_geometry/class_maps.csv")
BLC_MD5 = "78854a452a9c9ee9f293189d9c3db188"           # D-B118 RULES 4.4: primary map R 10, X 6 (EBD), N 54
AXES = ROOT / "data/paper_plan/plate_boundaries_v2/plate_axes_v2_adopted.csv"
ARMS = ["v4B_v4BM", "v4B", "v6.3", "v6.1"]
PRIMARY = "v4B_v4BM"
COVS = ["age_myr", "hf_smooth", "full_rate_mmyr", "rough10", "sed_thk_m"]
COVNAME = {"age_myr": "plate age (Myr)", "hf_smooth": "heat flow (mW/m2)", "full_rate_mmyr": "spreading rate (mm/yr)",
           "rough10": "roughness 10 km (m)", "sed_thk_m": "sediment (m)"}
BTYPE = {"subduction": "subducting plate"}
SEED, SEED_CHECK, NB_SEG = 20261215, 20261216, 2000
NMIN_SEG, NMIN_CELL, CELL_KM, COVER = 100, 50, 25.0, 0.5
LAEA = "+proj=laea +lat_0=44.5 +lon_0=-127.5 +ellps=WGS84 +units=m +no_defs"
BL_L, BL_DAXIS = 351.64, 15.0
BL_T = (pd.Timestamp("2012-09-01", tz="UTC"), pd.Timestamp("2015-10-01", tz="UTC"))
EG_REF, BL_REF = "analysis/external-geo", "9ea7fc2f"     # D-B114 code; ngeo Blanco frame code (pbv2_common, pb_common)
SW = "swarm"


def md5(p, n=1 << 20):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout


def import_external():
    """D-B114 field code and the Blanco frame code, unchanged, from git into a temporary folder."""
    tmp = Path(tempfile.mkdtemp(prefix="db212_3_"))
    for ref, path in ((EG_REF, "workflow/12_external_geo/eg_common.py"), (EG_REF, "workflow/12_external_geo/eg_bathy.py"),
                      (EG_REF, "workflow/12_external_geo/eg_build.py"), (BL_REF, "workflow/11_paper_plan/pb_common.py"),
                      (BL_REF, "workflow/11_paper_plan/pbv2_common.py")):
        (tmp / Path(path).name).write_text(git("show", f"{ref}:{path}"))
    sys.path.insert(0, str(tmp))
    import eg_bathy as EB  # noqa: E402
    import eg_build as EG  # noqa: E402
    import pbv2_common as PB2  # noqa: E402
    return EG, EB, PB2, tmp, {k: git("rev-parse", k).strip() for k in (EG_REF, BL_REF)}


def covariates(EG, EB, lon, lat, sites):
    """Per-event D-B114 fields at (lon, lat); roughness NaN on land (landfrac20 > 0.05) and outside the 500 m grid."""
    import pyproj
    import xarray as xr
    out = pd.DataFrame(index=range(len(lon)))
    a = EG.age_fields(lon, lat)
    for k in ("age_myr", "full_rate_mmyr", "sed_thk_m"):
        out[k] = np.asarray(a[k], float)
    h = EG.heat_flow(sites, lon, lat)
    out["hf_smooth"], out["hf_neff"], out["hf_n20"] = h.hf_smooth.values, h.hf_neff.values, h.hf_n20.values
    b = EG.bathy_fields(lon, lat)
    ds = xr.open_dataset(EG.C.DER / "bathy_roughness_500m.nc")
    x, y = ds.x.values, ds.y.values
    fx, fy = pyproj.Transformer.from_crs("EPSG:4326", EB.PROJ, always_xy=True).transform(lon, lat)
    ix, iy = np.round((fx - x[0]) / EB.DX), np.round((fy - y[0]) / EB.DX)
    inside = (ix >= 0) & (ix < x.size) & (iy >= 0) & (iy < y.size)
    out["in_bathy_grid"] = inside
    out["water_depth_km"] = np.where(inside, b["water_depth_km"], np.nan)
    out["rough10"] = np.where(inside & (np.asarray(b["landfrac20"]) <= 0.05), b["rough10"], np.nan)
    out["landfrac20"] = np.where(inside, b["landfrac20"], np.nan)
    return out


def agg(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    cov = float(ok.mean()) if len(v) else 0.0
    if not len(v) or cov < COVER:
        return np.nan, np.nan, np.nan, cov
    q = np.quantile(v[ok], [0.25, 0.5, 0.75])
    return float(q[1]), float(q[0]), float(q[2]), cov


def draws(keys, ct, inL, rng, nb=L.NBOOT):
    """min_final.boot5 exactly (same units, same rng call), returning the per-draw swarm share of each rule's ctype
    list ct (tuple of arrays) instead of quantiles, plus the per-draw swarm and total weights."""
    c = keys[inL]
    k = np.where(c >= 0, c, -1 - np.arange(len(c)))
    u, inv = np.unique(k, return_inverse=True)
    w = np.bincount(inv).astype(float)
    idx = rng.integers(0, len(u), size=(nb, len(u)))
    tot = w[idx].sum(1)
    out = []
    for t in ct:
        lab = pd.Series(t[inL]).groupby(inv).first().values
        sw = (w * (lab == SW))[idx].sum(1)
        out.append((sw / tot, sw, tot))
    return out


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(spearmanr(x, y).statistic)


def block_rho(x, y, groups, seed, nb=NB_SEG, ydraws=None):
    """Spearman with whole groups (segments) drawn with replacement; ydraws[g] (optional) = per-draw y of group g,
    used with draw b % len for the combined interval. Returns lo, hi, number of draws with a defined rho."""
    rng = np.random.default_rng(seed)
    g = np.asarray(groups)
    ug = np.unique(g)
    members = {k: np.where(g == k)[0] for k in ug}
    r = []
    for b in range(nb):
        pick = rng.integers(0, len(ug), len(ug))
        ii = np.concatenate([members[ug[j]] for j in pick])
        if ydraws is None:
            yy = np.asarray(y, float)[ii]
        else:
            yy = np.array([ydraws[i][b % len(ydraws[i])] for i in ii])
        r.append(spearman(np.asarray(x, float)[ii], yy))
    r = np.array(r)
    ok = np.isfinite(r)
    if ok.sum() < 0.5 * nb:
        return np.nan, np.nan, int(ok.sum())
    q = np.quantile(r[ok], [0.025, 0.975])
    return float(q[0]), float(q[1]), int(ok.sum())


def loo(x, y):
    r = [spearman(np.delete(x, i), np.delete(y, i)) for i in range(len(x))]
    r = np.array(r, float)
    return (float(np.nanmin(r)), float(np.nanmax(r))) if np.isfinite(r).any() else (np.nan, np.nan)


def load_arm(arm):
    e = pd.read_parquet(LAB / arm / "events_labels.parquet")
    e = e[e.seg.notna()].reset_index(drop=True)
    return e


def seg_measure(arm, e, cov, fs, segtype):
    """Per-segment shares (recomputed and read), covariate medians, per-draw swarm shares."""
    rows, crow, dr = [], [], {}
    for s in fs[fs.arm.eq(arm)].seg.unique():
        base = s.replace("_noFortuna", "")
        m = e.seg.eq(base).values
        g = e[m]
        inL = g.set.eq("L").values
        ib = g.in_box_db210.values.astype(bool)
        if s == "GS_noFortuna":
            inL = inL & ~ib
        keys = F10.units(g, ib)
        seed = L.SEED0[arm] + 1000 * C.SEG_ORDER.index(base)
        d = draws(keys, (g.cluster_type.values, g.cluster_type_r2.values), inL, np.random.default_rng(seed))
        dr[s] = d
        cg = cov[m][inL]
        cr = dict(arm=arm, seg=s, seg_type=BTYPE.get(segtype.get(base), segtype.get(base)), n_L=int(inL.sum()),
                  frac_offshore=float(np.mean(cg.water_depth_km > 0)), hf_n20_median=float(np.nanmedian(cg.hf_n20)))
        for k in COVS:
            med, lo, hi, cv = agg(cg[k])
            cr.update({k: med, f"{k}_p25": lo, f"{k}_p75": hi, f"{k}_coverage": cv})
        crow.append(cr)
        for rule, (sh, _, _) in zip((1, 2), d):
            f = fs[(fs.arm == arm) & (fs.seg == s) & (fs.rule == rule)].iloc[0]
            lab = (g.cluster_type if rule == 1 else g.cluster_type_r2).values
            share = float((lab[inL] == SW).mean())
            q = np.quantile(sh, [0.025, 0.975])
            rows.append(dict(arm=arm, seg=s, rule=rule, n_L=int(inL.sum()), unstable=bool(inL.sum() < NMIN_SEG),
                             swarm=share, swarm_lo=float(q[0]), swarm_hi=float(q[1]),
                             swarm_final=float(f.swarm), swarm_lo_final=float(f.swarm_lo),
                             swarm_hi_final=float(f.swarm_hi),
                             agrees_final=bool(np.isclose(share, f.swarm, atol=1e-12)
                                               and np.isclose(q[0], f.swarm_lo, atol=1e-12)
                                               and np.isclose(q[1], f.swarm_hi, atol=1e-12)),
                             shuf_median=float(f.shuf_swarm_median), shuf_lo=float(f.shuf_swarm_lo),
                             shuf_hi=float(f.shuf_swarm_hi), n_swarm_clusters=int(f.n_swarm_clusters),
                             role=f.role))
    return pd.DataFrame(rows), pd.DataFrame(crow), dr


def seg_spearman(arm, sh, cv, dr):
    out = []
    t = sh.merge(cv, on=["arm", "seg"], suffixes=("", "_c"))
    t = t[~t.seg.eq("GS_noFortuna") & ~t.unstable]
    for rule in (1, 2):
        tr = t[t.rule == rule]
        # measure "excess" = share - shuffled median: POST HOC (added 17:5x PST after the first run showed AX and EXP
        # at or below their shuffled level; EL-251 rule), printed beside the planned "share" rows
        for k, meas in [(k, m) for m in ("share", "excess over shuffled (post hoc)") for k in COVS]:
            u = tr[np.isfinite(tr[k])]
            off = u.shuf_median.values if meas != "share" else np.zeros(len(u))
            x, y = u[k].values, u.swarm.values - off
            lo, hi, nok = block_rho(x, y, u.seg.values, SEED)
            lo2, hi2, _ = block_rho(x, y, u.seg.values, SEED_CHECK)
            lc, hc, _ = block_rho(x, y, u.seg.values, SEED,
                                  ydraws=[dr[s][rule - 1][0] - o for s, o in zip(u.seg, off)])
            l1, l2 = loo(x, y)
            out.append(dict(arm=arm, rule=rule, measure=meas, covariate=k, n_segments=len(u), segments=";".join(u.seg),
                            rho=spearman(x, y), block_lo=lo, block_hi=hi, block_draws_defined=nok,
                            block_lo_check_seed=lo2, block_hi_check_seed=hi2, combined_lo=lc, combined_hi=hc,
                            loo_min=l1, loo_max=l2))
    return pd.DataFrame(out)


def type_pooled(arm, cv, dr, sh):
    out = []
    c = cv[~cv.seg.eq("GS_noFortuna")]
    for ty, g in c.groupby("seg_type"):
        for rule in (1, 2):
            sw = sum(dr[s][rule - 1][1] for s in g.seg)
            tot = sum(dr[s][rule - 1][2] for s in g.seg)
            pt = float(np.median(sw / tot))
            q = np.quantile(sw / tot, [0.025, 0.975])
            hs = sh[(sh.rule == rule) & sh.seg.isin(g.seg)]
            out.append(dict(arm=arm, rule=rule, seg_type=ty, segments=";".join(g.seg), n_L=int(g.n_L.sum()),
                            swarm=float((hs.swarm * hs.n_L).sum() / hs.n_L.sum()), swarm_pooled_median_draw=pt, swarm_lo=float(q[0]), swarm_hi=float(q[1])))
    return pd.DataFrame(out)


def pair_boot(keys, cls, lab_by_rule, classes, seed, nb=L.NBOOT):
    """Units drawn over the whole set; per-class swarm share in each draw (paired)."""
    c = keys
    k = np.where(c >= 0, c, -1 - np.arange(len(c)))
    u, inv = np.unique(k, return_inverse=True)
    idx = np.random.default_rng(seed).integers(0, len(u), size=(nb, len(u)))
    mult = np.zeros((nb, len(u)))
    for b in range(nb):
        mult[b] = np.bincount(idx[b], minlength=len(u))
    res = {}
    for rule, lab in lab_by_rule.items():
        for cl in classes:
            n_c = np.bincount(inv, weights=(cls == cl).astype(float), minlength=len(u))
            s_c = np.bincount(inv, weights=((cls == cl) & (lab == SW)).astype(float), minlength=len(u))
            with np.errstate(invalid="ignore", divide="ignore"):
                res[(rule, cl)] = (mult @ s_c) / (mult @ n_c)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT0))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o700)
    t0 = time.time()
    EG, EB, PB2, tmp, refs = import_external()
    sites = pd.read_csv(EXT / "derived/ghfdb_sites_area.csv")
    segtype = pd.read_csv(SEGTAB).set_index("seg").seg_type.to_dict()
    fs = pd.read_csv(LAB / "final_shares.csv")
    SH, CV, RHO, TY, ev = [], [], [], [], {}
    for arm in ARMS:
        e = load_arm(arm)
        lab_ok = (e.label.eq(e.cluster_type) & e.label_r2.eq(e.cluster_type_r2))[e.set.eq("L")]
        if not lab_ok.all():
            raise SystemExit(f"{arm}: label differs from cluster_type on {int((~lab_ok).sum())} L events")
        cov = covariates(EG, EB, e.lon.values, e.lat.values, sites)
        sh, cv, dr = seg_measure(arm, e, cov, fs, segtype)
        SH.append(sh), CV.append(cv), RHO.append(seg_spearman(arm, sh, cv, dr)), TY.append(type_pooled(arm, cv, dr, sh))
        ev[arm] = (e, cov)
        print(f"{arm}: segments {len(cv)}, recomputed = final {int(sh.agrees_final.sum())}/{len(sh)}, "
              f"{time.time() - t0:.0f} s", flush=True)
    SH, CV, RHO, TY = (pd.concat(x, ignore_index=True) for x in (SH, CV, RHO, TY))
    if not SH.agrees_final.all():
        print("WARNING: recomputed shares or intervals differ from final_shares.csv:\n",
              SH[~SH.agrees_final][["arm", "seg", "rule", "swarm", "swarm_final", "swarm_lo", "swarm_lo_final"]])
    # sanity check: BL swarm share from the label columns directly
    e, cov = ev[PRIMARY]
    bl = e[e.seg.eq("BL") & e.set.eq("L")]
    san = []
    for rule, col in ((1, "label"), (2, "label_r2")):
        v = float((bl[col] == SW).mean())
        f = float(fs[(fs.arm == PRIMARY) & (fs.seg == "BL") & (fs.rule == rule)].swarm.iloc[0])
        san.append(dict(arm=PRIMARY, seg="BL", rule=rule, n_L=len(bl), swarm_from_parquet=v, swarm_final_shares=f,
                        abs_diff=abs(v - f), equal_1e12=bool(abs(v - f) < 1e-12)))
    san = pd.DataFrame(san)
    print(san.to_string(index=False))
    CV.to_csv(out / "covariates_by_segment.csv", index=False)
    seg = SH.merge(CV, on=["arm", "seg", "n_L"], how="left")
    seg.to_csv(out / "shares_vs_covariates_segment.csv", index=False)
    RHO.to_csv(out / "spearman_segment.csv", index=False)
    TY.to_csv(out / "boundary_type_pooled.csv", index=False)
    san.to_csv(out / "sanity_check.csv", index=False)

    # ---------------------------------------------------------------- measure 2: 25 km cells, primary arm
    import pyproj
    tr = pyproj.Transformer.from_crs("EPSG:4326", LAEA, always_xy=True)
    x, y = tr.transform(e.lon.values, e.lat.values)
    cx, cy = np.floor(x / (CELL_KM * 1e3)).astype(int), np.floor(y / (CELL_KM * 1e3)).astype(int)
    inL = e.set.eq("L").values
    keys_all = np.empty(len(e), dtype=np.int64)
    for s, g in e.groupby("seg"):         # D-B210 units, made unique across segments
        kk = F10.units(g, g.in_box_db210.values.astype(bool))
        si = C.SEG_ORDER.index(s) if s in C.SEG_ORDER else 99
        keys_all[g.index.values] = np.where(kk >= 0, kk + (si + 1) * 10 ** 7, -1)
    cell = pd.Series([f"{i}_{j}" for i, j in zip(cx, cy)])
    shuf = fs[fs.arm.eq(PRIMARY)].set_index(["seg", "rule"])
    rows = []
    cl = cell[inL].value_counts()
    cells = sorted(cl[cl >= NMIN_CELL].index, key=lambda c: tuple(int(v) for v in c.split("_")))
    for ci, c in enumerate(cells):
        m = (cell.values == c) & inL
        g, cg = e[m], cov[m]
        off = float(np.mean(cg.water_depth_km > 0))
        if off < 0.5:
            continue
        maj = g.seg.value_counts()
        i, j = (int(v) for v in c.split("_"))
        lon_c, lat_c = tr.transform((i + 0.5) * CELL_KM * 1e3, (j + 0.5) * CELL_KM * 1e3, direction="INVERSE")
        d = draws(keys_all[m], (g.cluster_type.values, g.cluster_type_r2.values), np.ones(m.sum(), bool),
                  np.random.default_rng(SEED + ci))
        r = dict(cell=c, ix=i, iy=j, lon_c=lon_c, lat_c=lat_c, n_L=int(m.sum()), unstable=bool(m.sum() < NMIN_SEG),
                 seg_major=maj.index[0], seg_major_frac=float(maj.iloc[0] / m.sum()),
                 segs=";".join(f"{k}:{v}" for k, v in maj.items()), frac_offshore=off,
                 axial=bool(maj.index[0] == "AX"))
        for rule, (shd, _, _) in zip((1, 2), d):
            lab = (g.cluster_type if rule == 1 else g.cluster_type_r2).values
            q = np.quantile(shd, [0.025, 0.975])
            r[f"swarm_r{rule}"], r[f"swarm_r{rule}_lo"], r[f"swarm_r{rule}_hi"] = float((lab == SW).mean()), *q
            cid = g.cluster_id.values[lab == SW]
            r[f"n_swarm_clusters_r{rule}"] = int(pd.Series(cid).nunique())
            r[f"top_swarm_cluster_frac_r{rule}"] = (float(pd.Series(cid).value_counts().iloc[0] / len(cid))
                                                     if len(cid) else np.nan)
            sr = shuf.loc[(maj.index[0], rule)]
            r[f"shuf_seg_r{rule}"], r[f"shuf_seg_r{rule}_lo"], r[f"shuf_seg_r{rule}_hi"] = (
                float(sr.shuf_swarm_median), float(sr.shuf_swarm_lo), float(sr.shuf_swarm_hi))
        for k in COVS:
            med, lo, hi, cvg = agg(cg[k])
            r.update({k: med, f"{k}_p25": lo, f"{k}_p75": hi, f"{k}_coverage": cvg})
        rows.append(r)
    B = pd.DataFrame(rows)
    B.to_csv(out / "shares_vs_covariates_bins.csv", index=False)
    brho = []
    for sub, bb in (("all offshore cells", B), ("without Axial cells", B[~B.axial])):
        for rule in (1, 2):
            for k in COVS:
                u = bb[np.isfinite(bb[k])]
                lo, hi, nok = block_rho(u[k].values, u[f"swarm_r{rule}"].values, u.seg_major.values, SEED)
                lo2, hi2, _ = block_rho(u[k].values, u[f"swarm_r{rule}"].values, u.seg_major.values, SEED_CHECK)
                brho.append(dict(subset=sub, rule=rule, covariate=k, n_cells=len(u), n_segments=u.seg_major.nunique(),
                                 rho=spearman(u[k].values, u[f"swarm_r{rule}"].values), block_lo=lo, block_hi=hi,
                                 block_draws_defined=nok, block_lo_check_seed=lo2, block_hi_check_seed=hi2))
    brho = pd.DataFrame(brho)
    brho.to_csv(out / "spearman_bins.csv", index=False)

    # ---------------------------------------------------------------- measure 3: Blanco classes, primary arm
    ax = pd.read_csv(AXES)
    trace = np.vstack([PB2.P._densify(g[["lon", "lat"]].values) for _, g in
                       ax[ax.section.str.startswith("BL")].groupby("section", sort=False)])
    b = e[e.seg.eq("BL") & e.set.eq("L")].copy()
    b["s"], b["u"] = PB2.SECTIONS["BL"].su(b.lon.values, b.lat.values)
    b["d_axis"] = PB2.P.dist_to_trace(b.lon.values, b.lat.values, trace)
    import io
    txt = git("show", f"{BLC_GIT[0]}:{BLC_GIT[1]}")
    if hashlib.md5(txt.encode()).hexdigest() != BLC_MD5:
        raise SystemExit("class_maps.csv md5 differs from the D-B118 RULES 4.4 value")
    cmap_git = pd.read_csv(io.StringIO(txt))
    wd1 = pd.read_csv(BLC)
    print("Blanco /wd1 bins5km_classes_primary.csv equals class_maps column ebdR:",
          bool((wd1.cls.values == cmap_git.ebdR.values).all()), "; primary:",
          bool((wd1.cls.values == cmap_git.primary.values).all()))
    maps = {"D-B118 primary (class_maps.csv, EBD = X)": cmap_git.primary.values,
            "prereg/bins5km_classes_primary.csv (= ebdR draft, EBD = R)": wd1.cls.values}
    cls = cmap_git[["bin_lo", "bin_hi"]].astype(float)
    t = C.EPOCH + pd.to_timedelta(b.tday.values, unit="D")
    b["obs"] = (t >= BL_T[0]) & (t < BL_T[1])
    b = b[(b.d_axis <= BL_DAXIS) & (b.s >= 0) & (b.s <= BL_L)].copy()
    print("Blanco set:", len(b), "events; outside the OBS window:", int((~b.obs).sum()), "; time range",
          (C.EPOCH + pd.to_timedelta([b.tday.min(), b.tday.max()], unit="D")).strftime("%Y-%m-%d").tolist())
    edges = np.r_[cls.bin_lo.values, cls.bin_hi.values[-1]]          # D-B118 bin_of: [lo, hi), last bin closed
    ib = np.clip(np.searchsorted(edges, b.s.values, side="right") - 1, 0, len(cls) - 1)
    b["bin_lo"] = cls.bin_lo.values[ib]
    bkeys = keys_all[b.index.values]
    rows, binrows = [], []
    for (mapname, mv), (win, mw) in [(mp, w) for mp in maps.items() for w in
                                     (("OBS 2012-09-01 to 2015-10-01 (primary)", b.obs.values),
                                      ("all years", np.ones(len(b), bool)))]:
        b["cls"] = mv[ib]
        bw = b[mw]
        labs = {1: bw.cluster_type.values, 2: bw.cluster_type_r2.values}
        res = pair_boot(bkeys[mw], bw.cls.values, labs, ["R", "N", "X"], SEED)
        for rule in (1, 2):
            for c in ("R", "N", "X"):
                m = bw.cls.values == c
                q = np.nanquantile(res[(rule, c)], [0.025, 0.975])
                if not m.any():
                    rows.append(dict(map=mapname, window=win, rule=rule, cls=c, n_events=0, n_bins=int((mv == c).sum())))
                    continue
                rows.append(dict(map=mapname, window=win, rule=rule, cls=c, n_events=int(m.sum()),
                                 n_bins=int((mv == c).sum()), swarm=float((labs[rule][m] == SW).mean()),
                                 swarm_lo=float(q[0]), swarm_hi=float(q[1]),
                                 n_swarm_clusters=int(pd.Series(bw.cluster_id.values[m & (labs[rule] == SW)]).nunique())))
            dd = res[(rule, "R")] - res[(rule, "N")]
            q = np.nanquantile(dd, [0.025, 0.975])
            mr, mn = bw.cls.values == "R", bw.cls.values == "N"
            rows.append(dict(map=mapname, window=win, rule=rule, cls="R-N", n_events=int(mr.sum() + mn.sum()),
                             swarm=float((labs[rule][mr] == SW).mean() - (labs[rule][mn] == SW).mean()),
                             swarm_lo=float(q[0]), swarm_hi=float(q[1])))
        for (lo, c), g in bw.groupby(["bin_lo", "cls"]):
            binrows.append(dict(map=mapname, window=win, bin_lo=lo, cls=c, n_events=len(g), eligible=len(g) >= 30,
                                swarm_r1=float((g.cluster_type == SW).mean()),
                                swarm_r2=float((g.cluster_type_r2 == SW).mean())))
    BB = pd.DataFrame(binrows)
    # POST HOC (added after the first run): median of eligible-bin shares per class, the bin-level statistic of the
    # D-B118 gate (whose v6.1 Delta was -7.9 points); interval from bins drawn with replacement within each class
    rng = np.random.default_rng(SEED)
    for (mapname, win), g0 in BB.groupby(["map", "window"], sort=False):
        g0 = g0[g0.eligible]
        for rule in (1, 2):
            dd = {}
            for c in ("R", "N", "X"):
                v = g0[g0.cls == c][f"swarm_r{rule}"].values
                if not len(v):
                    continue
                dd[c] = np.median(v[rng.integers(0, len(v), (NB_SEG, len(v)))], axis=1)
                q = np.quantile(dd[c], [0.025, 0.975])
                rows.append(dict(map=mapname, window=win, rule=rule, cls=c, statistic="median of eligible bins (post hoc)",
                                 n_bins=len(v), swarm=float(np.median(v)), swarm_lo=float(q[0]), swarm_hi=float(q[1])))
            if "R" in dd and "N" in dd:
                q = np.quantile(dd["R"] - dd["N"], [0.025, 0.975])
                vr, vn = (g0[g0.cls == c][f"swarm_r{rule}"].values for c in ("R", "N"))
                rows.append(dict(map=mapname, window=win, rule=rule, cls="R-N",
                                 statistic="median of eligible bins (post hoc)", n_bins=len(vr) + len(vn),
                                 swarm=float(np.median(vr) - np.median(vn)), swarm_lo=float(q[0]), swarm_hi=float(q[1])))
    BC = pd.DataFrame(rows)
    BC["statistic"] = BC["statistic"].fillna("pooled events, paired cluster bootstrap") if "statistic" in BC else \
        "pooled events, paired cluster bootstrap"
    BC.to_csv(out / "blanco_classes.csv", index=False)
    BB.to_csv(out / "blanco_bins.csv", index=False)

    figures(out, seg[seg.arm.eq(PRIMARY)], RHO[RHO.arm.eq(PRIMARY)], B, BC, BB, ax, EG)
    meta = dict(script="workflow/12_cascade_driven/db212_swarm_geology.py", commit=git("rev-parse", "HEAD").strip(),
                plan="DB212/PLAN_DB212_3.md (17f01f7e)", refs=refs, seeds=dict(seg_block=SEED, check=SEED_CHECK,
                cell=f"{SEED} + cell index", blanco=SEED, segment_cluster="min_labels.SEED0[arm] + 1000 * SEG_ORDER index"),
                class_maps=f"{BLC_GIT[0]}:{BLC_GIT[1]} md5 {BLC_MD5}",
                inputs={str(p): md5(p) for p in [LAB / "final_shares.csv", SEGTAB, BLC, AXES,
                                                  EXT / "derived/ghfdb_sites_area.csv",
                                                  EXT / "derived/bathy_roughness_500m.nc"]
                        + [LAB / a / "events_labels.parquet" for a in ARMS]},
                n_cells=len(B), n_blanco=len(b), wall_s=round(time.time() - t0, 1),
                finished=time.strftime("%Y-%m-%d %H:%M:%S %Z"), temp_import=str(tmp))
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    for p in out.rglob("*"):
        p.chmod(0o700 if p.is_dir() else 0o600)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(RHO[RHO.arm.eq(PRIMARY)].round(3).to_string(index=False))
    print(brho.round(3).to_string(index=False))
    print(BC.round(4).to_string(index=False))
    print(f"done {time.time() - t0:.0f} s")


def figures(out, seg, rho, B, BC, BB, ax, EG):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    plt.rcParams.update({"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 14, "legend.fontsize": 14,
                         "xtick.labelsize": 14, "ytick.labelsize": 14})
    s1, s2 = seg[seg.rule.eq(1) & ~seg.seg.eq("GS_noFortuna")], seg[seg.rule.eq(2) & ~seg.seg.eq("GS_noFortuna")]
    # F1: swarm share against each covariate per segment
    fig, axs = plt.subplots(2, 3, figsize=(13, 9.5), constrained_layout=True)
    for a, k in zip(axs.flat, COVS + ["seg_type"]):
        if k == "seg_type":
            types = list(dict.fromkeys(s1.sort_values("swarm").seg_type))
            xs1 = np.array([types.index(v) for v in s1.seg_type], float)
            xs2 = np.array([types.index(v) for v in s2.seg_type], float)
            short = {"transform": "transf.", "intraplate": "intrapl.", "triple junction": "TJ",
                     "subducting plate": "slab", "ridge": "ridge", "arc": "arc"}
            a.set_xticks(range(len(types)), [short.get(v, v) for v in types], fontsize=14, rotation=30, ha="right")
            a.set_title("Boundary type")
        else:
            xs1, xs2 = s1[k].values, s2[k].values
            a.set_title(COVNAME[k].split(" (")[0].capitalize())
            a.set_xlabel(COVNAME[k])
            for i in range(len(s1)):
                a.plot([s1[f"{k}_p25"].iloc[i], s1[f"{k}_p75"].iloc[i]], [100 * s1.swarm.iloc[i]] * 2, color="0.75",
                       lw=1.5, zorder=1)
        st = s1.unstable.values
        for xs, d, mk, col, lab, dx in ((xs1, s1, "o", "C0", "rule 1", -0.12 if k == "seg_type" else 0),
                                        (xs2, s2, "s", "C3", "rule 2", 0.12 if k == "seg_type" else 0)):
            yy = 100 * d.swarm.values
            a.errorbar(xs + dx, yy, yerr=[yy - 100 * d.swarm_lo.values, 100 * d.swarm_hi.values - yy], fmt="none",
                       ecolor=col, alpha=0.6, lw=1.3, zorder=2)
            a.scatter((xs + dx)[~st], yy[~st], marker=mk, s=60, color=col, label=lab, zorder=3)
            a.scatter((xs + dx)[st], yy[st], marker=mk, s=60, facecolor="none", edgecolor=col, zorder=3)
            a.scatter(xs + dx, 100 * d.shuf_median.values, marker="_", s=150, color="k", lw=2, zorder=4,
                      label="shuffled" if mk == "o" else None)
        for xv, yv, sname in zip(xs1, 100 * s1.swarm.values, s1.seg):
            if np.isfinite(xv):
                a.annotate(sname, (xv, yv), xytext=(4, 4), textcoords="offset points", fontsize=14)
        if k != "seg_type":
            for rule, yo in ((1, 0.98), (2, 0.90)):
                r = rho[(rho.rule == rule) & (rho.covariate == k) & (rho.measure == "share")].iloc[0]
                a.text(0.03, yo, f"r{rule} rho {r.rho:+.2f} [{r.block_lo:+.2f}, {r.block_hi:+.2f}] n={r.n_segments}",
                       transform=a.transAxes, va="top", fontsize=14, color="C0" if rule == 1 else "C3",
                       bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))
        a.set_ylabel("swarm share (%)")
        a.set_ylim(-2, 64)
        a.grid(alpha=0.3)
    axs.flat[5].legend(loc="upper left", fontsize=14, ncol=2, framealpha=0.9)
    fig.suptitle("Swarm share by segment, v4B_v4BM (open: n_L < 100)", fontsize=16)
    fig.savefig(out / "F1_segments_vs_covariates.png", dpi=150)
    plt.close(fig)
    # F2: map of cell swarm share with plate boundaries
    import pyproj
    import xarray as xr
    tr = pyproj.Transformer.from_crs("EPSG:4326", LAEA, always_xy=True)
    ds = xr.open_dataset(EG.C.DER / "bathy_roughness_500m.nc")
    z, lo2, la2 = ds.z.values[::4, ::4], ds.lon.values[::4, ::4], ds.lat.values[::4, ::4]
    fig, axs = plt.subplots(1, 2, figsize=(13, 8.5), constrained_layout=True, sharey=True)
    cmap = plt.get_cmap("viridis")
    for a, rule in zip(axs, (1, 2)):
        a.contour(lo2, la2, z, levels=[0], colors="0.4", linewidths=0.8)
        for _, r in B.iterrows():
            xx = np.array([0, 1, 1, 0]) + r["ix"]
            yy = np.array([0, 0, 1, 1]) + r["iy"]
            plo, pla = tr.transform(xx * CELL_KM * 1e3, yy * CELL_KM * 1e3, direction="INVERSE")
            v = r[f"swarm_r{rule}"]
            a.add_patch(Polygon(np.c_[plo, pla], closed=True, facecolor=cmap(min(v / 0.5, 1)),
                                edgecolor="k" if not r.unstable else "0.6", lw=0.6, hatch="//" if r.unstable else None))
        for sname, g in ax.groupby("section", sort=False):
            a.plot(g.lon, g.lat, color="r", lw=1.6)
        a.set_xlim(-131.5, -123.0)
        a.set_ylim(40.0, 48.8)
        a.set_aspect(1 / np.cos(np.radians(44.5)))
        a.set_title(f"Rule {rule}")
        a.set_xlabel("longitude")
        a.grid(alpha=0.3)
    axs[0].set_ylabel("latitude")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 50))
    fig.colorbar(sm, ax=axs, shrink=0.7, label="swarm share (%), 25 km cells (hatched: n_L < 100)")
    fig.suptitle("Swarm share per offshore 25 km cell, v4B_v4BM; red: plate boundaries v2", fontsize=16)
    fig.savefig(out / "F2_map_cells.png", dpi=150)
    plt.close(fig)
    # F3: Blanco classes
    fig, axs = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True, gridspec_kw=dict(width_ratios=[3, 1.2]))
    a = axs[0]
    bb = BB[BB.window.str.contains("primary") & BB["map"].str.startswith("D-B118")]
    colr = {"R": "C1", "N": "0.5", "X": "C4"}
    for c, g in bb.groupby("cls"):
        e = g[g.eligible]
        a.bar(e.bin_lo + 2.5, 100 * e.swarm_r1, width=4.6, color=colr[c], alpha=0.8,
              label={"R": "R", "N": "N", "X": "X (EBD)"}[c] + " (rule 1)")
        a.scatter(e.bin_lo + 2.5, 100 * e.swarm_r2, marker="s", s=25, color="k", zorder=3,
                  label="rule 2" if c == "N" else None)
    a.set_xlabel("s along the Blanco (km, from the Gorda Ridge)")
    a.set_ylabel("swarm share (%)")
    a.set_title("Blanco 5 km bins (>= 30 events), OBS years")
    a.legend(fontsize=14, ncol=2)
    a.grid(alpha=0.3)
    a = axs[1]
    bc = BC[BC.window.str.contains("primary") & BC["map"].str.startswith("D-B118") & BC.cls.isin(["R", "N", "X"])
            & BC.statistic.str.startswith("pooled")]
    for rule, dx, mk, col in ((1, -0.12, "o", "C0"), (2, 0.12, "s", "C3")):
        d = bc[bc.rule == rule]
        xs = np.arange(len(d)) + dx
        a.errorbar(xs, 100 * d.swarm, yerr=[100 * (d.swarm - d.swarm_lo), 100 * (d.swarm_hi - d.swarm)], fmt=mk,
                   color=col, ms=8, capsize=4, label=f"rule {rule}")
        a.set_xticks(range(len(d)), d.cls)
    a.set_title("Per class")
    a.legend(fontsize=14)
    a.grid(alpha=0.3)
    fig.savefig(out / "F3_blanco_classes.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
