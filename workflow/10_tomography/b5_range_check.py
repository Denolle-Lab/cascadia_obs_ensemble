"""Physical-range check of an offshore start model (D-B165, PI 2026-12-07 13:57; start model v0.5.2): a build gate.

  python b5_range_check.py --product NC --nll DIR [--nodes NC] [--nodes-nosed NC]
                           [--parent NC --parent-nll DIR --parent-nodes NC --parent-nodes-nosed NC] --out DIR

Why: v0.5.0 and v0.5.1 put Cascadia Basin sediment Vp/Vs (Zhu+ 2020 law) into a 9-19 km thick forearc wedge off Cape
Mendocino: 47 cells of the 1 km NonLinLoc field had Vp/Vs < 1.414 (negative Poisson's ratio) and 429 < 1.5. The node
QC tested only Vs >= Vp. This tool tests every rock value of the product nodes, the tomoDD node files, the NonLinLoc
field and the plate column itself (where it has weight) against the hard limits of isotropic elasticity and against
per-domain Vp/Vs windows, and exits 1 on any STOP. Design: paper_plan/cascade_driven/rebuild_mins1/v052/fix_design.md
(section 3), amended by the review (fix_design_review.md: B1 change-set rule, R1 slab-top control value, R3 ratio
precision). It never changes a value: everything outside a window is counted and reported with its cause.

Ratio: Vp/Vs = S / P of the stored float32 values (slownesses in the field, velocities at nodes), computed in float64
(review R3; the field's flattening factor cancels). Rock: Vp >= 1.6 km/s (b4_time_grids.FLUID_VP). Window edges are
tested with a tolerance of 1e-6 (float32 storage of v0.4.4's D-B051 cap at exactly 1.600).

Domain classes (cell centre or node, plate column of the point, rule geometry of the product's own oceanic_rule):
  fluid; marine sediment (domain 1, seafloor to plate top); oceanic crust (domain 1, plate top to Moho); forearc wedge
  frontal transition (domain 2, above the slab top, column A sediment-law weight > 0); forearc wedge rest (domain 2,
  above the slab top, law weight 0 = the base model); subducted crust (domain 2, slab top to Moho); mantle under the
  rule (domains 1-2, Moho to Moho + lid + taper); offshore below the rule (deeper); continental (domain 0).
  Rock above the seafloor (station source columns) takes the class of its column's seafloor point.

STOP (only the PI overrides), each counted per object:
  S1 a non-finite or non-positive value; a fluid cell that is not D-B005's water or air pair; a fluid cell changed
     against the parent;
  S2 a rock cell, product node or tomoDD node with Vp/Vs < sqrt(2) (Poisson's ratio < 0; includes Vs >= Vp);
  S3 the plate column, wherever its own weight is above 0 in either phase (product nodes: w_dom wl (1 - [R > 0]),
     not the stored total weight, which v0.5.3 raises where only the wedge acts; every field sub-sample of the
     builder's cell average, CELL_SUB km), with Vp/Vs < sqrt(2) or Vs >= Vp, evaluated directly with
     Rule.plate_velocity (a small weight can hide an impossible column: v0.5.1 had 19,733 such field cells);
  S4 a field cell with Vp/Vs < 1.5 (Poisson's ratio < 0.10);
  S5 a forearc-wedge cell or node (both wedge classes) with Vp/Vs < 1.5999 (below v0.4.4's floor);
  S6 (review B1) a rock cell or node that differs from the parent by more than 1e-6 km/s and lies outside its
     window or below 1.6, whatever its P and S weights. Without a parent every value counts as changed;
  S7 an out-of-window value deeper than 1.5 km below the seafloor made by the rule itself (rule weight > 0, equal P
     and S weights, no published regional table, and the base model's own ratio at the point not beyond the same
     window edge: cause_of), changed or not.
FLAG (counted, cause stated): every other out-of-window value, by cause: inherited_base (rule weight 0 in both
phases, or equal weights with the base model beyond the same window edge), unequal_PS_weights (separate P and S resolution masks, family C), regional_table (published local column),
columnA_within_1.5km_bsf (column A's design near the seafloor). Also reported: (R1) forearc columns where the slab-top
control value takes the sediment law at a wedge thicker than the law window's end, with the plate column there; (R2)
product nodes with equal weights below 2.5 km bsf whose ratio is not between the plate column's and the base's.

v0.5.3 candidates (D-B172, rule key wedge): class wedge_published = forearc domain above the slab top where the
published wedge column has weight (oceanic_rule.Rule.wedge_column, before the resolution factor); window 1.6-15 within
1.5 km bsf and 1.6-2.5 below (the column: Zhu+ 2020 law in the top part, up to 9.4 at the seafloor; Vp/Vs 1.9 of Chen
& McGuire 2016 or the Zhu law (<= 2.38 below 1.5 km bsf) below; blends with v0.4.4's 1.6-2.0 in the tapers); S5
covers it; S3 also tests the wedge column wherever it has weight; out-of-window wedge values within 1.5 km bsf are
FLAGs with cause wedge_within_1.5km_bsf, deeper ones S7. Weights (causes) are the rule's total weight,
w (1 - ww) + ww.

Windows (Vp/Vs; sources in fix_design.md section 3.3, citations corrected by the review C1):
  marine sediment 1.74-15, above 2.5 only within 1.5 km bsf (Zhu+ 2020 interval Vp/Vs 6.4-6.7 at the top, 1.74-1.95
  at the basement; Hamilton 1979); forearc wedge frontal transition 1.6-15 (blend of the law inside its window and
  v0.4.4); forearc wedge rest 1.6-2.5 (v0.4.4's range; continental average Poisson's ratio 0.265, Christensen 1996);
  oceanic crust 1.6-3.0 (column design 2.1 / 1.87 / 1.85; Gong & McGuire 2022 ~1.8; Au & Clowes 1984 layer 2B
  Poisson's ratio 0.28-0.34); subducted crust 1.6-2.3 (Gong & McGuire 2022; Merrill+ 2022 dipping layer > 1.75 and
  > 1.8 in the subducting plate); mantle 1.6-1.9 (Au & Clowes 1984 apparent ratio 1.67 / 1.81; Hyndman & Rogers 1981
  1.71, abstract only; dunite 0.25, Christensen 1996; Merrill+ 2022 < 1.65 in the oceanic lithosphere); offshore
  below the rule and continental 1.6-2.0 (v0.4.4 range, D-B051 floor 1.6). The upper bounds only decide what is
  reported; the STOPs are S1-S7.
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b4_time_grids as TG  # noqa: E402
import oceanic_rule as OR  # noqa: E402
from b2_fwd_common import mod_velocity  # noqa: E402

SQ2 = float(np.sqrt(2.0))
TOL = 1e-6                     # ratio tolerance at window edges (float32 storage)
DV = 1e-6                      # km/s: a value "changed" against the parent
CLASSES = ["fluid", "marine_sediment", "oceanic_crust", "wedge_frontal_transition", "wedge_rest", "subducted_crust",
           "mantle_rule", "offshore_below_rule", "continental", "wedge_published"]
C = {n: i for i, n in enumerate(CLASSES)}
WIN = {"marine_sediment": (1.74, 15.0), "oceanic_crust": (1.6, 3.0), "wedge_frontal_transition": (1.6, 15.0),
       "wedge_rest": (1.6, 2.5), "subducted_crust": (1.6, 2.3), "mantle_rule": (1.6, 1.9),
       "offshore_below_rule": (1.6, 2.0), "continental": (1.6, 2.0), "wedge_published": (1.6, 15.0)}
SED_DEEP_HI, SED_SHALLOW_BSF, DEEP_BSF = 2.5, 1.5, 1.5
WEDGE = (C["wedge_frontal_transition"], C["wedge_rest"], C["wedge_published"])
CAUSES = ["inherited_base", "unequal_PS_weights", "regional_table", "columnA_within_1.5km_bsf", "rule_made_deep",
          "wedge_within_1.5km_bsf"]
LO = np.array([np.nan] + [WIN[c][0] for c in CLASSES[1:]])
HI = np.array([np.nan] + [WIN[c][1] for c in CLASSES[1:]])


def poisson(r):
    r2 = np.asarray(r, "f8") ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return (r2 - 2.0) / (2.0 * (r2 - 1.0))


# ------------------------------------------------------------------ geometry and classes
def geometry(R, X, Y, sf):
    """Rule geometry at Lambert km points X, Y (any shape) with seafloor sf (km bsl, positive down)."""
    col = R.columns(X, Y)
    top = R.plate_top(sf, col)
    moho = R.moho_depth(sf, col)
    m = R.prm["mantle"]
    C_ = R.prm.get("column") or {}
    g = dict(col=col, dom=np.asarray(col["domain"]).astype(int), wdom=np.asarray(col["w_dom"], "f8"), sf=sf, top=top,
             moho=moho, deep=moho + m["lid_km"] + m["taper_km"])
    # R1: forearc columns where the slab-top control value (the law at the wedge thickness) is reached
    if C_.get("mode") == "smooth":
        skip = R.prm["crust"].get("forearc_skip_km", 0.0)
        t = np.asarray(R.forearc_t(col), "f8") * np.ones(np.shape(sf))
        th = np.maximum(top - sf, 0.0)
        h1 = float((C_.get("wedge_law_bsf_km") or [None, 5.0])[1])
        g["knot"] = (g["dom"] == 2) & (g["wdom"] > 0) & (skip * t < C_["top_tz_km"]) & (th > h1)
        g["knot_h1"] = h1
    else:
        g["knot"] = np.zeros(np.shape(sf), bool)
        g["knot_h1"] = None
    return g


def classify(z, g, R):
    """class codes (CLASSES), depth below the seafloor and sediment-law weight of the points at depth z (km bsl)."""
    sf = g["sf"]
    zc = np.maximum(z, sf)
    dsf = zc - sf
    dom = g["dom"]
    above = zc < g["top"]
    lw = np.zeros(np.shape(zc))
    m2 = (dom == 2) & above
    if np.any(m2):
        lw = np.where(m2, g["wdom"] * R.wedge_law_weight(dsf, g["col"]), 0.0)
    ww = wedge_weight(R, z, g)
    cls = np.select([dom == 0, above & (dom == 1), above & (dom == 2) & (ww > 0), above & (dom == 2) & (lw > 0),
                     above & (dom == 2), (zc < g["moho"]) & (dom == 1), (zc < g["moho"]) & (dom == 2), zc < g["deep"]],
                    [C["continental"], C["marine_sediment"], C["wedge_published"], C["wedge_frontal_transition"],
                     C["wedge_rest"], C["oceanic_crust"], C["subducted_crust"], C["mantle_rule"]],
                    default=C["offshore_below_rule"]).astype(np.int8)
    return cls, dsf, lw


def wedge_weight(R, z, g, values=False):
    """v0.5.3 (rule key wedge): weight of the published wedge column at depth z (km bsl) in the columns of g, before
    the resolution factor (0 without the key); computed only where the plate's wedge_w > 0. values: also (Vp, Vs)."""
    sf = np.asarray(g["sf"], "f8")
    shp = np.broadcast_shapes(np.shape(z), np.shape(sf))
    ww = np.zeros(shp)
    vp, vs = np.ones(shp), np.ones(shp)
    if getattr(R, "wedge", None):
        m = np.broadcast_to(np.asarray(g["col"]["wedge_w"], "f8"), shp) > 0
        if m.any():
            cm = {k: np.broadcast_to(np.asarray(g["col"][k]), shp)[m] for k in R.wedge_keys}
            a, b, c = R.wedge_column(np.broadcast_to(np.asarray(z, "f8"), shp)[m], np.broadcast_to(sf, shp)[m], cm)
            vp[m], vs[m], ww[m] = a, b, c
    return (vp, vs, ww) if values else ww


def window(cls, dsf):
    lo, hi = LO[cls], HI[cls].copy()
    hi = np.where((cls == C["marine_sediment"]) & (dsf > SED_SHALLOW_BSF), SED_DEEP_HI, hi)
    hi = np.where((cls == C["wedge_published"]) & (dsf > SED_SHALLOW_BSF), SED_DEEP_HI, hi)
    return lo, hi


def cause_of(wP, wS, regw, dsf, r, rbase, lo, hi, wedge=None):
    """cause of an out-of-window value (CAUSES). inherited_base: rule weight 0 in both phases, or equal P and S weights
    with the base model's own ratio at the point beyond the same window edge at least as far as the value (with equal
    weights the blended ratio lies between the plate column's and the base's, so the rule moved the value towards
    the window, not out of it; e.g. v0.4.4's Vp/Vs 1.90 at 25-27 km under the Mendocino triple junction, rule weight
    < 0.002)."""
    eq = np.abs(wP - wS) <= 1e-6
    with np.errstate(invalid="ignore"):
        inh_b = eq & (((r < lo) & (rbase <= r + TOL)) | ((r > hi) & (rbase >= r - TOL)))
    wedge = np.zeros(np.shape(r), bool) if wedge is None else wedge
    return np.select([(wP == 0) & (wS == 0), ~eq, inh_b, regw > 0, wedge & (dsf <= DEEP_BSF), dsf <= DEEP_BSF],
                     [0, 1, 0, 2, 5, 3], default=4).astype(np.int8)


def regional_w(R, col):
    w = np.zeros(np.shape(col["domain"]))
    for r in (R.prm.get("regional") or {}).get("regions") or []:
        w = np.maximum(w, np.where(np.asarray(col["domain"]) == 1, np.clip(col[f"reg_w_{r['name']}"], 0.0, 1.0), 0.0))
    return w


def stats(r, dsf, oow_lo, oow_hi, cause, changed, deep_bsf=None):
    """counts of one object x class (r: ratios of its rock values)."""
    o = {"n": int(r.size)}
    if not r.size:
        return o
    nu = poisson(r)
    q = np.quantile(r, [0.001, 0.5, 0.999])
    dmax = lambda m: round(float(dsf[m].max()), 2) if m.any() else None  # noqa: E731
    o.update(vpvs_min=round(float(r.min()), 4), vpvs_p001=round(float(q[0]), 4), vpvs_median=round(float(q[1]), 4),
             vpvs_p999=round(float(q[2]), 4), vpvs_max=round(float(r.max()), 4),
             poisson_min=round(float(nu.min()), 4), poisson_max=round(float(nu.max()), 4))
    for lab, m in (("vs_ge_vp", r <= 1.0), ("lt_1.155", r < 2 / np.sqrt(3)), ("lt_1.414", r < SQ2), ("lt_1.5", r < 1.5),
                   ("lt_1.5999", r < 1.5999), ("lt_1.6", r < 1.6), ("lt_1.6_tol", r < 1.6 - TOL),
                   ("at_1.600_floor", np.abs(r - 1.6) <= TOL), ("below_window", oow_lo), ("above_window", oow_hi),
                   ("gt_2.5", r > 2.5), ("poisson_gt_0.45", nu > 0.45)):
        o[lab] = int(m.sum())
        if lab in ("lt_1.6", "below_window", "above_window", "gt_2.5", "poisson_gt_0.45") and m.any():
            o[lab + "_deepest_bsf"] = dmax(m)
    oow = oow_lo | oow_hi
    o["out_of_window_by_cause"] = {CAUSES[c]: int((oow & (cause == c)).sum()) for c in range(len(CAUSES))}
    o["changed_vs_parent"] = int(changed.sum())
    o["changed_out_of_window_or_lt_1.6"] = int((changed & (oow | (r < 1.6 - TOL))).sum())
    return o


# ------------------------------------------------------------------ nodes (product grid)
def node_geometry(ds, R):
    lon, lat, dep = ds.longitude.values, ds.latitude.values, ds.depth.values
    LON, LAT = np.meshgrid(lon, lat)
    xk, yk = (v / 1e3 for v in TG.proj()(LON, LAT))
    sfn = -ds.surface_elevation.values.astype("f8")
    return dict(lon=LON, lat=LAT, dep=dep, g=geometry(R, xk, yk, sfn))


def cell_top_dsf(NG, rock):
    """tomoDD nodes (b5_start_model.py nodes, D-B160) are slowness means over each node's depth cell, from the
    seafloor for the first rock node of a column: depth below the seafloor of the top of that cell. The node's class
    is the class of its point; its cause and the sediment window's 1.5 km test use the top of the cell, because a
    node 1.5-2 km below the seafloor carries the sediment and crust top above it."""
    dep, sf = NG["dep"], NG["g"]["sf"]
    edges = np.r_[dep[0] - (dep[1] - dep[0]) / 2, (dep[1:] + dep[:-1]) / 2, dep[-1] + (dep[-1] - dep[-2]) / 2]
    out = np.zeros(rock.shape)
    for k in range(len(dep)):
        top = np.full(sf.shape, edges[k])
        if k == 0:
            top[:] = -1e9
        else:
            top = np.where(rock[k] & ~rock[k - 1], -1e9, top)
        out[k] = np.maximum(top, sf) - sf
    return out


def check_nodes(name, Vp, Vs, rock, NG, R, wP, wS, parent=None, plate=None, base=None, cap_area=None, cell=False,
                rbase=None):
    """one node object: per class stats, STOPs, rows below 1.6. Vp, Vs: stored float32 (depth, lat, lon).
    cell: tomoDD cell nodes (cause and sediment window from the top of the node's cell, cell_top_dsf)."""
    g, dep = NG["g"], NG["dep"]
    nz = len(dep)
    cls = np.zeros(Vp.shape, np.int8)
    dsf = np.zeros(Vp.shape)
    for k in range(nz):
        cls[k], dsf[k], _ = classify(dep[k], g, R)
    dtop = cell_top_dsf(NG, rock) if cell else dsf
    r = np.where(rock, Vp.astype("f8") / Vs.astype("f8"), np.nan)
    regw = np.broadcast_to(regional_w(R, g["col"])[None], Vp.shape)
    lo, hi = window(cls, dtop)
    cause = cause_of(wP, wS, regw, dtop, r, rbase if rbase is not None else np.full(r.shape, np.nan), lo, hi,
                     wedge=(cls == C["wedge_published"]))
    oow_lo, oow_hi = rock & (r < lo - TOL), rock & (r > hi + TOL)
    if parent is not None:
        changed = rock & ((np.abs(Vp.astype("f8") - parent[0]) > DV) | (np.abs(Vs.astype("f8") - parent[1]) > DV))
    else:
        changed = rock.copy()
    fin = np.isfinite(Vp) & np.isfinite(Vs) & (Vp > 0) & (Vs > 0)
    oow = oow_lo | oow_hi
    stop = {"S1_nonfinite_or_nonpositive": int((rock & ~fin).sum()),
            "S2_vpvs_lt_sqrt2": int((rock & (r < SQ2)).sum()),
            "S5_wedge_lt_1.5999": int((rock & np.isin(cls, WEDGE) & (r < 1.5999)).sum()),
            "S6_changed_out_of_window_or_lt_1.6": int((changed & (oow | (r < 1.6 - TOL))).sum()),
            "S7_rule_made_out_of_window_deeper_1.5km_bsf": int((oow & (cause == 4)).sum())}
    out = {"rock": int(rock.sum()), "classes": {}}
    for c in CLASSES[1:]:
        m = rock & (cls == C[c])
        out["classes"][c] = stats(r[m], dsf[m], oow_lo[m], oow_hi[m], cause[m], changed[m])
    out["changed_by_class"] = {c: int((changed & (cls == C[c])).sum()) for c in CLASSES[1:]} if parent is not None else None
    out["changed_by_domain"] = ({str(d): int((changed & (g["dom"][None] == d)).sum()) for d in (0, 1, 2)}
                                if parent is not None else None)
    if plate is not None:                                  # S3 at product nodes
        pvp, pvs = plate[:2]
        # where the plate column has weight of its own: (w_P, w_S) of the plate when given (v0.5.3: the stored
        # oceanic_weight_p/s is the rule's total weight w (1 - ww) + ww, which is > 0 where only the wedge acts)
        pwP, pwS = plate[2:] if len(plate) == 4 else (wP, wS)
        wt = rock & ((pwP > 0) | (pwS > 0))
        pr = np.where(wt, pvp / pvs, np.inf)
        stop["S3_plate_column_impossible_where_weighted"] = int((wt & ((pr < SQ2) | (pvs >= pvp))).sum())
        if getattr(R, "wedge", None):                  # v0.5.3: the published wedge column where it has weight
            wvp, wvs, wwn = np.ones(Vp.shape), np.ones(Vp.shape), np.zeros(Vp.shape)
            for k in range(nz):
                wvp[k], wvs[k], wwn[k] = wedge_weight(R, dep[k], g, values=True)
            wtw = rock & (wwn > 0)
            bad_w = wtw & ((wvp / wvs < SQ2) | (wvs >= wvp) | ~np.isfinite(wvp) | ~np.isfinite(wvs) | (wvs <= 0))
            stop["S3_plate_column_impossible_where_weighted"] += int(bad_w.sum())
            out["wedge_column_where_weighted"] = {"nodes": int(wtw.sum()), "impossible": int(bad_w.sum()),
                                                  "vpvs_min": round(float((wvp / wvs)[wtw].min()), 4) if wtw.any() else None,
                                                  "vpvs_max": round(float((wvp / wvs)[wtw].max()), 4) if wtw.any() else None,
                                                  "vs_min": round(float(wvs[wtw].min()), 4) if wtw.any() else None}
        out["plate_column_where_weighted"] = {"nodes": int(wt.sum()), "vpvs_min": round(float(pr[wt].min()), 4) if wt.any() else None,
                                              "by_class_min": {c: round(float(pr[wt & (cls == C[c])].min()), 4)
                                                               for c in CLASSES[1:] if (wt & (cls == C[c])).any()}}
        if base is not None:                               # R2: mediant test (equal weights, no Vs cap, > 2.5 km bsf)
            rb = base[0].astype("f8") / base[1].astype("f8")
            eq = wt & (np.abs(wP - wS) <= 1e-6) & (dsf > 2.5) & ~cap_area
            lo2, hi2 = np.minimum(pr, rb) - 1e-5, np.maximum(pr, rb) + 1e-5
            bad = eq & ((r < lo2) | (r > hi2))
            out["R2_mediant"] = {"tested": int(eq.sum()), "outside": int(bad.sum())}
    out["stop"] = stop
    # rows: every value below 1.6 and every STOP
    sel = rock & ((r < 1.6) | (r < SQ2) | (changed & (oow | (r < 1.6 - TOL))) | (oow & (cause == 4)))
    kk, jj, ii = np.nonzero(sel)
    rows = pd.DataFrame({"object": name, "lon": NG["lon"][jj, ii], "lat": NG["lat"][jj, ii], "z_km": dep[kk],
                         "dsf_km": dsf[kk, jj, ii], "cell_top_dsf_km": dtop[kk, jj, ii],
                         "class": [CLASSES[c] for c in cls[kk, jj, ii]],
                         "vp": Vp[kk, jj, ii], "vs": Vs[kk, jj, ii], "vpvs": r[kk, jj, ii],
                         "poisson": poisson(r[kk, jj, ii]), "w_p": wP[kk, jj, ii], "w_s": wS[kk, jj, ii],
                         "cause": [CAUSES[c] for c in cause[kk, jj, ii]], "changed": changed[kk, jj, ii],
                         "out_of_window": oow[kk, jj, ii]})
    return out, rows


# ------------------------------------------------------------------ the NonLinLoc field
_W = {}


def _plate_slice(k):
    """S3 on the field: the plate column at the builder's sub-samples of slice k, wherever its weight is above 0."""
    W = _W
    P = np.memmap(W["pfile"], dtype="<f4", mode="r", shape=W["shape"])
    vp = W["h"] / (np.asarray(P[:, :, k], "f8").ravel() * W["ef"][k])
    zt, ztt, ztb = W["zt"][k], W["ztt"][k], W["ztb"][k]
    sel = W["osel"] & (vp >= TG.FLUID_VP) & (ztt < W["deep"])
    idx = np.nonzero(sel)[0]
    if not idx.size:
        return k, idx, np.zeros(0), np.zeros(0, int), np.zeros(0)
    R = W["R"]
    sf = W["sf"][idx]
    col = {kk: np.asarray(v)[idx] for kk, v in W["col"].items()}
    res = {}
    inb = W["inside"][idx] & (zt >= W["m"]["z"][0]) & (zt <= W["m"]["z"][-1])
    for ph in ("P", "S"):
        res[ph] = np.zeros(idx.size)
        if inb.any():
            res[ph][inb] = mod_velocity(dict(W["m"], vp=W["rax"][ph], vs=W["rax"][ph]), "P", W["lon"][idx][inb],
                                        W["lat"][idx][inb], np.full(int(inb.sum()), zt), clamp_surface=False)
    a = np.maximum(ztt, sf)
    b = np.maximum(ztb, sf)
    u = (np.arange(W["nsub"]) + 0.5) / W["nsub"]
    cmin, nbad, wmax = np.full(idx.size, np.inf), np.zeros(idx.size, int), np.zeros(idx.size)
    step = max(1, 2_000_000 // W["nsub"])
    for s0 in range(0, idx.size, step):
        s = slice(s0, min(idx.size, s0 + step))
        z = a[s, None] + (b[s] - a[s])[:, None] * u[None, :]
        c = {kk: v[s, None] for kk, v in col.items()}
        pvp, pvs, wl = R.plate_velocity(z, sf[s, None], c)
        wP = c["w_dom"] * wl * (1.0 - np.clip(res["P"][s, None], 0.0, 1.0))
        wS = c["w_dom"] * wl * (1.0 - np.clip(res["S"][s, None], 0.0, 1.0))
        wt = (wP > 0) | (wS > 0)
        rr = pvp / pvs
        cm = np.where(wt, rr, np.inf).min(axis=1)
        nb = (wt & ((rr < SQ2) | (pvs >= pvp))).sum(axis=1)
        wm = np.maximum(wP, wS).max(axis=1)
        if getattr(R, "wedge", None):                  # v0.5.3: the published wedge column where it has weight
            wvp, wvs, ww = R.wedge_column(z, sf[s, None], c)
            wwP = ww * (1.0 - np.clip(res["P"][s, None], 0.0, 1.0))
            wwS = ww * (1.0 - np.clip(res["S"][s, None], 0.0, 1.0))
            wtw = (wwP > 0) | (wwS > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                rw = wvp / wvs
            badw = wtw & ((rw < SQ2) | (wvs >= wvp) | ~np.isfinite(rw) | (wvs <= 0))
            cm = np.minimum(cm, np.where(wtw, np.where(np.isfinite(rw), rw, -np.inf), np.inf).min(axis=1))
            nb = nb + badw.sum(axis=1)
            wm = np.maximum(wm, np.maximum(wwP, wwS).max(axis=1))
        cmin[s], nbad[s], wmax[s] = cm, nb, wm
    keep = np.isfinite(cmin)                              # cells with weight somewhere
    return k, idx[keep], cmin[keep], nbad[keep], wmax[keep]


def check_field(name, nll, h, ds, R, parent_nll=None, nproc=12, log=print):
    shape = TG.field_shape(h)
    nx, ny, nz = shape
    xs, ys, zs = (TG.G[k0] + h * np.arange(n) + h / 2 for k0, n in (("x0", nx), ("y0", ny), ("z0", nz)))
    X2, Y2 = np.meshgrid(xs, ys, indexing="ij")
    lon, lat = TG.proj()(X2 * 1e3, Y2 * 1e3, inverse=True)
    from b4_surface import surface_m
    surf = surface_m(lon, lat) / 1e3
    sf = -surf
    g = geometry(R, X2, Y2, sf)
    zt = TG.RE * (1 - np.exp(-zs / TG.RE))
    ztt = TG.RE * (1 - np.exp(-(zs - h / 2) / TG.RE))
    ztb = TG.RE * (1 - np.exp(-(zs + h / 2) / TG.RE))
    ef = np.exp(zs / TG.RE)
    pf, sfile = Path(nll) / "model.P.mod.buf", Path(nll) / "model.S.mod.buf"
    P = np.fromfile(pf, "<f4").reshape(shape)
    S = np.fromfile(sfile, "<f4").reshape(shape)
    fv = TG.fluid_velocities()
    if parent_nll is not None:
        P0 = np.memmap(Path(parent_nll) / "model.P.mod.buf", dtype="<f4", mode="r", shape=shape)
        S0 = np.memmap(Path(parent_nll) / "model.S.mod.buf", dtype="<f4", mode="r", shape=shape)
    regw = regional_w(R, g["col"])
    acc = {c: dict(r=[], dsf=[], lo=[], hi=[], cause=[], ch=[]) for c in CLASSES[1:]}
    stop = dict.fromkeys(["S1_nonfinite_or_nonpositive", "S1_fluid_not_db005_pair", "S1_fluid_changed_vs_parent",
                          "S2_vpvs_lt_sqrt2", "S3_plate_column_impossible_where_weighted", "S4_vpvs_lt_1.5",
                          "S5_wedge_lt_1.5999", "S6_changed_out_of_window_or_lt_1.6",
                          "S7_rule_made_out_of_window_deeper_1.5km_bsf"], 0)
    counts = {"cells": int(np.prod(shape)), "rock": 0, "water": 0, "air": 0, "rock_above_seafloor": 0, "changed": 0,
              "changed_by_class": dict.fromkeys(CLASSES, 0), "changed_by_domain": {"0": 0, "1": 0, "2": 0}}
    rows = []
    cls3 = np.zeros(shape, np.int8)
    dsf3 = np.zeros(shape, "f4")
    rax = OR.resolved_axes(ds)
    m = dict(lon=ds.longitude.values, lat=ds.latitude.values, z=ds.depth.values)
    mb = dict(m, vp=ds.Vp_tomography.values.transpose(2, 1, 0), vs=ds.Vs_tomography.values.transpose(2, 1, 0))
    inside = (lon >= m["lon"][0]) & (lon <= m["lon"][-1]) & (lat >= m["lat"][0]) & (lat <= m["lat"][-1])
    t0 = time.time()
    for k in range(nz):
        p, s = P[:, :, k].astype("f8"), S[:, :, k].astype("f8")
        fin = np.isfinite(p) & np.isfinite(s) & (p > 0) & (s > 0)
        stop["S1_nonfinite_or_nonpositive"] += int((~fin).sum())
        vp, vs = h / (p * ef[k]), h / (s * ef[k])
        r = s / p
        rock = fin & (vp >= TG.FLUID_VP)
        kind = "water" if zt[k] >= 0 else "air"
        fl = fin & ~rock
        okpair = (np.abs(vp - fv["P"][kind]) <= 1e-4) & (np.abs(vs - fv["S"][kind]) <= 1e-4)
        stop["S1_fluid_not_db005_pair"] += int((fl & ~okpair).sum())
        counts["rock"] += int(rock.sum())
        counts[kind] += int(fl.sum())
        counts["rock_above_seafloor"] += int((rock & (zt[k] < sf)).sum())
        cls, dsf, _ = classify(zt[k], g, R)
        cls = np.where(rock, cls, C["fluid"]).astype(np.int8)
        cls3[:, :, k], dsf3[:, :, k] = cls, dsf
        if parent_nll is not None:
            p0, s0 = np.asarray(P0[:, :, k], "f8"), np.asarray(S0[:, :, k], "f8")
            ch = (np.abs(vp - h / (p0 * ef[k])) > DV) | (np.abs(vs - h / (s0 * ef[k])) > DV)
            stop["S1_fluid_changed_vs_parent"] += int((ch & fl).sum())
        else:
            ch = rock.copy()
        counts["changed"] += int((ch & rock).sum())
        for c in CLASSES:
            counts["changed_by_class"][c] += int((ch & (cls == C[c])).sum())
        for d in (0, 1, 2):
            counts["changed_by_domain"][str(d)] += int((ch & rock & (g["dom"] == d)).sum())
        lo, hi = window(cls, dsf)
        olo, ohi = rock & (r < lo - TOL), rock & (r > hi + TOL)
        oow = olo | ohi
        # causes: rule weights at the cell centre (point blend weights), only where needed
        cause = np.full(r.shape, -1, np.int8)
        wPk, wSk = np.zeros(r.shape), np.zeros(r.shape)
        need = oow | (rock & (r < 1.6))
        if need.any():
            ii, jj = np.nonzero(need)
            colk = {kk: np.asarray(v)[ii, jj] for kk, v in g["col"].items()}
            _, _, wl = R.plate_velocity(np.full(ii.size, zt[k]), sf[ii, jj], colk)
            wpk = {}
            for ph in ("P", "S"):
                rr_ = np.zeros(ii.size)
                inb = inside[ii, jj] & (zt[k] >= m["z"][0]) & (zt[k] <= m["z"][-1])
                if inb.any():
                    rr_[inb] = mod_velocity(dict(m, vp=rax[ph], vs=rax[ph]), "P", lon[ii, jj][inb], lat[ii, jj][inb],
                                            np.full(int(inb.sum()), zt[k]), clamp_surface=False)
                wpk[ph] = colk["w_dom"] * wl * (1.0 - np.clip(rr_, 0.0, 1.0))
                if getattr(R, "wedge", None):          # v0.5.3: total weight w (1 - ww) + ww, as Rule.wedge_blend
                    wwk = wedge_weight(R, zt[k], {"sf": sf[ii, jj], "col": colk}) * (1.0 - np.clip(rr_, 0.0, 1.0))
                    wpk[ph] = wpk[ph] * (1.0 - wwk) + wwk
            bv = {}
            inb = inside[ii, jj] & (zt[k] >= m["z"][0]) & (zt[k] <= m["z"][-1])
            for ph in ("P", "S"):                      # the base model at the cell centre (NaN outside its grid)
                bv[ph] = np.full(ii.size, np.nan)
                if inb.any():
                    bv[ph][inb] = mod_velocity(mb, ph, lon[ii, jj][inb], lat[ii, jj][inb], np.full(int(inb.sum()), zt[k]),
                                               clamp_surface=False)
            cause[ii, jj] = cause_of(wpk["P"], wpk["S"], regw[ii, jj], dsf[ii, jj], r[ii, jj], bv["P"] / bv["S"],
                                     lo[ii, jj], hi[ii, jj], wedge=(cls[ii, jj] == C["wedge_published"]))
            wPk[ii, jj], wSk[ii, jj] = wpk["P"], wpk["S"]
        stop["S2_vpvs_lt_sqrt2"] += int((rock & (r < SQ2)).sum())
        stop["S4_vpvs_lt_1.5"] += int((rock & (r < 1.5)).sum())
        stop["S5_wedge_lt_1.5999"] += int((rock & np.isin(cls, WEDGE) & (r < 1.5999)).sum())
        s6 = rock & ch & (oow | (r < 1.6 - TOL))
        s7 = oow & (cause == 4)
        stop["S6_changed_out_of_window_or_lt_1.6"] += int(s6.sum())
        stop["S7_rule_made_out_of_window_deeper_1.5km_bsf"] += int(s7.sum())
        for c in CLASSES[1:]:
            mm = rock & (cls == C[c])
            a = acc[c]
            a["r"].append(r[mm].astype("f8")); a["dsf"].append(dsf[mm].astype("f4"))
            a["lo"].append(olo[mm]); a["hi"].append(ohi[mm]); a["cause"].append(cause[mm]); a["ch"].append(ch[mm])
        sel = rock & ((r < 1.6) | s6 | s7)
        if sel.any():
            ii, jj = np.nonzero(sel)
            rows.append(pd.DataFrame({"object": name, "i": ii, "j": jj, "k": k, "lon": lon[ii, jj], "lat": lat[ii, jj],
                                      "z_km": zt[k], "dsf_km": dsf[ii, jj], "class": [CLASSES[c] for c in cls[ii, jj]],
                                      "vp": vp[ii, jj], "vs": vs[ii, jj], "vpvs": r[ii, jj], "poisson": poisson(r[ii, jj]),
                                      "w_p": wPk[ii, jj], "w_s": wSk[ii, jj],
                                      "cause": [CAUSES[c] if c >= 0 else "" for c in cause[ii, jj]],
                                      "changed": ch[ii, jj], "out_of_window": oow[ii, jj]}))
    log(f"{name}: classes and values done ({time.time() - t0:.0f} s)")
    out = {"counts": counts, "classes": {}}
    for c in CLASSES[1:]:
        a = {kk: np.concatenate(v) for kk, v in acc[c].items()}
        out["classes"][c] = stats(a["r"], a["dsf"], a["lo"], a["hi"], a["cause"], a["ch"])
    del acc
    # S3: the plate column at every sub-sample where it has weight (parallel over depth slices)
    nsub = max(1, int(np.ceil(h / TG.CELL_SUB))) if TG.CELL_SUB else 1
    osel = ((g["dom"] == 1) | (g["dom"] == 2)) & (g["wdom"] > 0)
    if getattr(R, "wedge", None):                      # v0.5.3: and the columns of the published wedge
        osel = osel | ((g["dom"] == 2) & (np.asarray(g["col"]["wedge_w"], "f8") > 0))
    _W.clear()
    _W.update(pfile=str(pf), shape=shape, h=h, ef=ef, zt=zt, ztt=ztt, ztb=ztb, osel=osel.ravel(),
              deep=g["deep"].ravel(), R=R, sf=sf.ravel(), col={kk: np.asarray(v).ravel() for kk, v in g["col"].items()},
              inside=inside.ravel(), lon=lon.ravel(), lat=lat.ravel(), m=m, rax=rax, nsub=nsub)
    t0 = time.time()
    pc = {"cells_weighted": 0, "cells_impossible": 0, "subsamples_impossible": 0, "vpvs_min": np.inf,
          "by_class_min": {}, "by_class_cells": {}, "knot_columns": int((g["knot"] & osel).sum()),
          "knot_h1_km": g["knot_h1"], "knot_cells_weighted": 0, "knot_vpvs_min": np.inf,
          "rule_columns": int(osel.sum()), "rule_columns_without_geometry": int((osel & ~np.isfinite(g["deep"])).sum())}
    bad_rows = []
    knot = g["knot"].ravel()
    with mp.get_context("fork").Pool(nproc) as pool:
        for k, idx, cmin, nbad, wmax in pool.imap_unordered(_plate_slice, range(nz)):
            if not idx.size:
                continue
            ii, jj = np.unravel_index(idx, (nx, ny))
            ck = cls3[ii, jj, k]
            pc["cells_weighted"] += int(idx.size)
            pc["cells_impossible"] += int((nbad > 0).sum())
            pc["subsamples_impossible"] += int(nbad.sum())
            pc["vpvs_min"] = min(pc["vpvs_min"], float(cmin.min()))
            for c in np.unique(ck):
                mm = ck == c
                n_ = CLASSES[c]
                pc["by_class_min"][n_] = min(pc["by_class_min"].get(n_, np.inf), float(cmin[mm].min()))
                pc["by_class_cells"][n_] = pc["by_class_cells"].get(n_, 0) + int(mm.sum())
            kn = knot[idx]
            if kn.any():
                pc["knot_cells_weighted"] += int(kn.sum())
                pc["knot_vpvs_min"] = min(pc["knot_vpvs_min"], float(cmin[kn].min()))
            if (nbad > 0).any():
                b_ = nbad > 0
                bad_rows.append(pd.DataFrame({"object": name + "_plate_column", "i": ii[b_], "j": jj[b_], "k": k,
                                              "lon": lon[ii[b_], jj[b_]], "lat": lat[ii[b_], jj[b_]], "z_km": zt[k],
                                              "dsf_km": dsf3[ii[b_], jj[b_], k],
                                              "class": [CLASSES[c] for c in ck[b_]], "vpvs": cmin[b_],
                                              "w_p": wmax[b_], "cause": "plate_column_impossible_where_weighted"}))
    stop["S3_plate_column_impossible_where_weighted"] = pc["cells_impossible"]
    pc = {kk: (None if isinstance(v, float) and not np.isfinite(v) else v) for kk, v in pc.items()}
    pc["by_class_min"] = {kk: round(v, 4) for kk, v in pc["by_class_min"].items()}
    out["plate_column"] = pc
    log(f"{name}: plate column done ({time.time() - t0:.0f} s)")
    out["stop"] = stop
    rows = pd.concat(rows + bad_rows, ignore_index=True) if rows or bad_rows else pd.DataFrame()
    return out, rows


def family(df):
    """family label of each row below 1.6 (fix_design.md section 2.4 names)."""
    f = np.full(len(df), "other", object)
    wedge = df["class"].isin(["wedge_frontal_transition", "wedge_rest"]).values
    pub = (df["class"] == "wedge_published").values
    inh = (df["cause"] == "inherited_base").values
    floor = (np.abs(df["vpvs"] - 1.6) <= TOL).values if "vpvs" in df else np.zeros(len(df), bool)
    f[wedge & ~inh & (df["lat"] < 45).values] = "A: forearc wedge rule, Mendocino"
    f[wedge & ~inh & (df["lat"] >= 45).values] = "B: forearc wedge rule, north"
    f[(df["cause"] == "unequal_PS_weights").values] = "C: unequal P/S weights"
    f[inh & floor] = "D: v0.4.4 floor 1.600 (inherited)"
    f[inh & ~floor] = "inherited from v0.4.4"
    f[pub & ~inh] = "W: published wedge column (v0.5.3)"
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--product", required=True)
    ap.add_argument("--nll", help="folder with model.P.mod.buf, model.S.mod.buf (the product's NonLinLoc field)")
    ap.add_argument("--cell", type=float, default=1.0, help="field cell size, km (1.0, or 0.5 at the grid gate)")
    ap.add_argument("--nodes")
    ap.add_argument("--nodes-nosed")
    ap.add_argument("--parent")
    ap.add_argument("--parent-nll")
    ap.add_argument("--parent-nodes")
    ap.add_argument("--parent-nodes-nosed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nproc", type=int, default=12)
    a = ap.parse_args()
    np.seterr(divide="ignore", invalid="ignore")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda s: print(f"{time.strftime('%F %T')} {s}", flush=True)  # noqa: E731
    ds = xr.open_dataset(a.product).load()
    R = OR.Rule.from_dataset(ds, store=Path(a.product).parent)
    if R is None:
        raise SystemExit(f"{a.product}: no oceanic_rule (nothing to check)")
    rep = {"product": str(a.product), "product_sha256": OR.sha256(a.product), "version": ds.attrs.get("version"),
           "variant": R.prm.get("variant"), "parent": a.parent, "windows": WIN, "tolerance_ratio": TOL,
           "changed_threshold_km_s": DV, "objects": {}}
    allrows = []
    NG = node_geometry(ds, R)
    rock = ds.medium.values == 0
    wP, wS = ds.oceanic_weight_p.values.astype("f8"), ds.oceanic_weight_s.values.astype("f8")
    par = xr.open_dataset(a.parent).load() if a.parent else None
    # plate column at the product nodes, and the plate's own weight there as b4_v62_model builds it
    # (w_dom wl (1 - [resolution > 0]) per phase; S3 tests the plate column where this is > 0, as the field part does)
    pvp, pvs = np.zeros(ds.Vp.shape), np.ones(ds.Vp.shape)
    pwP, pwS = np.zeros(ds.Vp.shape), np.zeros(ds.Vp.shape)
    wdom = np.asarray(NG["g"]["col"]["w_dom"], "f8")
    for k, z in enumerate(NG["dep"]):
        pvp[k], pvs[k], wl = R.plate_velocity(z, NG["g"]["sf"], NG["g"]["col"])
        pwP[k] = wdom * wl * (1.0 - (ds.resolution_p.values[k] > 0))
        pwS[k] = wdom * wl * (1.0 - (ds.resolution_s.values[k] > 0))
    dep = NG["dep"]
    rbase = ds.Vp_tomography.values.astype("f8") / ds.Vs_tomography.values.astype("f8")   # base model ratio at the nodes
    sct = float(ds.attrs.get("shallow_crust_thickness_km", 0.0) or 0.0)
    cap = rock & (ds.offshore.values[None] == 1) & (dep[:, None, None] >= 0) & (dep[:, None, None] + ds.surface_elevation.values[None] <= sct)
    o, rw = check_nodes("product_nodes", ds.Vp.values, ds.Vs.values, rock, NG, R, wP, wS,
                        parent=(par.Vp.values.astype("f8"), par.Vs.values.astype("f8")) if par is not None else None,
                        plate=(pvp, pvs, pwP, pwS), base=(ds.Vp_tomography.values, ds.Vs_tomography.values), cap_area=cap,
                        rbase=rbase)
    rep["objects"]["product_nodes"] = o
    allrows.append(rw)
    log("product nodes done")
    for lab, f, pf in (("tomodd_nodes", a.nodes, a.parent_nodes), ("tomodd_nodes_nosed", a.nodes_nosed, a.parent_nodes_nosed)):
        if not f:
            continue
        tn = xr.open_dataset(f).load()
        rk = tn.medium.values == 0
        pp = None
        if pf:
            tp = xr.open_dataset(pf).load()
            pp = (tp.Vp.values.astype("f8"), tp.Vs.values.astype("f8"))
        o, rw = check_nodes(lab, tn.Vp.values, tn.Vs.values, rk, NG, R, wP, wS, parent=pp, cell=True, rbase=rbase)
        rep["objects"][lab] = o
        allrows.append(rw)
        log(f"{lab} done")
    if a.nll:
        o, rw = check_field(f"field_{a.cell:g}km", a.nll, a.cell, ds, R, parent_nll=a.parent_nll, nproc=a.nproc, log=log)
        rep["objects"][f"field_{a.cell:g}km"] = o
        allrows.append(rw)
    rows = pd.concat([r for r in allrows if len(r)], ignore_index=True) if any(len(r) for r in allrows) else pd.DataFrame()
    if len(rows):
        rows["family"] = family(rows)
        rows.to_csv(out / "range_check_rows.csv", index=False, float_format="%.6g")
        lt16 = rows[(rows["vpvs"] < 1.6) & ~rows["object"].str.endswith("_plate_column")]
        rep["below_1.6_by_object_family"] = {f"{ob} | {fa}": int(n) for (ob, fa), n in
                                             lt16.groupby(["object", "family"]).size().items()}
    stops = {ob: {kk: v for kk, v in o["stop"].items() if v} for ob, o in rep["objects"].items()}
    rep["stops"] = {ob: s for ob, s in stops.items() if s}
    rep["verdict"] = "STOP" if rep["stops"] else "PASS"
    rep["seconds"] = round(time.time() - t0)
    rep["utc"] = time.strftime("%FT%T%z")

    def _clean(x):
        if isinstance(x, dict):
            return {str(kk): _clean(v) for kk, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_clean(v) for v in x]
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        return x
    (out / "range_check.json").write_text(json.dumps(_clean(rep), indent=1))
    log(f"verdict {rep['verdict']}: {json.dumps(_clean(rep['stops']))}")
    sys.exit(1 if rep["stops"] else 0)


if __name__ == "__main__":
    main()
