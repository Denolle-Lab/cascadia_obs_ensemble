#!/usr/bin/env python
"""F1 (depth-fix study, plan EL-099): fm3d (FMTOMO v1.1 forward solver) against exact layered 1D times.

Laterally homogeneous models on a sphere (seafloor = explicit top interface, receivers on it), run with fm3d as a
local-earthquake problem (sources at depth, receivers on the seafloor, P = velocity type 1, S = type 2), compared with
exact first-arrival times (`seismo forward reference --flatten`, direct and head waves in fine flat layers after the
Earth-flattening transform, which is exact for a spherically symmetric model).

Two references per run:
  * 'own'    : the exact times of fm3d's OWN continuous model (each region's cubic B-spline evaluated every 0.01 km,
               cut at the region's interfaces). FMTOMO minus 'own' = the solver error (FMM, grid, source refinement).
  * 'target' : the exact times of the target model (the layers we meant). FMTOMO minus 'target' = solver error plus
               the representation error of the B-spline nodes (how the velocity grid carries a thin layer).
Models: 'stress' (0.4 km at Vp 1.75 / Vs 0.45 over oceanic crust), 'extreme' (0.3 km at Vp 1.60 / Vs 0.30),
'wedge' (3 km of wedge sediment, Vs 0.6-2.0, vertical S delay 2.6 s, under a slope OBS at 1 km), 'v052col' (the
v0.5.2 oceanic-rule column at the centre of tile t10_45, reconstructed from the rule parameters in
field_1.P.mask.json and the plate column: 0.114 km of sediment with Vs from 0.18 km/s, 6 km crust, mantle 8.0).
Representations: 'explicit' (slow layer between two interfaces), 'nodes' (slow layer as B-spline nodes; Moho kept as
an interface), 'allnodes' (one region below the seafloor). Propagation grids: C1 (1.0 km lateral, 0.5 km vertical),
C2 (0.5, 0.25), C3 (0.25, 0.1; near box to 50 km). Source refinement 5 x 5 unless --refine.

Usage (nice 15, <= 6 workers):
  python f1_1d.py run --fm3d BIN/fm3d --work /wd4/.../F/f1_1d --out <study>/F/checks/forward/1d [--only REGEX]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fm3d_io as F  # noqa: E402

R = F.R_EARTH
LAT_LO, LAT_HI, SRC_LAT, SRC_LON = 48.70, 48.90, 48.80, -130.0
WEST_KM = 8.0
DIST = [0, 0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12.5, 15, 17.5, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 110, 120,
        130, 140, 150]
CONFIGS = {  # name: (lateral km, vertical km, max distance km, bottom km bsl)
    "C1": (1.0, 0.5, 150.0, 40.0),
    "C2": (0.5, 0.25, 150.0, 40.0),
    "C3": (0.25, 0.1, 50.0, 24.0),
}


def lin(h0, h1, v0, v1):
    return lambda h: v0 + (v1 - v0) * (np.asarray(h, float) - h0) / (h1 - h0)


def const(v):
    return lambda h: np.full(np.shape(h), float(v))


# v0.5.2 oceanic rule at the t10_45 centre (field_1.P.mask.json oceanic_rule; v0.5.2_plate.nc column x -270.5,
# y 408.5: seafloor 2.817 km, sed_km 0.114, crust_km 6.0, mantle_vp 8.0)
_A, _B, _C, _E = 6.672, 7.299, 2.728, 0.09


def _sed_vp(h):
    return np.minimum(1.7 + 0.6 * np.asarray(h, float), 4.0)


def _sed_vs(h):
    h = np.asarray(h, float)
    return np.maximum(_sed_vp(h) / (_A * np.exp(-_B * h) + _C * np.exp(-_E * h)), 0.1)


SED = 0.114
MODELS = {
    "stress": dict(d_sf=2.6, slow=0.4, moho=6.4, segs=[
        (0.0, 0.4, const(1.75), const(0.45)),
        (0.4, 2.4, lin(0.4, 2.4, 4.5, 6.5), lin(0.4, 2.4, 2.4, 3.5)),
        (2.4, 6.4, lin(2.4, 6.4, 6.6, 7.0), lin(2.4, 6.4, 3.65, 3.85)),
        (6.4, 60.0, const(8.0), const(4.5))]),
    "extreme": dict(d_sf=2.6, slow=0.3, moho=6.3, segs=[
        (0.0, 0.3, const(1.60), const(0.30)),
        (0.3, 2.3, lin(0.3, 2.3, 4.5, 6.5), lin(0.3, 2.3, 2.4, 3.5)),
        (2.3, 6.3, lin(2.3, 6.3, 6.6, 7.0), lin(2.3, 6.3, 3.65, 3.85)),
        (6.3, 60.0, const(8.0), const(4.5))]),
    "wedge": dict(d_sf=1.0, slow=3.0, moho=18.0, segs=[
        (0.0, 3.0, lin(0, 3.0, 1.9, 4.0), lin(0, 3.0, 0.6, 2.0)),
        (3.0, 18.0, lin(3.0, 18.0, 5.0, 6.8), lin(3.0, 18.0, 2.8, 3.85)),
        (18.0, 60.0, const(7.8), const(4.4))]),
    "v052col": dict(d_sf=2.817, slow=SED, moho=SED + 6.0, segs=[
        (0.0, SED, _sed_vp, _sed_vs),
        (SED, SED + 0.5, lin(SED, SED + 0.5, 3.5, 4.8), lin(SED, SED + 0.5, 3.5 / 2.1, 4.8 / 2.1)),
        (SED + 0.5, SED + 2.5, lin(SED + 0.5, SED + 2.5, 4.8, 6.5), lin(SED + 0.5, SED + 2.5, 4.8 / 1.87, 6.5 / 1.87)),
        (SED + 2.5, SED + 6.0, lin(SED + 2.5, SED + 6.0, 6.6, 7.1), lin(SED + 2.5, SED + 6.0, 6.6 / 1.85, 7.1 / 1.85)),
        (SED + 6.0, 60.0, const(8.0), const(8.0 / 1.75))]),
}


def _v052s():
    """The production v0.5.2 column (v052_model.velocity: the blend the NLL fields average, checked against the 0.5
    and 1 km field cells to 6e-8) at OBS J69C.7D (Lambert -216.48, 406.41; tile t10_45): seafloor 2.569 km, sediment
    0.516 km (Vs 0.18 -> 0.72 km/s), crust 8.46 km, smooth Moho (1 km gradient to 8.0), lid to Moho + 10 km, then the
    taper to v0.4.2's mantle. Tabulated every 2 m; interpolated linearly."""
    import v052_model as V
    x, y = -216.48, 406.41
    sf = float(-V.surface_km(np.array([x]), np.array([y]))[0])
    rule, _, _, _ = V.load()
    col = rule.columns(np.array([x]), np.array([y]))
    h = np.arange(0.0, 60.0 + 1e-9, 0.002)
    vp, vs, _, _ = V.velocity(np.full(h.shape, x), np.full(h.shape, y), sf + h, sf=sf)
    sed = float(col["sed_km"][0])
    return dict(d_sf=round(sf, 4), slow=round(sed, 4), moho=round(sed + float(col["crust_km"][0]), 4),
                table=(h, vp, vs), station="J69C.7D", x=x, y=y)


VARIANTS = [  # name, model, representation, control spacing dz_v (km; or (region 1, other regions))
    ("stress_explicit", "stress", "explicit", 0.25),
    ("stress_nodes0.1", "stress", "nodes", 0.1),
    ("stress_nodes0.5", "stress", "nodes", 0.5),
    ("extreme_explicit", "extreme", "explicit", 0.25),
    ("extreme_nodes0.1", "extreme", "nodes", 0.1),
    ("wedge_explicit", "wedge", "explicit", 0.25),
    ("wedge_nodes0.25", "wedge", "nodes", 0.25),
    ("wedge_nodes1.0", "wedge", "nodes", 1.0),
    ("v052col_explicit", "v052col", "explicit", 0.05),
    ("v052col_nodes0.1", "v052col", "nodes", 0.1),
    ("v052col_allnodes0.25", "v052col", "allnodes", 0.25),
    ("v052col_allnodes0.5", "v052col", "allnodes", 0.5),
    # 'top' (the F2 candidate): the slow layer between two explicit interfaces, crust and mantle (Moho) as nodes: one
    # path per phase is the first arrival (no head-wave branch, whose ray validity fails over grid-dependent ranges)
    ("stress_top", "stress", "top", (0.1, 0.25)),
    ("extreme_top", "extreme", "top", (0.1, 0.25)),
    ("wedge_top", "wedge", "top", (0.25, 0.25)),
    ("v052s_top", "v052s", "top", (0.02, 0.25)),
    ("v052s_allnodes0.1", "v052s", "allnodes", 0.1),
]
LAZY = {"v052s": _v052s}


def model(name):
    if name not in MODELS:
        MODELS[name] = LAZY[name]()
    return MODELS[name]


def target(model, phase, h):
    """Target velocity at depth h below the seafloor (km)."""
    m = globals()["model"](model)
    h = np.asarray(h, float)
    if "table" in m:
        hh, vp, vs = m["table"]
        return np.interp(np.maximum(h, 0.0), hh, vp if phase == "P" else vs)
    out = np.full(h.shape, np.nan)
    for h0, h1, fp, fs in m["segs"]:
        sel = (h >= h0) & (h < h1) if h1 < 60 else (h >= h0)
        out[sel] = (fp if phase == "P" else fs)(h[sel])
    sel = h < 0
    out[sel] = (m["segs"][0][2] if phase == "P" else m["segs"][0][3])(np.zeros(sel.sum()))
    return out


def regions(model, rep):
    """Region boundaries (depth below seafloor of each interior interface)."""
    m = globals()["model"](model)
    if rep == "explicit":
        return [m["slow"], m["moho"]]
    if rep == "top":
        return [m["slow"]]
    if rep == "nodes":
        return [m["moho"]]
    return []


def region_controls(model, phase, h_nodes, h_top, h_bot, dz, top_const=False):
    """Control values of one region at node depths h_nodes: target inside [h_top, h_bot]; outside, linear
    continuation of the boundary slope for 2.5 nodes, then constant (so the spline inside the region is unaffected
    beyond 2 nodes and a linear segment is reproduced exactly). top_const: constant above h_top (used when the region
    holds a thin layer as nodes, whose top slope would cross the layer)."""
    eps = 1e-6
    v = target(model, phase, np.clip(h_nodes, h_top, h_bot - eps))
    st = (target(model, phase, np.array([h_top + dz])) - target(model, phase, np.array([h_top + eps])))[0] / (dz - eps)
    sb = (target(model, phase, np.array([h_bot - eps])) - target(model, phase, np.array([h_bot - dz])))[0] / (dz - eps)
    above = h_nodes < h_top
    below = h_nodes > h_bot
    da = np.clip(h_top - h_nodes[above], 0, 2.5 * dz)
    db = np.clip(h_nodes[below] - h_bot, 0, 2.5 * dz)
    v[above] = target(model, phase, np.array([h_top + eps]))[0] - (0.0 if top_const else st) * da
    v[below] = target(model, phase, np.array([h_bot - eps]))[0] + sb * db
    return np.maximum(v, 0.05)


def build_run(run, variant, cfg, refine=(5, 5), recip=False):
    name, model, rep, dzv = variant
    m = globals()["model"](model)
    dh, dr, dmax, zbot = CONFIGS[cfg]
    d_sf = m["d_sf"]
    run.mkdir(parents=True, exist_ok=True)
    # propagation grid
    km_lat = np.pi * R / 180.0
    km_lon = km_lat * np.cos(np.radians(SRC_LAT))
    dlat, dlon = dh / km_lat, dh / km_lon
    lon0 = SRC_LON - WEST_KM / km_lon
    nlon = int(np.ceil((WEST_KM + dmax + 6.0) / dh)) + 1
    nlat = int(np.ceil((LAT_HI - LAT_LO) / dlat)) + 1
    top = -(d_sf - dr)
    nr = int(np.ceil((zbot - (d_sf - dr)) / dr)) + 1
    pg = F.PropGrid(nr, nlat, nlon, dr, dlat, dlon, top, LAT_LO, lon0, refine[0], refine[1])
    pg.write(run / "propgrid.in")
    # interfaces: top (seafloor), interior, bottom
    b = regions(model, rep)
    il = 0.02
    ilat0, ilon0 = LAT_LO - 2 * il, lon0 - 2 * il
    inlat = int(np.ceil((pg.lat1 - LAT_LO) / il)) + 5
    inlon = int(np.ceil((pg.lon1 - lon0) / il)) + 5
    zb_if = zbot - 0.5 * dr
    depths = [d_sf] + [d_sf + h for h in b] + [zb_if]
    F.write_interfaces(run / "interfaces.in", ilat0, il, inlat, ilon0, il, inlon,
                       [np.full((inlat, inlon), R - d) for d in depths])
    # velocity grids (laterally constant), one per region, two types (P, S)
    tops = [0.0] + list(b)
    bots = list(b) + [zb_if - d_sf]
    dzs = [dzv[0] if k == 0 else dzv[1] for k in range(len(tops))] if isinstance(dzv, (list, tuple)) else [dzv] * len(tops)
    vgs = [F.Grid3.covering(pg, dz, 0.05, 0.05) for dz in dzs]
    vals, prof = [], {}
    for ph in ("P", "S"):
        per = []
        for k, (ht, hb) in enumerate(zip(tops, bots)):
            vg, dzv_k = vgs[k], dzs[k]
            r_nodes = vg.axes()[0]
            h_nodes = (R - r_nodes) - d_sf
            if rep == "allnodes":
                c = target(model, ph, h_nodes)                    # nodes sample the target as is (grid3dg practice)
            elif rep == "nodes" and k == 0:                       # slow layer as nodes, Moho continued as for a region
                c = region_controls(model, ph, h_nodes, ht, hb, dzv_k, top_const=True)
            else:
                c = region_controls(model, ph, h_nodes, ht, hb, dzv_k)
            per.append(np.broadcast_to(c[:, None, None], (vg.nr, vg.nlat, vg.nlon)))
            prof[(ph, k)] = c
        vals.append(per)
    F.write_vgrids(run / "vgrids.in", vgs, vals)
    F.write_mode_set(run / "mode_set.in")
    F.write_frechet_off(run / "frechet.in")
    # sources and receivers
    sdeps = [3.5, 4, 5, 7, 10, 15, 20, 27] if model == "wedge" else [0.5, 1, 2, 4, 7, 10, 15, 20, 27]
    if cfg == "C3":
        sdeps = [h for h in sdeps if h <= 10]
    dists = [d for d in DIST if d <= dmax]
    srcs, rays, branches = [], [], []
    moho_if = (b.index(m["moho"]) + 2) if m["moho"] in b else None      # interface number of an explicit Moho
    for i, h in enumerate(sdeps):
        k = int(np.searchsorted(np.array(b), h, side="right")) + 1     # region of the source
        paths = [F.path_up(k, 1), F.path_up(k, 2)]
        br = [("P", "direct"), ("S", "direct")]
        if moho_if is not None and moho_if > k:                        # first arrivals may come through the mantle
            paths += [F.path_refracted(k, moho_if, 1), F.path_refracted(k, moho_if, 2)]
            br += [("P", "refracted"), ("S", "refracted")]
        srcs.append(F.Source(d_sf + h, SRC_LAT, SRC_LON, paths))
        rays += [(i + 1, j + 1) for j in range(len(paths))]
        branches += br
    rlat, rlon = F.destination(SRC_LAT, SRC_LON, 90.0, np.array(dists, float))
    recip_rows = None
    if recip:            # reciprocal geometry: one source just below the seafloor, receivers at the source points
        assert rep in ("top", "allnodes"), "reciprocal runs need the Moho as nodes (one path per phase)"
        regs = sorted({int(np.searchsorted(np.array(b), h, side="right")) + 1 for h in sdeps})
        paths, pid = [], {}
        for k in regs:
            for vt, ph in ((1, "P"), (2, "S")):
                pid[(k, ph)] = len(paths) + 1
                paths.append(F.path_down(k, vt))
        srcs = [F.Source(d_sf + 0.005, SRC_LAT, SRC_LON, paths)]
        recs, recip_rows = [], []
        for h in sdeps:
            k = int(np.searchsorted(np.array(b), h, side="right")) + 1
            for la, lo, dd in zip(rlat, rlon, dists):
                recs.append((d_sf + h, float(la), float(lo), [(1, pid[(k, "P")]), (1, pid[(k, "S")])]))
                recip_rows.append((h, dd))
        rays, branches = [], [("P", "direct"), ("S", "direct")]
    else:
        recs = []
        for la, lo in zip(rlat, rlon):
            recs.append((d_sf, float(la), float(lo), rays))
    F.write_sources(run / "sources.in", srcs)
    F.write_receivers(run / "receivers.in", recs)
    meta = dict(variant=name, model=model, rep=rep, dz_v=dzv, config=cfg, refine=list(refine), d_sf=d_sf,
                interfaces_bsf=b, n_nodes=pg.n_nodes, prop=pg.__dict__, vgrids=[g.__dict__ for g in vgs],
                sources_bsf=sdeps, distances=dists, receivers=[(float(a), float(o)) for a, o in zip(rlat, rlon)],
                rays=rays, branches=branches, recip=recip, recip_rows=recip_rows)
    (run / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    np.savez(run / "controls.npz", **{f"{ph}{k}": v for (ph, k), v in prof.items()})
    return meta


def run_fm3d(run, fm3d):
    t0 = time.time()
    with open(run / "fm3d.log", "w") as log:
        p = subprocess.run(["nice", "-n", "15", fm3d], cwd=run, stdout=log, stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL)
    (run / "fm3d.rc").write_text(f"{p.returncode}\n{time.time() - t0:.1f}\n")
    return p.returncode, time.time() - t0


def own_profile(run, meta, phase, dz=0.01):
    """fm3d's own continuous model: per region, its B-spline in radius, between its interfaces."""
    c = np.load(run / "controls.npz")
    vgs = meta["vgrids"] if "vgrids" in meta else [meta["vgrid"]] * (len(meta["interfaces_bsf"]) + 1)
    d_sf = meta["d_sf"]
    b = meta["interfaces_bsf"]
    tops = [0.0] + list(b)
    bots = list(b) + [CONFIGS[meta["config"]][3] - 0.5 * meta["prop"]["dr"] - d_sf]
    rows = []
    for k, (ht, hb) in enumerate(zip(tops, bots)):
        h = np.arange(ht, hb - 1e-9, dz)
        hm = np.minimum(h + dz / 2, hb - 1e-9)
        v = F.eval_bspline_1d(c[f"{phase}{k}"], vgs[k]["r0"], vgs[k]["dr"], R - (d_sf + hm))
        rows.append(np.c_[d_sf + h, v])
    return np.vstack(rows)


def target_profile(meta, phase, dz=0.01):
    d_sf = meta["d_sf"]
    zb = CONFIGS[meta["config"]][3]
    mm = model(meta["model"])
    edges = (sorted(set([0.0] + [s[0] for s in mm["segs"]] + [s[1] for s in mm["segs"] if s[1] < 60])) if "segs" in mm
             else [0.0, mm["slow"]])
    h = np.unique(np.r_[np.arange(0.0, zb - d_sf, dz), edges])
    h = h[h < zb - d_sf]
    hm = np.r_[(h[:-1] + h[1:]) / 2, h[-1] + dz / 2]
    return np.c_[d_sf + h, target(meta["model"], phase, hm)]


def write_model_csv(path, prof_p, prof_s):
    assert np.allclose(prof_p[:, 0], prof_s[:, 0])
    pd.DataFrame(dict(depth_km=np.round(prof_p[:, 0], 6), vp=prof_p[:, 1], vs=prof_s[:, 1])).to_csv(path, index=False)


def candidate_table(run, meta):
    arr = F.read_arrivals(run / "arrivals.dat")
    d_sf = meta["d_sf"]
    rows = []
    rays, branches = meta["rays"], meta["branches"]   # arrivals.dat column 3 = index of the ray in the receiver's list
    if meta.get("recip"):    # receivers at (h, distance), ray 1 = P, ray 2 = S; source just below the seafloor
        for _, a in arr.iterrows():
            h, dd = meta["recip_rows"][a.rec - 1]
            la, lo = F.destination(SRC_LAT, SRC_LON, 90.0, dd)
            rows.append(dict(phase=("P", "S")[a.path - 1], branch="reciprocal", source_depth_km=round(d_sf + h, 6),
                             receiver_depth_km=d_sf, distance_km=round(float(F.gc_distance_km(SRC_LAT, SRC_LON, la, lo)), 4),
                             time_s=a.time_s if a.time_s >= 0 else np.nan, nominal_km=dd, diffracted=a.diffracted,
                             headwave=a.headwave))
        arr = arr.iloc[0:0]
    for _, a in arr.iterrows():
        rlat, rlon = meta["receivers"][a.rec - 1]
        src, path = rays[a.path - 1]
        assert src == a.src, (src, a.src)
        ph, br = branches[a.path - 1]
        rows.append(dict(phase=ph, branch=br, source_depth_km=round(d_sf + meta["sources_bsf"][a.src - 1], 6),
                         receiver_depth_km=d_sf, distance_km=round(float(F.gc_distance_km(SRC_LAT, SRC_LON, rlat, rlon)), 4),
                         time_s=a.time_s if a.time_s >= 0 else np.nan, nominal_km=meta["distances"][a.rec - 1],
                         diffracted=a.diffracted, headwave=a.headwave))
    t = pd.DataFrame(rows)
    (run / "branches.csv").write_text(t.to_csv(index=False))
    k = ["phase", "source_depth_km", "receiver_depth_km", "distance_km"]
    t = t.sort_values("time_s").groupby(k, as_index=False).first()     # first arrival = earliest valid branch
    return t


def seismo(*args):
    p = subprocess.run(["seismo", *args], capture_output=True, text=True)
    try:
        return p.returncode, json.loads(p.stdout)
    except json.JSONDecodeError:
        return p.returncode, {"stdout": p.stdout[-2000:], "stderr": p.stderr[-2000:]}


def analyse(run, meta, out):
    out.mkdir(parents=True, exist_ok=True)
    cand = candidate_table(run, meta)
    cand.to_csv(out / "candidate.csv", index=False)
    geom = cand[["phase", "source_depth_km", "receiver_depth_km", "distance_km"]]
    geom.to_csv(out / "geometry.csv", index=False)
    res = {}
    for ref in ("own", "target"):
        if ref == "own":
            write_model_csv(out / "model_own.csv", own_profile(run, meta, "P"), own_profile(run, meta, "S"))
        else:
            write_model_csv(out / "model_target.csv", target_profile(meta, "P"), target_profile(meta, "S"))
        rc, j = seismo("forward", "reference", "--model", str(out / f"model_{ref}.csv"), "--geometry",
                       str(out / "geometry.csv"), "--flatten", "--out", str(out / f"reference_{ref}.csv"))
        if rc not in (0, 2):
            res[ref] = dict(error=j)
            continue
        rc, j = seismo("forward", "compare", "--candidate", str(out / "candidate.csv"), "--reference",
                       str(out / f"reference_{ref}.csv"), "--out-dir", str(out / ref), "--label",
                       f"fm3d (FMTOMO v1.1, gfortran -O2) vs exact 1D ({ref} model), {meta['variant']} {meta['config']}")
        res[ref] = dict(rc=rc, stats=j.get("stats"), verdict=j.get("verdict"),
                        checks={c.get("check_id"): c["status"] for c in j.get("checks", [])} if isinstance(j.get("checks"), list) else None)
    (out / "summary.json").write_text(json.dumps(dict(meta={k: meta[k] for k in ("variant", "model", "rep", "dz_v",
                                                                                  "config", "refine", "n_nodes")},
                                                      results=res), indent=1, default=float))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyse"])
    ap.add_argument("--fm3d", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=".*")
    ap.add_argument("--configs", default="C1,C2,C3")
    ap.add_argument("--refine", default="5,5")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--recip", action="store_true", help="reciprocal geometry (station as the source)")
    a = ap.parse_args()
    refine = tuple(int(x) for x in a.refine.split(","))
    tag = ("" if refine == (5, 5) else f"_r{refine[0]}x{refine[1]}") + ("_recip" if a.recip else "")
    jobs = []
    for v in VARIANTS:
        if not re.search(a.only, v[0]):
            continue
        for cfg in a.configs.split(","):
            jobs.append((v, cfg, Path(a.work) / f"{v[0]}__{cfg}{tag}", Path(a.out) / f"{v[0]}__{cfg}{tag}"))

    def one(job):
        v, cfg, run, out = job
        if a.cmd == "run" or not (run / "arrivals.dat").exists():
            meta = build_run(run, v, cfg, refine, a.recip)
            rc, dt = run_fm3d(run, a.fm3d)
            print(f"{time.strftime('%H:%M:%S')} {run.name}: fm3d rc {rc} {dt:.0f} s, {meta['n_nodes']} nodes", flush=True)
            if rc != 0 or not (run / "arrivals.dat").exists():
                return run.name, dict(error=f"fm3d rc {rc}")
        meta = json.loads((run / "meta.json").read_text())
        return run.name, analyse(run, meta, out)

    with ThreadPoolExecutor(a.workers) as ex:
        for name, res in ex.map(one, jobs):
            line = []
            for ref, r in res.items() if isinstance(res, dict) else []:
                if isinstance(r, dict) and r.get("stats"):
                    s = r["stats"]
                    line.append(f"{ref}: " + " ".join(f"{ph} med {s[ph]['median_dt']:+.4f} p95 {s[ph]['p95_abs_dt']:.4f}"
                                                       for ph in ("P", "S") if ph in s) + f" [{r.get('verdict')}]")
                else:
                    line.append(f"{ref}: {r}")
            print(name, " | ".join(line), flush=True)


if __name__ == "__main__":
    main()
