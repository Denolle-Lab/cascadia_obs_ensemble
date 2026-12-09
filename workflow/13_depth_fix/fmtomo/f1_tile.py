#!/usr/bin/env python
"""F1 (depth-fix study, plan EL-099): fm3d (FMTOMO v1.1) in model v0.5.2 on tile t10_45 (Nootka-Explorer seaward)
against the production NonLinLoc grids (time_v6_v0.5.2 fine 1 km, wide 2 km) and against exact vertical times.

Model. The continuous v0.5.2 model that the production fields average (v052_model.velocity; its cell averages equal
the 0.5 km and 1 km field cells to 6e-8), represented in fm3d as
  interface 1 = the seafloor (b4_surface.surface_m, the merged surface of the NLL fields),
  interface 2 = the sediment base (oceanic_rule plate top = seafloor + sed_km; pinched to the seafloor in the forearc
                corner, whose wedge law is left to region 2's nodes),
  interface 3 = the bottom (40 km);
  region 1 (sediment) and region 2 (crust, smooth Moho, mantle) each with its own B-spline grid, laterally aligned with
  the propagation grid columns, values interpolated in 3-D (prefiltered B-spline) from the continuous model, continued
  linearly beyond the region for 2.5 nodes, then constant.
One path per phase (source region up to the surface): with the Moho as nodes no head-wave branch is needed.

Frame. NLL works in the Lambert plane with the Earth-flattening transform (a sphere of radius 6371 km whose surface arc
equals the Lambert distance); fm3d works on that sphere. Every Lambert point (x, y) is placed on the fm3d sphere by an
azimuthal-equidistant map around the tile centre, put at latitude 0, longitude 0 (so the grid is nearly Cartesian):
distances from the centre are exact and pairwise distances differ from the Lambert ones by < 1e-4 (checked and
written to frame.json). fm3d's latitudes and longitudes are therefore NOT geographic. True depth = 6371 - r.

Geometry. Stations: the OBS of the tile's picks inside the box (station depth from the NLL grid header, as NLLoc
uses it). Sources: a synthetic 5 x 5 epicentre grid over the tile box (no event location is used) at 8 depths below
the seafloor, and vertical sources under six station sites (exact vertical reference). Nothing derived from picks.

Usage (nice 15, <= 6 fm3d at a time):
  python f1_tile.py build --cfg C1 --work /wd4/.../F/f1_tile
  python f1_tile.py run   --cfg C1 --work ... --fm3d BIN/fm3d --jobs 6
  python f1_tile.py analyse --cfg C1 --work ... --out <study>/F/checks/forward/tile_t10_45
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fm3d_io as F  # noqa: E402
import nll_side as N  # noqa: E402
import v052_model as V  # noqa: E402

R = F.R_EARTH
KPD = np.pi * R / 180.0                       # km per degree of arc on the fm3d sphere
TILE = dict(name="t10_45", box=(-338.0, 341.0, -163.0, 516.0))
CENTRE = (-250.5, 428.5)                      # Lambert km, tile box centre
HALF = 112.0                                  # km, half width of the fm3d box (square in the Lambert plane)
ZBOT = 40.0                                   # km bsl, bottom of the propagation grid
STATIONS = ["J63A.7D", "J63B.7D", "J63C.7D", "J69C.7D", "KEMF.NV", "NCHR.NV", "J68A.7D", "J68C.7D", "J61A.7D",
            "J61C.7D"]
VERT_SITES = ["J63C.7D", "J69C.7D", "KEMF.NV", "NCHR.NV", "J68C.7D", "J61C.7D"]
EPI_OFF = [-75.0, -37.5, 0.0, 37.5, 75.0]     # km from the tile centre, both axes
DEPTHS_BSF = [1.0, 2.0, 4.0, 7.0, 10.0, 15.0, 20.0, 27.0]
CONFIGS = {"C1": dict(dh=1.0, dr=0.5), "C2": dict(dh=0.5, dr=0.25),
           # local boxes around one OBS (grid convergence of the near-station sediment leg on identical geometry)
           "C1L": dict(dh=1.0, dr=0.5, local="J69C.7D", half=40.0),
           "C2L": dict(dh=0.5, dr=0.25, local="J69C.7D", half=40.0)}
LOCAL_OFF = [10.0, 30.0]           # km, cross pattern of epicentres around the local station


def use(cfg):
    """Set the module geometry for a config (tile box, or a local box around one station)."""
    global CENTRE, HALF, STATIONS, VERT_SITES
    c = CONFIGS[cfg]
    if c.get("local"):
        h = N.read_hdr(str(N.grid_path("P", c["local"], "fine")) + ".hdr")
        CENTRE, HALF = (h["sx"], h["sy"]), c["half"]
        STATIONS, VERT_SITES = [c["local"]], [c["local"]]


def epicentres():
    xc, yc = CENTRE
    if CONFIGS[CFG].get("local"):
        pts = [(d * sx, d * sy) for d in LOCAL_OFF for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    else:
        pts = [(ox, oy) for ox in EPI_OFF for oy in EPI_OFF]
    return [dict(kind="grid", site=f"g{ox:+.1f}_{oy:+.1f}", x=xc + ox, y=yc + oy) for ox, oy in pts]


CFG = "C1"
DZ1, DZ2 = 0.05, 0.25                         # km, vertical control spacing of regions 1 and 2
DI = 0.5                                      # km, interface control spacing


# ------------------------------------------------------------------------------------------------ frame
def lcc_to_sph(x, y):
    dx, dy = np.asarray(x, float) - CENTRE[0], np.asarray(y, float) - CENTRE[1]
    rho, az = np.hypot(dx, dy), np.degrees(np.arctan2(dx, dy))
    return F.destination(0.0, 0.0, az, rho)


def sph_to_lcc(lat, lon):
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    rho = F.gc_distance_km(0.0, 0.0, np.degrees(la), np.degrees(lo))
    az = np.arctan2(np.sin(lo) * np.cos(la), np.sin(la))
    return CENTRE[0] + rho * np.sin(az), CENTRE[1] + rho * np.cos(az)


def frame_check(pts_a, pts_b):
    """Pairwise distance of Lambert point sets: Lambert Euclidean, fm3d sphere arc, WGS84 geodesic."""
    from pyproj import Geod
    xa, ya = pts_a
    xb, yb = pts_b
    XA, XB = np.meshgrid(xa, xb, indexing="ij")
    YA, YB = np.meshgrid(ya, yb, indexing="ij")
    d_l = np.hypot(XA - XB, YA - YB)
    la, lo = lcc_to_sph(XA, YA)
    lb, lob = lcc_to_sph(XB, YB)
    d_s = F.gc_distance_km(la, lo, lb, lob)
    ga, gb = N.to_lonlat(XA, YA), N.to_lonlat(XB, YB)
    _, _, d_g = Geod(ellps="WGS84").inv(ga[0].ravel(), ga[1].ravel(), gb[0].ravel(), gb[1].ravel())
    d_g = d_g.reshape(d_l.shape) / 1e3
    ok = d_l > 1.0
    return dict(n_pairs=int(ok.sum()), max_dist_km=float(d_l.max()),
                sphere_minus_lambert_max_km=float(np.abs(d_s - d_l)[ok].max()),
                sphere_over_lambert_rel_max=float(np.abs(d_s / d_l - 1)[ok].max()),
                geodesic_over_lambert_rel=dict(min=float((d_g / d_l - 1)[ok].min()), max=float((d_g / d_l - 1)[ok].max()),
                                               median=float(np.median((d_g / d_l - 1)[ok]))),
                note="fm3d runs in the Lambert frame of the NLL grids (sphere arc = Lambert distance); the geodesic "
                     "ratio is the Lambert frame's own distance error, common to NLL and to this fm3d setup")


# ------------------------------------------------------------------------------------------------ build
def stations():
    out = {}
    for s in STATIONS:
        h = N.read_hdr(str(N.grid_path("P", s, "fine")) + ".hdr")
        out[s] = dict(x=h["sx"], y=h["sy"], zt=float(N.unflat(h["sz"])), z_flat=h["sz"])
    return out


def plate_top(x, y, sf):
    rule, _, _, _ = V.load()
    col = rule.columns(x, y)
    top = np.where(col["domain"] == 1, rule.plate_top(sf, col), sf)     # forearc: pinched (no explicit base)
    return top, col


def build(cfg, work):
    c = CONFIGS[cfg]
    dh, dr = c["dh"], c["dr"]
    run = Path(work) / cfg
    run.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # interfaces (control grid every DI km of arc, 3 cushion nodes beyond the propagation box)
    dI = DI / KPD
    nI = int(np.ceil(2 * HALF / DI)) + 7
    i0 = -HALF / KPD - 3 * dI
    ax = i0 + dI * np.arange(nI)
    LA, LO = np.meshgrid(ax, ax, indexing="ij")
    X, Y = sph_to_lcc(LA, LO)
    sf = -V.surface_km(X, Y)
    pt, col = plate_top(X, Y, sf)
    c1 = F.prefilter_1d(F.prefilter_1d(sf, 0), 1)
    c2 = F.prefilter_1d(F.prefilter_1d(pt, 0), 1)
    # propagation grid
    dd = dh / KPD
    n = int(round(2 * HALF / dh)) + 1
    top_km = float(-(c1.min()) + 0.1)                     # above every surface control value (fm3d check)
    nr = int(np.ceil((top_km + ZBOT) / dr)) + 1
    pg = F.PropGrid(nr, n, n, dr, dd, dd, top_km, -HALF / KPD, -HALF / KPD, 5, 5)
    pg.write(run / "propgrid.in")
    zb_if = (nr - 1) * dr - top_km - 0.5 * dr              # bottom interface half a cell above the grid bottom
    F.write_interfaces(run / "interfaces.in", i0, dI, nI, i0, dI, nI, [R - c1, R - c2, np.full_like(c1, R - zb_if)])
    # velocity grids: lateral nodes on the propagation grid columns (2 cushions), own vertical spacing per region
    lat0v = pg.lat0 - 2 * dd
    nv = n + 4
    axv = lat0v + dd * np.arange(nv)
    LV, OV = np.meshgrid(axv, axv, indexing="ij")
    XV, YV = sph_to_lcc(LV, OV)
    sfv = -V.surface_km(XV, YV)
    ptv, _ = plate_top(XV, YV, sfv)
    # vertical extent of each region's grid: from the interface node values (0.5 km, finer than the columns), with
    # 0.3 km margins (fm3d assigns nodes to regions by its interface splines; a region grid that misses one stops it)
    zs_min = float(min(sf.min(), sfv.min(), c1.min())) - 0.3
    zp_max = float(max(pt.max(), ptv.max(), c2.max())) + 0.3
    reg = [(sfv, ptv, DZ1, zs_min, zp_max),
           (ptv, np.full_like(sfv, zb_if), DZ2, zs_min, zb_if + 0.3)]
    grids, vals = [], [[], []]
    for k, (ztop, zbot, dz, zlo, zhi) in enumerate(reg):
        nz = int(np.ceil((zhi - zlo) / dz)) + 7
        r0 = R - (zhi + 3 * dz)
        g = F.Grid3(r0, dz, nz, lat0v, dd, nv, lat0v, dd, nv)
        grids.append(g)
        zn = R - (r0 + dz * np.arange(nz))                 # node depths, deepest first
        pv, sv = region_values(XV, YV, sfv, ztop, zbot, zn, dz)
        for j, v in enumerate((pv, sv)):
            cc = F.prefilter_1d(F.prefilter_1d(F.prefilter_1d(v, 0), 1), 2)
            vals[j].append(np.maximum(cc, 0.05))
        print(f"region {k + 1}: {nz} x {nv} x {nv} controls, dz {dz}", flush=True)
    F.write_vgrids(run / "vgrids.in", grids, vals)
    F.write_mode_set(run / "mode_set.in")
    F.write_frechet_off(run / "frechet.in")
    np.savez_compressed(run / "controls.npz", c1=c1, c2=c2, i0=i0, dI=dI,
                        **{f"{ph}{k}": vals[j][k] for j, ph in enumerate("PS") for k in range(2)})
    meta = dict(cfg=cfg, tile=TILE, centre=CENTRE, half=HALF, zbot=ZBOT, prop=pg.__dict__, n_nodes=pg.n_nodes,
                vgrids=[g.__dict__ for g in grids], dz=[DZ1, DZ2], interface_km=DI, zb_if=zb_if,
                model=V.load()[3], built_s=round(time.time() - t0, 1))
    (run / "model.json").write_text(json.dumps(meta, indent=1, default=float))
    return run, meta


def region_values(XV, YV, sfv, ztop, zbot, zn, dz):
    """Control values (nz, nlat, nlon) of one region: the continuous model inside [ztop, zbot] of each column;
    outside, the boundary slope continued for 2.5 nodes, then constant (as f1_1d.region_controls)."""
    eps = 1e-4
    nz = zn.size
    Z = np.broadcast_to(zn[:, None, None], (nz,) + XV.shape)
    zc = np.clip(Z, ztop[None] + eps, np.maximum(zbot[None] - eps, ztop[None] + eps))
    shp = (nz,) + XV.shape
    Xb, Yb, Sb = (np.broadcast_to(a[None], shp) for a in (XV, YV, sfv))
    out = []
    vp, vs, _, _ = _vel(Xb, Yb, zc, Sb)
    # boundary slopes
    tA, tB = ztop + eps, np.minimum(ztop + dz, np.maximum(zbot - eps, ztop + 2 * eps))
    bA, bB = np.maximum(zbot - eps, ztop + eps), np.maximum(zbot - dz, ztop + eps)
    ends = [_vel(XV, YV, z, sfv) for z in (tA, tB, bA, bB)]
    for j, v in enumerate((vp, vs)):
        vtA, vtB, vbA, vbB = (e[j] for e in ends)
        st = np.where(tB > tA, (vtB - vtA) / np.maximum(tB - tA, 1e-9), 0.0)
        sb = np.where(bA > bB, (vbA - vbB) / np.maximum(bA - bB, 1e-9), 0.0)
        da = np.clip(ztop[None] - Z, 0, 2.5 * dz)
        db = np.clip(Z - zbot[None], 0, 2.5 * dz)
        w = np.where(Z < ztop[None], vtA[None] - st[None] * da, np.where(Z > zbot[None], vbA[None] + sb[None] * db, v))
        out.append(np.asarray(w, float))
    return out


def _vel(X, Y, Z, S, chunk=2_000_000):
    X, Y, Z, S = (np.asarray(a, float) for a in np.broadcast_arrays(X, Y, Z, S))
    vp, vs = np.empty(X.shape), np.empty(X.shape)
    fx, fy, fz, fs = X.ravel(), Y.ravel(), Z.ravel(), S.ravel()
    op, os_ = vp.reshape(-1), vs.reshape(-1)
    for i in range(0, fx.size, chunk):
        s = slice(i, i + chunk)
        a, b, _, _ = V.velocity(fx[s], fy[s], fz[s], sf=fs[s])
        op[s], os_[s] = a, b
    return vp, vs, None, None


# ------------------------------------------------------------------------------------------------ geometry
def iface_depth(ctrl, lat, lon, i0, dI):
    return F.eval_bspline_2d(ctrl, i0, dI, i0, dI, np.asarray(lat, float), np.asarray(lon, float))


def geometry(run):
    """Sources (synthetic epicentre grid x depths below the seafloor; vertical sources under station sites) and
    receivers (stations) with their fm3d positions, regions and paths."""
    ctl = np.load(run / "controls.npz")
    i0, dI = float(ctl["i0"]), float(ctl["dI"])
    st = stations()
    recs = []
    for s, d in st.items():
        la, lo = lcc_to_sph(d["x"], d["y"])
        z1 = float(iface_depth(ctl["c1"], la, lo, i0, dI))
        z2 = float(iface_depth(ctl["c2"], la, lo, i0, dI))
        sf = float(-V.surface_km(np.array([d["x"]]), np.array([d["y"]]))[0])
        zr = d["zt"]
        flag = ""
        if zr < z1:
            flag = "above_fm3d_surface"
            zr = z1 + 1e-3
        recs.append(dict(station=s, x=d["x"], y=d["y"], lat=float(la), lon=float(lo), zt_nll=d["zt"], z_fm3d=zr,
                         surface_m_km=sf, fm3d_surface_km=z1, fm3d_sediment_base_km=z2,
                         station_minus_surface_km=d["zt"] - sf, in_region=1 if zr < z2 else 2, flag=flag))
    srcs = epicentres()
    for s in VERT_SITES:
        srcs.append(dict(kind="vertical", site=s, x=st[s]["x"], y=st[s]["y"]))
    out = []
    for e in srcs:
        la, lo = lcc_to_sph(e["x"], e["y"])
        sf = float(-V.surface_km(np.array([e["x"]]), np.array([e["y"]]))[0])
        z1 = float(iface_depth(ctl["c1"], la, lo, i0, dI))
        z2 = float(iface_depth(ctl["c2"], la, lo, i0, dI))
        base = st[e["site"]]["zt"] if e["kind"] == "vertical" else sf
        for h in DEPTHS_BSF:
            zt = base + h
            out.append(dict(e, lat=float(la), lon=float(lo), h_bsf=h, zt=zt, surface_m_km=sf, fm3d_surface_km=z1,
                            fm3d_sediment_base_km=z2, region=1 if zt < z2 else 2))
    for i, s in enumerate(out):
        s["event_id"] = f"s{i + 1:03d}"
    return recs, out


def write_jobs(run, cfg, njobs):
    recs, srcs = geometry(run)
    (run / "geometry.json").write_text(json.dumps(dict(receivers=recs, sources=srcs), indent=1, default=float))
    jobs = []
    for j in range(njobs):
        jd = run / f"job{j}"
        jd.mkdir(exist_ok=True)
        for f in ("propgrid.in", "interfaces.in", "vgrids.in", "mode_set.in", "frechet.in"):
            p = jd / f
            if p.exists() or p.is_symlink():
                p.unlink()
            p.symlink_to(run / f)
        write_job_sources(jd, srcs[j::njobs], recs)
        jobs.append(jd)
    return jobs


def write_job_sources(jd, mine, recs):
    """Sources of one job: path up from the source region; a source in the sediment (region 1) also gets the path down
    through the sediment base, turning in region 2, back up (README_0.7 '0 2  2 3  2 1'): the path up alone stays in
    the sediment, and at distance the first arrival goes through the crust. analyse() keeps the earliest time."""
    S, rays, ids = [], [], []
    for i, s in enumerate(mine):
        paths = [F.path_up(s["region"], 1), F.path_up(s["region"], 2)]
        pids = [(s["event_id"], "P"), (s["event_id"], "S")]
        if s["region"] == 1:
            paths += [F.path_refracted(1, 2, 1), F.path_refracted(1, 2, 2)]
            pids += [(s["event_id"], "P"), (s["event_id"], "S")]
        S.append(F.Source(s["zt"], s["lat"], s["lon"], paths))
        rays += [(i + 1, k + 1) for k in range(len(paths))]
        ids += pids
    F.write_sources(jd / "sources.in", S)
    F.write_receivers(jd / "receivers.in", [(r["z_fm3d"], r["lat"], r["lon"], rays) for r in recs])
    (jd / "rays.json").write_text(json.dumps(dict(rays=rays, ids=ids, stations=[r["station"] for r in recs])))


def add_r1_job(run):
    """Extra job jobR1: the region-1 (sediment) sources again, with the refracted branch (for runs built before
    write_job_sources had it). The earliest valid time per (event, station, phase) is kept by analyse()."""
    geo = json.loads((run / "geometry.json").read_text())
    r1 = [s for s in geo["sources"] if s["region"] == 1]
    if not r1:
        return None
    jd = run / "jobR1"
    jd.mkdir(exist_ok=True)
    for f in ("propgrid.in", "interfaces.in", "vgrids.in", "mode_set.in", "frechet.in"):
        p = jd / f
        if not (p.exists() or p.is_symlink()):
            p.symlink_to(run / f)
    write_job_sources(jd, r1, geo["receivers"])
    return jd


def run_job(jd, fm3d):
    t0 = time.time()
    with open(jd / "fm3d.log", "w") as log:
        p = subprocess.run(["/usr/bin/time", "-v", "nice", "-n", "15", fm3d], cwd=jd, stdout=log,
                           stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    rc = p.returncode
    if rc == 0 and not (jd / "arrivals.dat").exists():          # fm3d stops with status 0 on input errors
        rc = 99
    (jd / "fm3d.rc").write_text(f"{rc}\n{time.time() - t0:.1f}\n")
    return jd.name, rc, time.time() - t0


# ------------------------------------------------------------------------------------------------ analysis
def exact_vertical(x, y, z0, z1, phase, dz=0.001):
    """Vertical time (s) through the continuous model from z0 (station) to z1 (source), true depths."""
    z = np.arange(z0, z1, dz)
    zm = np.minimum(z + dz / 2, z1)
    w = np.minimum(z + dz, z1) - z
    sf = float(-V.surface_km(np.array([x]), np.array([y]))[0])
    vp, vs, _, _ = V.velocity(np.full(z.shape, x), np.full(z.shape, y), zm, sf=sf)
    return float(np.sum(w / (vp if phase == "P" else vs)))


_CTL = {}


def _controls(run):
    if str(run) not in _CTL:
        with np.load(run / "controls.npz") as z:
            _CTL[str(run)] = {k: z[k] for k in z.files}
    return _CTL[str(run)]


def own_vertical(run, meta, x, y, z0, z1, phase, dz=0.001):
    """Vertical time through fm3d's own model (its B-spline regions between its B-spline interfaces)."""
    ctl = _controls(run)
    i0, dI = float(ctl["i0"]), float(ctl["dI"])
    la, lo = lcc_to_sph(x, y)
    z2 = float(iface_depth(ctl["c2"], la, lo, i0, dI))
    z = np.arange(z0, z1, dz)
    zm = np.minimum(z + dz / 2, z1)
    w = np.minimum(z + dz, z1) - z
    v = np.empty(zm.size)
    for k in (0, 1):
        g = meta["vgrids"][k]
        sel = (zm < z2) if k == 0 else (zm >= z2)
        if not sel.any():
            continue
        c = ctl[f"{phase}{k}"]
        rr = R - zm[sel]
        iy, uy = F._locate(np.full(rr.shape, la), g["lat0"], g["dlat"], c.shape[1])
        ix, ux = F._locate(np.full(rr.shape, lo), g["lon0"], g["dlon"], c.shape[2])
        ir, ur = F._locate(rr, g["r0"], g["dr"], c.shape[0])
        wr, wy, wx = F.bspline_weights(ur), F.bspline_weights(uy), F.bspline_weights(ux)
        acc = np.zeros(rr.size)
        for a in range(4):
            for b in range(4):
                for d in range(4):
                    acc += wr[:, a] * wy[:, b] * wx[:, d] * c[ir + a - 1, iy + b - 1, ix + d - 1]
        v[sel] = acc
    return float(np.sum(w / v))


def analyse(run, out, cfg):
    import pandas as pd
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((run / "model.json").read_text())
    geo = json.loads((run / "geometry.json").read_text())
    recs = {r["station"]: r for r in geo["receivers"]}
    srcs = {s["event_id"]: s for s in geo["sources"]}
    rows, runtimes = [], {}
    for jd in sorted(run.glob("job*")):
        rj = json.loads((jd / "rays.json").read_text())
        rc = (jd / "fm3d.rc").read_text().split()
        runtimes[jd.name] = dict(rc=int(rc[0]), wall_s=float(rc[1]))
        arr = F.read_arrivals(jd / "arrivals.dat")
        for _, a in arr.iterrows():
            sta = rj["stations"][a.rec - 1]
            eid, ph = rj["ids"][a.path - 1]
            rows.append(dict(event_id=eid, station=sta, phase=ph, time_s=a.time_s if a.time_s >= 0 else np.nan))
    fm = pd.DataFrame(rows)
    n_branches = len(fm)
    fm = fm.groupby(["event_id", "station", "phase"], as_index=False, sort=False).time_s.min()  # earliest valid branch
    geom = []
    for _, r in fm.iterrows():
        s, st = srcs[r.event_id], recs[r.station]
        geom.append(dict(source_depth_km=round(s["zt"], 4), receiver_depth_km=round(st["zt_nll"], 4),
                         distance_km=round(float(np.hypot(s["x"] - st["x"], s["y"] - st["y"])), 4), kind=s["kind"],
                         site=s["site"], h_bsf=s["h_bsf"], region=s["region"]))
    fm = pd.concat([fm, pd.DataFrame(geom)], axis=1)
    keys = ["event_id", "station", "phase", "source_depth_km", "receiver_depth_km", "distance_km"]
    fm[keys + ["time_s", "kind", "site", "h_bsf", "region"]].to_csv(out / "candidate_fm3d.csv", index=False)
    # NLL references (trilinear in the production grids, as NLLoc)
    refs = {}
    for kind in ("fine", "wide"):
        t = []
        for (sta, ph), g in fm.groupby(["station", "phase"]):
            xs = np.array([srcs[e]["x"] for e in g.event_id])
            ys = np.array([srcs[e]["y"] for e in g.event_id])
            zs = np.array([srcs[e]["zt"] for e in g.event_id])
            tt, _ = N.tt_at(ph, sta, kind, xs, ys, zs)
            t.append(g[keys].assign(time_s=tt))
        refs[kind] = pd.concat(t)
        refs[kind].to_csv(out / f"reference_nll_{kind}.csv", index=False)
    # exact vertical (sources under a station site, at that site's own receivers)
    vert = fm[(fm.kind == "vertical") & (fm.site == fm.station)].copy()
    ex, own = [], []
    for _, r in vert.iterrows():
        st = recs[r.station]
        ex.append(exact_vertical(st["x"], st["y"], st["zt_nll"], srcs[r.event_id]["zt"], r.phase))
        own.append(own_vertical(run, meta, st["x"], st["y"], st["zt_nll"], srcs[r.event_id]["zt"], r.phase))
    vert = vert[keys].assign(time_s=ex)
    vert.to_csv(out / "reference_exact_vertical.csv", index=False)
    vown = vert[keys].assign(time_s=own)
    vown.to_csv(out / "reference_fm3d_own_vertical.csv", index=False)
    results = {}

    def cmp(cand, ref, label, tag):
        rc, j = seismo("forward", "compare", "--candidate", str(cand), "--reference", str(ref), "--out-dir",
                       str(out / tag), "--label", label, "--allow-missing")
        results[tag] = dict(rc=rc, stats=j.get("stats"), verdict=j.get("verdict"),
                            checks={c.get("check_id"): c["status"] for c in j.get("checks", [])}
                            if isinstance(j.get("checks"), list) else j)

    sub = out / "candidate_fm3d.csv"
    cmp(sub, out / "reference_nll_fine.csv", f"fm3d (FMTOMO v1.1) vs NLL v0.5.2 fine grids, tile t10_45, {cfg}", "fm3d_vs_nll_fine")
    cmp(sub, out / "reference_nll_wide.csv", f"fm3d (FMTOMO v1.1) vs NLL v0.5.2 wide grids, tile t10_45, {cfg}", "fm3d_vs_nll_wide")
    cmp(out / "reference_nll_fine.csv", out / "reference_nll_wide.csv", "NLL fine vs NLL wide, tile t10_45", "nll_fine_vs_wide")
    vc = out / "candidate_fm3d_vertical.csv"
    fm[(fm.kind == "vertical") & (fm.site == fm.station)][keys + ["time_s"]].to_csv(vc, index=False)
    cmp(vc, out / "reference_exact_vertical.csv", f"fm3d vs exact vertical time (continuous v0.5.2), {cfg}", "fm3d_vs_exact_vertical")
    cmp(vc, out / "reference_fm3d_own_vertical.csv", f"fm3d vs exact vertical time in fm3d's own B-spline model, {cfg}", "fm3d_vs_own_vertical")
    nv = out / "nll_fine_vertical.csv"
    refs["fine"].merge(vert[keys], on=keys)[keys + ["time_s"]].to_csv(nv, index=False)
    cmp(nv, out / "reference_exact_vertical.csv", "NLL v0.5.2 fine grids vs exact vertical time (continuous v0.5.2)", "nll_fine_vs_exact_vertical")
    # frame
    st_xy = (np.array([r["x"] for r in recs.values()]), np.array([r["y"] for r in recs.values()]))
    sxy = np.array([(s["x"], s["y"]) for s in srcs.values()])
    frame = frame_check((sxy[:, 0], sxy[:, 1]), st_xy)
    # station elevation against the model surface: vertical time of the model column between surface_m (where v0.5.2's
    # sediment law starts, Vs 0.18 km/s) and the station depth the grids use
    for r in recs.values():
        gap = r["zt_nll"] - r["surface_m_km"]
        for ph in ("P", "S"):
            r[f"surface_to_station_{ph}_s"] = (exact_vertical(r["x"], r["y"], r["surface_m_km"], r["zt_nll"], ph)
                                               if gap > 0 else -exact_vertical(r["x"], r["y"], r["zt_nll"], r["surface_m_km"], ph))
    invalid = {ph: int(fm[(fm.phase == ph)].time_s.isna().sum()) for ph in ("P", "S")}
    negative = {ph: int((fm[(fm.phase == ph)].time_s <= 0).sum()) for ph in ("P", "S")}
    summary = dict(cfg=cfg, n_nodes=meta["n_nodes"], runtimes=runtimes, frame=frame, receivers=list(recs.values()),
                   n_arrivals=int(len(fm)), n_branch_times=int(n_branches), invalid_or_missing=invalid, nonpositive=negative,
                   model_build_s=meta.get("built_s"), results=results)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    return summary


def seismo(*args):
    p = subprocess.run(["seismo", *args], capture_output=True, text=True)
    try:
        return p.returncode, json.loads(p.stdout)
    except json.JSONDecodeError:
        return p.returncode, {"stdout": p.stdout[-2000:], "stderr": p.stderr[-2000:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "analyse", "addr1"])
    ap.add_argument("--cfg", default="C1")
    ap.add_argument("--work", required=True)
    ap.add_argument("--fm3d")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out")
    a = ap.parse_args()
    global CFG
    CFG = a.cfg
    use(a.cfg)
    run = Path(a.work) / a.cfg
    if a.cmd == "build":
        run, meta = build(a.cfg, a.work)
        jobs = write_jobs(run, a.cfg, a.jobs)
        print(json.dumps(dict(run=str(run), n_nodes=meta["n_nodes"], built_s=meta["built_s"], jobs=len(jobs))))
    elif a.cmd == "addr1":
        print(add_r1_job(run))
    elif a.cmd == "run":
        jobs = [j for j in sorted(run.glob("job*"))          # a job already done (rc 0, arrivals) is not rerun
                if not ((j / "arrivals.dat").exists() and (j / "fm3d.rc").exists()
                        and (j / "fm3d.rc").read_text().split()[0] == "0")]
        with ThreadPoolExecutor(a.jobs) as ex:
            for name, rc, dt in ex.map(lambda j: run_job(j, a.fm3d), jobs):
                print(f"{time.strftime('%H:%M:%S')} {name}: fm3d rc {rc} {dt:.0f} s", flush=True)
    else:
        s = analyse(run, Path(a.out) / a.cfg, a.cfg)
        for k, r in s["results"].items():
            st = r.get("stats") or {}
            print(k, " ".join(f"{p} med {st[p]['median_dt']:+.4f} p95 {st[p]['p95_abs_dt']:.4f}" for p in ("P", "S")
                              if isinstance(st, dict) and p in st), r.get("verdict"))


if __name__ == "__main__":
    main()
