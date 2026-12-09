"""Catalog v6.2 (D-B122): model v0.4.3 = model v0.4.2 with an oceanic crust and uppermost mantle where v0.4.2 is
unresolved offshore (proposed D-B130-D-B133; rule in oceanic_rule.py, numbers and sources in params.yaml v62_model and
workflow/12_cascade_driven/notes/v62_model.md).

  python b4_v62_model.py plate  [--out DIR]                    # plate file (1 km lattice columns) -> DIR/plate_<tag>.nc
  python b4_v62_model.py build VERSION [--variant NAME] [--store DIR] [--nll]
      product DIR/cascadia_obs_tomo/v<VERSION>.nc (+ provenance json); --nll also writes v<VERSION>_nll/model.<P|S>.mod.buf
      (the 1 km NonLinLoc fields of b4_time_grids.build_field, the chain's identity reference)
  python b4_v62_model.py register VERSION [--dry-run]           # PI only: staged product -> model store + registry

Plate file (dims x, y = the 1 km D-B005 lattice column centres, Lambert km, as b4_time_grids.build_field at dx 1):
* seafloor: b4_surface.surface_m (D-B068 merged surface) at the column centres; offshore: b4_time_grids.offshore_mask
  (the D-B073 coast-scan rule with its cuts: Salish Sea and the Columbia River mouth are not offshore);
* plate_top_slab_km: top of the subducting plate, McCrory et al. (2012, USGS DS 633) modelled slab grid, linear
  between its nodes, forearc columns only;
* domain: 2 (forearc) offshore, inside the slab footprint and landward of the deformation front (cmd_front: Watt et
  al. 2026 frontal thrust, PB2002 beyond its ends) or where the slab top is deeper than front_sed_max_km below the
  seafloor, 1 (oceanic) other offshore columns, 0 elsewhere;
* sed_km (proposed D-B155 implementation, 2026-12-05): oceanic domain only, one field with no edge at any grid limit:
  GlobSed v3 (Straume et al. 2019; m -> km, bilinear) plus the excess measured at the front, tapered to 0 at
  sed_taper_km west of it: sed = GlobSed + E * max(0, 1 - d / sed_taper_km), d = distance to the nearest forearc
  column at the front (smoothed beyond the front: front_dist_smooth_km, front_dist_blend_km), E = Gaussian kernel
  average (width sed_front_smooth_km / 2 + d / 2) of (McCrory slab top - seafloor - GlobSed) over the front columns
  (the forearc columns next to an oceanic column, slab top 0 to front_sed_max_km + front_edge_tol_km below the
  seafloor); at least 0. Near the front this is
  McCrory's surface (so plate top and Moho meet the forearc slab top), 200 km west of it GlobSed, as the reflection
  and refraction lines measure the thickening (Horning+ 2016 R38: thin cover until ~200-250 km west of the front, then
  thickening to 3.1-3.2 km at the trench; Han+ 2016 R39: ~0.3-0.8 km at 180-340 km, 3.49 km at the front);
  sed_globsed_km, sed_front_excess_km and front_dist_km are kept for the record;
* forearc_skip_w: forearc columns, 0 at the front, linear to 1 at forearc_skip_ramp_km east of it (distance to the
  nearest oceanic column): the share of crust.forearc_skip_km applied (proposed D-B155 front transition);
* crust_km: igneous crust thickness (params; one value per variant);
* w_dom: 1 offshore, linear to 0 over coast_taper_km towards the nearest non-offshore column; south of the Mendocino
  transform (the adopted boundaries v2 trace, D-B117, extended at its end latitudes) and east of south_lon_min, times
  the seafloor-depth ramp south_sf_km (the northern California margin left to the model; the Mendocino Ridge and the
  Pacific abyssal plain kept).
"""
import argparse
import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import oceanic_rule as OR  # noqa: E402
from manifest import load_params, write_manifest  # noqa: E402

P = load_params()
V = P["v62_model"]
X = P["tomodd"]["models"]


def lattice_columns():
    import b4_time_grids as TG
    nx, ny, _ = TG.field_shape(1.0)
    xs = TG.G["x0"] + np.arange(nx) + 0.5
    ys = TG.G["y0"] + np.arange(ny) + 0.5
    X2, Y2 = np.meshgrid(xs, ys, indexing="ij")
    lon, lat = TG.proj()(X2 * 1e3, Y2 * 1e3, inverse=True)
    return TG, xs, ys, X2, Y2, lon, lat


def mfz_lat(lon):
    """latitude of the Mendocino transform (adopted boundaries v2, seismicity traces + connector), constant beyond."""
    g = json.loads(Path(V["inputs"]["boundaries_v2"]).read_text())
    pts = []
    for f in g["features"]:
        p = f["properties"]
        if p.get("section_code") == "MFZ" and f["geometry"]["type"] == "LineString" and \
                p.get("type", "").startswith("transform") and "alternative" not in p.get("type", ""):
            pts += f["geometry"]["coordinates"]
    pts = np.array(sorted(pts))
    return np.interp(lon, pts[:, 0], pts[:, 1])


def smoothstep(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def plate_side(cand, xs, ys):
    """candidate plate files: the Pacific side of the JdF/Gorda plate boundary on the lattice.

    The boundary is every non-alternative LineString of cand['sections'] in boundaries_v2 (PB2002 pieces only south
    of cand['pb2002_max_lat']: Endeavour and the Sovanco transform), plus cand['connectors'] (gaps between traced
    pieces) and two closing lines: due west from cand['close_west_from'] and due east from cand['close_east_from'] to
    beyond the lattice. Rasterised on the 1 km lattice (0.5 km densified, dilated by one column so no diagonal leak),
    the complement is labelled; the Pacific side is the component holding cand['pacific_seed'] (lon, lat).
    Returns (barrier bool, pacific bool, labels checked at cand['check_points'])."""
    import b4_time_grids as TG
    from scipy.ndimage import binary_dilation, label
    g = json.loads(Path(V["inputs"]["boundaries_v2"]).read_text())
    lines = []
    for f in g["features"]:
        p = f["properties"]
        if f["geometry"]["type"] != "LineString" or p.get("section_code") not in cand["sections"]:
            continue
        if "alternative" in p.get("type", ""):
            continue
        c = np.array(f["geometry"]["coordinates"], float)
        if p["section_code"].startswith("PB2002") and c[:, 1].min() >= cand["pb2002_max_lat"]:
            continue
        lines.append(c)
    lines += [np.array(c, float) for c in cand["connectors"]]
    w0, e0 = cand["close_west_from"], cand["close_east_from"]
    lines += [np.array([w0, [-150.0, w0[1]]]), np.array([e0, [-100.0, e0[1]]])]
    bar = np.zeros((len(xs), len(ys)), bool)
    pr = TG.proj()
    for c in lines:
        for (x0, y0), (x1, y1) in zip(c[:-1], c[1:]):
            n = max(2, int(np.ceil(np.hypot(x1 - x0, y1 - y0) / 0.005)))
            lo, la = np.linspace(x0, x1, n), np.linspace(y0, y1, n)
            X, Y = pr(lo, la)
            i = np.rint((X / 1e3 - xs[0]) / (xs[1] - xs[0])).astype(int)
            j = np.rint((Y / 1e3 - ys[0]) / (ys[1] - ys[0])).astype(int)
            ok = (i >= 0) & (i < len(xs)) & (j >= 0) & (j < len(ys))
            bar[i[ok], j[ok]] = True
    bar = binary_dilation(bar, np.ones((3, 3), bool))
    lab, _ = label(~bar)

    def at(lo, la):
        X, Y = pr(lo, la)
        return lab[int(np.rint((X / 1e3 - xs[0]) / (xs[1] - xs[0]))), int(np.rint((Y / 1e3 - ys[0]) / (ys[1] - ys[0])))]
    pid = at(*cand["pacific_seed"])
    assert pid > 0, "Pacific seed on the boundary"
    chk = {f"{lo:g},{la:g}": ("pacific" if at(lo, la) == pid else "plate") for lo, la, _ in cand["check_points"]}
    bad = [k for (lo, la, want), k in zip(cand["check_points"], chk) if chk[k] != want]
    assert not bad, f"plate side check failed at {bad}: the boundary leaks ({chk})"
    return bar, lab == pid, chk


def cmd_front(a):
    """deformation front trace (lat -> lon) for the forearc domain: the frontal thrust of Watt et al. (2026, USGS data
    release 10.5066/P14HJMM9; westernmost trace per 0.02 deg of latitude, gaps linear) where it is mapped (41.0-47.9 N),
    PB2002 JF\\NA (Bird 2003) elsewhere, shifted by the Watt - PB2002 offset at the nearest mapped end (no step)."""
    import geopandas as gpd                                            # default pixi env (not in the models env)
    g = gpd.read_file(f"zip://{V['inputs']['watt2026_zip']}!cascadia_offshore_qfaults.shp")
    f = g[g.FAULT_NAME == "Frontal thrust"]
    co = np.vstack([np.asarray(ls.coords)[:, :2] for geom in f.geometry
                    for ls in (geom.geoms if geom.geom_type.startswith("Multi") else [geom])])
    b = np.round(co[:, 1] / 0.02).astype(int)
    lat_w = np.array(sorted(set(b))) * 0.02
    lon_w = np.array([co[b == k, 0].min() for k in sorted(set(b))])
    d = json.loads(Path(V["inputs"]["pb2002"]).read_text())
    pb = [np.array(x["geometry"]["coordinates"]) for x in d["features"] if x["properties"]["Name"] == "JF\\NA"][0]
    pb = pb[np.argsort(pb[:, 1])]
    lat = np.round(np.arange(39.0, 52.0 + 1e-9, 0.01), 2)
    lon = np.interp(lat, lat_w, lon_w)
    lo, hi = lat_w.min(), lat_w.max()
    off_lo = lon_w[0] - np.interp(lo, pb[:, 1], pb[:, 0])
    off_hi = lon_w[-1] - np.interp(hi, pb[:, 1], pb[:, 0])
    src = np.where((lat >= lo) & (lat <= hi), "watt2026", "pb2002")
    lon = np.where(lat < lo, np.interp(lat, pb[:, 1], pb[:, 0]) + off_lo, lon)
    lon = np.where(lat > hi, np.interp(lat, pb[:, 1], pb[:, 0]) + off_hi, lon)
    import pandas as pd
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fo = out / "deformation_front.csv"
    pd.DataFrame({"lat": lat, "lon_df": np.round(lon, 4), "source": src}).to_csv(fo, index=False)
    cnt = {"watt_lat_range": [float(lo), float(hi)], "offset_deg_south_end": round(float(off_lo), 4),
           "offset_deg_north_end": round(float(off_hi), 4), "watt_segments": int(len(f)), "rows": int(len(lat))}
    print(json.dumps(cnt))
    write_manifest("b4_v62_front", out, inputs=[V["inputs"]["watt2026_zip"], V["inputs"]["pb2002"]], outputs=[fo],
                   params={k: V["inputs"][k] for k in ("watt2026_zip", "pb2002")}, counts=cnt)


def cmd_plate(a):
    from scipy.interpolate import griddata
    from scipy.ndimage import distance_transform_edt
    TG, xs, ys, X2, Y2, lon, lat = lattice_columns()
    from b4_surface import surface_m
    t0 = time.time()
    surf = surface_m(lon, lat) / 1e3                                  # km, positive up
    off = TG.offshore_mask(surf, lon, lat, 1.0)
    # slab top (McCrory et al. 2012): Depth_km negative below sea level -> km bsl positive down
    import pandas as pd
    mc = pd.read_csv(V["inputs"]["mccrory_grid"])
    slab = griddata((mc.Longitude.values, mc.Latitude.values), -mc.Depth_km.values, (lon, lat), method="linear")
    # sediment (GlobSed v3, m)
    gs = xr.open_dataset(V["inputs"]["globsed"])
    sed = gs["z"].interp(lon=xr.DataArray(lon, dims=("x", "y")), lat=xr.DataArray(lat, dims=("x", "y"))).values / 1e3
    # GlobSed has no value on parts of the shelf (1,492 oceanic columns, off northern Vancouver Island): the nearest
    # GlobSed value, not 0 (a 0 fill left a 1.1 km step at its coverage limit; D-B155: no edge at any grid limit)
    _, (fi, fj) = distance_transform_edt(~np.isfinite(sed), return_indices=True)
    sed = sed[fi, fj]
    # forearc = offshore, inside the slab footprint and landward of the deformation front (cmd_front): McCrory's grid
    # also covers the incoming plate west of the front (its surface there is the top of the oceanic crust, 1.4-2.2 km
    # below the seafloor), which stays oceanic (seafloor + GlobSed sediment)
    import pandas as pd
    fr = pd.read_csv(Path(a.out) / "deformation_front.csv")
    east = lon >= np.interp(lat, fr.lat.values, fr.lon_df.values)
    # a column whose slab top lies deeper than front_sed_max_km below the seafloor is landward of the front whatever the
    # trace says (the trace is extrapolated south of 41.04 N and north of 47.86 N and has gaps): the incoming plate
    # carries at most that much sediment at the front
    deep = (slab - (-surf)) > V["front_sed_max_km"]
    fore = off & np.isfinite(slab) & (east | deep)
    dom = np.zeros(off.shape, np.int8)
    dom[fore] = 2
    dom[off & ~fore] = 1
    # sediment of the oceanic domain (proposed D-B155 implementation): GlobSed + the excess measured at the front,
    # tapered to 0 at sed_taper_km west of it. The first build took McCrory's surface - seafloor wherever the slab grid
    # covered the incoming plate and GlobSed elsewhere: a 0.9-2.0 km step (median 1.2) at the grid's western limit,
    # because McCrory's surface stays 2.0-2.3 km below the seafloor 100-170 km west of the front instead of thinning
    gl = sed.copy()
    nb_oc = np.zeros(off.shape, bool)                                 # forearc columns next to an oceanic column
    for sh in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb_oc |= np.roll(dom == 1, sh, axis=(0, 1))
    # the trench front only: slab top at most front_sed_max_km + front_edge_tol_km below the seafloor (forearc columns
    # that touch the oceanic domain where the slab is already deep, at the lateral ends of the slab grid, 8-25 km, are
    # not the front). The tolerance keeps the boundary set by the depth test above (slab top just past
    # front_sed_max_km, 3.50-3.79 km at 44.5-46 N and next to the triple junctions): without it 45.1-46.1 N had no front
    # column and the oceanic plate top sat 0.7-1.0 km above the forearc slab next to it
    edge = (dom == 2) & nb_oc & np.isfinite(slab) & (slab - (-surf) >= 0) & \
        (slab - (-surf) <= V["front_sed_max_km"] + V["front_edge_tol_km"])
    exc_e = (slab - (-surf) - gl)[edge]
    # E at a column: Gaussian kernel average of the front excess over the front columns, width sigma = s0 + d / 2
    # (s0 = sed_front_smooth_km / 2, d = distance to the nearest front column): the local front value at the front (so
    # plate top and Moho meet the forearc slab top), a broad along-strike average far from it, smooth everywhere (the
    # value of the nearest front column jumped where the nearest column changed; a latitude profile left 0.3-0.8 km
    # kinks at the front, e.g. 47 N)
    # d: distance to the nearest front column, smoothed away from the front. The plain nearest-column distance has a
    # crease (slope break) where the nearest column switches between two parts of a curved front (e.g. 45.4-45.5 N,
    # from the front out to 128 W), which the taper and the kernel width carried into the excess as a 0.1-0.15 km
    # streak; d = exact distance at the front, blended (smoothstep over front_dist_blend_km) into the distance
    # Gaussian-smoothed with front_dist_smooth_km
    from scipy.ndimage import gaussian_filter
    dist_e = distance_transform_edt(~edge)
    dist_g = gaussian_filter(dist_e, V["front_dist_smooth_km"], mode="nearest")
    tb = np.clip(dist_e / V["front_dist_blend_km"], 0.0, 1.0)
    bl = tb * tb * (3.0 - 2.0 * tb)
    dist_f = np.where(edge, 0.0, (1.0 - bl) * dist_e + bl * dist_g)
    xe, ye = X2[edge], Y2[edge]
    s0 = V["sed_front_smooth_km"] / 2.0
    # D-B156 (PI 2026-12-05 15:50): the plate boundaries rule (params v62_model.plate_bounds) is part of v0.4.3;
    # --candidate NAME builds params v62_model.plate_candidates[NAME] instead, as plate_v0.4.3_NAME.nc
    cname = getattr(a, "candidate", None)
    cand = V["plate_candidates"][cname] if cname else V.get("plate_bounds")
    if cand:                                           # taper length per front column (Gorda segment shorter)
        gd = cand["gorda"]
        tl = np.clip((lat[edge] - (gd["lat_north"] - gd["transition_deg"] / 2.0)) / gd["transition_deg"], 0.0, 1.0)
        L_e = gd["taper_km"] + (V["sed_taper_km"] - gd["taper_km"]) * tl
        L_near = np.full(off.shape, float(V["sed_taper_km"]))
    need = (dom == 1) & (dist_f < V["sed_taper_km"]) | edge
    exc_near = np.zeros(off.shape)
    qi = np.argwhere(need)
    for k0 in range(0, len(qi), 4000):
        q = qi[k0:k0 + 4000]
        xq, yq = X2[q[:, 0], q[:, 1]], Y2[q[:, 0], q[:, 1]]
        r2 = (xq[:, None] - xe[None, :]) ** 2 + (yq[:, None] - ye[None, :]) ** 2
        sig = s0 + 0.5 * dist_f[q[:, 0], q[:, 1]]
        w = np.exp(-0.5 * r2 / sig[:, None] ** 2)
        exc_near[q[:, 0], q[:, 1]] = (w @ exc_e) / np.maximum(w.sum(1), 1e-300)
        if cand:
            L_near[q[:, 0], q[:, 1]] = (w @ L_e) / np.maximum(w.sum(1), 1e-300)
    exc_s = exc_near[edge]
    taper = np.clip(1.0 - dist_f / V["sed_taper_km"], 0.0, 1.0) if edge.any() else np.zeros(off.shape)
    cand_cnt = {}
    if cand:
        # D-B156: taper over the kernel-averaged length L_near; the excess goes to 0 at the JdF/Gorda -
        # Pacific boundary (smoothstep over ramp_km on the plate side, except within ramp_km of the front, which keeps
        # the front tie-in) and is 0 on the Pacific side
        taper0 = taper
        taper = np.clip(1.0 - dist_f / L_near, 0.0, 1.0)
        bar, pac, chk = plate_side(cand, xs, ys)
        d_b = distance_transform_edt(~bar)
        ramp = smoothstep(d_b / cand["ramp_km"])
        fac = np.where(pac, 0.0, 1.0 - (1.0 - ramp) * smoothstep(dist_e / cand["ramp_km"]))
        taper = taper * fac
        gone = (dom == 1) & (exc_near * (taper0 - taper) > 0)
        nb_front = np.zeros(off.shape, bool)
        for sh in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb_front |= np.roll(edge, sh, axis=(0, 1))
        cand_cnt = {"plate_bounds": cname or "v62_model.plate_bounds (D-B156)", "check_points": chk,
                    "oceanic_excess_reduced": int(gone.sum()),
                    "excess_removed_km_max": round(float((exc_near * (taper0 - taper))[dom == 1].max()), 3),
                    "pacific_oceanic_with_old_excess": int(((dom == 1) & pac & (exc_near * taper0 > 0)).sum()),
                    "front_neighbours_on_pacific_side": int((nb_front & (dom == 1) & pac).sum()),
                    "taper_km_front_min_max": [round(float(L_e.min()), 1), round(float(L_e.max()), 1)]}
    sed = np.maximum(gl + exc_near * taper, 0.0)
    # forearc: share of crust.forearc_skip_km applied, 0 at the front -> 1 at forearc_skip_ramp_km east of it
    dist_oc = distance_transform_edt(dom != 1) if (dom == 1).any() else np.full(off.shape, np.inf)
    skip_w = np.where(dom == 2, np.clip(dist_oc / V["forearc_skip_ramp_km"], 0.0, 1.0), 0.0)
    dist = distance_transform_edt(off) * 1.0                          # km to the nearest non-offshore column
    w = np.clip(dist / V["coast_taper_km"], 0.0, 1.0) * off
    s0, s1 = V["south_sf_km"]
    w_s = np.clip((-surf - s0) / (s1 - s0), 0.0, 1.0)
    rk = V.get("south_lon_ramp_km", 0.0)
    if getattr(a, "no_south_ramp", False):
        rk = 0.0
    if rk > 0:
        # PI 2026-12-05 16:0x (hub, switch the PI may refuse): the seafloor-depth ramp of the margin starts across a
        # smoothstep of width south_lon_ramp_km centred on south_lon_min instead of at that longitude (w_dom stepped
        # from 1 to 0 there on the Mendocino Ridge crest; Vp 8.0 -> v0.4.2 below 10 km at 40.25 N)
        xe = (lon - V["south_lon_min"]) * 111.32 * np.cos(np.deg2rad(lat))     # km east of the cut
        rs = smoothstep(xe / rk + 0.5)
        south = lat < mfz_lat(lon)
        w = np.where(south, w * (1.0 - rs + rs * w_s), w)
    else:
        south = (lat < mfz_lat(lon)) & (lon > V["south_lon_min"])    # the margin only (Mendocino Ridge stays oceanic)
        w = np.where(south, w * w_s, w)
    ex = dict(V.get("explorer_line") or {})
    exw = None
    if ex.get("file"):                                                 # sourced trace kept in the private staging area
        import hashlib
        fb = Path(ex["file"]).read_bytes()
        assert hashlib.md5(fb).hexdigest() == ex["md5"], f"{ex['file']}: md5 differs from params explorer_line.md5"
        ex["lonlat"] = json.loads(fb)["features"][0]["geometry"]["coordinates"]
    if ex.get("lonlat"):
        # D-B157 (arm B): weight of the Explorer plate side of the Nootka fault zone line (params explorer_line, sourced
        # trace, vertices SW -> NE). Signed distance to the line extended 500 km along its end segments; positive on the
        # left (north-west) side; smoothstep over ramp_km centred on the line. Used only by rules with
        # domain.explorer = exclude (oceanic_rule.Rule.columns); the other fields of the plate are unchanged.
        lx, ly = (np.asarray(v, "f8") / 1e3 for v in TG.proj()(*np.asarray(ex["lonlat"], "f8").T))
        assert lx[-1] > lx[0], "explorer_line vertices must run SW -> NE"
        for e0, e1 in ((0, 1), (-1, -2)):                          # extend both ends along the end segments
            dx_, dy_ = lx[e0] - lx[e1], ly[e0] - ly[e1]
            n_ = np.hypot(dx_, dy_)
            ext = (lx[e0] + 500 * dx_ / n_, ly[e0] + 500 * dy_ / n_)
            lx, ly = (np.r_[ext[0], lx], np.r_[ext[1], ly]) if e0 == 0 else (np.r_[lx, ext[0]], np.r_[ly, ext[1]])
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        best = np.full(X.shape, np.inf)
        sgn = np.zeros(X.shape)
        for k in range(len(lx) - 1):
            ax_, ay_, bx_, by_ = lx[k], ly[k], lx[k + 1], ly[k + 1]
            vx, vy = bx_ - ax_, by_ - ay_
            t = np.clip(((X - ax_) * vx + (Y - ay_) * vy) / (vx * vx + vy * vy), 0.0, 1.0)
            dd = np.hypot(X - (ax_ + t * vx), Y - (ay_ + t * vy))
            cr = vx * (Y - ay_) - vy * (X - ax_)                       # > 0: left of SW -> NE = Explorer side
            upd = dd < best
            best = np.where(upd, dd, best)
            sgn = np.where(upd, np.sign(cr), sgn)
        exw = smoothstep(sgn * best / float(ex.get("ramp_km", 20.0)) + 0.5)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / (f"plate_v0.4.3_{cname}.nc" if cname else "plate_v0.4.3.nc")
    ds = xr.Dataset(
        {"domain": (("x", "y"), dom), "w_dom": (("x", "y"), w.astype("f4")),
         "sed_km": (("x", "y"), np.where(dom == 1, sed, 0.0).astype("f4")),
         "sed_globsed_km": (("x", "y"), gl.astype("f4")),
         "sed_front_excess_km": (("x", "y"), np.where(dom == 1, exc_near * taper, 0.0).astype("f4")),
         "front_dist_km": (("x", "y"), dist_f.astype("f4")),
         "forearc_skip_w": (("x", "y"), skip_w.astype("f4")),
         "plate_top_slab_km": (("x", "y"), np.where(dom == 2, slab, np.nan).astype("f4")),
         "crust_km": (("x", "y"), np.full(off.shape, np.nan, "f4")),     # filled per variant by build
         "seafloor_km": (("x", "y"), (-surf).astype("f4")), "offshore": (("x", "y"), off.astype(np.int8)),
         "lon": (("x", "y"), lon.astype("f4")), "lat": (("x", "y"), lat.astype("f4"))},
        coords={"x": xs, "y": ys})
    ds.attrs.update(about=__doc__.split("Plate file")[1][:2000], utc=time.strftime("%FT%T%z"),
                    inputs=json.dumps(V["inputs"]), coast_taper_km=V["coast_taper_km"],
                    south_sf_km=json.dumps(V["south_sf_km"]), south_lon_min=V["south_lon_min"])
    if exw is not None:
        ds["explorer_w"] = (("x", "y"), exw.astype("f4"))
        ds.attrs.update(explorer_line=json.dumps(ex))
    if cand:
        ds["sed_taper_len_km"] = (("x", "y"), np.where(dom == 1, L_near, np.nan).astype("f4"))
        ds["pacific_side"] = (("x", "y"), pac.astype(np.int8))
        ds.attrs.update(plate_bounds=json.dumps(cand),
                        plate_bounds_status=(f"candidate {cname}: not adopted" if cname else "D-B156 (PI 2026-12-05 15:50)"))
    ds.to_netcdf(f.with_suffix(".tmp.nc"))
    f.with_suffix(".tmp.nc").rename(f)
    cnt = {"columns": int(off.size), "offshore": int(off.sum()), "oceanic": int((dom == 1).sum()),
           "forearc": int((dom == 2).sum()), "w_dom_gt0": int((w > 0).sum()), "south_kept": int((south & (w > 0)).sum()),
           "front_columns": int(edge.sum()), "front_excess_km_q05_50_95": [round(float(v), 3) for v in np.quantile(exc_s, [.05, .5, .95])],
           "oceanic_with_front_excess": int(((dom == 1) & (taper > 0)).sum()), "forearc_by_depth_only": int((off & np.isfinite(slab) & deep & ~east).sum()),
           "seconds": round(time.time() - t0), **cand_cnt}
    print(json.dumps(cnt))
    write_manifest(f"b4_v62_plate_{cname}" if cname else "b4_v62_plate", out, inputs=[V["inputs"]["mccrory_grid"], V["inputs"]["globsed"],
                                                V["inputs"]["boundaries_v2"], Path(a.out) / "deformation_front.csv"],
                   outputs=[f], params=V, counts=cnt)


def variant_rule(name, plate_path):
    """rule parameters of a variant: params v62_model.nominal updated by v62_model.variants[name]."""
    r = json.loads(json.dumps(V["nominal"]))
    for k, v in (V["variants"].get(name) or {}).items():
        sect, key = k.split(".")
        r.setdefault(sect, {})[key] = v
    if (r.get("regional") or {}).get("from"):          # D-B159: published regional columns, numbers embedded
        S = P[r["regional"]["from"]]
        r["regional"]["moho_vp"] = S["moho_vp"]
        r["regional"]["regions"] = OR.regional_columns([HERE / c for c in S["columns_csv"]],
                                                       {k: {"paper_key": v["paper_key"]} for k, v in S["regions"].items()},
                                                       S["moho_vp"])
    if (r.get("wedge") or {}).get("from"):             # D-B172: v0.5.3 candidates, published wedge columns embedded
        S = P[r["wedge"]["from"]]
        csvp = HERE / S["columns_csv"]
        md5 = __import__("hashlib").md5(csvp.read_bytes()).hexdigest()
        with xr.open_dataset(plate_path) as _p:
            pm = json.loads(_p.attrs.get("wedge_params", "{}"))
        if pm.get("columns_csv_md5") != md5:
            raise SystemExit(f"{plate_path}: wedge plate fields built from columns table md5 {pm.get('columns_csv_md5')}, "
                             f"not {md5} ({csvp}): rebuild the plate (b5_start_model.py wedge-plate)")
        r["wedge"].update(top=S["top"], vpvs=S["vpvs"], vpvs_key=S["vpvs_key"], zhu_to_km=S["zhu_to_km"],
                          backstop_vp=S["backstop_vp"], backstop_keys=S["backstop_keys"],
                          base_taper_km=S["base_taper_km"], columns_csv=S["columns_csv"], columns_csv_md5=md5,
                          components=OR.wedge_columns(csvp, S["components"]),
                          horizontal={k: S[k] for k in ("front_ramp_km", "coast_ramp_km", "family_lat", "shelf_sf_km",
                                                        "seajade_lat", "holes")})
        if any(k in r["wedge"] for k in ("limit_bsf_km", "deep_vs", "deep_limit_bsf_km")):   # VW1-B (EL-105): A / B
            if pm.get("deep_lat") != S["deep_lat"]:
                raise SystemExit(f"{plate_path}: plate wedge_w_deep built for deep_lat {pm.get('deep_lat')}, params "
                                 f"start_model_v053.deep_lat {S['deep_lat']}: rebuild the plate (wedge-plate)")
            r["wedge"]["limit_taper_km"] = S["limit_taper_km"]
            r["wedge"]["horizontal"]["deep_lat"] = S["deep_lat"]
        if r["wedge"].get("stone_ref"):                # VW1-A item 3 (EL-103): Stone+ 2018 S3 datum sensitivity arm
            if r["wedge"]["stone_ref"] not in ("bsf", "bsl"):
                raise SystemExit(f"wedge.stone_ref {r['wedge']['stone_ref']!r} (bsf|bsl)")
            for c in r["wedge"]["components"].values():
                if c["paper_key"].startswith("stone2018_"):
                    c["ref"] = r["wedge"]["stone_ref"]
    r["variant"] = name
    r["plate_file"] = Path(plate_path).name
    r["plate_sha256"] = OR.sha256(plate_path)
    return r


def cmd_build(a):
    import b4_time_grids as TG
    store = Path(a.store) / X["name"]
    store.mkdir(parents=True, exist_ok=True)
    bv = str(a.base_version)                           # D-B162: base model version and store (staging allowed); the
    src = Path(a.base_store) / X["name"] / f"v{bv}.nc"  # defaults (v62_model.base_version, models store) rebuild v0.5.0
    plate_src = Path(a.plate)
    rule_prm = variant_rule(a.variant, plate_src)
    # the plate file of this product: crust_km filled, written next to the product
    pf = store / f"v{a.version}_plate.nc"
    p = xr.open_dataset(plate_src).load()
    if not rule_prm["crust"].get("crust_from_plate"):   # D-B159: the start-model plate carries its own crust_km field
        p["crust_km"] = (("x", "y"), np.full(p.domain.shape, float(rule_prm["crust"]["crust_km"]), "f4"))
    p.attrs["variant"] = a.variant
    p.to_netcdf(pf.with_suffix(".tmp.nc"))
    pf.with_suffix(".tmp.nc").rename(pf)
    rule_prm["plate_file"] = pf.name
    rule_prm["plate_sha256"] = OR.sha256(pf)
    rule = OR.Rule(rule_prm, pf)
    ds = xr.open_dataset(src).load()
    # node values: rock nodes (medium 0) take the blend; water and air unchanged; D-B073 node rule re-applied to Vs
    lon, lat, dep = ds.longitude.values, ds.latitude.values, ds.depth.values
    LO, LA = np.meshgrid(lon, lat)                                     # (lat, lon)
    xk, yk = (v / 1e3 for v in TG.proj()(LO, LA))
    col = rule.columns(xk, yk)
    sf = -ds.surface_elevation.values                                  # km bsl
    vp_t, vs_t = ds.Vp_tomography.values, ds.Vs_tomography.values
    med = ds.medium.values
    Vp, Vs = ds.Vp.values.copy(), ds.Vs.values.copy()
    wP = np.zeros(Vp.shape, "f4")
    wS = np.zeros(Vp.shape, "f4")
    for k, z in enumerate(dep):
        rp = (ds.resolution_p.values[k] > 0).astype("f8")
        rs = (ds.resolution_s.values[k] > 0).astype("f8")
        vp, w1 = rule.blend(vp_t[k], "P", z, sf, col, rp)
        vs, w2 = rule.blend(vs_t[k], "S", z, sf, col, rs)
        rock = med[k] == 0
        Vp[k] = np.where(rock, vp, Vp[k])
        Vs[k] = np.where(rock, vs, Vs[k])
        wP[k], wS[k] = np.where(rock, w1, 0), np.where(rock, w2, 0)
    # check (PI 2026-12-05): no fall of Vp or Vs with depth near the plate top made by the rule (model inversions allowed)
    top_n = rule.plate_top(sf, col)
    hb = float(rule_prm["crust"].get("top_blend_km", rule_prm["crust"]["h2a_km"]))
    dz_n = 0.0                                                       # steps that touch [top, top + hb] only
    inv = {}
    rockall = med == 0
    for ph, new, old in (("P", Vp, vp_t), ("S", Vs, vs_t)):
        nn = np.where(rockall, new, np.nan)
        oo = np.where(rockall, old, np.nan)
        cnt, worst = OR.inversion_count(np.nan_to_num(nn, nan=1e9), np.nan_to_num(oo, nan=1e9), dep,
                                        np.where((col["w_dom"] > 0) & (col["domain"] == 1), top_n, np.nan)[None], hb,
                                        V["inversion_tol"], dz_n)
        inv[ph] = {"steps": cnt, "worst_km_s": round(worst, 3)}
    print("plate-top inversion check (product nodes):", json.dumps(inv), flush=True)
    if any(v["steps"] for v in inv.values()):
        import pandas as pd                            # where: one row per failing step, next to the product
        rows = []
        zc = dep[:, None, None]
        for ph, new, old, ww in (("P", Vp, vp_t, wP), ("S", Vs, vs_t, wS)):
            dn, dm = np.diff(new, axis=0), np.diff(old, axis=0)
            near = (zc[1:] >= top_n[None] - dz_n) & (zc[:-1] <= top_n[None] + hb + dz_n) & (col["w_dom"][None] > 0) \
                & (col["domain"][None] == 1) \
                & rockall[1:] & rockall[:-1]
            bad = near & (dn < -V["inversion_tol"]) & (dn < dm - V["inversion_tol"])
            for k, i, j in np.argwhere(bad):
                rows.append(dict(phase=ph, lon=lon[j], lat=lat[i], z0=dep[k], z1=dep[k + 1], plate_top=top_n[i, j],
                                 domain=int(col["domain"][i, j]), v0=new[k, i, j], v1=new[k + 1, i, j], m0=old[k, i, j],
                                 m1=old[k + 1, i, j], w0=ww[k, i, j], w1=ww[k + 1, i, j],
                                 res0=float(ds[f"resolution_{ph.lower()}"].values[k, i, j] > 0),
                                 res1=float(ds[f"resolution_{ph.lower()}"].values[k + 1, i, j] > 0)))
        pd.DataFrame(rows).to_csv(store / f"v{a.version}_inversions.csv", index=False, float_format="%.4f")
        if __import__("os").environ.get("V62_INV_CHECK") != "report":   # comparison products for the PI only (never for grids)
            raise SystemExit(f"plate-top velocity inversion at product nodes: {inv} (tolerance {V['inversion_tol']} km/s)")
        print(f"WARNING: built anyway (V62_INV_CHECK=report, comparison product): {inv}", flush=True)
        rule_prm["inversion_check"] = dict(inv, status="FAILED, built for comparison only (V62_INV_CHECK=report)")
    sc = ds.attrs.get("shallow_crust_vpvs")
    if sc:                                                             # D-B073 at the nodes, as v0.4.2 (b2_model_v041)
        area = ((med == 0) & (ds.offshore.values[None] == 1) & (dep[:, None, None] >= 0)
                & (dep[:, None, None] + ds.surface_elevation.values[None] <= float(ds.attrs["shallow_crust_thickness_km"])))
        new = np.minimum(Vs, Vp / float(sc))
        if (rule_prm.get("column") or {}).get("shallow_cap") == "weighted":   # D-B157 (A): A keeps its own Vp/Vs law;
            new = wS * Vs + (1.0 - wS) * new                                  # the cap acts on the model's share only
        ds["shallow_crust_node"].values[:] = (area & (new < Vs - 1e-6)).astype(np.int8)
        Vs = np.where(area, new, Vs)
    ds["Vp"].values[:] = Vp.astype("f4")
    ds["Vs"].values[:] = Vs.astype("f4")
    ds["VpVs"].values[:] = (Vp / Vs).astype("f4")
    ds["oceanic_weight_p"] = (("depth", "latitude", "longitude"), wP)
    ds["oceanic_weight_s"] = (("depth", "latitude", "longitude"), wS)
    top = np.where(col["domain"] == 2, col["plate_top_slab_km"], sf + np.where(col["domain"] == 1, col["sed_km"], 0))
    ds["plate_top"] = (("latitude", "longitude"), np.where(col["domain"] > 0, top, np.nan).astype("f4"))
    ds["moho_depth"] = (("latitude", "longitude"), np.where(col["domain"] > 0, rule.moho_depth(sf, col), np.nan).astype("f4"))
    ds["ocean_domain"] = (("latitude", "longitude"), col["domain"].astype(np.int8))
    for v, ln, u, s in (("oceanic_weight_p", "weight of the oceanic plate column in Vp", "1", "oceanic_rule.py"),
                        ("oceanic_weight_s", "weight of the oceanic plate column in Vs", "1", "oceanic_rule.py"),
                        ("plate_top", "top of the igneous crust (seafloor + sediment; slab top in the forearc)", "km", "plate file"),
                        ("moho_depth", "Moho depth of the plate column", "km", "plate_top + crust_km"),
                        ("ocean_domain", "0 none, 1 oceanic (seafloor-referenced), 2 forearc (slab-referenced)", "1", "plate file")):
        ds[v].attrs.update(long_name=ln, units=u, source=s)
    for v in ("Vp", "Vs"):
        ds[v].attrs["source"] = (ds[v].attrs.get("source", "") + f" | v{a.version}: rock nodes blended with the oceanic "
                                 "plate column, v = (1 - w) v + w v_plate (oceanic_rule.py; D-B130-D-B133 proposed)")
    title = (f"cascadia_obs_tomo v{a.version}: v{bv} with an oceanic crust and uppermost mantle where "
             f"v{bv} is unresolved offshore (variant {a.variant}; D-B122, proposed D-B130-D-B133)")
    d165 = (rule_prm.get("column") or {}).get("forearc_ramp") == "front_ocean"   # start model v0.5.2 (D-B165)
    if rule_prm.get("regional"):                       # D-B159 start model
        title += ("; published local columns (" + ", ".join(r["name"] for r in rule_prm["regional"]["regions"])
                  + "), per-column crust thickness and mantle Vp (offshore start model, D-B159)")
        if d165:
            title += "; forearc-wedge rule corrected (D-B165)"
        if rule_prm.get("wedge"):                      # D-B172: v0.5.3 candidates
            title += (f"; published accretionary wedge and shelf/slope sediment, Vs {rule_prm['wedge']['vs']}, "
                      f"Vancouver Island column {rule_prm['wedge']['vi_column']} (candidate, D-B172)")
        ds.attrs["summary"] = (f"Offshore start model (D-B159, PI 2026-12-06): v{bv} onshore, in the forearc wedge and at "
                               "resolved nodes; elsewhere offshore column A of v0.4.3 (seafloor-referenced sediment, crust "
                               "and mantle) with the published local location models at Axial (Wilcock+ 2016), Endeavour "
                               "(Weekly+ 2013) and the Blanco transform (Kuna 2020 as used by Liu+ 2025), a 9 km crust at "
                               "Nootka-Explorer (Moho ~13 km bsl, Hutchinson+ 2019, 2023), mantle Vp 7.7 km/s under Gorda "
                               "and Vp/Vs 2.1 0.5 km into the basement. Design and sources: workflow/10_tomography/"
                               "start_model/README.md. A prior from published surveys, not an inversion result offshore.")
        cA = rule_prm.get("column") or {}
        if cA.get("forearc_ramp") == "front_ocean" or "wedge_law_bsf_km" in cA:   # D-B165: start model v0.5.2
            h0, h1 = cA.get("wedge_law_bsf_km", [None, None])
            ds.attrs["summary"] = ds.attrs["summary"].replace(
                f"v{bv} onshore, in the forearc wedge and at resolved nodes",
                f"v{bv} onshore, at resolved nodes and in the forearc wedge (except its frontal transition, below)")
            ds.attrs["summary"] += (
                f" Forearc wedge (D-B155, corrected by D-B165): v{bv}, except the D-B155 frontal transition, where column "
                "A's sediment law (Vp Horning+ 2016, Vp/Vs Zhu+ 2020) has weight 1 at the front, falling to 0 at "
                f"{cA.get('forearc_ramp_km')} km from the oceanic columns that face the trench front"
                + (f", and only above {h1} km below the seafloor (full weight to {h0} km)" if h1 is not None else "")
                + ". The subducted crust starts in layer 3 (D-B133) with the same transition from the front. The v0.5.0 "
                "and v0.5.1 rule measured the transition from any oceanic column (so the Mendocino transform and the "
                "50 N slab-grid end counted as a front) and used the law to the slab top (up to 19.5 km below the "
                "seafloor): Vp/Vs below 1.414 in the wedge off Cape Mendocino. This rule also changes the subducted "
                "crust at those two lateral ends.")
        if rule_prm.get("wedge"):                      # D-B172: v0.5.3 candidates
            W = rule_prm["wedge"]
            ds.attrs["summary"] += (
                " Start model v0.5.3 candidate (D-B172, PI 2026-12-08; not registered): in the forearc domain between the "
                "deformation front and the coast, above the slab top (McCrory+ 2012), the published accretionary wedge "
                "and shelf/slope sediment laid over v0.5.2 where the base model is unresolved: top 0.3 km Vp 1.7 + 0.6 z "
                "(Horning+ 2016) and Vp/Vs of Zhu+ 2020 eq. 3, or the harmonic wireline-log Vp and Vs of the nearest "
                "ODP/IODP hole within 30 km; below, the Stone+ 2018 zone models (NWashington north of 46.2 N, Oregon "
                "south of it and borrowed for northern California; Shelf above 0.5 km of water, Trench below)"
                + (", the SeaJade start model (Hutchinson+ 2023) north of 48.3 N" if W["vi_column"] == "seajade" else "")
                + f", each down to its {W['backstop_vp']} km/s backstop (Ashraf+ 2025) or the slab top; Vs = Vp / "
                + ("1.9 (Chen & McGuire 2016)" if W["vs"] == "fast" else
                   f"the Zhu+ 2020 law to {W['zhu_to_km']} km bsf, then Vp / 1.9 (Chen & McGuire 2016)")
                + ". Wedge Vs below 0.3 km bsf is not measured in any source read: it is an extrapolation. "
                "Columns: workflow/10_tomography/start_model/literature/wedge_v053_columns.csv.")
        if bv != "0.4.2":                              # D-B162: v0.5.1 = the v0.5.0 recipe on v0.4.4
            ds.attrs["summary"] += (f" v{a.version} = the v0.5.0 recipe (D-B159, D-B160) on base model v{bv} (D-B162)"
                                    + (f" with the corrected forearc-wedge rule (variant {a.variant}, D-B165)."
                                       if cA.get("forearc_ramp") == "front_ocean" else "."))
    ds.attrs.update(title=title, id=f"{X['name']}.v{a.version}", version=f"v{a.version}", data_revision=f"r{a.version}",
                    history=ds.attrs.get("history", "") + f"\n{time.strftime('%FT%T%z')} b4_v62_model.py build {a.version} "
                    f"--variant {a.variant}" + (" (D-B165: corrected forearc-wedge rule)" if d165 else "")
                    + (" (D-B172: published wedge, candidate)" if rule_prm.get("wedge") else ""), base_version=bv,
                    base_netcdf=str(src), base_netcdf_sha256=OR.sha256(src))
    # the registry row records provenance_run / provenance_git_commit: this build's, the base's kept under base_*
    import subprocess
    git = lambda *c: subprocess.run(["git", "-C", str(HERE), *c], capture_output=True, text=True).stdout.strip()  # noqa: E731
    ds.attrs.update(base_provenance_run=ds.attrs.get("provenance_run", ""),
                    base_provenance_git_commit=ds.attrs.get("provenance_git_commit", ""),
                    provenance_run=f"v{bv} + oceanic rule (b4_v62_model.py build {a.version} --variant {a.variant})",
                    provenance_git_commit=git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain", "--", str(HERE)) else ""))
    ds.attrs[OR.RULE_ATTR] = json.dumps(rule_prm)
    nc = store / f"v{a.version}.nc"
    ds.to_netcdf(nc.with_suffix(".tmp.nc"))
    nc.with_suffix(".tmp.nc").rename(nc)
    prov = {"version": a.version, "variant": a.variant, "rule": rule_prm, "base": str(src), "plate": str(pf),
            "sources": V["sources"], "utc": time.strftime("%FT%T%z"), "netcdf_sha256": OR.sha256(nc),
            "attributes": {k: (v if isinstance(v, (str, int, float)) else str(v)) for k, v in ds.attrs.items()}}
    (store / f"v{a.version}.provenance.json").write_text(json.dumps(prov, indent=1))
    cnt = {"rock_nodes": int((med == 0).sum()), "w_p_gt0": int((wP > 0).sum()), "w_p_eq1": int((wP >= 0.999).sum()),
           "w_s_gt0": int((wS > 0).sum())}
    print(json.dumps({"product": str(nc), **cnt}))
    if a.nll:
        import os
        os.environ["MODEL_STORE"] = str(Path(a.store))
        TG.STORE = Path(a.store)                       # b4_time_grids read MODEL_STORE at import (before this line):
                                                       # open_model and the plate file came from params' store otherwise
        nll = store / f"v{a.version}_nll"
        work = nll / "work"
        work.mkdir(parents=True, exist_ok=True)
        dsm, used = TG.open_model(a.version)
        fields, shape = TG.build_field(dsm, 1.0, work)
        import hashlib
        import shutil
        md5 = {}
        for ph in ("P", "S"):
            shutil.copy(fields[ph], nll / f"model.{ph}.mod.buf")
            md5[ph] = hashlib.md5((nll / f"model.{ph}.mod.buf").read_bytes()).hexdigest()
        shutil.rmtree(work)
        (nll / "reference.json").write_text(json.dumps({"version": a.version, "md5": md5, "shape": list(shape),
                                                        "model_vars": used, "utc": time.strftime("%FT%T%z")}, indent=1))
        cnt["nll_md5"] = md5
        print(json.dumps({"nll": str(nll), "md5": md5}))
    write_manifest(f"b4_v62_model_v{a.version}", store, inputs=[src, pf], outputs=[nc, store / f"v{a.version}.provenance.json"],
                   params={"rule": rule_prm, "v62_model": V}, counts=cnt)


def cmd_register(a):
    """PI only (the registry is append-only): copy the staged product VERSION (netCDF, plate file, NonLinLoc fields)
    from the staging store into the model store, write its Zarr copy, check the read-back and register it with
    b2_model_export.register. --dry-run checks the staged files and prints the plan without writing anything."""
    import shutil
    import b2_model_export as EX
    name, stem = X["name"], f"v{a.version}"
    src, dst = Path(a.store) / name, Path(X["store"]) / name
    need = [src / f"{stem}.nc", src / f"{stem}_plate.nc", src / f"{stem}_nll" / "model.P.mod.buf",
            src / f"{stem}_nll" / "model.S.mod.buf", src / f"{stem}_nll" / "reference.json"]
    miss = [str(p) for p in need if not p.exists()]
    if miss:
        raise SystemExit(f"staged files missing: {miss}")
    ds = xr.open_dataset(src / f"{stem}.nc")
    rule = json.loads(ds.attrs[OR.RULE_ATTR])
    if OR.sha256(src / rule["plate_file"]) != rule["plate_sha256"]:
        raise SystemExit(f"{src / rule['plate_file']}: sha256 differs from the product's oceanic_rule")
    for k in ("provenance_run", "provenance_git_commit"):
        if k not in ds.attrs:
            raise SystemExit(f"{stem}.nc has no attribute {k} (needed by the registry row)")
    there = [str(p) for p in (dst / f"{stem}.nc", dst / f"{stem}.zarr", dst / f"{stem}_nll", dst / f"{stem}_plate.nc")
             if p.exists()]
    if there:
        raise SystemExit(f"already in the model store (versions are immutable): {there}")
    desc = a.description or ds.attrs.get("title", stem)
    plan = dict(copy=[str(src / f"{stem}.nc"), str(src / f"{stem}_plate.nc"), str(src / f"{stem}_nll")], to=str(dst),
                zarr=str(dst / f"{stem}.zarr"), status=a.status, description=desc)
    if a.dry_run:
        print(json.dumps(dict(dry_run=True, **plan), indent=1))
        return
    ds.close()
    for f in (f"{stem}.nc", f"{stem}_plate.nc"):
        shutil.copy2(src / f, dst / f)
    shutil.copytree(src / f"{stem}_nll", dst / f"{stem}_nll")
    ds = xr.open_dataset(dst / f"{stem}.nc")
    ds.to_zarr(dst / f"{stem}.zarr", consolidated=True, mode="w-")
    back = xr.open_zarr(dst / f"{stem}.zarr", consolidated=True)
    for v in ("Vp", "Vs", "Vp_tomography", "Vs_tomography"):
        if not np.array_equal(back[v].values, ds[v].values, equal_nan=True):
            raise SystemExit(f"read-back of {dst / f'{stem}.zarr'} differs in {v}: NOT registered (remove the copies)")
    files = {"zarr": dst / f"{stem}.zarr", "netcdf": dst / f"{stem}.nc", "plate": dst / f"{stem}_plate.nc",
             "nll_P": dst / f"{stem}_nll" / "model.P.mod.buf", "nll_S": dst / f"{stem}_nll" / "model.S.mod.buf"}
    pj = EX.register(ds, a.version, desc, files, a.status)
    print("registered", pj)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("register")
    r.add_argument("version")
    r.add_argument("--store", default=V["store"], help="staging store holding the product")
    r.add_argument("--status", default="candidate")
    r.add_argument("--description", default=None)
    r.add_argument("--dry-run", action="store_true")
    p = sp.add_parser("plate")
    p.add_argument("--out", default=V["staging"])
    p.add_argument("--candidate", help="params v62_model.plate_candidates NAME: write plate_v0.4.3_NAME.nc (candidate only)")
    p.add_argument("--no-south-ramp", action="store_true", help="hard cut at south_lon_min (comparison builds only)")
    fr = sp.add_parser("front")
    fr.add_argument("--out", default=V["staging"])
    b = sp.add_parser("build")
    b.add_argument("version")
    b.add_argument("--variant", default="nominal")
    b.add_argument("--store", default=V["store"])
    b.add_argument("--plate", default=str(Path(V["staging"]) / "plate_v0.4.3.nc"))
    b.add_argument("--nll", action="store_true")
    b.add_argument("--base-version", default=str(V["base_version"]), help="base model version (D-B162: 0.4.4 for v0.5.1)")
    b.add_argument("--base-store", default=X["store"], help="store root holding <name>/v<base>.nc (a staging store is "
                                                           "allowed, D-B162)")
    a = ap.parse_args()
    {"plate": cmd_plate, "build": cmd_build, "front": cmd_front, "register": cmd_register}[a.cmd](a)


if __name__ == "__main__":
    main()
