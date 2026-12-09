"""Offshore start model v0.5.0 (D-B159, PI 2026-12-06 10:56): column A of model v0.4.3 (D-B157 arm A) corrected where
the published local studies say it is wrong. Why: paper_plan/cascade_driven/why_model/README.md (offshore, v0.4.2 is
its own start model; depth errors follow the start-model source). Design and sources: start_model/README.md.

  python b5_start_model.py plate                 # start-model plate file -> <staging>/plate_v0.5.0.nc (+ manifest)
  python b4_v62_model.py build 0.5.0 --variant S050 --plate <staging>/plate_v0.5.0.nc --store <scratch>/store [--nll]
  python b5_start_model.py qc [--product NC]     # columns against the published models, maps, vertical times -> <staging>/qc
  python b5_start_model.py nodes --product NC [--strip-sediment]   # tomoDD node values: slowness averaged over each
                                                 # node's depth cell (D-B160); optionally without the oceanic sediment
  python b5_start_model.py seddelay --product NC --stations station.dat --out CSV   # the stripped sediment's delays
  python b5_start_model.py wedge-table           # v0.5.3 candidates (D-B172): published wedge columns and drill-hole
                                                 # logs from the W1 table -> start_model/literature/wedge_v053_columns.csv
  python b5_start_model.py wedge-plate           # plate_v0.5.0.nc + wedge fields -> <staging v0.5.3>/inputs/plate_v0.5.3.nc

Plate file = the column A plate (v0.4.3Anom_plate.nc, sha256 checked) plus:
* reg_w_<region>: footprint weight of each published regional column (params start_model_v050.regions): 1 within
  r_full_km of the centre (point regions) or of the adopted boundary trace (trace regions: boundaries v2 LineStrings of
  type "transform" with that section code), smoothstep to 0 at r_zero_km; oceanic domain only; where footprints
  overlap the weights are scaled to sum to 1;
* w_side: 0 on the Pacific side of the plate file (pacific_side), smoothstep to 1 at side_ramp_km from it (the
  Euclidean distance on the 1 km lattice), so crust and mantle changes do not step at a ridge;
* w_nootka_explorer = smoothstep of latitude (lat_zero -> lat_full) x smoothstep of longitude (lon_zero -> lon_full)
  x w_side, domain > 0; crust_km = nominal crust +
  w_nootka_explorer (nootka_explorer.crust_km - nominal crust);
* w_gorda = smoothstep of latitude (lat_zero -> lat_full, southwards) x w_side, domain > 0; mantle_vp = nominal mantle
  Vp + w_gorda (gorda.mantle_vp - nominal mantle Vp).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import oceanic_rule as OR  # noqa: E402
from manifest import load_params, write_manifest  # noqa: E402

P = load_params()
S = P["start_model_v050"]
S3 = P["start_model_v053"]
V = P["v62_model"]
X = P["tomodd"]["models"]


def smoothstep(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def trace_km(code, proj):
    """boundaries v2 LineStrings of type 'transform' with section_code `code`, projected (Lambert km)."""
    import shapely
    g = json.loads(Path(V["inputs"]["boundaries_v2"]).read_text())
    lines = []
    for f in g["features"]:
        pr = f["properties"]
        if pr.get("section_code") == code and pr.get("type") == "transform" and f["geometry"]["type"] == "LineString":
            c = np.asarray(f["geometry"]["coordinates"], "f8")
            x, y = proj(c[:, 0], c[:, 1])
            lines.append(shapely.LineString(np.c_[np.asarray(x) / 1e3, np.asarray(y) / 1e3]))
    if not lines:
        raise SystemExit(f"no transform LineString with section_code {code} in {V['inputs']['boundaries_v2']}")
    return shapely.MultiLineString(lines), len(lines)


def cmd_plate(a):
    import shapely
    from scipy.ndimage import distance_transform_edt
    import b4_time_grids as TG
    t0 = time.time()
    src = Path(S["base_plate"])
    if OR.sha256(src) != S["base_plate_sha256"]:
        raise SystemExit(f"{src}: sha256 differs from start_model_v050.base_plate_sha256")
    p = xr.open_dataset(src).load()
    dom = p.domain.values
    lat = p.lat.values.astype("f8")
    xk, yk = np.meshgrid(p.x.values.astype("f8"), p.y.values.astype("f8"), indexing="ij")
    dx = float(p.x.values[1] - p.x.values[0])
    proj = TG.proj()
    # Pacific side ramp
    pac = p.pacific_side.values == 1
    w_side = smoothstep(distance_transform_edt(~pac) * dx / S["side_ramp_km"])
    # Nootka-Explorer crust
    ne = S["nootka_explorer"]
    c0 = float(V["nominal"]["crust"]["crust_km"])
    lon = p.lon.values.astype("f8")
    w_ne = (smoothstep((lat - ne["lat_zero"]) / (ne["lat_full"] - ne["lat_zero"]))
            * smoothstep((lon - ne["lon_zero"]) / (ne["lon_full"] - ne["lon_zero"])) * w_side * (dom > 0))
    crust = c0 + w_ne * (float(ne["crust_km"]) - c0)
    # Gorda mantle
    gd = S["gorda"]
    m0 = float(V["nominal"]["mantle"]["vp"])
    w_g = smoothstep((gd["lat_zero"] - lat) / (gd["lat_zero"] - gd["lat_full"])) * w_side * (dom > 0)
    mvp = m0 + w_g * (float(gd["mantle_vp"]) - m0)
    # regional footprints
    reg = {}
    info = {}
    for name, r in S["regions"].items():
        if "center" in r:
            cx, cy = (v / 1e3 for v in proj(*r["center"]))
            d = np.hypot(xk - cx, yk - cy)
            info[name] = {"center_km": [round(cx, 3), round(cy, 3)]}
        else:
            geom, n = trace_km(r["trace"], proj)
            d = shapely.distance(shapely.points(xk.ravel(), yk.ravel()), geom).reshape(xk.shape)
            info[name] = {"trace": r["trace"], "linestrings": n, "length_km": round(geom.length, 1)}
        w = 1.0 - smoothstep((d - r["r_full_km"]) / (r["r_zero_km"] - r["r_full_km"]))
        reg[name] = np.where(dom == 1, w, 0.0)
    tot = sum(reg.values())
    over = tot > 1.0
    for name in reg:
        reg[name] = np.where(over, reg[name] / np.where(over, tot, 1.0), reg[name])
    # write
    p["crust_km"] = (("x", "y"), crust.astype("f4"))
    p["mantle_vp"] = (("x", "y"), mvp.astype("f4"))
    p["w_side"] = (("x", "y"), w_side.astype("f4"))
    p["w_nootka_explorer"] = (("x", "y"), w_ne.astype("f4"))
    p["w_gorda"] = (("x", "y"), w_g.astype("f4"))
    for name, w in reg.items():
        p[f"reg_w_{name}"] = (("x", "y"), w.astype("f4"))
    for v, ln, u in (("crust_km", "igneous crust thickness (D-B159: Nootka-Explorer thickened)", "km"),
                     ("mantle_vp", "uppermost-mantle Vp of the column (D-B159: Gorda 7.7)", "km/s"),
                     ("w_side", "0 on the Pacific side, smoothstep to 1 at side_ramp_km", "1"),
                     ("w_nootka_explorer", "weight of the Nootka-Explorer crust thickness", "1"),
                     ("w_gorda", "weight of the Gorda mantle Vp", "1"),
                     *((f"reg_w_{n}", f"footprint weight of the published column {n} ({S['regions'][n]['paper_key']})", "1")
                       for n in reg)):
        p[v].attrs.update(long_name=ln, units=u, source="b5_start_model.py plate (D-B159)")
    p.attrs.update(variant="S050", start_model="v0.5.0 (D-B159)", base_plate=str(src), base_plate_sha256=S["base_plate_sha256"],
                   start_model_params=json.dumps(S), utc_start_plate=time.strftime("%FT%T%z"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "plate_v0.5.0.nc"
    p.to_netcdf(f.with_suffix(".tmp.nc"))
    f.with_suffix(".tmp.nc").rename(f)
    oc = dom == 1
    cnt = {"columns_oceanic": int(oc.sum()),
           "nootka_explorer_w_gt0": int((w_ne > 0).sum()), "nootka_explorer_w_eq1": int((w_ne >= 0.999).sum()),
           "gorda_w_gt0": int((w_g > 0).sum()), "gorda_w_eq1": int((w_g >= 0.999).sum()),
           **{f"{n}_w_gt0": int((w > 0).sum()) for n, w in reg.items()},
           **{f"{n}_w_eq1": int((w >= 0.999).sum()) for n, w in reg.items()},
           "overlap_columns": int(over.sum()), "regions": info, "sha256": OR.sha256(f), "seconds": round(time.time() - t0)}
    print(json.dumps(cnt))
    write_manifest("b5_start_plate_v0.5.0", out, inputs=[src, V["inputs"]["boundaries_v2"]], outputs=[f],
                   params={"start_model_v050": S, "nominal_crust_km": c0, "nominal_mantle_vp": m0}, counts=cnt)


def cmd_nodes(a):
    """tomoDD node values of a rule product (pilot D-B158 proposal P2, adopted D-B160): at every rock node, the rule's
    blend averaged in slowness over the node's depth cell (half-way to the nodes above and below), the same cell
    average as the NonLinLoc fields (oceanic_rule.Rule.blend_cell, sub-samples of b4.oceanic_cell_sub_km), instead of
    the point value at the node. A point value under thin sediment carries the seafloor Vs (0.2-0.3 km/s) over a 2 km
    node interval, and the MOD writer copies it into the water nodes above (rock continuation). The D-B073 shallow
    S cap is applied to the cell values as the builder applies it to the point values. Non-rock nodes stay NaN (the
    MOD writer rock-continues them). Output: <out>/<stem>_tomodd_nodes.nc with Vp, Vs, medium, surface_elevation,
    offshore and the point values for reference (Vp_point, Vs_point); same coordinates as the product."""
    import b4_time_grids as TG
    src = Path(a.product)
    ds = xr.open_dataset(src).load()
    rule = OR.Rule.from_dataset(ds, store=src.parent)
    if rule is None:
        raise SystemExit(f"{src}: no oceanic_rule attribute (nothing to average: the product's nodes are its model)")
    if a.strip_sediment:
        strip_sediment(rule)
    lat, lon, dep = ds.latitude.values, ds.longitude.values, ds.depth.values
    LO, LA = np.meshgrid(lon, lat)
    xk, yk = (v.ravel() / 1e3 for v in TG.proj()(LO, LA))
    col = rule.columns(xk, yk)
    sf = -ds.surface_elevation.values.ravel()
    edges = np.r_[dep[0] - (dep[1] - dep[0]) / 2, (dep[1:] + dep[:-1]) / 2, dep[-1] + (dep[-1] - dep[-2]) / 2]
    sub = float(P["b4"]["oceanic_cell_sub_km"])
    med = ds.medium.values
    rock = med == 0
    out = {k: np.full(ds.Vp.shape, np.nan, "f8") for k in ("Vp", "Vs", "wS")}
    for k in range(len(dep)):
        # the shallowest rock node of a column carries the rock from the seafloor down (its cell top = the seafloor):
        # with the half-way edge, the rock between the seafloor and that edge (up to 1 km, the slowest part) fell in
        # the water node's cell and was lost (node check 2026-12-06: G34D.7D vertical S -1.24 s -> -0.32 s)
        top_k = np.full(sf.shape, edges[k])
        if k == 0:
            top_k[:] = -1e9
        else:
            top_k = np.where(rock[k].ravel() & ~rock[k - 1].ravel(), -1e9, top_k)
        h_max = edges[k + 1] - max(float(np.min(np.maximum(top_k, sf))), edges[k] - 3.0)
        n_sub = int(min(400, max(8, np.ceil(max(h_max, edges[k + 1] - edges[k]) / sub))))
        for ph, var, tgt in (("P", "Vp_tomography", "Vp"), ("S", "Vs_tomography", "Vs")):
            vm = ds[var].values[k].ravel().astype("f8")
            rs = (ds[f"resolution_{ph.lower()}"].values[k] > 0).astype("f8").ravel()
            v, w = rule.blend_cell(vm, ph, top_k, edges[k + 1], sf, col, rs, n_sub)
            out[tgt][k] = np.where(rock[k].ravel(), v, np.nan).reshape(LA.shape)
            if ph == "S":
                out["wS"][k] = w.reshape(LA.shape)
    vp, vs = out["Vp"], out["Vs"]
    g, h = float(ds.attrs["shallow_crust_vpvs"]), float(ds.attrs["shallow_crust_thickness_km"])
    area = (rock & (ds.offshore.values[None] == 1) & (dep[:, None, None] >= 0)
            & (dep[:, None, None] + ds.surface_elevation.values[None] <= h))
    capped = np.minimum(vs, vp / g)
    if (rule.prm.get("column") or {}).get("shallow_cap") == "weighted":
        capped = out["wS"] * vs + (1.0 - out["wS"]) * capped
    vs = np.where(area, capped, vs)
    dims = ("depth", "latitude", "longitude")
    o = xr.Dataset({"Vp": (dims, vp.astype("f4")), "Vs": (dims, vs.astype("f4")), "medium": ds.medium,
                    "surface_elevation": ds.surface_elevation, "offshore": ds.offshore,
                    "Vp_point": ds.Vp, "Vs_point": ds.Vs},
                   coords={"depth": dep, "latitude": lat, "longitude": lon})
    o["Vp"].attrs.update(long_name="P velocity of the node's depth cell (slowness mean, rock nodes)", units="km/s")
    o["Vs"].attrs.update(long_name="S velocity of the node's depth cell (slowness mean, rock nodes; D-B073 cap)", units="km/s")
    o.attrs.update(title=f"tomoDD node values of {src.name}: cell-averaged slowness (D-B160, pilot proposal P2)"
                   + ("; oceanic sediment replaced by the plate-top value (its time goes to station delays: "
                      "b5_start_model.py seddelay)" if a.strip_sediment else ""),
                   sediment_stripped=int(bool(a.strip_sediment)),
                   product=str(src), product_sha256=OR.sha256(src), cell_edges_km=json.dumps(edges.round(3).tolist()),
                   sub_sample_km=sub, utc=time.strftime("%FT%T%z"))
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    f = outdir / f"{src.stem}_tomodd_nodes{'_nosed' if a.strip_sediment else ''}.nc"
    o.to_netcdf(f.with_suffix(".tmp.nc"))
    f.with_suffix(".tmp.nc").rename(f)
    d_p, d_s = vp - ds.Vp.values, vs - ds.Vs.values
    cnt = {"rock_nodes": int(rock.sum()), "nodes_changed_p_gt_0.05": int((np.abs(d_p) > 0.05).sum()),
           "nodes_changed_s_gt_0.05": int((np.abs(d_s) > 0.05).sum()),
           "max_dvp": float(np.nanmax(np.abs(d_p))), "max_dvs": float(np.nanmax(np.abs(d_s))),
           "min_vs_cell": float(np.nanmin(vs)), "min_vs_point": float(np.nanmin(np.where(rock, ds.Vs.values, np.nan))),
           "sha256": OR.sha256(f)}
    print(json.dumps(cnt))
    write_manifest(f"b5_tomodd_nodes_{src.stem}", outdir, inputs=[src, rule.path], outputs=[f],
                   params={"sub_sample_km": sub, "edges_km": edges.tolist()}, counts=cnt)


def strip_depth_bsf(rule, seafloor_km, col):
    """Thickness below the seafloor of the slow top that strip_sediment removes: oceanic sediment (sed_km) plus, in
    smooth mode (column A), the crust-top transition (column.top_tz_km = 0.5 km). Over that transition column A ramps
    Vp/Vs from the sediment law's value at the plate top (zhu(sed), about 8 under bare basement, so Vs ~0.2 km/s at the
    basement top) to vpvs2a; on 2 km nodes the ramp is as unrepresentable as the sediment. 0 outside domain 1."""
    tz = float((rule.prm.get("column") or {}).get("top_tz_km", 0.0)) if \
        (rule.prm.get("column") or {}).get("mode") == "smooth" else 0.0
    top = rule.plate_top(seafloor_km, col)
    return np.where(np.asarray(col["domain"]) == 1, np.maximum(top - seafloor_km, 0.0) + tz, 0.0)


def strip_sediment(rule):
    """Pilot proposal P2, second form: in oceanic-domain columns (domain 1) the rule's value at any depth above
    seafloor + strip_depth_bsf (sediment + column A's 0.5 km crust-top transition) becomes its value at that depth,
    where column A reaches its crust-top value (3.1-4.3 km/s, Vp/Vs vpvs2a). The forearc wedge (domain 2) is kept: it
    is kilometres thick and a real structure. The removed layer's travel time goes to per-station delays
    (cmd_seddelay)."""
    pv0 = rule.plate_velocity

    def pv(zt, seafloor_km, col):
        zr = seafloor_km + strip_depth_bsf(rule, seafloor_km, col)
        return pv0(np.where(np.asarray(col["domain"]) == 1, np.maximum(zt, zr), zt), seafloor_km, col)
    rule.plate_velocity = pv
    return rule


def cmd_seddelay(a):
    """Per-station vertical delays for the stripped node values (strip_sediment): for each station on the seafloor of
    an oceanic-domain column, delay = one-way vertical time through the product's exact column (D-B073 cap, 0.005 km
    steps) minus the time through the stripped column, over the stripped thickness (strip_depth_bsf). Picks get
    tt - delay, so the stripped model predicts them. Seafloor: the product's
    surface at the station (the surface the nodes use); the station elevation is reported beside it. Vertical
    incidence: in sediment of Vs 0.3-1 km/s under crust of 3-4 km/s, S rays are within 15-20 degrees of vertical."""
    import b5_start_model_qc as QC
    st = pd.read_csv(a.stations, sep=r"\s+", header=None, names=["code", "lat", "lon", "elev_m"])
    if a.forward:          # station.dat in tomoDD's ellipsoid-rescaled frame (pilot inputs) -> geographic
        fw = json.loads(Path(a.forward).read_text())
        assert fw["coords"] == "ellipsoid", fw["coords"]
        clat, clon = fw["center"]
        st["lat"] = clat + (st.lat - clat) / fw["lat_scale_M_over_R"]
        st["lon"] = clon + (st.lon - clon) / fw["lon_scale_N_over_R"]
    M = QC.Model(a.product, Path(a.product).stem)
    if M.rule is None:
        raise SystemExit(f"{a.product}: no rule, no sediment")
    Ms = QC.Model(a.product, Path(a.product).stem + "_stripped")
    strip_sediment(Ms.rule)
    import b4_time_grids as TG
    xk, yk = (v / 1e3 for v in TG.proj()(st.lon.values, st.lat.values))
    col = M.rule.columns(xk, yk)
    sf0 = -M.ds.surface_elevation.interp(latitude=xr.DataArray(st.lat.values, dims="c"),
                                         longitude=xr.DataArray(st.lon.values, dims="c")).values
    sed = np.where(np.asarray(col["domain"]) == 1, np.maximum(np.asarray(col["sed_km"], "f8"), 0.0), 0.0)
    th = strip_depth_bsf(M.rule, sf0, col)
    ok = np.isfinite(th) & (sf0 > 0) & (st.elev_m.values < 0)
    th, sed = np.where(ok, th, 0.0), np.where(ok, sed, 0.0)
    dz = 0.005
    zb = np.arange(dz / 2, max(th.max(), dz) + dz, dz)
    vp, vs, sf = M.columns(st.lat.values, st.lon.values, zb)
    vp2, vs2, _ = Ms.columns(st.lat.values, st.lon.values, zb)
    inside = zb[None, :] < th[:, None]
    rows = []
    for ph, v, v2 in (("P", vp, vp2), ("S", vs, vs2)):
        t_sed = np.where(inside, dz / v, 0.0).sum(1)
        t_top = np.where(inside, dz / v2, 0.0).sum(1)
        for i, r in st.iterrows():
            rows.append(dict(code=r.code, lat=r.lat, lon=r.lon, elev_m=r.elev_m, seafloor_model_km=round(sf[i], 3),
                             sed_km=round(sed[i], 3), strip_km=round(th[i], 3), phase=ph,
                             v_seafloor=round(v[i, 0], 3), v_stripped=round(v2[i, 0], 3), t_exact_s=round(t_sed[i], 4),
                             t_stripped_s=round(t_top[i], 4), delay_s=round(t_sed[i] - t_top[i], 4)))
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    d = out[out.strip_km > 0]
    print(json.dumps({"stations": len(st), "with_sediment": int((th > 0).sum()),
                      "P_delay_median_max": [float(d[d.phase == "P"].delay_s.median()), float(d[d.phase == "P"].delay_s.max())],
                      "S_delay_median_max": [float(d[d.phase == "S"].delay_s.median()), float(d[d.phase == "S"].delay_s.max())],
                      "product_sha256": OR.sha256(Path(a.product)), "out": a.out}))




def md5f(path):
    import hashlib
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def cmd_wedge_table(a):
    """v0.5.3 candidates (D-B172): copy the published numbers the wedge uses from the W1 table (start_model_v053.
    source_csv, under verification) into the committed literature table (columns_csv), so the build reads one
    versioned file and a corrected value is a rerun of this command and the build, not a code edit. Rows:
      component: the layer (or node) rows of each params component (paper_key, DOI, datum, layer top, Vp);
      hole: the LDEO LogDB holes with both a Vp and a Vs log (W1 statistics, zbin 0-all): interval = deeper of the two
        log tops to the shallower of the two bottoms, harmonic Vp and Vs over it (W1's rule), DOI of the hole's rows;
      scalar: the single values the params use (Horning Vp, Zhu eq. 3, Chen Vp/Vs, the backstop), with their
        locators, for the record (the numbers the build uses are in params start_model_v053).
    Only published values with a DOI; no project data."""
    src, logs = Path(S3["source_csv"]), Path(S3["source_logs"])
    L = pd.read_csv(src, dtype=str, keep_default_na=False)
    rows = []
    for name, cfg in S3["components"].items():
        g = L[L.paper_key == cfg["paper_key"]]
        if g.empty:
            raise SystemExit(f"{src}: no rows for {cfg['paper_key']}")
        for _, r in g.iterrows():
            rows.append(dict(kind="component", name=name, paper_key=r.paper_key, doi=r.doi, datum=r.datum,
                             ref=cfg["ref"], interp=cfg["interp"], z_top_km=float(r.layer_top_km), vp_kms=float(r.vp_kms),
                             vs_kms=r.vs_kms, vpvs=r.vpvs, verified=r.verified, segment=r.segment,
                             locator=r.source_location.split(";")[0][:160]))
    lg = pd.read_csv(logs)
    lg = lg[lg.zbin == "0-all"]
    for h, g in lg.groupby("hole"):
        k = set(g.kind)
        if not {"Vp", "Vs"} <= k:
            continue
        vp, vs = g[g.kind == "Vp"].iloc[0], g[g.kind == "Vs"].iloc[0]
        lr = L[L.paper_key == f"ldeo_logdb_{h}"]
        if lr.empty or not lr.doi.iloc[0].startswith("10."):
            raise SystemExit(f"hole {h}: no DOI row ldeo_logdb_{h} in {src}")
        rows.append(dict(kind="hole", name=h, paper_key=f"ldeo_logdb_{h}", doi=lr.doi.iloc[0], datum="bsf", ref="bsf",
                         interp="", z_top_km=round(max(vp.z_lo, vs.z_lo) / 1e3, 4), z_bot_km=round(min(vp.z_hi, vs.z_hi) / 1e3, 4),
                         vp_kms=float(vp.harmonic), vs_kms=float(vs.harmonic), lat=float(vp.lat), lon=float(vp.lon),
                         n_vp=int(vp.n), n_vs=int(vs.n), verified=lr.verified.iloc[0],
                         locator=f"LDEO LogDB wireline logs, harmonic mean over the logged interval (W1 w1_logstats.py)"))
    for key, what in ((S3["top"]["vp_key"], "Vp = 1.7 + 0.6 z km/s"), (S3["top"]["vpvs_key"], "Vp/Vs eq. 3 coefficients"),
                      (S3["vpvs_key"], "wedge Vp/Vs 1.9"), *((k, "backstop 5.5 km/s iso-velocity") for k in S3["backstop_keys"])):
        r = L[L.paper_key == key]
        if r.empty:
            raise SystemExit(f"{src}: no row for {key}")
        if "backstop" in what and r.source_location.str.contains("5.5 km/s").any():   # the row that gives it
            r = r[r.source_location.str.contains("5.5 km/s")]
        r = r.iloc[0]
        rows.append(dict(kind="scalar", name=key, paper_key=key, doi=r.doi, datum=r.datum, verified=r.verified,
                         locator=f"{what}: " + r.source_location[:200]))
    out = HERE / S3["columns_csv"]
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["kind", "name", "paper_key", "doi", "datum", "ref", "interp", "z_top_km", "z_bot_km", "vp_kms", "vs_kms",
            "vpvs", "lat", "lon", "n_vp", "n_vs", "segment", "verified", "locator"]
    pd.DataFrame(rows).reindex(columns=cols).to_csv(out, index=False)
    print(json.dumps({"out": str(out), "rows": len(rows), "components": int(sum(r["kind"] == "component" for r in rows)),
                      "holes": [r["name"] for r in rows if r["kind"] == "hole"], "md5": md5f(out),
                      "source_csv_md5": md5f(src), "source_logs_md5": md5f(logs)}))


def cmd_wedge_plate(a):
    """v0.5.3 candidates (D-B172): the v0.5.2 plate (start_model_v053.base_plate, sha256 checked) plus the lattice
    fields of the published wedge (oceanic_rule.WEDGE_FIELDS; the rule's wedge_column):
      wedge_w: horizontal weight = forearc domain (2) x smoothstep(distance to the nearest oceanic column /
        front_ramp_km) x smoothstep(distance to the nearest non-offshore column / coast_ramp_km). The first ramp starts
        at the deformation front and at the lateral ends of the forearc domain (Mendocino transform, 50.1 N slab-grid
        end), where the wedge meets column A or the oceanic regional columns; the second at the coast and the
        inland-water cuts (offshore_mask). Distances: Euclidean, 1 km lattice.
      wedge_w_nw: smoothstep of latitude across family_lat (1 = Stone NWashington zone models, 0 = Oregon);
      wedge_w_shelf: 1 - smoothstep of the plate's seafloor depth across shelf_sf_km (1 = Shelf zone model);
      wedge_w_sj: smoothstep of latitude across seajade_lat (used by the SeaJade arm only);
      wedge_hole_*: the nearest drill hole with Vp and Vs logs (columns table, kind hole): logged interval and
        harmonic Vp, Vs (defined at every column), and its footprint weight wedge_hole_w = 1 - smoothstep((d -
        r_full_km) / (r_zero_km - r_full_km)), d the Lambert distance to the hole."""
    from scipy.ndimage import distance_transform_edt
    import b4_time_grids as TG
    t0 = time.time()
    src = Path(S3["base_plate"])
    if OR.sha256(src) != S3["base_plate_sha256"]:
        raise SystemExit(f"{src}: sha256 differs from start_model_v053.base_plate_sha256")
    tab = HERE / S3["columns_csv"]
    T = pd.read_csv(tab)
    p = xr.open_dataset(src).load()
    dom = p.domain.values
    lat = p.lat.values.astype("f8")
    sfl = p.seafloor_km.values.astype("f8")
    d_oc = distance_transform_edt(dom != 1)
    d_land = distance_transform_edt(dom != 0)
    w = np.where(dom == 2, smoothstep(d_oc / S3["front_ramp_km"]) * smoothstep(d_land / S3["coast_ramp_km"]), 0.0)
    f0, f1 = S3["family_lat"]
    w_nw = smoothstep((lat - f0) / (f1 - f0))
    s0, s1 = S3["shelf_sf_km"]
    w_sh = 1.0 - smoothstep((sfl - s0) / (s1 - s0))
    j0, j1 = S3["seajade_lat"]
    w_sj = smoothstep((lat - j0) / (j1 - j0))
    e0, e1 = S3["deep_lat"]                           # VW1-B (EL-105): Nootka-Explorer margin, wedge to its base
    w_dp = smoothstep((lat - e0) / (e1 - e0))
    H = T[T.kind == "hole"].reset_index(drop=True)
    if H.empty:
        raise SystemExit(f"{tab}: no hole rows")
    hx, hy = (np.asarray(v, "f8") / 1e3 for v in TG.proj()(H.lon.values, H.lat.values))
    xk, yk = np.meshgrid(p.x.values.astype("f8"), p.y.values.astype("f8"), indexing="ij")
    dist = np.stack([np.hypot(xk - x_, yk - y_) for x_, y_ in zip(hx, hy)])
    near = np.argmin(dist, axis=0)
    dn = np.take_along_axis(dist, near[None], 0)[0]
    hcfg = S3["holes"]
    hw = 1.0 - smoothstep((dn - hcfg["r_full_km"]) / (hcfg["r_zero_km"] - hcfg["r_full_km"]))
    fields = {"wedge_w": w, "wedge_w_nw": w_nw, "wedge_w_shelf": w_sh, "wedge_w_sj": w_sj, "wedge_hole_w": hw,
              "wedge_hole_top_km": H.z_top_km.values[near], "wedge_hole_bot_km": H.z_bot_km.values[near],
              "wedge_hole_vp": H.vp_kms.values[near], "wedge_hole_vs": H.vs_kms.values[near], "wedge_w_deep": w_dp}
    assert set(fields) == set(OR.WEDGE_FIELDS) | {"wedge_w_deep"}
    meta = {"wedge_w": ("horizontal weight of the published wedge (forearc domain; ramps at the oceanic domain and the coast)", "1"),
            "wedge_w_nw": ("weight of the Stone+ 2018 NWashington zone models (1 - that: Oregon)", "1"),
            "wedge_w_shelf": ("weight of the Shelf zone model (1 - that: Trench), from the seafloor depth", "1"),
            "wedge_w_sj": ("weight of the SeaJade start model (Hutchinson+ 2023; S053FSJ only)", "1"),
            "wedge_hole_w": ("footprint weight of the nearest drill hole with Vp and Vs logs", "1"),
            "wedge_hole_top_km": ("top of the nearest hole's logged interval, below the seafloor", "km"),
            "wedge_hole_bot_km": ("bottom of the nearest hole's logged interval, below the seafloor", "km"),
            "wedge_hole_vp": ("harmonic log Vp of the nearest hole", "km/s"),
            "wedge_hole_vs": ("harmonic log Vs of the nearest hole", "km/s"),
            "wedge_w_deep": ("weight of the deep region (Nootka-Explorer margin, VW1-B EL-105): the wedge to its base "
                             "there (v0.5.3-A), elsewhere to wedge.limit_bsf_km", "1")}
    for k, v in fields.items():
        p[k] = (("x", "y"), np.asarray(v, "f8").astype("f4"))
        p[k].attrs.update(long_name=meta[k][0], units=meta[k][1], source="b5_start_model.py wedge-plate (D-B172)")
    pm = {k: S3[k] for k in ("front_ramp_km", "coast_ramp_km", "family_lat", "shelf_sf_km", "seajade_lat", "holes",
                             "deep_lat")}
    pm.update(columns_csv=S3["columns_csv"], columns_csv_md5=md5f(tab), base_plate=str(src),
              base_plate_sha256=S3["base_plate_sha256"], holes_used=H.name.tolist())
    p.attrs.update(start_model="v0.5.3 candidates (D-B172)", wedge_params=json.dumps(pm),
                   utc_wedge_plate=time.strftime("%FT%T%z"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "plate_v0.5.3.nc"
    if f.exists():
        raise SystemExit(f"{f} exists: refusing to replace it (new folder)")
    p.to_netcdf(f.with_suffix(".tmp.nc"))
    f.with_suffix(".tmp.nc").rename(f)
    m2 = dom == 2
    cnt = {"forearc_columns": int(m2.sum()), "wedge_w_gt0": int((w > 0).sum()), "wedge_w_eq1": int((w >= 0.999).sum()),
           "wedge_w_gt0_outside_forearc": int(((w > 0) & ~m2).sum()),
           "hole_w_gt0_forearc": int(((hw > 0) & m2).sum()), "hole_w_eq1_forearc": int(((hw >= 0.999) & m2).sum()),
           "nw_forearc": int(((w_nw > 0.5) & m2).sum()), "shelf_forearc": int(((w_sh > 0.5) & m2).sum()),
           "sj_forearc": int(((w_sj > 0.5) & m2).sum()), "deep_forearc": int(((w_dp > 0.5) & m2).sum()),
           "holes": H.name.tolist(), "sha256": OR.sha256(f),
           "columns_csv_md5": pm["columns_csv_md5"], "seconds": round(time.time() - t0)}
    print(json.dumps(cnt))
    write_manifest("b5_start_plate_v0.5.3", out, inputs=[src, tab], outputs=[f], params={"start_model_v053": S3},
                   counts=cnt)


WEDGE_BITS = {1: "top law (Horning+ 2016 Vp, Zhu+ 2020 Vp/Vs)", 2: "drill-hole log (LDEO LogDB harmonic Vp, Vs)",
              4: "Stone+ 2018 zone model Vp (S3 layer-top datum inferred, not stated in the source: VW1-A item 3)",
              8: "Stone+ 2018 Oregon zone model used south of 42 N (borrowed for N California)",
              16: "SeaJade start model Vp (Hutchinson+ 2023, node values linear in depth)",
              32: "Vs below the top part from a Vp/Vs rule (not measured; 1.9 of Chen & McGuire 2016, N California, "
                  "borrowed north of 42 N; central arm: Zhu+ 2020 law to zhu_to_km)",
              64: "Stone+ 2018 zone model outside the area Stone verified and located in (south of 41 N or north of "
                  "48.5 N; stone2018 text: Mendocino and Nootka left out; VW1-B EL-105)"}


def wedge_bits(rule, zt, sf, col, lat):
    """bitmask (WEDGE_BITS) and shares of the wedge sources at points zt (km bsl), columns col; lat broadcastable."""
    vp, vs, ww, sh = rule.wedge_column(zt, sf, col, parts=True)
    stone = sum(sh[k] for k in ("nw_shelf", "nw_trench", "or_shelf", "or_trench"))
    orz = sh["or_shelf"] + sh["or_trench"]
    on = ww > 0
    bits = ((on & (sh["top_law"] > 0)) * 1 + (on & (sh["hole_log"] > 0)) * 2 + (on & (stone > 0)) * 4
            + (on & (orz > 0) & (np.asarray(lat) < 42.0)) * 8 + (on & (sh["seajade"] > 0)) * 16
            + (on & ((stone + sh["seajade"]) > 0)) * 32
            + (on & (stone > 0) & ((np.asarray(lat) < 41.0) | (np.asarray(lat) > 48.5))) * 64).astype(np.int16)
    return bits, ww, {"top_law": sh["top_law"], "hole_log": sh["hole_log"], "stone": stone, "seajade": sh["seajade"]}


def cmd_wedge_flags(a):
    """v0.5.3 candidates (D-B172; VW1-A item 3, EL-103): where each node's value comes from, as a companion file of
    the product (the product and its NonLinLoc field are not changed). At the product nodes: the wedge weight before
    and after the resolution factor, the source shares, and the bitmask WEDGE_BITS where the node carries the wedge
    (weight x (1 - resolved) > 0 in P or S); at the tomoDD cell nodes (b5_start_model.py nodes: slowness averaged
    over the node's depth cell, top cell from the seafloor), the OR of the bits over 0.1 km samples of the cell.
    Output: <out>/v<version>_wedge_flags.nc."""
    import b4_time_grids as TG
    src = Path(a.product)
    ds = xr.open_dataset(src).load()
    rule = OR.Rule.from_dataset(ds, store=src.parent)
    if rule is None or not rule.wedge:
        raise SystemExit(f"{src}: no wedge in the product's rule")
    lat, lon, dep = ds.latitude.values, ds.longitude.values, ds.depth.values
    LO, LA = np.meshgrid(lon, lat)
    xk, yk = (v / 1e3 for v in TG.proj()(LO, LA))
    col = rule.columns(xk, yk)
    sf = -ds.surface_elevation.values
    rock = ds.medium.values == 0
    shp = ds.Vp.shape
    o = {k: np.zeros(shp, "f4") for k in ("wedge_weight", "wedge_weight_p", "wedge_weight_s", "share_top_law",
                                          "share_hole_log", "share_stone", "share_seajade")}
    bits = np.zeros(shp, np.int16)
    for k, z in enumerate(dep):
        b, ww, sh = wedge_bits(rule, z, sf, col, LA)
        rp = (ds.resolution_p.values[k] > 0).astype("f8")
        rs = (ds.resolution_s.values[k] > 0).astype("f8")
        o["wedge_weight"][k] = np.where(rock[k], ww, 0)
        o["wedge_weight_p"][k] = np.where(rock[k], ww * (1 - rp), 0)
        o["wedge_weight_s"][k] = np.where(rock[k], ww * (1 - rs), 0)
        for kk, v in sh.items():
            o[f"share_{kk}"][k] = np.where(rock[k], v, 0)
        carry = rock[k] & ((o["wedge_weight_p"][k] > 0) | (o["wedge_weight_s"][k] > 0))
        bits[k] = np.where(carry, b, 0)
    # tomoDD cell nodes: cells as cmd_nodes (half-way edges; the shallowest rock node's cell starts at the seafloor)
    edges = np.r_[dep[0] - (dep[1] - dep[0]) / 2, (dep[1:] + dep[:-1]) / 2, dep[-1] + (dep[-1] - dep[-2]) / 2]
    cbits = np.zeros(shp, np.int16)
    for k in range(len(dep)):
        top = np.full(sf.shape, edges[k])
        if k == 0:
            top[:] = sf
        else:
            top = np.where(rock[k] & ~rock[k - 1], np.minimum(sf, edges[k]), top)
        top = np.maximum(top, sf)
        n = int(np.ceil((edges[k + 1] - np.min(top)) / 0.1)) if np.isfinite(np.min(top)) else 1
        n = max(1, min(n, 400))
        u = (np.arange(n) + 0.5) / n
        m = rock[k] & (np.asarray(col["wedge_w"]) > 0)
        if not m.any():
            continue
        ii, jj = np.nonzero(m)
        cm = {kk: np.asarray(v)[ii, jj][:, None] for kk, v in col.items()}
        zt = top[ii, jj][:, None] + (edges[k + 1] - top[ii, jj])[:, None] * u[None, :]
        b, ww, _ = wedge_bits(rule, zt, sf[ii, jj][:, None], cm, LA[ii, jj][:, None])
        rpk = (ds.resolution_p.values[k][ii, jj] > 0)
        rsk = (ds.resolution_s.values[k][ii, jj] > 0)
        b = np.where((~rpk | ~rsk)[:, None], b, 0)
        cbits[k][ii, jj] = np.bitwise_or.reduce(b, axis=1)   # resolution: the node's own masks (as cmd_nodes)
    out = xr.Dataset({k: (("depth", "latitude", "longitude"), v) for k, v in o.items()},
                     coords={"depth": dep, "latitude": lat, "longitude": lon})
    out["wedge_flags"] = (("depth", "latitude", "longitude"), bits)
    out["wedge_flags_tomodd_cell"] = (("depth", "latitude", "longitude"), cbits)
    out["wedge_flags"].attrs["flag_masks"] = list(WEDGE_BITS)
    out["wedge_flags"].attrs["flag_meanings"] = json.dumps({str(k): v for k, v in WEDGE_BITS.items()})
    out["wedge_flags_tomodd_cell"].attrs["flag_meanings"] = "as wedge_flags, OR over 0.1 km samples of the tomoDD cell"
    out.attrs.update(title=f"wedge source flags of {src.name} (v0.5.3 candidates, D-B172)", product=str(src),
                     product_sha256=OR.sha256(src), utc=time.strftime("%FT%T%z"),
                     note="weights before (wedge_weight) and after (wedge_weight_p/s) the resolution factor; shares of "
                          "the wedge value by source; bits where the node carries the wedge")
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    f = d / (src.stem + "_wedge_flags.nc")
    if f.exists():
        raise SystemExit(f"{f} exists: refusing to replace it")
    out.to_netcdf(f, encoding={k: {"zlib": True} for k in out.data_vars})
    cnt = {"nodes_carrying_wedge": int((bits > 0).sum()), "stone_nodes": int(((bits & 4) > 0).sum()),
           "stone_borrowed_nc_nodes": int(((bits & 8) > 0).sum()), "seajade_nodes": int(((bits & 16) > 0).sum()),
           "hole_nodes": int(((bits & 2) > 0).sum()), "top_law_nodes": int(((bits & 1) > 0).sum()),
           "vs_rule_nodes": int(((bits & 32) > 0).sum()), "stone_outside_verified_nodes": int(((bits & 64) > 0).sum()),
           "tomodd_cells_carrying_wedge": int((cbits > 0).sum()),
           "tomodd_cells_stone": int(((cbits & 4) > 0).sum()), "sha256": OR.sha256(f)}
    print(json.dumps(cnt))
    write_manifest(f"b5_wedge_flags_{src.stem}", d, inputs=[src], outputs=[f], params={"bits": WEDGE_BITS}, counts=cnt)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("wedge-table")
    wf = sp.add_parser("wedge-flags")
    wf.add_argument("--product", required=True)
    wf.add_argument("--out", required=True)
    wp = sp.add_parser("wedge-plate")
    wp.add_argument("--out", default=str(Path(S3["staging"]) / "inputs"))
    nd = sp.add_parser("nodes")
    nd.add_argument("--product", required=True)
    nd.add_argument("--out", default=str(Path(S["staging"]) / "tomodd_nodes"))
    nd.add_argument("--strip-sediment", action="store_true")
    sd = sp.add_parser("seddelay")
    sd.add_argument("--product", required=True)
    sd.add_argument("--stations", required=True, help="station.dat: code lat lon elevation_m")
    sd.add_argument("--out", required=True)
    sd.add_argument("--forward", help="forward.json of the tile when station.dat is in tomoDD's rescaled frame")
    pl = sp.add_parser("plate")
    pl.add_argument("--out", default=S["staging"])
    q = sp.add_parser("qc")
    q.add_argument("--product", default=str(Path(S["scratch"]) / "store" / X["name"] / "v0.5.0.nc"))
    q.add_argument("--out", default=str(Path(S["staging"]) / "qc"))
    a = ap.parse_args()
    if a.cmd == "qc":
        import b5_start_model_qc as QC
        QC.run(a)
    elif a.cmd == "nodes":
        cmd_nodes(a)
    elif a.cmd == "seddelay":
        cmd_seddelay(a)
    elif a.cmd == "wedge-table":
        cmd_wedge_table(a)
    elif a.cmd == "wedge-plate":
        cmd_wedge_plate(a)
    elif a.cmd == "wedge-flags":
        cmd_wedge_flags(a)
    else:
        cmd_plate(a)


if __name__ == "__main__":
    main()
