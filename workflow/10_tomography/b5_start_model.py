"""Offshore start model v0.5.0 (D-B159, PI 2026-12-06 10:56): column A of model v0.4.3 (D-B157 arm A) corrected where
the published local studies say it is wrong. Why: paper_plan/cascade_driven/why_model/README.md (offshore, v0.4.2 is
its own start model; depth errors follow the start-model source). Design and sources: start_model/README.md.

  python b5_start_model.py plate                 # start-model plate file -> <staging>/plate_v0.5.0.nc (+ manifest)
  python b4_v62_model.py build 0.5.0 --variant S050 --plate <staging>/plate_v0.5.0.nc --store <scratch>/store [--nll]
  python b5_start_model.py qc [--product NC]     # columns against the published models, maps, vertical times -> <staging>/qc
  python b5_start_model.py nodes --product NC [--strip-sediment]   # tomoDD node values: slowness averaged over each
                                                 # node's depth cell (D-B160); optionally without the oceanic sediment
  python b5_start_model.py seddelay --product NC --stations station.dat --out CSV   # the stripped sediment's delays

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


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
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
    else:
        cmd_plate(a)


if __name__ == "__main__":
    main()
