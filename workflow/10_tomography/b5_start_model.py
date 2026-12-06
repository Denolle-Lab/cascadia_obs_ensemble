"""Offshore start model v0.5.0 (D-B159, PI 2026-12-06 10:56): column A of model v0.4.3 (D-B157 arm A) corrected where
the published local studies say it is wrong. Why: paper_plan/cascade_driven/why_model/README.md (offshore, v0.4.2 is
its own start model; depth errors follow the start-model source). Design and sources: start_model/README.md.

  python b5_start_model.py plate                 # start-model plate file -> <staging>/plate_v0.5.0.nc (+ manifest)
  python b4_v62_model.py build 0.5.0 --variant S050 --plate <staging>/plate_v0.5.0.nc --store <scratch>/store [--nll]
  python b5_start_model.py qc [--product NC]     # columns against the published models, maps, vertical times -> <staging>/qc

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


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    pl = sp.add_parser("plate")
    pl.add_argument("--out", default=S["staging"])
    q = sp.add_parser("qc")
    q.add_argument("--product", default=str(Path(S["scratch"]) / "store" / X["name"] / "v0.5.0.nc"))
    q.add_argument("--out", default=str(Path(S["staging"]) / "qc"))
    a = ap.parse_args()
    if a.cmd == "qc":
        import b5_start_model_qc as QC
        QC.run(a)
    else:
        cmd_plate(a)


if __name__ == "__main__":
    main()
