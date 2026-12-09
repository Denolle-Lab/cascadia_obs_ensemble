"""The continuous v0.5.2 velocity model as the production NLL fields discretise it (read-only; F1, plan EL-099).

The fields of time_v6_v0.5.2 (b4_time_grids.build_field, git 6780325c, code md5 b4_time_grids b5ecd891, oceanic_rule
4f529caf, b4_surface d786e5f5: the manifest's code_md5, checked at load) take, in every rock cell,
    v = (1 - w) v_model + w v_plate      (oceanic_rule.Rule.blend; w = w_dom w_layer (1 - R))
with v_model the trilinear (lon, lat, depth) lookup of Vp_tomography / Vs_tomography (b2_fwd_common.mod_velocity,
unclamped), R the trilinear resolution indicator (resolution_<p|s> > 0), then for S the D-B073 shallow-crust cap
(Vs = min(Vs, Vp / 2.1) within 2.5 km below the seafloor offshore, on the model's share only: shallow_cap weighted),
and in cells that reach above the oceanic Moho the slowness average of the blend over the cell (blend_cell,
oceanic_cell_sub_km 0.025). This module gives the same blend at any POINT (no cell average): the continuous model
that the 0.5 km and 1 km cells average. It imports the production code (workflow/10_tomography) and never writes.

Frame: Lambert x, y (km; LCC lat_0 45, lon_0 -125.8, lat_1 41, lat_2 49, WGS84), true depth zt (km below sea level).
"""
from __future__ import annotations

import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROD = HERE.parents[1] / "10_tomography"
sys.path.insert(0, str(PROD))
sys.path.insert(0, str(HERE))
import nll_side as N  # noqa: E402

MODEL_DIR = Path("/wd1/mdenolle_data/tomo_v1/rebuild_mins1/start_model_v0.5.2/models/cascadia_obs_tomo")
NC = MODEL_DIR / "v0.5.2.nc"
GRID_MANIFEST = N.FINE / "b4_time_grids_time_v6_v0.5.2.manifest.json"
CELL_SUB = 0.025          # params b4.oceanic_cell_sub_km of the v0.5.2 grids (manifest)
SC = dict(vpvs=2.1, thickness_km=2.5)   # params b4.shallow_crust of the v0.5.2 grids (manifest)


def _md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def load():
    """(rule, model dict, resolution axes, provenance) of v0.5.2; checks the production code md5 against the grids."""
    import xarray as xr
    from oceanic_rule import Rule, resolved_axes
    man = json.loads(GRID_MANIFEST.read_text())
    prm = man["params"]
    for name, md5 in prm["code_md5"].items():
        got = _md5(PROD / name)
        if got != md5:
            raise SystemExit(f"{name}: md5 {got} differs from the v0.5.2 grid manifest ({md5})")
    assert float(prm["oceanic_cell_sub_km"]) == CELL_SUB
    assert float(prm["shallow_crust"]["vpvs"]) == SC["vpvs"] and float(prm["shallow_crust"]["thickness_km"]) == SC["thickness_km"]
    ds = xr.open_dataset(NC)
    rule = Rule.from_dataset(ds, store=MODEL_DIR)
    m = dict(lon=ds.longitude.values, lat=ds.latitude.values, z=ds.depth.values,
             vp=ds["Vp_tomography"].values.transpose(2, 1, 0).astype("f8"),
             vs=ds["Vs_tomography"].values.transpose(2, 1, 0).astype("f8"))
    rax = resolved_axes(ds)
    prov = dict(model=str(NC), model_md5=_md5(NC), grid_manifest=str(GRID_MANIFEST), code_md5=prm["code_md5"],
                git_commit=man["git_commit"], model_vars=prm["model_vars"])
    return rule, m, rax, prov


def surface_km(x, y):
    """Merged solid surface (km, positive UP) at Lambert points."""
    from b4_surface import surface_m
    lon, lat = N.to_lonlat(x, y)
    return surface_m(lon, lat) / 1e3


def _mod(m, field, lon, lat, z):
    from b2_fwd_common import mod_velocity
    return mod_velocity(dict(m, vp=field, vs=field), "P", lon, lat, z, clamp_surface=False)


def velocity(x, y, zt, sf=None):
    """Continuous v0.5.2 (Vp, Vs, w_P, w_S) at Lambert points (x, y km) and true depths zt (km bsl), broadcast.
    sf: seafloor depth (km bsl, positive down) at the points if already known (else from b4_surface)."""
    rule, m, rax, _ = load()
    x, y, zt = np.broadcast_arrays(*(np.asarray(a, "f8") for a in (x, y, zt)))
    if sf is None:
        sf = -surface_km(x, y)
    sf = np.broadcast_to(np.asarray(sf, "f8"), x.shape)
    lon, lat = N.to_lonlat(x, y)
    col = rule.columns(x, y)
    out = {}
    for ph, var in (("P", "vp"), ("S", "vs")):
        vm = _mod(m, m[var], lon, lat, zt)
        res = _mod(m, rax[ph], lon, lat, zt)
        out[ph] = rule.blend(vm, ph, zt, sf, col, res)
    vp, wp = out["P"]
    vs, ws = out["S"]
    off = np.asarray(col.get("domain", 1)) > 0      # offshore lattice columns (plate file 'offshore' = coast scan)
    top = off & (zt > 0) & (zt - sf <= SC["thickness_km"]) & (vp >= 1.6)
    capped = np.minimum(vs, vp / SC["vpvs"])
    vs = np.where(top, ws * vs + (1.0 - ws) * capped, vs)
    return vp, vs, wp, ws


def field_check(dx, xs, ys, zmax=30.0):
    """Validation of velocity() against the production field: at lattice columns nearest to (xs, ys), the cell
    values the build computes (blend_cell over the part below the seafloor in oceanic columns for cells reaching
    above the Moho, blend at the cell centre otherwise; D-B073 cap with the P cell value) and the stored field, for
    the rock cells whose centre is at or below the seafloor and above zmax. Returns rows (phase, x, y, zt_centre,
    computed, field)."""
    rule, m, rax, _ = load()
    fx, fy, fz = N.field_axes(dx)
    nsub = max(1, int(np.ceil(dx / CELL_SUB)))
    rows = []
    for x0, y0 in zip(np.atleast_1d(xs), np.atleast_1d(ys)):
        i, j = int(np.argmin(abs(fx - x0))), int(np.argmin(abs(fy - y0)))
        x, y = fx[i], fy[j]
        sf = float(-surface_km(np.array([x]), np.array([y]))[0])
        lon, lat = N.to_lonlat(np.array([x]), np.array([y]))
        col = rule.columns(np.array([x]), np.array([y]))
        moho = rule.plate_top(np.array([sf]), col) + col["crust_km"]
        ks = [k for k in range(len(fz)) if N.unflat(fz[k]) >= sf and N.unflat(fz[k]) <= zmax]
        vals = {}
        for ph, var in (("P", "vp"), ("S", "vs")):
            out = []
            for k in ks:
                zf = fz[k]
                zt = float(N.unflat(zf))
                ztt, ztb = float(N.unflat(zf - dx / 2)), float(N.unflat(zf + dx / 2))
                vm = _mod(m, m[var], lon, lat, np.array([zt]))
                res = _mod(m, rax[ph], lon, lat, np.array([zt]))
                if col["w_dom"][0] > 0 and ztt < moho[0]:
                    v, w = rule.blend_cell(vm, ph, np.array([ztt]), np.array([ztb]), np.array([sf]), col, res, nsub)
                else:
                    v, w = rule.blend(vm, ph, np.array([zt]), np.array([sf]), col, res)
                out.append((zt, float(v[0]), float(w[0])))
            vals[ph] = out
        fieldP = N.field("P", dx)
        fieldS = N.field("S", dx)
        for n, k in enumerate(ks):
            zt, vp, wp = vals["P"][n]
            _, vs, ws = vals["S"][n]
            if zt > 0 and zt - sf <= SC["thickness_km"] and vp >= 1.6:
                vs = ws * vs + (1.0 - ws) * min(vs, vp / SC["vpvs"])
            fp = dx / (float(fieldP[i, j, k]) * np.exp(fz[k] / N.RE))   # SLOW_LEN = dx / (v e^(z'/Re))
            fs = dx / (float(fieldS[i, j, k]) * np.exp(fz[k] / N.RE))   # SLOW_LEN = dx / (v e^(z'/Re))
            rows.append(("P", x, y, zt, sf, vp, fp))
            rows.append(("S", x, y, zt, sf, vs, fs))
    return rows
