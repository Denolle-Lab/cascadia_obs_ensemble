"""Velocity-model audit (lessons L046, L066).

Command
  audit   equals-start mask, unresolved mask, the share of hypocentres in those nodes, and a
          start-model sanity test per column against a reference 1-D profile from the prior
          registry (oceanic units: a Moho and mantle velocities within the prior band).

Model grid (docs/DESIGN.md 3.5): NetCDF with coordinates depth (km below sea level), latitude,
longitude and variables Vp, optional Vp_start, resolution_p. Variable names are options.

The reference profile comes from `seismo_agents.priors.reference_profile(unit_type, age_myr=None,
water_depth_km=None, crust_thickness_km=None, overrides=None)` (columns depth_km, vp, vs, layer,
sigma_vp). Python callers may inject another function with `reference=`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ._common import CheckResult
from .depth import (LAT_NAMES, LON_NAMES, _find_name, attach_details, datum_of, emit_check, load_grid2d,
                    read_table, sample_bilinear, sample_nearest)

OCEANIC_TYPES = ("oceanic_plate", "ridge_axis", "transform")
DEPTH_NAMES = ("depth", "depth_km", "z")
WATER_VP = 1.6


# ----------------------------------------------------------------------------------------------
# grid helpers
# ----------------------------------------------------------------------------------------------
def load_var(src, var: str):
    """A 3-D variable as an xarray DataArray with dims (depth, latitude, longitude), axes ascending."""
    import xarray as xr

    ds = xr.open_dataset(src) if not isinstance(src, xr.Dataset) else src
    if var not in ds.variables:
        raise ValueError(f"variable {var!r} not found (has {list(ds.data_vars)})")
    da = ds[var]
    dn = _find_name(da.dims, DEPTH_NAMES)
    la = _find_name(da.dims, LAT_NAMES)
    lo = _find_name(da.dims, LON_NAMES)
    if not (dn and la and lo):
        raise ValueError(f"variable {var!r} needs depth, latitude, longitude dims (has {da.dims})")
    da = da.transpose(dn, la, lo).rename({dn: "depth", la: "latitude", lo: "longitude"})
    for c in ("depth", "latitude", "longitude"):
        if da[c].values[0] > da[c].values[-1]:
            da = da.isel({c: slice(None, None, -1)})
    return da.astype(float).load()


def _nearest_index(axis: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    i = np.clip(np.searchsorted(axis, q), 1, len(axis) - 1)
    i = np.where(np.abs(axis[i - 1] - q) <= np.abs(axis[i] - q), i - 1, i)
    inside = (q >= axis[0]) & (q <= axis[-1])
    return i, inside


def profile_features(ref: pd.DataFrame, moho_vp: float = 7.5) -> dict[str, float | None]:
    """Seafloor (top of rock) and Moho depth of a reference profile."""
    ref = ref.sort_values("depth_km", kind="stable")
    z = ref["depth_km"].to_numpy(float)
    vp = ref["vp"].to_numpy(float)
    layer = ref["layer"].astype(str).str.lower().to_numpy() if "layer" in ref.columns else None
    if layer is not None and np.any(layer == "water"):
        rock = np.nonzero(layer != "water")[0]
    else:
        rock = np.nonzero(vp > WATER_VP)[0]
    seafloor = float(z[rock[0]]) if rock.size else None
    mantle = np.nonzero(np.char.find(layer.astype(str), "mantle") >= 0)[0] if layer is not None else np.array([], int)
    if mantle.size == 0:
        mantle = np.nonzero(vp >= moho_vp)[0]
    moho = float(z[mantle[0]]) if mantle.size else None
    return dict(seafloor=seafloor, moho=moho)


def _interp_profile(ref: pd.DataFrame, z: np.ndarray, col: str) -> np.ndarray:
    r = ref.sort_values("depth_km", kind="stable")
    return np.interp(z, r["depth_km"].to_numpy(float), r[col].to_numpy(float))


def model_moho(z: np.ndarray, v: np.ndarray, moho_vp: float = 7.5) -> float | None:
    """Shallowest depth where Vp reaches moho_vp (linear between nodes); None if never."""
    ok = np.isfinite(v)
    z, v = z[ok], v[ok]
    k = np.nonzero(v >= moho_vp)[0]
    if k.size == 0:
        return None
    k = int(k[0])
    if k == 0:
        return float(z[0])
    v0, v1, z0, z1 = v[k - 1], v[k], z[k - 1], z[k]
    return float(z0 + (moho_vp - v0) / (v1 - v0) * (z1 - z0)) if v1 != v0 else float(z1)


def infer_water_depth(z: np.ndarray, v: np.ndarray) -> float:
    """Water depth from a model column: depth of the first finite node faster than water."""
    ok = np.isfinite(v) & (v > WATER_VP)
    if not ok.any():
        return float("nan")
    k = int(np.nonzero(ok)[0][0])
    return max(float(z[k]), 0.0) if k > 0 or z[0] > 0 else 0.0


def units_from_config(config: dict, lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tectonic unit label and type per point from the region config.

    Uses seismo_agents.region if it offers an assignment function (its errors propagate: an unset
    site variable or a missing geometry file stops the caller); only when that module cannot be
    imported does it read inline polygon geometry (region schema: geometry.kind 'polygon' with coordinates [[lon, lat], ...]) and a
    'default' unit for uncovered points. Lower `priority` is assigned first; later units do not
    overwrite earlier ones."""
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    units = config.get("tectonic_units", []) or []
    tmap = {u.get("id"): u.get("type") for u in units}
    try:
        from . import region as _region  # builder B's module, optional
    except ImportError:                  # module absent: inline polygon geometry only
        _region = None
    fn = None
    for name in ("assign_units", "units_for_points", "assign_unit"):
        cand = getattr(_region, name, None) if _region is not None else None
        if callable(cand):
            fn = cand
            break
    if fn is not None:
        # Errors propagate: an unset site variable (SiteConfigError), a missing geometry file or a bad
        # unit definition must stop the audit, never fall back silently to the inline polygons (which
        # drop every line, file and slab-model unit and change the result).
        out = fn(config, lat, lon)       # region.assign_units -> (ids, types, info)
        if isinstance(out, tuple) and len(out) >= 2:
            labels, types = np.asarray(out[0], object), np.asarray(out[1], object)
        else:
            labels = np.asarray(out, object)
            types = np.array([tmap.get(x) for x in labels], object)
        unassigned = np.array([t in (None, "unassigned") for t in types])
        labels[unassigned] = None
        types[unassigned] = None
        return labels, types
    from matplotlib.path import Path as _MPath

    labels = np.full(lat.size, None, object)
    pts = np.column_stack([lon, lat])
    default = None
    for u in sorted(units, key=lambda u: u.get("priority", 100)):
        g = u.get("geometry") or {}
        kind = g.get("kind") if isinstance(g, dict) else None
        if kind == "default" or u.get("default"):
            default = default or u.get("id")
            continue
        coords = g.get("coordinates") if isinstance(g, dict) else None
        if kind != "polygon" or not coords or len(coords) < 3:
            continue
        inside = _MPath(np.asarray(coords, float)[:, :2]).contains_points(pts) & (labels == None)  # noqa: E711
        labels[inside] = u.get("id")
    if default is not None:
        labels[labels == None] = default  # noqa: E711
    return labels, np.array([tmap.get(x) for x in labels], object)


def load_label_grid(path, var: str | None = None) -> dict:
    """A 2-D grid of tectonic-unit labels (strings or integers) on latitude/longitude axes."""
    import xarray as xr

    with xr.open_dataset(path) as ds:
        var = var or [v for v in ds.data_vars if ds[v].ndim == 2][0]
        da = ds[var].load()
    la, lo = _find_name(da.dims, LAT_NAMES), _find_name(da.dims, LON_NAMES)
    if not (la and lo):
        raise ValueError(f"label grid {path} needs latitude/longitude dims (has {da.dims})")
    da = da.transpose(la, lo).sortby(la).sortby(lo)
    return dict(lat=da[la].values.astype(float), lon=da[lo].values.astype(float), values=da.values)


def unit_params_from_config(config: dict | None) -> dict:
    """Per-unit prior inputs from the region config: age_myr, crust_thickness_km, prior overrides."""
    out = {}
    if not config:
        return out
    try:
        from .region import unit_overrides as _ov  # builder B's merge of registry and unit overrides
    except Exception:
        _ov = None
    for u in config.get("tectonic_units", []) or []:
        ov = None
        if _ov is not None:
            try:
                ov = _ov(config, u) or None
            except Exception:
                ov = u.get("prior_overrides") or None
        else:
            ov = u.get("prior_overrides") or None
        out[u.get("id")] = dict(age_myr=u.get("age_myr"), crust_thickness_km=u.get("crust_thickness_km"),
                                overrides=ov)
    return out


# ----------------------------------------------------------------------------------------------
# audit
# ----------------------------------------------------------------------------------------------
def audit(model, *, vp_var: str = "Vp", vp_start_var: str | None = "Vp_start", start_model=None,
          start_var: str | None = None, res_var: str | None = None, res_threshold: float | None = None,
          res_sense: str = "higher_is_better", unresolved_value: float | None = None, eq_tol: float = 0.01, catalog: pd.DataFrame | None = None,
          unit_type: str | None = None, unit_of: Callable | None = None, unit_grid: dict | None = None,
          unit_types: dict | None = None, config: dict | None = None, unit_params: dict | None = None,
          oceanic_types: tuple[str, ...] = OCEANIC_TYPES, reference: Callable | None = None,
          surface: dict | None = None, age_grid: dict | None = None, moho_vp: float = 7.5,
          moho_tol_km: float = 1.5, moho_tol_frac: float = 0.25, mantle_offset_km: float = 1.0,
          mantle_window_km: float = 10.0, mantle_min_frac: float = 0.75, n_sigma: float = 2.0,
          max_fail_share: float = 0.0, column_eq_frac: float = 0.9, hypo_share_warn: float = 0.20,
          out_dir: str | Path | None = None) -> list[CheckResult]:
    """Audit a velocity model; returns [MODEL_START_SANITY, MODEL_HYPOCENTRE_SUPPORT]."""
    import xarray as xr

    notes: list[str] = []
    vp = load_var(model, vp_var)
    z = vp.depth.values.astype(float)
    lat = vp.latitude.values.astype(float)
    lon = vp.longitude.values.astype(float)
    nz, ny, nx = vp.shape

    # start model: a variable in the same file or a second file, put on the model grid
    vps = None
    ds_model = xr.open_dataset(model) if not isinstance(model, xr.Dataset) else model
    if start_model is not None:
        vps = load_var(start_model, start_var or vp_var)
    elif vp_start_var and vp_start_var in ds_model.variables:
        vps = load_var(ds_model, vp_start_var)
    if vps is not None and (vps.shape != vp.shape or not (np.allclose(vps.depth, vp.depth)
                                                          and np.allclose(vps.latitude, vp.latitude)
                                                          and np.allclose(vps.longitude, vp.longitude))):
        vps = vps.interp(depth=vp.depth, latitude=vp.latitude, longitude=vp.longitude)
        notes.append("start model interpolated (linear) onto the model grid")
    V = vp.values
    VS = vps.values if vps is not None else None

    # masks
    eq = (np.isfinite(V) & np.isfinite(VS) & (np.abs(V - VS) < eq_tol)) if VS is not None else None
    unres = None
    if res_var:
        if res_var not in ds_model.variables:
            raise ValueError(f"resolution variable {res_var!r} not in the model file")
        if res_threshold is None:
            raise ValueError("a resolution variable needs a threshold")
        R = load_var(ds_model, res_var).values
        # NaN counts as unresolved; 'cell_size': a resolved length, smaller is better
        if res_sense == "higher_is_better":
            unres = ~(R >= res_threshold)
        elif res_sense in ("cell_size", "lower_is_better"):
            unres = ~(R <= res_threshold)
        else:
            raise ValueError(f"unknown resolution sense {res_sense!r}")
        if unresolved_value is not None:
            unres |= np.isclose(R, unresolved_value)

    # per-column unit assignment
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    flat_lat, flat_lon = LAT.ravel(), LON.ravel()
    labels = types = None
    if unit_of is not None:
        labels, types = unit_of(flat_lat, flat_lon)
    elif unit_grid is not None:
        labels = sample_nearest(unit_grid, flat_lat, flat_lon)
        types = np.array([(unit_types or {}).get(str(x), (unit_types or {}).get(x)) for x in labels], object)
    elif unit_type is not None:
        labels = np.full(flat_lat.size, unit_type, object)
        types = labels.copy()
    elif config is not None and config.get("tectonic_units"):
        labels, types = units_from_config(config, flat_lat, flat_lon)
    labels = None if labels is None else np.asarray(labels, object).reshape(ny, nx)
    types = None if types is None else np.asarray(types, object).reshape(ny, nx)

    # water depth and age per column
    if surface is not None:
        wd = np.maximum(-sample_bilinear(surface, flat_lat, flat_lon), 0.0).reshape(ny, nx)
        wd_src = "surface grid"
    else:
        Vt = VS if VS is not None else V
        wd = np.array([[infer_water_depth(z, Vt[:, i, j]) for j in range(nx)] for i in range(ny)])
        wd_src = "inferred from the model (first node faster than water)"
        notes.append("water depth inferred from the model column; give --surface for a better estimate")
    age = sample_bilinear(age_grid, flat_lat, flat_lon).reshape(ny, nx) if age_grid is not None else None

    # start-model sanity per column
    tested_model = "start" if VS is not None else "final"
    if VS is None:
        notes.append("no start model: the sanity test ran on the final model")
    VT = VS if VS is not None else V
    ref_fn, ref_err = reference, None
    if ref_fn is None:
        try:
            from .priors import reference_profile as ref_fn  # builder B's module
        except ImportError as exc:
            ref_err = f"priors module not available ({exc})"
    col_rows: list[dict[str, Any]] = []
    tested = np.zeros((ny, nx), bool)
    failed = np.zeros((ny, nx), bool)
    moho_m = np.full((ny, nx), np.nan)
    moho_e = np.full((ny, nx), np.nan)
    cache: dict = {}
    if ref_fn is not None and types is not None:
        for i in range(ny):
            for j in range(nx):
                ut = types[i, j]
                if ut is None or (isinstance(ut, float) and np.isnan(ut)):
                    continue
                lab = labels[i, j] if labels is not None else ut
                up = (unit_params or {}).get(lab) or {}
                w = None if not np.isfinite(wd[i, j]) else round(float(wd[i, j]), 1)
                a = None if age is None or not np.isfinite(age[i, j]) else round(float(age[i, j]), 0)
                if a is None and up.get("age_myr") is not None:
                    a = float(up["age_myr"])
                hc_u = up.get("crust_thickness_km")
                ov = up.get("overrides") or None
                key = (ut, a, w, hc_u, json.dumps(ov, sort_keys=True, default=str))
                if key not in cache:
                    try:
                        kw = dict(age_myr=a, water_depth_km=w)
                        if hc_u is not None:
                            kw["crust_thickness_km"] = float(hc_u)
                        if ov:
                            kw["overrides"] = ov
                        cache[key] = ref_fn(ut, **kw)
                    except Exception as exc:  # unit type unknown to the registry etc.
                        cache[key] = exc
                ref = cache[key]
                row = dict(lat=lat[i], lon=lon[j], unit=labels[i, j] if labels is not None else ut,
                           unit_type=ut, oceanic=ut in oceanic_types, water_depth_km=w, age_myr=a)
                if isinstance(ref, Exception):
                    row.update(status="not_tested", reason=f"no reference profile: {ref}")
                    col_rows.append(row)
                    continue
                f = profile_features(ref, moho_vp)
                if f["moho"] is None or f["moho"] > z.max() + 50:
                    row.update(status="not_tested", reason="reference profile has no Moho")
                    col_rows.append(row)
                    continue
                hc = f["moho"] - (f["seafloor"] or 0.0)
                tol = max(moho_tol_km, moho_tol_frac * hc)
                lo_e, hi_e = f["moho"] - tol, f["moho"] + tol
                v = VT[:, i, j]
                zm = model_moho(z, v, moho_vp)
                win = (z >= f["moho"] + mantle_offset_km) & (z <= f["moho"] + mantle_offset_km + mantle_window_km)
                win &= np.isfinite(v)
                reasons = []
                if zm is None:
                    reasons.append("no_moho")
                elif not (lo_e <= zm <= hi_e):
                    reasons.append("moho_out_of_range")
                frac_band = np.nan
                if win.any():
                    vr = _interp_profile(ref, z[win], "vp")
                    sr = _interp_profile(ref, z[win], "sigma_vp") if "sigma_vp" in ref.columns \
                        else np.full(win.sum(), 0.1)
                    frac_band = float(np.mean(np.abs(v[win] - vr) <= n_sigma * sr))
                    if frac_band < mantle_min_frac:
                        reasons.append("mantle_vp_out_of_band")
                else:
                    reasons.append("no_mantle_nodes_in_model")
                eqf = np.nan
                if eq is not None:
                    # the nodes that should hold the uppermost mantle
                    zone = (z >= f["moho"]) & (z <= f["moho"] + mantle_offset_km + mantle_window_km)
                    eqf = float(eq[zone, i, j].mean()) if zone.any() else np.nan
                tested[i, j] = True
                failed[i, j] = bool(reasons)
                moho_m[i, j] = np.nan if zm is None else zm
                moho_e[i, j] = f["moho"]
                row.update(status="fail" if reasons else "pass", reason=";".join(reasons),
                           moho_model_km=zm, moho_expected_km=f["moho"], moho_lo_km=lo_e, moho_hi_km=hi_e,
                           mantle_frac_in_band=frac_band, equals_start_frac=eqf,
                           equals_start=bool(np.isfinite(eqf) and eqf >= column_eq_frac))
                col_rows.append(row)
    cols = pd.DataFrame(col_rows)

    # hypocentres in equals-start or unresolved nodes
    hyp_rows = None
    if catalog is not None and len(catalog):
        cz = catalog["depth_km"].to_numpy(float)
        dat = datum_of(catalog)
        if (dat == "surface").any():
            if surface is not None:
                el = sample_bilinear(surface, catalog["lat"], catalog["lon"])
                cz = np.where(dat == "surface", cz - el, cz)
            else:
                notes.append("some depths are below the surface; without a surface grid they were used as "
                             "depths below sea level")
        iz, inz = _nearest_index(z, cz)
        iy, iny = _nearest_index(lat, catalog["lat"].to_numpy(float))
        ix, inx = _nearest_index(lon, catalog["lon"].to_numpy(float))
        inside = inz & iny & inx
        hyp_rows = pd.DataFrame({"event_id": catalog["event_id"].astype(str) if "event_id" in catalog.columns
                                 else np.arange(len(catalog)).astype(str), "inside_grid": inside})
        hyp_rows["in_equals_start"] = np.where(inside, eq[iz, iy, ix], False) if eq is not None else np.nan
        hyp_rows["in_unresolved"] = np.where(inside, unres[iz, iy, ix], False) if unres is not None else np.nan
        hyp_rows["column_start_fails"] = np.where(inside, failed[iy, ix], False)

    # outputs
    evidence: list[str] = []
    if out_dir:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        dvars = {"column_tested": (("latitude", "longitude"), tested.astype("int8")),
                 "column_start_fails": (("latitude", "longitude"), failed.astype("int8")),
                 "moho_model_km": (("latitude", "longitude"), moho_m),
                 "moho_expected_km": (("latitude", "longitude"), moho_e),
                 "water_depth_km": (("latitude", "longitude"), wd)}
        if eq is not None:
            dvars["equals_start"] = (("depth", "latitude", "longitude"), eq.astype("int8"))
        if unres is not None:
            dvars["unresolved"] = (("depth", "latitude", "longitude"), unres.astype("int8"))
        mds = xr.Dataset(dvars, coords={"depth": z, "latitude": lat, "longitude": lon},
                         attrs={"title": "seismo-agents model audit masks", "tested_model": tested_model,
                                "equals_start_tol_km_s": eq_tol, "moho_vp_km_s": moho_vp})
        mpath = od / "model_audit_masks.nc"
        mds.to_netcdf(mpath)
        evidence.append(str(mpath))
        fpath = od / "model_audit_failing_columns.csv"
        (cols[cols.status == "fail"] if len(cols) else cols).to_csv(fpath, index=False)
        evidence.append(str(fpath))
        if hyp_rows is not None:
            hpath = od / "model_audit_hypocentres.csv"
            hyp_rows.to_csv(hpath, index=False)
            evidence.append(str(hpath))

    if not isinstance(model, xr.Dataset):
        ds_model.close()
    results = [_sanity_result(cols, ref_fn, ref_err, types, oceanic_types, max_fail_share, tested_model,
                              eq is not None, evidence, notes, wd_src),
               _support_result(hyp_rows, eq, unres, hypo_share_warn, evidence)]
    for r in results:
        r.details.update(dict(notes=notes, grid=dict(nz=nz, ny=ny, nx=nx)))  # type: ignore[attr-defined]
        if eq is not None:
            r.details["share_nodes_equal_start"] = float(np.mean(eq))  # type: ignore[attr-defined]
        if unres is not None:
            r.details["share_nodes_unresolved"] = float(np.mean(unres))  # type: ignore[attr-defined]
    return results


def _sanity_result(cols, ref_fn, ref_err, types, oceanic_types, max_fail_share, tested_model, have_eq,
                   evidence, notes, wd_src) -> CheckResult:
    cid, les = "MODEL_START_SANITY", ["L046", "L066"]
    if ref_fn is None:
        return attach_details(CheckResult(cid, "error", les, "critical", message=f"could not run: {ref_err}"), {})
    if types is None:
        return attach_details(CheckResult(cid, "error", les, "critical",
                                          message="could not run: no tectonic unit per column (give a unit "
                                                  "type, a unit grid or a region config with units)"), {})
    if not any(t is not None for t in np.ravel(types)):
        return attach_details(CheckResult(cid, "error", les, "critical",
                                          message="could not run: no model column was assigned a tectonic "
                                                  "unit"), {})
    no_ref_oc = cols[(cols.status == "not_tested") & cols.oceanic
                     & cols.reason.astype(str).str.startswith("no reference profile")] if len(cols) else cols
    if len(no_ref_oc) and not (cols.oceanic & (cols.status == "fail")).any():
        return attach_details(CheckResult(cid, "error", les, "critical",
                                          message=f"could not run: {len(no_ref_oc)} oceanic columns got no "
                                                  f"reference profile ({no_ref_oc.reason.iloc[0]})"),
                              dict(n_columns=len(cols)))
    if cols.empty or not (cols.status != "not_tested").any():
        return attach_details(CheckResult(cid, "not_applicable", les, "critical",
                                          message="no column has a unit with a reference Moho"),
                              dict(n_columns=len(cols)))
    t = cols[cols.status != "not_tested"]
    oc = t[t.oceanic]
    ot = t[~t.oceanic]
    oc_fail = oc[oc.status == "fail"]
    oc_share = len(oc_fail) / len(oc) if len(oc) else 0.0
    ot_share = (ot.status == "fail").mean() if len(ot) else 0.0
    eq_share = float(oc_fail.equals_start.mean()) if have_eq and len(oc_fail) else None
    reasons = oc_fail.reason.str.split(";").explode().value_counts().to_dict() if len(oc_fail) else {}
    det = dict(tested_model=tested_model, water_depth_source=wd_src, n_oceanic_tested=len(oc),
               n_oceanic_without_reference=len(no_ref_oc),
               n_oceanic_fail=len(oc_fail), oceanic_fail_share=oc_share, reasons=reasons,
               fail_share_equals_start=eq_share, n_other_tested=len(ot), other_fail_share=float(ot_share),
               per_unit=t.groupby("unit").status.apply(lambda s: float((s == "fail").mean())).to_dict())
    thr = f"share of oceanic columns lacking a Moho or mantle Vp <= {max_fail_share:g}"
    if len(oc) and oc_share > max_fail_share:
        msg = (f"{len(oc_fail)} of {len(oc)} oceanic columns of the {tested_model} model lack an oceanic "
               f"mantle ({', '.join(f'{k}: {v}' for k, v in reasons.items())}). Locations in this model "
               "trade depth against a slow mantle.")
        if eq_share is not None:
            msg += (f" {eq_share:.0%} of these columns also equal the start model, so the inversion did not "
                    "correct them.")
        status = "fail"
    elif len(ot) and ot_share > max_fail_share:
        status = "warn"
        msg = (f"Oceanic columns pass ({len(oc)} tested), but {ot_share:.0%} of {len(ot)} other columns differ "
               "from their reference Moho or mantle velocity.")
    else:
        status = "pass"
        msg = f"All {len(t)} tested columns have a Moho and mantle Vp consistent with their reference profile."
    return attach_details(CheckResult(cid, status, les, "critical", value=round(oc_share, 4), threshold=thr,
                                      unit="fraction", message=msg, evidence=list(evidence)), det)


def _support_result(hyp, eq, unres, share_warn, evidence) -> CheckResult:
    cid, les = "MODEL_HYPOCENTRE_SUPPORT", ["L046", "L066"]
    if hyp is None:
        return attach_details(CheckResult(cid, "not_applicable", les, "major",
                                          message="no catalog given; hypocentre support not computed"), {})
    if eq is None and unres is None:
        return attach_details(CheckResult(cid, "error", les, "major",
                                          message="could not run: neither a start model nor a resolution "
                                                  "variable is available"), {})
    h = hyp[hyp.inside_grid]
    if h.empty:
        return attach_details(CheckResult(cid, "error", les, "major",
                                          message="no hypocentre lies inside the model grid"),
                              dict(n_outside=int((~hyp.inside_grid).sum())))
    in_eq = h.in_equals_start.astype(bool) if eq is not None else pd.Series(False, index=h.index)
    in_un = h.in_unresolved.astype(bool) if unres is not None else pd.Series(False, index=h.index)
    either = in_eq | in_un
    share = float(either.mean())
    det = dict(n_inside=len(h), n_outside=int((~hyp.inside_grid).sum()),
               share_in_equals_start=(float(in_eq.mean()) if eq is not None else None),
               share_in_unresolved=(float(in_un.mean()) if unres is not None else None),
               share_in_either=share, share_in_failing_start_columns=float(h.column_start_fails.mean()))
    parts = []
    if eq is not None:
        parts.append(f"{det['share_in_equals_start']:.1%} in nodes equal to the start model")
    if unres is not None:
        parts.append(f"{det['share_in_unresolved']:.1%} in unresolved nodes")
    msg = f"Of {len(h)} hypocentres inside the grid, " + " and ".join(parts) + "."
    if share > share_warn:
        msg += " Depths and structure there rest on the start model; do not interpret them."
    status = "warn" if share > share_warn else "pass"
    return attach_details(CheckResult(cid, status, les, "major", value=round(share, 4),
                                      threshold=f"share of hypocentres in equals-start or unresolved nodes "
                                                f"<= {share_warn:.0%}", unit="fraction", message=msg,
                                      evidence=list(evidence)), det)


# ----------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------
def _load_mapping(s: str | None) -> dict | None:
    if not s:
        return None
    p = Path(s)
    if p.exists():
        import yaml
        return yaml.safe_load(p.read_text())
    return dict(kv.split("=", 1) for kv in s.split(",") if "=" in kv)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m seismo_agents.model", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="equals-start, unresolved and start-model sanity")
    a.add_argument("--model", required=True, help="model NetCDF")
    a.add_argument("--vp", default="Vp")
    a.add_argument("--vp-start", default="Vp_start", help="start-model variable in the same file")
    a.add_argument("--start-model", help="separate start-model NetCDF")
    a.add_argument("--start-var", help="variable in --start-model (default: --vp)")
    a.add_argument("--res-var")
    a.add_argument("--res-threshold", type=float)
    a.add_argument("--res-sense", default="higher_is_better", choices=["higher_is_better", "cell_size"])
    a.add_argument("--unresolved-value", type=float)
    a.add_argument("--eq-tol", type=float, default=0.01, help="km/s")
    a.add_argument("--catalog")
    g = a.add_mutually_exclusive_group()
    g.add_argument("--unit-type", help="one tectonic unit type for every column")
    g.add_argument("--unit-grid", help="NetCDF 2-D label grid")
    g.add_argument("--config", help="region config with tectonic_units")
    a.add_argument("--unit-var", help="label variable in --unit-grid")
    a.add_argument("--unit-types", help="label=type,... or a YAML/JSON file mapping labels to types")
    a.add_argument("--oceanic-types", default=",".join(OCEANIC_TYPES))
    a.add_argument("--surface", help="surface grid (elevation, positive up) for water depth")
    a.add_argument("--surface-var")
    a.add_argument("--surface-units", default="auto")
    a.add_argument("--age-grid")
    a.add_argument("--age-var")
    a.add_argument("--moho-vp", type=float, default=7.5)
    a.add_argument("--moho-tol-km", type=float, default=1.5)
    a.add_argument("--mantle-window-km", type=float, default=10.0)
    a.add_argument("--max-fail-share", type=float, default=0.0)
    a.add_argument("--hypo-share-warn", type=float, default=0.20)
    a.add_argument("--out-dir")
    args = ap.parse_args(argv)
    try:
        cfg = None
        if args.config:
            from .battery import load_config
            cfg = load_config(args.config)[0]
        ugrid = load_label_grid(args.unit_grid, args.unit_var) if args.unit_grid else None
        res = audit(args.model, vp_var=args.vp, vp_start_var=args.vp_start, start_model=args.start_model,
                    start_var=args.start_var, res_var=args.res_var, res_threshold=args.res_threshold,
                    res_sense=args.res_sense, unresolved_value=args.unresolved_value, eq_tol=args.eq_tol,
                    catalog=read_table(args.catalog) if args.catalog else None, unit_type=args.unit_type,
                    unit_grid=ugrid, unit_types=_load_mapping(args.unit_types), config=cfg,
                    unit_params=unit_params_from_config(cfg),
                    oceanic_types=tuple(s.strip() for s in args.oceanic_types.split(",")),
                    surface=load_grid2d(args.surface, args.surface_var, args.surface_units) if args.surface else None,
                    age_grid=load_grid2d(args.age_grid, args.age_var, units="km") if args.age_grid else None,
                    moho_vp=args.moho_vp, moho_tol_km=args.moho_tol_km, mantle_window_km=args.mantle_window_km,
                    max_fail_share=args.max_fail_share, hypo_share_warn=args.hypo_share_warn,
                    out_dir=args.out_dir)
    except Exception as exc:
        emit_check(CheckResult("MODEL_AUDIT", "error", ["L046", "L066"], "critical",
                               message=f"could not run: {type(exc).__name__}: {exc}"))
        return
    from ._common import summarize, verdict
    from .depth import to_jsonable
    payload = {"checks": [], "summary": summarize(res), "verdict": verdict(res)}
    for r in res:
        d = r.to_dict()
        d["details"] = getattr(r, "details", {})
        payload["checks"].append(d)
    print(json.dumps(to_jsonable(payload), indent=2))
    sys.exit(1 if any(r.status == "error" for r in res) else 2 if any(r.status == "fail" for r in res) else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
