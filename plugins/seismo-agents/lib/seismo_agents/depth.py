"""Depth integrity and reliability checks on a canonical catalog (lessons L021, L022, L036, L038, L100).

Commands
  above-surface     events above the solid surface (bilinear sampling of the surface grid)
  station-trend     Spearman rho of a depth residual against nearest-station distance, by unit and tier
  no-clamp          raw locator depth against catalog depth after the documented frame transform
  model-controlled  events whose nearest station is farther than k times the focal depth
  bimodal-offset    paired depth offsets: 1- vs 2-component Gaussian mixture, medians by distance and tier

Depths follow the canonical table (docs/DESIGN.md 3.4): depth_km positive down; depth_datum says
whether it is measured below sea level (`sea_level`) or below the local surface (`surface`). An
`unknown` datum is read both ways (rule B7). Surface grids are elevations, positive up.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as _st

from ._common import EXIT_ERROR, EXIT_FAIL, EXIT_OK, CheckResult

LAT_NAMES = ("latitude", "lat", "y")
LON_NAMES = ("longitude", "lon", "x")
SURFACE_VAR_NAMES = ("elevation", "z", "topo", "topography", "bathymetry", "surface_elevation", "elev",
                     "height", "Band1")


# ----------------------------------------------------------------------------------------------
# shared helpers (also used by model.py and battery.py)
# ----------------------------------------------------------------------------------------------
def read_table(path: str | Path) -> pd.DataFrame:
    """CSV or Parquet table."""
    p = Path(path)
    if p.suffix.lower() in (".parquet", ".pq"):
        return pd.read_parquet(p)
    return pd.read_csv(p)


def _find_name(names, candidates) -> str | None:
    low = {str(n).lower(): n for n in names}
    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]
    return None


def attach_details(res: CheckResult, details: dict) -> CheckResult:
    """Keep the full numbers next to the result (not written to checks.json)."""
    res.details = details  # type: ignore[attr-defined]
    return res


def load_grid2d(path: str | Path, var: str | None = None, units: str = "auto",
                positive: str = "up", bbox: tuple[float, float, float, float] | None = None,
                margin: float = 0.5) -> dict[str, Any]:
    """Read a 2-D grid (NetCDF, or GMT netCDF .grd/.nc) on latitude/longitude axes.

    bbox = (lat_min, lat_max, lon_min, lon_max) reads only that window plus `margin` degrees (for
    large global grids). Returns dict(lat, lon (ascending 1-D), values (lat x lon, km, positive up
    unless the caller reads another quantity), var, units_in, note)."""
    import xarray as xr

    ds = xr.open_dataset(path)
    names = list(ds.variables)
    if var is None:
        var = _find_name(ds.data_vars, SURFACE_VAR_NAMES)
        if var is None:
            cands = [v for v in ds.data_vars if ds[v].ndim == 2]
            if len(cands) != 1:
                raise ValueError(f"cannot pick the grid variable in {path}: give --var (candidates {cands})")
            var = cands[0]
    if var not in ds.variables:
        raise ValueError(f"variable {var!r} not in {path} (has {names})")
    da = ds[var].squeeze(drop=True)
    if da.ndim != 2:
        raise ValueError(f"variable {var!r} must be 2-D, has dims {da.dims}")
    lat_n = _find_name(da.dims, LAT_NAMES) or _find_name(da.coords, LAT_NAMES)
    lon_n = _find_name(da.dims, LON_NAMES) or _find_name(da.coords, LON_NAMES)
    if lat_n is None or lon_n is None:
        raise ValueError(f"cannot find latitude/longitude axes in {path} (dims {da.dims})")
    da = da.transpose(lat_n, lon_n)
    if bbox is not None and all(np.isfinite(bbox)):
        la0, la1, lo0, lo1 = bbox
        glat, glon = np.asarray(da[lat_n].values, float), np.asarray(da[lon_n].values, float)
        lo_q = _wrap_lon(np.array([lo0, lo1]), glon)
        ilat = np.nonzero((glat >= la0 - margin) & (glat <= la1 + margin))[0]
        if lo_q[0] <= lo_q[1]:
            ilon = np.nonzero((glon >= lo_q[0] - margin) & (glon <= lo_q[1] + margin))[0]
        else:  # window crosses the grid's longitude seam: keep everything
            ilon = np.arange(glon.size)
        if ilat.size >= 2 and ilon.size >= 2:
            da = da.isel({lat_n: slice(ilat.min(), ilat.max() + 1), lon_n: slice(ilon.min(), ilon.max() + 1)})
    lat = np.asarray(da[lat_n].values, float)
    lon = np.asarray(da[lon_n].values, float)
    vals = np.asarray(da.values, float)
    if lat[0] > lat[-1]:
        lat, vals = lat[::-1], vals[::-1, :]
    if lon[0] > lon[-1]:
        lon, vals = lon[::-1], vals[:, ::-1]
    note = ""
    units_in = str(da.attrs.get("units", "")).strip().lower()
    u = units.lower()
    if u == "auto":
        if units_in in ("m", "meter", "meters", "metre", "metres"):
            u = "m"
        elif units_in in ("km", "kilometer", "kilometers", "kilometre", "kilometres"):
            u = "km"
        elif units_in in ("", "none", "1", "unknown"):
            u = "m" if np.nanmax(np.abs(vals)) > 50 else "km"
            note = f"grid units not stated; read as {u} from the value range"
        else:
            u = units_in
    scale = {"m": 1e-3, "km": 1.0}.get(u)
    if scale is None:
        raise ValueError(f"unsupported grid units {u!r}; use --units m or km")
    if positive == "down":
        vals = -vals
    ds.close()
    return dict(lat=lat, lon=lon, values=vals * scale, var=var, units_in=units_in or u, note=note)


def _wrap_lon(lon_q: np.ndarray, lon_axis: np.ndarray) -> np.ndarray:
    lon_q = np.asarray(lon_q, float).copy()
    if lon_axis.max() > 180.0:
        lon_q = np.where(lon_q < 0, lon_q + 360.0, lon_q)
    elif lon_axis.min() < 0.0:
        lon_q = np.where(lon_q > 180.0, lon_q - 360.0, lon_q)
    return lon_q


def sample_bilinear(grid: dict, lat, lon) -> np.ndarray:
    """Bilinear interpolation of grid['values'] at points; NaN outside the grid.

    Never nearest-node: on a coarse grid a nearest-node lookup put 1,079 events above the surface."""
    from scipy.interpolate import RegularGridInterpolator

    f = RegularGridInterpolator((grid["lat"], grid["lon"]), grid["values"], method="linear",
                                bounds_error=False, fill_value=np.nan)
    lat = np.asarray(lat, float)
    lon = _wrap_lon(lon, grid["lon"])
    return f(np.column_stack([lat, lon]))


def sample_nearest(grid: dict, lat, lon) -> np.ndarray:
    """Nearest-node lookup, for categorical grids only (labels)."""
    lat = np.asarray(lat, float)
    lon = _wrap_lon(lon, grid["lon"])
    i = np.clip(np.searchsorted(grid["lat"], lat), 1, len(grid["lat"]) - 1)
    i = np.where(np.abs(grid["lat"][i - 1] - lat) <= np.abs(grid["lat"][i] - lat), i - 1, i)
    j = np.clip(np.searchsorted(grid["lon"], lon), 1, len(grid["lon"]) - 1)
    j = np.where(np.abs(grid["lon"][j - 1] - lon) <= np.abs(grid["lon"][j] - lon), j - 1, j)
    out = grid["values"][i, j]
    outside = (lat < grid["lat"][0]) | (lat > grid["lat"][-1]) | (lon < grid["lon"][0]) | (lon > grid["lon"][-1])
    if out.dtype.kind == "f":
        out = np.where(outside, np.nan, out)
    return out


def datum_of(cat: pd.DataFrame, override: str | None = None) -> np.ndarray:
    """Per-row datum: sea_level, surface or unknown."""
    if override:
        return np.full(len(cat), override)
    if "depth_datum" not in cat.columns:
        return np.full(len(cat), "unknown")
    d = cat["depth_datum"].astype(str).str.strip().str.lower().to_numpy()
    return np.where(np.isin(d, ["sea_level", "surface"]), d, "unknown")


def surface_elevation(cat: pd.DataFrame, surface: dict | None = None, column: str | None = None) -> np.ndarray:
    """Surface elevation (km, positive up) at each event: bilinear from a grid, or from a column."""
    if surface is not None:
        return sample_bilinear(surface, cat["lat"].to_numpy(float), cat["lon"].to_numpy(float))
    if column and column in cat.columns:
        return cat[column].to_numpy(float)
    return np.full(len(cat), np.nan)


def catalog_bbox(cat: pd.DataFrame | None) -> tuple[float, float, float, float] | None:
    """(lat_min, lat_max, lon_min, lon_max) of a catalog, or None."""
    if cat is None or not {"lat", "lon"} <= set(cat.columns) or not len(cat):
        return None
    la, lo = cat["lat"].astype(float), cat["lon"].astype(float)
    return (float(la.min()), float(la.max()), float(lo.min()), float(lo.max()))


def _units(cat: pd.DataFrame) -> pd.Series:
    if "unit" in cat.columns:
        return cat["unit"].astype(str).fillna("none")
    return pd.Series(["all"] * len(cat), index=cat.index)


def _require(cat: pd.DataFrame, cols) -> list[str]:
    return [c for c in cols if c not in cat.columns]


# ----------------------------------------------------------------------------------------------
# above-surface
# ----------------------------------------------------------------------------------------------
def above_surface(cat: pd.DataFrame, surface: dict | None = None, *, surface_col: str | None = None,
                  tol_km: float = 0.1, datum: str | None = None, domain_top: float | None = None,
                  domain_top_col: str = "depth_km", domain_top_tol: float = 1e-3,
                  out: str | Path | None = None) -> CheckResult:
    """Events above the solid surface by more than tol_km (critical; L022)."""
    cid, les = "DEPTH_ABOVE_SURFACE", ["L022"]
    miss = _require(cat, ["event_id", "lat", "lon", "depth_km"])
    if miss:
        return CheckResult(cid, "error", les, "critical", message=f"catalog lacks columns {miss}")
    dat = datum_of(cat, datum)
    z = cat["depth_km"].to_numpy(float)
    s = surface_elevation(cat, surface, surface_col)
    need_s = dat != "surface"
    if need_s.any() and surface is None and not (surface_col and surface_col in cat.columns):
        return CheckResult(cid, "error", les, "critical",
                           message="depths are not all below the surface datum, so a surface grid "
                                   "(or a surface elevation column) is needed")
    h_sl = -z - s           # height above the surface if depth_km is below sea level
    h_sf = -z               # height above the surface if depth_km is below the surface
    height = np.where(dat == "surface", h_sf, np.where(dat == "sea_level", h_sl, np.fmax(h_sl, h_sf)))
    outside = need_s & ~np.isfinite(s)
    above_sl = np.isfinite(h_sl) & (h_sl > tol_km)
    above_sf = h_sf > tol_km
    definite = np.where(dat == "surface", above_sf,
                        np.where(dat == "sea_level", above_sl, above_sl & above_sf))
    ambiguous = (dat == "unknown") & (above_sl ^ above_sf)
    n_checked = int((~outside).sum())
    if n_checked == 0:
        return CheckResult(cid, "error", les, "critical",
                           message="no event lies inside the surface grid; nothing could be checked")
    units = _units(cat)
    per_unit = {}
    for u in sorted(units.unique()):
        m = (units == u).to_numpy() & ~outside
        n, k = int(m.sum()), int((definite & m).sum())
        per_unit[u] = dict(n=n, n_above=k, share=(k / n if n else None),
                           median_height_above_km=(float(np.median(height[definite & m])) if k else None),
                           n_ambiguous_datum=int((ambiguous & m).sum()))
    n_above, n_amb = int(definite.sum()), int(ambiguous.sum())
    top = {}
    if domain_top is not None:
        col = domain_top_col if domain_top_col in cat.columns else "depth_km"
        at_top = np.abs(cat[col].to_numpy(float) - domain_top) <= domain_top_tol
        top = dict(domain_top_km=domain_top, column=col, n_at_top=int(at_top.sum()),
                   share_at_top=float(at_top.mean()))
    evidence = []
    if out:
        flagged = cat.loc[definite | ambiguous, [c for c in ("event_id", "lat", "lon", "depth_km", "unit")
                                                  if c in cat.columns]].copy()
        flagged["depth_datum"] = dat[definite | ambiguous]
        flagged["surface_elev_km"] = s[definite | ambiguous]
        flagged["height_above_surface_km"] = height[definite | ambiguous]
        flagged["reading"] = np.where(definite[definite | ambiguous], "above", "above_in_one_datum_reading")
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        flagged.to_csv(out, index=False)
        evidence.append(str(out))
    med = float(np.median(height[definite])) if n_above else None
    parts = []
    if n_above:
        parts.append(f"{n_above} of {n_checked} events ({n_above / n_checked:.1%}) lie above the solid "
                     f"surface by more than {tol_km:g} km (median {med:.2f} km). This is a computation "
                     "error: trace the datum, the surface sampling and the frame transform; do not move "
                     "the events.")
    if n_amb:
        parts.append(f"{n_amb} events with an unknown depth datum are above the surface in one reading "
                     "only; document the datum.")
    if top.get("n_at_top"):
        parts.append(f"{top['n_at_top']} events ({top['share_at_top']:.1%}) sit exactly at the search-domain "
                     f"top ({domain_top:g} km): the locator wanted them higher.")
    if int(outside.sum()):
        parts.append(f"{int(outside.sum())} events lie outside the surface grid and were not checked.")
    if n_above:
        status = "fail"
    elif n_amb or top.get("n_at_top"):
        status = "warn"
    else:
        status = "pass"
        parts.insert(0, f"No event lies above the surface by more than {tol_km:g} km ({n_checked} checked).")
    res = CheckResult(cid, status, les, "critical", value=n_above,
                      threshold=f"height above surface <= {tol_km:g} km for every event", unit="events",
                      message=" ".join(parts), evidence=evidence)
    return attach_details(res, dict(n_checked=n_checked, n_outside_grid=int(outside.sum()),
                                    n_above=n_above, share_above=n_above / n_checked,
                                    median_height_above_km=med, n_ambiguous_datum=n_amb,
                                    per_unit=per_unit, domain_top=top,
                                    above_ids=cat.loc[definite, "event_id"].astype(str).head(50).tolist()))


# ----------------------------------------------------------------------------------------------
# station-trend
# ----------------------------------------------------------------------------------------------
def depth_residual(cat: pd.DataFrame, reference_col: str | None = None,
                   reference: pd.DataFrame | None = None, key: str = "event_id",
                   ref_depth_col: str = "depth_km") -> tuple[pd.Series, str]:
    """depth_km, or depth_km minus a reference (a column, or a joined independent catalog)."""
    if reference is not None:
        ref = reference[[key, ref_depth_col]].drop_duplicates(key).rename(columns={ref_depth_col: "_ref"})
        ref[key] = ref[key].astype(str)
        j = cat.assign(**{key: cat[key].astype(str)}).merge(ref, on=key, how="left")
        return pd.Series(j["depth_km"].to_numpy(float) - j["_ref"].to_numpy(float), index=cat.index), \
            f"depth_km - reference.{ref_depth_col}"
    if reference_col:
        return cat["depth_km"].astype(float) - cat[reference_col].astype(float), f"depth_km - {reference_col}"
    return cat["depth_km"].astype(float), "depth_km"


def station_trend(cat: pd.DataFrame, *, reference_col: str | None = None,
                  reference: pd.DataFrame | None = None, key: str = "event_id",
                  ref_depth_col: str = "depth_km", rho_max: float = 0.3, p_max: float = 0.01,
                  n_min: int = 30, out: str | Path | None = None) -> CheckResult:
    """Spearman rho between a depth residual and dist_min_km, per unit and per tier (L038)."""
    cid, les = "DEPTH_STATION_TREND", ["L038"]
    miss = _require(cat, ["depth_km", "dist_min_km"] + ([reference_col] if reference_col else []))
    if miss:
        return CheckResult(cid, "error", les, "major", message=f"catalog lacks columns {miss}")
    resid, label = depth_residual(cat, reference_col, reference, key, ref_depth_col)
    d = pd.DataFrame({"r": resid.to_numpy(float), "x": cat["dist_min_km"].to_numpy(float),
                      "unit": _units(cat).to_numpy(),
                      "tier": cat["tier"].astype(str).to_numpy() if "tier" in cat.columns else "all"})
    d = d[np.isfinite(d.r) & np.isfinite(d.x)]
    relative = reference is not None or reference_col is not None
    has_units = d.unit.nunique() > 1
    has_tier = "tier" in cat.columns
    groups: list[tuple[str, pd.DataFrame]] = []
    if relative or not has_units:          # raw depths are compared only within one unit
        groups.append(("all", d))
        if has_tier:
            groups += [(f"tier={t}", g) for t, g in d.groupby("tier")]
    if has_units:
        for u, g in d.groupby("unit"):
            groups.append((f"unit={u}", g))
            if has_tier:
                groups += [(f"unit={u}|tier={t}", gg) for t, gg in g.groupby("tier")]
    seen, rows = set(), []
    for name, g in groups:
        if name in seen:
            continue
        seen.add(name)
        n = len(g)
        if n >= 3 and g.x.nunique() > 1 and g.r.nunique() > 1:
            rho, p = _st.spearmanr(g.x, g.r)
            rho, p = float(rho), float(p)
        else:
            rho, p = np.nan, np.nan
        rows.append(dict(group=name, n=n, rho=rho, p=p,
                         significant=bool(n >= n_min and np.isfinite(rho) and abs(rho) > rho_max and p < p_max)))
    tab = pd.DataFrame(rows)
    eligible = tab[(tab.n >= n_min) & np.isfinite(tab.rho)]
    evidence = []
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        tab.to_csv(out, index=False)
        evidence.append(str(out))
    thr = f"|spearman rho| <= {rho_max:g} or p >= {p_max:g} (n >= {n_min})"
    if eligible.empty:
        return attach_details(CheckResult(cid, "error", les, "major", threshold=thr,
                                          message=f"no group has {n_min} or more events with a residual "
                                                  "and dist_min_km; the trend cannot be tested",
                                          evidence=evidence), dict(groups=rows, residual=label))
    worst = eligible.loc[eligible.rho.abs().idxmax()]
    sig = tab[tab.significant]
    if len(sig):
        w = sig.loc[sig.rho.abs().idxmax()]
        msg = (f"{label} changes with nearest-station distance in {len(sig)} group(s); strongest "
               f"{w.group}: rho = {w.rho:.2f}, p = {w.p:.1e}, n = {int(w.n)}. Depths depend on station "
               "geometry; stratify by distance and do not interpret the trend as structure.")
        status, val = "fail", round(float(w.rho), 4)
    else:
        msg = (f"No group shows a significant trend of {label} with nearest-station distance "
               f"(largest |rho| = {abs(worst.rho):.2f} in {worst.group}).")
        status, val = "pass", round(float(worst.rho), 4)
    res = CheckResult(cid, status, les, "major", value=val, threshold=thr, unit="", message=msg,
                      evidence=evidence)
    return attach_details(res, dict(groups=rows, residual=label))


# ----------------------------------------------------------------------------------------------
# no-clamp
# ----------------------------------------------------------------------------------------------
_FALSY = {"", "0", "false", "no", "none", "null", "off", "n", "f"}


def manifest_clamp_flags(manifest: dict | None) -> list[str]:
    """Keys mentioning 'clamp' with a truthy value anywhere in the manifest params (or top level)."""
    hits: list[str] = []

    def walk(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                p = f"{path}.{k}" if path else str(k)
                if "clamp" in str(k).lower() and not isinstance(v, (dict, list)) \
                        and str(v).strip().lower() not in _FALSY:
                    hits.append(f"{p}={v}")
                walk(v, p)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]")

    if manifest:
        walk({k: v for k, v in manifest.items() if k not in ("inputs", "outputs", "tools")}, "")
    return hits


def no_clamp(cat: pd.DataFrame, *, transform: str = "none", transform_col: str | None = None,
             col_scale: float = 1.0, tol_km: float = 1e-3, manifest: dict | None = None,
             out: str | Path | None = None) -> CheckResult:
    """raw_depth_km after the documented transform must equal depth_km (critical; L021, L127).

    transform: 'none', 'add' (depth = raw + scale*col) or 'subtract' (depth = raw - scale*col)."""
    cid, les = "DEPTH_NO_CLAMP", ["L021", "L127"]
    flags = manifest_clamp_flags(manifest)
    if "raw_depth_km" not in cat.columns or "depth_km" not in cat.columns:
        if flags:
            return CheckResult(cid, "fail", les, "critical", value=None,
                               message=f"The run manifest says depths were clamped ({'; '.join(flags)}). "
                                       "Clamping hides a computation error; find the cause and recompute.")
        return CheckResult(cid, "error", les, "critical",
                           message="catalog lacks raw_depth_km (or depth_km); raw and catalog depths "
                                   "cannot be compared")
    raw = cat["raw_depth_km"].to_numpy(float)
    if transform == "none":
        expected = raw.copy()
        tdesc = "depth_km = raw_depth_km"
    elif transform in ("add", "subtract"):
        if not transform_col or transform_col not in cat.columns:
            return CheckResult(cid, "error", les, "critical",
                               message=f"transform {transform!r} needs a column; {transform_col!r} missing")
        sign = 1.0 if transform == "add" else -1.0
        expected = raw + sign * col_scale * cat[transform_col].to_numpy(float)
        tdesc = f"depth_km = raw_depth_km {'+' if sign > 0 else '-'} {col_scale:g} * {transform_col}"
    else:
        return CheckResult(cid, "error", les, "critical", message=f"unknown transform {transform!r}")
    dep = cat["depth_km"].to_numpy(float)
    both_nan = np.isnan(dep) & np.isnan(expected)
    diff = dep - expected
    bad = ~both_nan & ~(np.abs(diff) <= tol_km)
    n_bad = int(bad.sum())
    pile = {}
    if n_bad:
        vc = pd.Series(dep[bad]).round(3).value_counts(dropna=False)
        pile = dict(value_km=(None if pd.isna(vc.index[0]) else float(vc.index[0])), n=int(vc.iloc[0]))
    evidence = []
    if out and n_bad:
        t = cat.loc[bad, [c for c in ("event_id", "raw_depth_km", "depth_km") if c in cat.columns]].copy()
        t["expected_depth_km"] = expected[bad]
        t["difference_km"] = diff[bad]
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(out, index=False)
        evidence.append(str(out))
    parts = []
    if n_bad:
        parts.append(f"{n_bad} of {len(cat)} events differ from the raw locator depth after the documented "
                     f"transform ({tdesc}).")
        if pile and pile["n"] > 1:
            parts.append(f"{pile['n']} of them share depth_km = {pile['value_km']} km: a clamp signature.")
        parts.append("Do not edit depths; find the step that changed them and recompute.")
    if flags:
        parts.append(f"The run manifest says depths were clamped ({'; '.join(flags)}).")
    status = "fail" if (n_bad or flags) else "pass"
    if status == "pass":
        parts.append(f"All {len(cat)} catalog depths equal the raw locator depths after the documented "
                     f"transform ({tdesc}).")
    res = CheckResult(cid, status, les, "critical", value=n_bad,
                      threshold=f"|depth_km - transformed raw| <= {tol_km:g} km for every event; no clamp "
                                "in the manifest", unit="events", message=" ".join(parts), evidence=evidence)
    return attach_details(res, dict(n_differ=n_bad, pile=pile, manifest_flags=flags, transform=tdesc,
                                    differ_ids=cat.loc[bad, "event_id"].astype(str).head(50).tolist()
                                    if "event_id" in cat.columns else []))


# ----------------------------------------------------------------------------------------------
# model-controlled
# ----------------------------------------------------------------------------------------------
def model_controlled(cat: pd.DataFrame, surface: dict | None = None, *, surface_col: str | None = None,
                     k: float = 1.5, datum: str | None = None, share_warn: float = 0.20,
                     interpret_ids: set[str] | None = None, out: str | Path | None = None) -> CheckResult:
    """Flag events with dist_min_km > k * focal depth below the surface (L036, rule B5)."""
    cid, les = "DEPTH_MODEL_CONTROLLED", ["L036"]
    miss = _require(cat, ["event_id", "depth_km", "dist_min_km"])
    if miss:
        return CheckResult(cid, "error", les, "major", message=f"catalog lacks columns {miss}")
    dat = datum_of(cat, datum)
    z = cat["depth_km"].to_numpy(float)
    if surface is not None and _require(cat, ["lat", "lon"]):
        return CheckResult(cid, "error", les, "major", message="catalog lacks lat/lon to sample the surface")
    s = surface_elevation(cat, surface, surface_col)
    if (dat != "surface").any() and not np.isfinite(s).any():
        return CheckResult(cid, "error", les, "major",
                           message="depths below sea level need the surface elevation (grid or column) to "
                                   "get the focal depth below the surface")
    d_sl = z + s                     # depth below the surface when depth_km is below sea level
    d_sf = z
    dmin = cat["dist_min_km"].to_numpy(float)
    f_sl = np.isfinite(d_sl) & ((d_sl <= 0) | (dmin > k * d_sl))
    f_sf = (d_sf <= 0) | (dmin > k * d_sf)
    flag = np.where(dat == "surface", f_sf, np.where(dat == "sea_level", f_sl, f_sl | f_sf))
    usable = np.isfinite(dmin) & np.where(dat == "surface", np.isfinite(d_sf), np.isfinite(d_sl))
    flag = flag & usable
    dbs = np.where(dat == "surface", d_sf, d_sl)
    units = _units(cat)
    per_unit = {}
    for u in sorted(units.unique()):
        m = (units == u).to_numpy() & usable
        n = int(m.sum())
        per_unit[u] = dict(n=n, n_flagged=int((flag & m).sum()), share=(float((flag & m).sum() / n) if n else None))
    n_use = int(usable.sum())
    if n_use == 0:
        return CheckResult(cid, "error", les, "major", message="no event has both dist_min_km and a focal depth")
    n_flag = int(flag.sum())
    share = n_flag / n_use
    evidence = []
    if out:
        t = cat.loc[flag, [c for c in ("event_id", "lat", "lon", "depth_km", "dist_min_km", "unit", "tier")
                           if c in cat.columns]].copy()
        t["depth_below_surface_km"] = dbs[flag]
        t["ratio_dist_to_depth"] = dmin[flag] / np.where(dbs[flag] > 0, dbs[flag], np.nan)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(out, index=False)
        evidence.append(str(out))
    flagged_ids = set(cat.loc[flag, "event_id"].astype(str))
    bad_interp = sorted(flagged_ids & {str(i) for i in interpret_ids}) if interpret_ids else []
    worst_unit = max((v["share"] or 0.0 for v in per_unit.values()), default=0.0)
    if bad_interp:
        status, sev = "fail", "critical"
        msg = (f"{len(bad_interp)} events in the interpretation set have no station within {k:g} focal "
               "depths; their depths are model-controlled and must not be interpreted.")
    elif worst_unit > share_warn:
        status, sev = "warn", "major"
        msg = (f"{n_flag} of {n_use} events ({share:.1%}) have no station within {k:g} focal depths; the "
               f"highest unit share is {worst_unit:.1%}. Label them model-controlled and do not interpret "
               "their depths.")
    else:
        status, sev = "pass", "major"
        msg = f"{n_flag} of {n_use} events ({share:.1%}) are model-controlled; no unit exceeds {share_warn:.0%}."
    res = CheckResult(cid, status, les, sev, value=round(share, 4),
                      threshold=f"share per unit <= {share_warn:.0%}; no flagged event in the "
                                "interpretation set", unit="fraction", message=msg, evidence=evidence)
    return attach_details(res, dict(n_used=n_use, n_flagged=n_flag, per_unit=per_unit, k=k,
                                    interpret_flagged=bad_interp[:100],
                                    flagged_ids=sorted(flagged_ids)[:100]))


# ----------------------------------------------------------------------------------------------
# bimodal-offset
# ----------------------------------------------------------------------------------------------
def _norm_logpdf(x, mu, var):
    return -0.5 * (np.log(2 * np.pi * var) + (x - mu) ** 2 / var)


def gmm1(x: np.ndarray) -> dict:
    mu, var = float(np.mean(x)), float(np.var(x))
    var = max(var, 1e-12)
    ll = float(_norm_logpdf(x, mu, var).sum())
    return dict(k=1, mu=[mu], sd=[var ** 0.5], w=[1.0], loglik=ll, bic=-2 * ll + 2 * np.log(len(x)))


def gmm2(x: np.ndarray, max_iter: int = 1000, tol: float = 1e-9) -> dict:
    """Two-component 1-D Gaussian mixture by EM, several deterministic starts, best likelihood."""
    n = len(x)
    sd0 = float(np.std(x))
    floor = max((1e-3 * sd0) ** 2, 1e-6)
    starts = []
    for qa, qb in ((25, 75), (10, 90), (5, 50), (50, 95), (33, 67)):
        starts.append((np.percentile(x, qa), np.percentile(x, qb)))
    best = None
    for m1, m2 in starts:
        mu = np.array([m1, m2], float)
        if mu[0] == mu[1]:
            mu[1] += max(sd0, 1e-3)
        var = np.full(2, max(np.var(x) / 2, floor))
        w = np.array([0.5, 0.5])
        ll_old = -np.inf
        for _ in range(max_iter):
            lp = np.stack([np.log(w[k]) + _norm_logpdf(x, mu[k], var[k]) for k in range(2)])
            lmax = lp.max(0)
            lse = lmax + np.log(np.exp(lp - lmax).sum(0))
            ll = float(lse.sum())
            r = np.exp(lp - lse)
            nk = r.sum(1)
            if np.any(nk < 1e-8):
                break
            w = nk / n
            mu = (r * x).sum(1) / nk
            var = np.maximum((r * (x - mu[:, None]) ** 2).sum(1) / nk, floor)
            if abs(ll - ll_old) < tol * max(1.0, abs(ll)):
                break
            ll_old = ll
        if not np.isfinite(ll):
            continue
        if best is None or ll > best["loglik"]:
            o = np.argsort(mu)
            best = dict(k=2, mu=mu[o].tolist(), sd=np.sqrt(var[o]).tolist(), w=w[o].tolist(), loglik=ll,
                        bic=-2 * ll + 5 * np.log(n))
    return best


def _class_labels(edges: list[float]) -> list[str]:
    lab = [f"<={edges[0]:g}"]
    lab += [f"{a:g}-{b:g}" for a, b in zip(edges[:-1], edges[1:])]
    lab.append(f">{edges[-1]:g}")
    return lab


def bimodal_offset(offsets: pd.DataFrame, *, offset_col: str = "offset_km",
                   dist_edges: tuple[float, ...] = (15.0, 30.0), dbic_min: float = 10.0,
                   median_tol_km: float = 3.0, min_class_n: int = 5, min_n: int = 20,
                   out: str | Path | None = None) -> CheckResult:
    """Paired depth offsets (ours minus independent): 1- vs 2-component mixture and class medians (L038, L100)."""
    cid, les = "DEPTH_BIMODAL_OFFSET", ["L038", "L100"]
    if offset_col not in offsets.columns:
        return CheckResult(cid, "error", les, "major", message=f"no column {offset_col!r} in the paired table")
    d = offsets[np.isfinite(offsets[offset_col].astype(float))].copy()
    x = d[offset_col].to_numpy(float)
    if len(x) < min_n:
        return CheckResult(cid, "error", les, "major",
                           message=f"only {len(x)} paired offsets; at least {min_n} are needed to compare mixtures")
    g1, g2 = gmm1(x), gmm2(x)
    dbic = g1["bic"] - g2["bic"] if g2 else -np.inf
    rows = []
    spread_d = spread_t = 0.0
    if "dist_min_km" in d.columns:
        edges = sorted(dist_edges)
        bins = [-np.inf] + edges + [np.inf]
        d["dist_class"] = pd.cut(d["dist_min_km"].astype(float), bins=bins, labels=_class_labels(edges),
                                 right=True)
        med = []
        for c, g in d.groupby("dist_class", observed=True):
            rows.append(dict(stratum="dist_class", value=str(c), n=len(g), median_km=float(g[offset_col].median())))
            if len(g) >= min_class_n:
                med.append(float(g[offset_col].median()))
        spread_d = (max(med) - min(med)) if len(med) > 1 else 0.0
    if "tier" in d.columns:
        med = []
        for t, g in d.groupby(d["tier"].astype(str)):
            rows.append(dict(stratum="tier", value=str(t), n=len(g), median_km=float(g[offset_col].median())))
            if len(g) >= min_class_n:
                med.append(float(g[offset_col].median()))
        spread_t = (max(med) - min(med)) if len(med) > 1 else 0.0
    tab = pd.DataFrame(rows, columns=["stratum", "value", "n", "median_km"])
    evidence = []
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        tab.to_csv(out, index=False)
        evidence.append(str(out))
    spread = max(spread_d, spread_t)
    bimodal = dbic > dbic_min
    if bimodal and spread > median_tol_km:
        status = "fail"
        msg = (f"Depth offsets are bimodal (2-component mixture wins by dBIC = {dbic:.1f}; modes "
               f"{g2['mu'][0]:.1f} and {g2['mu'][1]:.1f} km) and medians differ by {spread:.1f} km between "
               "distance classes or tiers. One uniform offset must not be applied; report offsets by "
               "class.")
    elif bimodal:
        status = "warn"
        msg = (f"Depth offsets are bimodal (dBIC = {dbic:.1f}) but distance-class and tier medians differ by "
               f"only {spread:.1f} km. Do not apply one offset; find what separates the modes.")
    else:
        status = "pass"
        msg = f"One Gaussian describes the depth offsets as well as two (dBIC = {dbic:.1f}); median {np.median(x):.2f} km."
    res = CheckResult(cid, status, les, "major", value=round(float(dbic), 3),
                      threshold=f"not (dBIC(1-2) > {dbic_min:g} and class-median spread > {median_tol_km:g} km)",
                      unit="", message=msg, evidence=evidence)
    return attach_details(res, dict(n=len(x), median_km=float(np.median(x)), gmm1=g1, gmm2=g2, dbic=dbic,
                                    spread_dist_km=spread_d, spread_tier_km=spread_t, strata=rows))


def paired_offsets(cat: pd.DataFrame, reference: pd.DataFrame, key: str = "event_id",
                   ref_key: str | None = None, ref_depth_col: str = "depth_km") -> pd.DataFrame:
    """Join two catalogs on an event key; offset_km = ours minus independent."""
    rk = ref_key or key
    ref = reference[[rk, ref_depth_col] + (["depth_datum"] if "depth_datum" in reference.columns else [])]
    ref = ref.rename(columns={rk: key, ref_depth_col: "ref_depth_km", "depth_datum": "ref_depth_datum"})
    ref = ref.assign(**{key: ref[key].astype(str)}).drop_duplicates(key)
    j = cat.assign(**{key: cat[key].astype(str)}).merge(ref, on=key, how="inner")
    j["offset_km"] = j["depth_km"].astype(float) - j["ref_depth_km"].astype(float)
    return j


# ----------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------
def to_jsonable(o):
    """Recursively turn numpy and pandas values into plain JSON values (NaN and inf become null)."""
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [to_jsonable(v) for v in o.tolist()]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if o is None or isinstance(o, str):
        return o
    if isinstance(o, Path):
        return str(o)
    try:
        if pd.isna(o):
            return None
    except (TypeError, ValueError):
        pass
    return str(o)


def emit_check(res: CheckResult) -> None:
    """Print the result with its details and exit with the documented code."""
    payload = res.to_dict()
    if getattr(res, "details", None) is not None:
        payload["details"] = res.details  # type: ignore[attr-defined]
    print(json.dumps(to_jsonable(payload), indent=2))
    sys.exit(EXIT_ERROR if res.status == "error" else EXIT_FAIL if res.status == "fail" else EXIT_OK)


def _read_ids(path: str | None) -> set[str] | None:
    if not path:
        return None
    p = Path(path)
    if p.suffix.lower() in (".csv", ".parquet"):
        t = read_table(p)
        col = "event_id" if "event_id" in t.columns else t.columns[0]
        return set(t[col].astype(str))
    return {s for s in p.read_text().split() if s}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m seismo_agents.depth", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def surf(p):
        p.add_argument("--surface", help="surface grid (NetCDF / GMT netCDF), elevation positive up")
        p.add_argument("--var", help="grid variable name (default: guessed)")
        p.add_argument("--units", default="auto", choices=["auto", "m", "km"])
        p.add_argument("--positive", default="up", choices=["up", "down"])
        p.add_argument("--surface-col", help="catalog column with surface elevation in km (instead of a grid)")
        p.add_argument("--datum", choices=["sea_level", "surface", "unknown"],
                       help="override the catalog depth_datum column")

    a1 = sub.add_parser("above-surface")
    a1.add_argument("catalog")
    surf(a1)
    a1.add_argument("--tol", type=float, default=0.1, help="km")
    a1.add_argument("--domain-top", type=float, help="search-domain top, km below sea level")
    a1.add_argument("--domain-top-col", default="depth_km")
    a1.add_argument("--out")

    a2 = sub.add_parser("station-trend")
    a2.add_argument("catalog")
    a2.add_argument("--reference-col", help="catalog column to subtract (e.g. isotherm depth)")
    a2.add_argument("--reference", help="independent catalog joined on --key")
    a2.add_argument("--key", default="event_id")
    a2.add_argument("--ref-depth-col", default="depth_km")
    a2.add_argument("--rho", type=float, default=0.3)
    a2.add_argument("--p", type=float, default=0.01)
    a2.add_argument("--n-min", type=int, default=30)
    a2.add_argument("--out")

    a3 = sub.add_parser("no-clamp")
    a3.add_argument("catalog")
    a3.add_argument("--transform", default="none", help="none | add:<col> | subtract:<col>")
    a3.add_argument("--col-scale", type=float, default=1.0, help="multiply the column (e.g. 0.001 for m)")
    a3.add_argument("--tol", type=float, default=1e-3)
    a3.add_argument("--manifest", help="run manifest.json")
    a3.add_argument("--out")

    a4 = sub.add_parser("model-controlled")
    a4.add_argument("catalog")
    surf(a4)
    a4.add_argument("--k", type=float, default=1.5)
    a4.add_argument("--share-warn", type=float, default=0.20)
    a4.add_argument("--interpret-ids", help="file of event ids (text, or CSV with event_id)")
    a4.add_argument("--out")

    a5 = sub.add_parser("bimodal-offset")
    a5.add_argument("table", help="paired table with offset_km, or our catalog with --reference")
    a5.add_argument("--reference", help="independent catalog joined on --key")
    a5.add_argument("--key", default="event_id")
    a5.add_argument("--ref-key")
    a5.add_argument("--ref-depth-col", default="depth_km")
    a5.add_argument("--offset-col", default="offset_km")
    a5.add_argument("--dist-edges", default="15,30")
    a5.add_argument("--dbic", type=float, default=10.0)
    a5.add_argument("--median-tol", type=float, default=3.0)
    a5.add_argument("--out")

    a = ap.parse_args(argv)
    cid = {"above-surface": "DEPTH_ABOVE_SURFACE", "station-trend": "DEPTH_STATION_TREND",
           "no-clamp": "DEPTH_NO_CLAMP", "model-controlled": "DEPTH_MODEL_CONTROLLED",
           "bimodal-offset": "DEPTH_BIMODAL_OFFSET"}[a.cmd]
    try:
        if a.cmd == "bimodal-offset":
            t = read_table(a.table)
            if a.reference:
                t = paired_offsets(t, read_table(a.reference), a.key, a.ref_key, a.ref_depth_col)
                a.offset_col = "offset_km"
            emit_check(bimodal_offset(t, offset_col=a.offset_col,
                                      dist_edges=tuple(float(e) for e in a.dist_edges.split(",")),
                                      dbic_min=a.dbic, median_tol_km=a.median_tol, out=a.out))
        cat = read_table(a.catalog)
        if a.cmd in ("above-surface", "model-controlled"):
            grid = load_grid2d(a.surface, a.var, a.units, a.positive, bbox=catalog_bbox(cat)) if a.surface else None
            if a.cmd == "above-surface":
                res = above_surface(cat, grid, surface_col=a.surface_col, tol_km=a.tol, datum=a.datum,
                                    domain_top=a.domain_top, domain_top_col=a.domain_top_col, out=a.out)
            else:
                res = model_controlled(cat, grid, surface_col=a.surface_col, k=a.k, datum=a.datum,
                                       share_warn=a.share_warn, interpret_ids=_read_ids(a.interpret_ids),
                                       out=a.out)
            if grid is not None and grid.get("note") and getattr(res, "details", None) is not None:
                res.details["grid_note"] = grid["note"]
            emit_check(res)
        if a.cmd == "station-trend":
            ref = read_table(a.reference) if a.reference else None
            emit_check(station_trend(cat, reference_col=a.reference_col, reference=ref, key=a.key,
                                     ref_depth_col=a.ref_depth_col, rho_max=a.rho, p_max=a.p,
                                     n_min=a.n_min, out=a.out))
        if a.cmd == "no-clamp":
            man = json.loads(Path(a.manifest).read_text()) if a.manifest else None
            tr, col = (a.transform.split(":", 1) + [None])[:2] if ":" in a.transform else (a.transform, None)
            emit_check(no_clamp(cat, transform=tr, transform_col=col, col_scale=a.col_scale, tol_km=a.tol,
                                manifest=man, out=a.out))
    except SystemExit:
        raise
    except Exception as exc:
        emit_check(CheckResult(cid, "error", [], "major", message=f"could not run: {type(exc).__name__}: {exc}"))


if __name__ == "__main__":
    main(sys.argv[1:])
