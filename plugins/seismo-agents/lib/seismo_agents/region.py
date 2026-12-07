"""Region config: load, validate, summarise, and assign tectonic units (DESIGN.md section 5).

Region facts (bounds, projection, networks, catalogs, models, units, rules) live in
regions/<region>.yaml only. This module reads them; it holds no region constants.

    python -m seismo_agents.region validate <config>
    python -m seismo_agents.region show <config>
    python -m seismo_agents.region units <config> <catalog_csv> <out_csv> [--lat-col C --lon-col C --depth-col C]

validate exit codes: 0 every check passed (warnings allowed), 2 a check failed, 1 a check could not run.
"""
from __future__ import annotations

import argparse
import copy
import datetime as _dt
import functools
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from . import site as _site
from ._common import CheckResult, emit, exit_code_for, now_iso, sha256, summarize, verdict
from .site import SiteConfigError, need_path  # noqa: F401  (re-exported: region.need_path)

SCHEMA_PATH = Path(__file__).with_name("region.schema.json")
UNIT_TYPES = ("oceanic_plate", "ridge_axis", "transform", "slab", "continental_crust", "forearc",
              "plateau", "volcanic_arc", "other")
REQUIRED_GATE_ACTIONS = ("merge", "delete", "publish", "doi", "contact", "overwrite")
PATH_KEYS = {"path", "runs_root", "approval_dir", "station_source", "registry", "project_ledger",
             "index", "papers_index", "config", "kb_index", "crust1_path"}
PATH_LIST_KEYS = {"source_files", "evidence"}
DEFAULT_PRIORITY = {"line": 10, "slab_model": 20, "file": 30, "polygon": 30, "default": 99}
NOT_SIGNED = "not signed off: agents must not use this config for production runs"
_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
KM_PER_DEG = 111.195


# ------------------------------------------------------------------------------------ loading
def is_placeholder(value: Any) -> bool:
    """'TO DECIDE', 'TO CHECK', 'TO FILL', 'TO PRODUCE', 'TBD' mark a value a person must still choose."""
    return isinstance(value, str) and value.strip().upper().startswith(
        ("TO DECIDE", "TO CHECK", "TO FILL", "TO PRODUCE", "TO CONFIRM", "TBD"))


def _jsonable(obj: Any) -> Any:
    """YAML dates become ISO strings so the JSON schema sees strings."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (_dt.datetime, _dt.date)):
        return obj.isoformat()
    return obj


def _expand_env(obj: Any, missing: set[str], site: "_site.Site | None" = None) -> Any:
    """${VAR} and ${VAR:-default} from the environment, then the site file, then the built-ins
    (site.py). A variable set nowhere (or empty) stays as written and is listed in `missing`: loading
    never fails on it, using the path does (need_path raises SiteConfigError)."""
    site = site or _site.load()
    if isinstance(obj, dict):
        return {k: _expand_env(v, missing, site) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env(v, missing, site) for v in obj]
    if isinstance(obj, str) and "${" in obj:
        def repl(m: re.Match) -> str:
            name, default = m.group(1), m.group(2)
            got = site.get(name)
            if got:
                return got
            if default is not None:
                return default
            missing.add(name)        # set nowhere, or empty: an empty root must not become a path at /
            return m.group(0)
        return _ENV_RE.sub(repl, obj)
    return obj


def _path_like(key: str, value: str) -> bool:
    if not isinstance(value, str) or not value.strip() or is_placeholder(value) or "://" in value:
        return False
    if "${" in value:
        return False
    if key == "station_source":
        return "/" in value or value.endswith((".csv", ".xml", ".txt", ".json"))
    return True


def _resolve_paths(obj: Any, base: Path, key: str = "") -> Any:
    if isinstance(obj, dict):
        return {k: _resolve_paths(v, base, k) for k, v in obj.items()}
    if isinstance(obj, list):
        if key in PATH_LIST_KEYS:
            return [_resolve_one(v, base, key) for v in obj]
        return [_resolve_paths(v, base, key) for v in obj]
    if key in PATH_KEYS:
        return _resolve_one(obj, base, key)
    return obj


def _resolve_one(value: Any, base: Path, key: str) -> Any:
    if not _path_like(key, value):
        return value
    p = Path(os.path.expanduser(value))
    if not p.is_absolute():
        p = (base / p).resolve()
    return str(p)


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a region YAML; expand ${VAR} and ${VAR:-default} (environment, then the site config,
    then built-ins; see site.py); resolve relative paths against the config's folder. The result
    carries `_meta` (config path, sha256, unresolved variables, the site file read)."""
    path = Path(path).expanduser().resolve()
    with open(path) as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: the top level must be a mapping")
    site = _site.load()
    missing: set[str] = set()
    cfg = _expand_env(_jsonable(raw), missing, site)
    cfg = _resolve_paths(cfg, path.parent)
    cfg["_meta"] = {"config_path": str(path), "config_dir": str(path.parent), "sha256": sha256(path),
                    "unresolved_env": sorted(missing), "site_config": str(site.path),
                    "site_config_exists": site.exists, "loaded_at": now_iso()}
    return cfg


def _as_config(config: str | Path | dict) -> dict[str, Any]:
    return config if isinstance(config, dict) else load_config(config)


def strip_meta(cfg: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in cfg.items() if k != "_meta"}


@functools.lru_cache(maxsize=1)
def load_schema() -> dict[str, Any]:
    with open(SCHEMA_PATH) as f:
        return json.load(f)


def schema_errors(cfg: dict[str, Any]) -> list[str]:
    """JSON-schema (2020-12) errors of a config, as 'location: message' strings."""
    import jsonschema
    validator = jsonschema.Draft202012Validator(load_schema())
    errs = sorted(validator.iter_errors(strip_meta(cfg)), key=lambda e: list(e.path))
    return [f"{'/'.join(str(p) for p in e.path) or '<root>'}: {e.message}" for e in errs]


# ------------------------------------------------------------------------------ geometry tools
def _lon_center(cfg: dict[str, Any]) -> float:
    b = cfg.get("bounds") or {}
    try:
        return 0.5 * (float(b["lon_min"]) + float(b["lon_max"]))
    except (KeyError, TypeError, ValueError):
        return 0.0


def norm_lon(lon: Any, center: float) -> np.ndarray:
    """Longitudes wrapped into [center - 180, center + 180)."""
    lon = np.asarray(lon, dtype=float)
    return ((lon - center + 180.0) % 360.0) - 180.0 + center


def points_in_polygon(lon: np.ndarray, lat: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Even-odd rule, vectorised over points. ring: (n, 2) lon, lat."""
    inside = np.zeros(lon.shape, dtype=bool)
    if len(ring) < 3:
        return inside
    xj, yj = ring[-1, 0], ring[-1, 1]
    for xi, yi in ring[:, :2]:
        crosses = (yi > lat) != (yj > lat)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (xj - xi) * (lat - yi) / (yj - yi) + xi
        inside ^= crosses & (lon < xint)
        xj, yj = xi, yi
    return inside


def dist_to_lines_km(lon: np.ndarray, lat: np.ndarray, lines: list[np.ndarray], max_km: float,
                     chunk: int = 20000) -> np.ndarray:
    """Distance (km) from points to the nearest polyline, in a local equirectangular frame per
    segment (accurate to about 1 % for buffers of tens of km). inf beyond max_km + bbox margin."""
    d = np.full(lon.shape, np.inf)
    for line in lines:
        line = np.asarray(line, dtype=float)[:, :2]
        if len(line) == 1:
            line = np.vstack([line, line])
        dlat = max_km / KM_PER_DEG + 1e-6
        coslat = max(math.cos(math.radians(min(89.0, float(np.max(np.abs(line[:, 1]))) + dlat))), 1e-3)
        dlon = max_km / (KM_PER_DEG * coslat) + 1e-6
        sel = ((lon >= line[:, 0].min() - dlon) & (lon <= line[:, 0].max() + dlon)
               & (lat >= line[:, 1].min() - dlat) & (lat <= line[:, 1].max() + dlat))
        idx = np.flatnonzero(sel)
        if idx.size == 0:
            continue
        a, b = line[:-1], line[1:]
        kx = KM_PER_DEG * np.cos(np.radians(0.5 * (a[:, 1] + b[:, 1])))
        for s in range(0, idx.size, chunk):
            ii = idx[s:s + chunk]
            px, py = lon[ii][:, None], lat[ii][:, None]
            ax, ay = (a[:, 0] - px) * kx, (a[:, 1] - py) * KM_PER_DEG
            bx, by = (b[:, 0] - px) * kx, (b[:, 1] - py) * KM_PER_DEG
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(l2 > 0, -(ax * dx + ay * dy) / l2, 0.0)
            t = np.clip(t, 0.0, 1.0)
            cx, cy = ax + t * dx, ay + t * dy
            d[ii] = np.minimum(d[ii], np.sqrt(cx * cx + cy * cy).min(axis=1))
    return d


def _match(props: dict[str, Any], flt: dict[str, Any] | None) -> bool:
    if not flt:
        return True
    for k, want in flt.items():
        have = props.get(k)
        if isinstance(want, list):
            if have not in want:
                return False
        elif have != want:
            return False
    return True


def _read_geojson(path: str, flt: dict[str, Any] | None):
    with open(path) as f:
        gj = json.load(f)
    feats = gj.get("features", [gj] if gj.get("type") == "Feature" else [])
    polys, lines = [], []
    for ft in feats:
        if not _match(ft.get("properties") or {}, flt):
            continue
        g = ft.get("geometry") or {}
        t, c = g.get("type"), g.get("coordinates")
        if t == "Polygon":
            polys.append([np.asarray(r, float) for r in c])
        elif t == "MultiPolygon":
            polys.extend([[np.asarray(r, float) for r in p] for p in c])
        elif t == "LineString":
            lines.append(np.asarray(c, float))
        elif t == "MultiLineString":
            lines.extend(np.asarray(l, float) for l in c)
        elif t == "Point":
            lines.append(np.asarray([c], float))
    return polys, lines


def _read_xy(path: str, latlon: bool):
    segs, cur = [], []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith(">"):
                if cur:
                    segs.append(cur)
                    cur = []
                continue
            v = [float(x) for x in re.split(r"[,\s]+", s)[:2]]
            cur.append([v[1], v[0]] if latlon else v)
    if cur:
        segs.append(cur)
    polys, lines = [], []
    for seg in segs:
        arr = np.asarray(seg, float)
        if len(arr) >= 4 and np.allclose(arr[0], arr[-1]):
            polys.append([arr])
        else:
            lines.append(arr)
    return polys, lines


@dataclass
class Unit:
    id: str
    type: str
    kind: str
    priority: int
    order: int
    polygons: list = field(default_factory=list)   # list of [outer, hole, ...]
    lines: list = field(default_factory=list)
    buffer_km: float = 0.0
    above_km: float = 3.0
    min_slab_depth_km: float = 0.0
    is_default: bool = False
    cfg: dict = field(default_factory=dict)


def compile_units(cfg: dict[str, Any]) -> list[Unit]:
    """Tectonic units with their geometries read, sorted in assignment order (priority, then list
    order). Default priorities: line buffers 10, slab_model 20, polygons and files 30, default 99."""
    center = _lon_center(cfg)
    units = []
    for i, u in enumerate(cfg.get("tectonic_units") or []):
        g = u.get("geometry") or {}
        kind = g.get("kind", "default")
        is_default = bool(u.get("default")) or kind == "default"
        unit = Unit(id=u["id"], type=u["type"], kind=kind, priority=0, order=i, is_default=is_default,
                    buffer_km=float(g.get("buffer_km", 0.0) or 0.0), above_km=float(g.get("above_km", 3.0)),
                    min_slab_depth_km=float(g.get("min_slab_depth_km", 0.0)), cfg=u)
        if kind == "polygon":
            unit.polygons = [[np.asarray(g["coordinates"], float)]]
        elif kind == "line":
            unit.lines = [np.asarray(g["coordinates"], float)]
        elif kind == "file":
            path = need_path(g.get("path"), f"tectonic_units[{u['id']}].geometry.path")
            if not Path(path).exists():
                raise FileNotFoundError(f"unit {u['id']}: geometry file missing: {path}")
            fmt = g.get("format") or ("geojson" if str(path).endswith((".geojson", ".json")) else "xy_lonlat")
            if fmt == "geojson":
                unit.polygons, unit.lines = _read_geojson(path, g.get("feature_filter"))
            else:
                unit.polygons, unit.lines = _read_xy(path, latlon=(fmt == "xy_latlon"))
            if not unit.polygons and not unit.lines:
                raise ValueError(f"unit {u['id']}: no feature of {path} matches {g.get('feature_filter')}")
        if unit.lines and unit.buffer_km <= 0 and kind in ("line", "file"):
            raise ValueError(f"unit {u['id']}: line geometry needs buffer_km > 0")
        unit.polygons = [[np.c_[norm_lon(r[:, 0], center), r[:, 1]] for r in p] for p in unit.polygons]
        unit.lines = [np.c_[norm_lon(l[:, 0], center), l[:, 1]] for l in unit.lines]
        if "priority" in u:
            unit.priority = int(u["priority"])
        elif is_default:
            unit.priority = DEFAULT_PRIORITY["default"]
        elif kind == "file" and not unit.polygons:
            unit.priority = DEFAULT_PRIORITY["line"]
        else:
            unit.priority = DEFAULT_PRIORITY.get(kind, 30)
        units.append(unit)
    return sorted(units, key=lambda x: (x.priority, x.order))


# ------------------------------------------------------------------------------ grids and slab
def _coord_name(ds, candidates):
    for c in candidates:
        if c in ds.coords or c in ds.dims:
            return c
    raise KeyError(f"none of {candidates} in {list(ds.coords)}")


def sample_grid(grid: dict[str, Any], lat: Any, lon: Any) -> np.ndarray:
    """Bilinear sample of a 2-D NetCDF grid (region config grid reference) at points; NaN outside."""
    import xarray as xr
    lat = np.asarray(lat, float).ravel()
    lon = np.asarray(lon, float).ravel()
    out = np.full(lat.shape, np.nan)
    ok = np.isfinite(lat) & np.isfinite(lon)
    if not ok.any():
        return out
    with xr.open_dataset(grid["path"]) as ds:
        var = grid.get("variable") or next(iter(ds.data_vars))
        latn = grid.get("lat_name") or _coord_name(ds, ("lat", "latitude", "y"))
        lonn = grid.get("lon_name") or _coord_name(ds, ("lon", "longitude", "x"))
        da = ds[var]
        glon = ds[lonn].values
        qlon = lon[ok] % 360.0 if np.nanmax(glon) > 180.0 else norm_lon(lon[ok], 0.0)
        qlat = lat[ok]
        m = 0.5
        latv = ds[latn].values
        lat_sl = slice(qlat.min() - m, qlat.max() + m) if latv[0] < latv[-1] else slice(qlat.max() + m, qlat.min() - m)
        lon_sl = slice(qlon.min() - m, qlon.max() + m) if glon[0] < glon[-1] else slice(qlon.max() + m, qlon.min() - m)
        sub = da.sel({latn: lat_sl, lonn: lon_sl}).load()
        vals = sub.interp({latn: xr.DataArray(qlat, dims="pts"), lonn: xr.DataArray(qlon, dims="pts")})
        out[ok] = np.asarray(vals.values, float)
    return out


def surface_elevation_km(cfg: dict[str, Any], lat: Any, lon: Any) -> np.ndarray | None:
    """Solid-surface elevation (km, positive up) from surfaces.topography, or None if unavailable."""
    topo = (cfg.get("surfaces") or {}).get("topography") or {}
    if not topo.get("path"):
        return None
    if not Path(need_path(topo["path"], "surfaces.topography.path")).exists():
        return None
    z = sample_grid(topo, lat, lon)
    units = (topo.get("units") or "m").lower()
    if units in ("m", "meter", "meters", "metre", "metres"):
        z = z / 1000.0
    if (topo.get("positive") or "up") == "down":
        z = -z
    return z


@functools.lru_cache(maxsize=4)
def _slab_interpolator(path: str, fmt: str, depth_positive: str, variable: str | None):
    from scipy.interpolate import RegularGridInterpolator
    if fmt == "netcdf":
        import xarray as xr
        with xr.open_dataset(path) as ds:
            var = variable or next(iter(ds.data_vars))
            latn = _coord_name(ds, ("lat", "latitude", "y"))
            lonn = _coord_name(ds, ("lon", "longitude", "x"))
            da = ds[var].transpose(latn, lonn)
            lats, lons, z = ds[latn].values.astype(float), ds[lonn].values.astype(float), da.values.astype(float)
    else:
        arr = pd.read_csv(path, sep=None, engine="python", header=None, names=["lon", "lat", "z"],
                          na_values=["NaN", "nan"])
        lons, lats = np.unique(arr["lon"].values), np.unique(arr["lat"].values)
        z = np.full((lats.size, lons.size), np.nan)
        z[np.searchsorted(lats, arr["lat"].values), np.searchsorted(lons, arr["lon"].values)] = arr["z"].values
    if depth_positive == "up":
        z = -z
    if lats[0] > lats[-1]:
        lats, z = lats[::-1], z[::-1]
    if lons[0] > lons[-1]:
        lons, z = lons[::-1], z[:, ::-1]
    return RegularGridInterpolator((lats, lons), z, bounds_error=False, fill_value=np.nan), float(lons.max())


def slab_top_depth(cfg: dict[str, Any], lat: Any, lon: Any) -> np.ndarray | None:
    """Slab-top depth (km below sea level, positive down) from slab_model, NaN outside it; None if
    the config has no readable slab model."""
    sm = cfg.get("slab_model") or {}
    path = sm.get("path")
    if not path:
        return None
    if not Path(need_path(path, "slab_model.path")).exists():
        return None
    fmt = sm.get("format") or ("netcdf" if str(path).endswith((".nc", ".grd")) else "xyz")
    interp, lon_max = _slab_interpolator(str(path), fmt, sm.get("depth_positive", "up"), sm.get("variable"))
    lat = np.asarray(lat, float).ravel()
    lon = np.asarray(lon, float).ravel()
    qlon = lon % 360.0 if lon_max > 180.0 else norm_lon(lon, 0.0)
    return interp(np.c_[lat, qlon])


# ------------------------------------------------------------------------------ unit assignment
def assign_units(cfg: dict[str, Any], lat: Any, lon: Any, depth: Any = None,
                 units: list[Unit] | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Tectonic unit id and type for each point. Units are tried in assignment order; the first
    whose geometry holds the point wins. slab_model units need depths (skipped without them).
    Points no unit holds get the default unit, else 'unassigned'."""
    units = compile_units(cfg) if units is None else units
    lat = np.asarray(lat, float).ravel()
    lon = norm_lon(np.asarray(lon, float).ravel(), _lon_center(cfg))
    dep = None if depth is None else np.asarray(depth, float).ravel()
    n = lat.size
    ids = np.full(n, "unassigned", dtype=object)
    done = np.zeros(n, dtype=bool)
    valid = np.isfinite(lat) & np.isfinite(lon)
    skipped: list[str] = []
    slab = None
    default = next((u for u in units if u.is_default), None)
    for u in units:
        if u.is_default:
            continue
        cand = np.flatnonzero(valid & ~done)
        if cand.size == 0:
            break
        if u.kind == "slab_model":
            if dep is None:
                skipped.append(f"{u.id} (no depths)")
                continue
            if slab is None:
                slab = slab_top_depth(cfg, lat, lon)
                if slab is None:
                    skipped.append(f"{u.id} (slab model missing)")
                    slab = np.full(n, np.nan)
            st = slab[cand]
            with np.errstate(invalid="ignore"):
                hit = np.isfinite(st) & (st >= u.min_slab_depth_km) & (dep[cand] >= st - u.above_km)
        else:
            x, y = lon[cand], lat[cand]
            hit = np.zeros(cand.size, dtype=bool)
            for rings in u.polygons:
                inside = points_in_polygon(x, y, rings[0])
                for hole in rings[1:]:
                    inside &= ~points_in_polygon(x, y, hole)
                hit |= inside
            if u.lines and u.buffer_km > 0:
                hit |= dist_to_lines_km(x, y, u.lines, u.buffer_km) <= u.buffer_km
            if u.polygons and u.buffer_km > 0:
                rings = [r for p in u.polygons for r in p]
                hit |= dist_to_lines_km(x, y, rings, u.buffer_km) <= u.buffer_km
        ids[cand[hit]] = u.id
        done[cand[hit]] = True
    n_default = 0
    if default is not None:
        rest = valid & ~done
        ids[rest] = default.id
        n_default = int(rest.sum())
    type_of = {u.id: u.type for u in units}
    types = np.array([type_of.get(i, "unassigned") for i in ids], dtype=object)
    counts = pd.Series(ids).value_counts().to_dict()
    info = {"n": int(n), "counts": {str(k): int(v) for k, v in counts.items()},
            "n_unassigned": int((ids == "unassigned").sum()), "n_no_position": int((~valid).sum()),
            "n_default": n_default, "default_unit": default.id if default else None, "skipped_units": skipped,
            "order": [u.id for u in units]}
    return ids, types, info


# ------------------------------------------------------------------------------ validation
def _walk_paths(obj: Any, loc: str = "") -> list[tuple[str, str]]:
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            here = f"{loc}/{k}" if loc else k
            if k in PATH_KEYS and isinstance(v, str) and _path_like(k, v):
                out.append((here, v))
            elif k in PATH_LIST_KEYS and isinstance(v, list):
                out.extend((f"{here}/{i}", p) for i, p in enumerate(v) if isinstance(p, str) and _path_like(k, p))
            else:
                out.extend(_walk_paths(v, here))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(_walk_paths(v, f"{loc}/{i}"))
    return out


def _check(fn, check_id: str, lessons: list[str], severity: str = "major") -> CheckResult:
    try:
        return fn()
    except Exception as e:  # a check that cannot run reports error, never pass (A4)
        return CheckResult(check_id, "error", lessons, severity, message=f"could not run: {type(e).__name__}: {e}")


def _merged_overrides(cfg: dict[str, Any], unit: dict[str, Any]) -> dict[str, Any]:
    base = copy.deepcopy(((cfg.get("priors") or {}).get("overrides") or {}).get(unit["type"], {}))
    for k, v in (unit.get("prior_overrides") or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = {**base[k], **v}
        else:
            base[k] = v
    return base


def unit_overrides(cfg: dict[str, Any], unit: dict[str, Any]) -> dict[str, Any]:
    """Prior overrides for a unit: priors.overrides[<type>] updated by the unit's prior_overrides."""
    return _merged_overrides(cfg, unit)


def validate_config(config: str | Path | dict) -> list[CheckResult]:
    """Schema validation, then semantic checks as CheckResults (see the module docstring)."""
    cfg = _as_config(config)
    res: list[CheckResult] = []

    errs = schema_errors(cfg)
    res.append(CheckResult("REGION_SCHEMA", "fail" if errs else "pass", ["L085"], "critical",
                           value=len(errs), threshold="0 schema errors",
                           message="; ".join(errs[:20]) if errs else "config matches region.schema.json"))

    so = cfg.get("signed_off")
    if isinstance(so, dict) and all(str(so.get(k, "")).strip() for k in ("by", "date", "scope")):
        res.append(CheckResult("REGION_SIGNED_OFF", "pass", [], "critical", value=so,
                               message=f"signed off by {so['by']} on {so['date']} for {so['scope']}"))
    else:
        res.append(CheckResult("REGION_SIGNED_OFF", "fail", [], "critical", value=None,
                               threshold="signed_off {by, date, scope}", message=NOT_SIGNED))

    def bounds():
        b = cfg["bounds"]
        la0, la1, lo0, lo1 = (float(b[k]) for k in ("lat_min", "lat_max", "lon_min", "lon_max"))
        bad = []
        if not (-90 <= la0 < la1 <= 90):
            bad.append(f"latitudes {la0}..{la1}")
        if not (-180 <= lo0 < lo1 <= 360) or lo1 - lo0 > 360:
            bad.append(f"longitudes {lo0}..{lo1}")
        if la1 - la0 > 60 or lo1 - lo0 > 120:
            bad.append("box larger than 60 x 120 degrees")
        msg = []
        if b.get("polygon"):
            poly = np.asarray(b["polygon"], float)
            out = ((poly[:, 1] < la0 - 1e-9) | (poly[:, 1] > la1 + 1e-9) | (poly[:, 0] < lo0 - 1e-9) | (poly[:, 0] > lo1 + 1e-9)).sum()
            if out:
                msg.append(f"{int(out)} polygon vertices outside the box")
        status = "fail" if bad else ("warn" if msg else "pass")
        return CheckResult("REGION_BOUNDS", status, [], "critical", value=[la0, la1, lo0, lo1],
                           message="; ".join(bad + msg) or "bounds are sane")
    res.append(_check(bounds, "REGION_BOUNDS", [], "critical"))

    def projection():
        p, b = cfg["projection"], cfg["bounds"]
        la0, la1, lo0, lo1 = (float(b[k]) for k in ("lat_min", "lat_max", "lon_min", "lon_max"))
        mlat = max(2.0, 0.5 * (la1 - la0))
        mlon = max(2.0, 0.5 * (lo1 - lo0))
        t = p["type"]
        notes, status = [], "pass"
        if t == "latlon":
            return CheckResult("REGION_PROJECTION", "pass", [], "major", value=t, message="geographic coordinates")
        if t == "other":
            ok = bool(p.get("proj"))
            return CheckResult("REGION_PROJECTION", "pass" if ok else "fail", [], "major", value=p.get("proj"),
                               message="PROJ string given" if ok else "projection type other needs a proj string")
        if t == "utm":
            if not p.get("utm_zone"):
                return CheckResult("REGION_PROJECTION", "fail", [], "major", message="utm needs utm_zone")
            zone = int(re.match(r"\d+", str(p["utm_zone"])).group())
            cm = -183 + 6 * zone
            off = abs(norm_lon(cm, 0.5 * (lo0 + lo1)) - 0.5 * (lo0 + lo1))
            st = "pass" if off <= 6 else "warn"
            return CheckResult("REGION_PROJECTION", st, [], "major", value=cm,
                               message=f"UTM zone {zone} central meridian {cm} is {off:.1f} deg from the box centre")
        for k in ("lat0", "lon0"):
            if p.get(k) is None:
                return CheckResult("REGION_PROJECTION", "fail", [], "major", message=f"{t} needs {k}")
        lat0, lon0 = float(p["lat0"]), float(norm_lon(p["lon0"], 0.5 * (lo0 + lo1)))
        dlat = max(la0 - lat0, lat0 - la1, 0.0)
        dlon = max(lo0 - lon0, lon0 - lo1, 0.0)
        if dlat == 0 and dlon == 0:
            notes.append("origin inside the bounds")
        elif dlat <= mlat and dlon <= mlon:
            notes.append(f"origin {dlat:.1f} deg lat / {dlon:.1f} deg lon outside the bounds (near)")
        elif dlat <= 2 * mlat and dlon <= 2 * mlon:
            status = "warn"
            notes.append(f"origin {dlat:.1f} deg lat / {dlon:.1f} deg lon outside the bounds")
        else:
            status = "fail"
            notes.append(f"origin far from the bounds ({dlat:.1f} deg lat, {dlon:.1f} deg lon)")
        if t == "lcc":
            sps = [p.get("sp1"), p.get("sp2")]
            if any(s is None for s in sps):
                return CheckResult("REGION_PROJECTION", "fail", [], "major", message="lcc needs sp1 and sp2")
            far = [s for s in sps if not (la0 - mlat <= float(s) <= la1 + mlat)]
            if far:
                status = "warn" if status == "pass" else status
                notes.append(f"standard parallels {far} far from the latitude range")
            else:
                notes.append("standard parallels within the latitude range (+- margin)")
        return CheckResult("REGION_PROJECTION", status, [], "major", value={"lat0": lat0, "lon0": lon0},
                           threshold=f"within {mlat:.1f} deg lat / {mlon:.1f} deg lon of the bounds", message="; ".join(notes))
    res.append(_check(projection, "REGION_PROJECTION", []))

    def time_window():
        tw = cfg["time_window"]
        t0, t1 = pd.Timestamp(tw["start"]), pd.Timestamp(tw["end"])
        ok = t0 < t1
        return CheckResult("REGION_TIME_WINDOW", "pass" if ok else "fail", [], "major", value=[str(t0), str(t1)],
                           message="start before end" if ok else "time_window start is not before end")
    res.append(_check(time_window, "REGION_TIME_WINDOW", []))

    def env():
        meta = cfg.get("_meta") or {}
        miss = meta.get("unresolved_env") or []
        signed = isinstance(so, dict) and all(str(so.get(k, "")).strip() for k in ("by", "date", "scope"))
        where = meta.get("site_config") or str(_site.site_path())
        return CheckResult("REGION_ENV", ("fail" if signed else "warn") if miss else "pass", [], "minor", value=miss,
                           message=(f"variables set neither in the environment nor in the site config {where}: "
                                    f"{', '.join(miss)}; paths that use them cannot be opened. Fix: seismo site init, "
                                    f"then seismo site check {meta.get('config_path') or '<region.yaml>'}"
                                    if miss else "no unresolved variables"))
    res.append(_check(env, "REGION_ENV", [], "minor"))

    def site_cfg():
        meta = cfg.get("_meta") or {}
        s = _site.load()
        notes, bad = [], []
        text = Path(meta["config_path"]).read_text() if meta.get("config_path") else ""
        used = _site.variables_used(text)
        if not used and not s.exists:   # a self-contained region (relative paths only) needs no site config
            return CheckResult("REGION_SITE", "pass", [], "minor", value=str(s.path),
                               message="the region uses no site variable; no site config needed")
        if not s.exists:
            notes.append(f"no site config at {s.path} (seismo site init)")
        else:
            top = _site.inside_git_tree(s.path)
            if top is not None:
                notes.append(f"the site config {s.path} sits inside the git work tree {top}; keep it out of git")
        for name in used:
            try:
                v = s.get(name)
            except SiteConfigError as e:
                bad.append(str(e))
                continue
            if isinstance(v, str) and v.startswith(_site.PLACEHOLDER_PREFIX):
                bad.append(f"{name} still holds the template value {v} ({s.source(name)})")
        st = "fail" if bad else ("warn" if notes else "pass")
        return CheckResult("REGION_SITE", st, [], "minor", value=str(s.path),
                           message="; ".join(bad + notes) or f"site config {s.path}")
    res.append(_check(site_cfg, "REGION_SITE", [], "minor"))

    def files():
        refs = _walk_paths(strip_meta(cfg))
        missing = [f"{loc}: {p}" for loc, p in refs if not Path(p).exists()]
        unres = [f"{loc}: {p}" for loc, p in _walk_unresolved(strip_meta(cfg))]
        allm = missing + unres
        return CheckResult("REGION_FILES", "warn" if allm else "pass", [], "minor", value=len(allm),
                           threshold="every referenced file exists on this site",
                           message=(f"{len(allm)} of {len(refs) + len(unres)} referenced paths missing on this site (configs are per site)"
                                    if allm else f"all {len(refs)} referenced paths exist"),
                           evidence=allm)
    res.append(_check(files, "REGION_FILES", [], "minor"))

    def datum():
        unk = [c["id"] for c in cfg.get("catalogs") or [] if c.get("depth_datum") == "unknown"]
        return CheckResult("REGION_CATALOG_DATUM", "warn" if unk else "pass", ["L009", "L011"], "major", value=unk,
                           message=(f"depth datum unknown for {', '.join(unk)}: carry both readings (below sea level, below the surface) (L011)"
                                    if unk else "every catalog states its depth datum"))
    res.append(_check(datum, "REGION_CATALOG_DATUM", ["L009", "L011"]))

    def licence():
        cats = cfg.get("catalogs") or []
        none = [c["id"] for c in cats if not str(c.get("licence") or "").strip()]
        unsure = [c["id"] for c in cats if c["id"] not in none and (is_placeholder(c.get("licence"))
                  or str(c.get("licence")).strip().lower() in ("unknown", "not stated"))]
        st = "fail" if none else ("warn" if unsure else "pass")
        msg = []
        if none:
            msg.append(f"no licence for {', '.join(none)}")
        if unsure:
            msg.append(f"licence to check for {', '.join(unsure)}")
        return CheckResult("REGION_CATALOG_LICENCE", st, ["L012"], "major", value={"missing": none, "to_check": unsure},
                           message="; ".join(msg) or "every catalog states its licence")
    res.append(_check(licence, "REGION_CATALOG_LICENCE", ["L012"]))

    def roles():
        prim = [c["id"] for c in cfg.get("catalogs") or [] if c.get("role") == "primary"]
        st = "pass" if len(prim) == 1 else "warn"
        return CheckResult("REGION_CATALOG_ROLES", st, [], "minor", value=prim,
                           message=("one primary catalog" if st == "pass" else f"{len(prim)} primary catalogs (expected 1)"))
    res.append(_check(roles, "REGION_CATALOG_ROLES", [], "minor"))

    def velocity():
        v = cfg["velocity"]
        msg, st = [], "pass"
        for k in ("start_model", "final_model"):
            m = v.get(k) or {}
            mid = str(m.get("id") or "").strip()
            if not mid:
                st = "fail"
                msg.append(f"{k} not named")
            elif is_placeholder(mid) or m.get("status") == "TO DECIDE":
                st = "fail"
                msg.append(f"{k} is TO DECIDE (gated: the PI chooses it)")
            else:
                msg.append(f"{k}: {mid}")
        vm = v.get("variable_map") or {}
        if "Vp" not in vm:
            st = "warn" if st == "pass" else st
            msg.append("variable_map has no Vp entry (Vp assumed)")
        sense = v.get("resolution_sense", "higher_is_better")
        if sense == "higher_is_better" and v.get("resolution_threshold") is None:
            st = "warn" if st == "pass" else st
            msg.append("no resolution_threshold")
        return CheckResult("REGION_VELOCITY_MODELS", st, ["L046", "L066"], "major",
                           value={"start": (v.get("start_model") or {}).get("id"), "final": (v.get("final_model") or {}).get("id")},
                           message="; ".join(msg))
    res.append(_check(velocity, "REGION_VELOCITY_MODELS", ["L046", "L066"]))

    def coverage():
        units = compile_units(cfg)
        dflt = [u.id for u in units if u.is_default]
        if dflt:
            return CheckResult("REGION_UNIT_COVERAGE", "pass", ["L046"], "major", value=0.0,
                               message=f"default unit {dflt[0]} covers points no other unit holds")
        b = cfg["bounds"]
        la = np.linspace(float(b["lat_min"]), float(b["lat_max"]), 41)
        lo = np.linspace(float(b["lon_min"]), float(b["lon_max"]), 41)
        LA, LO = np.meshgrid(la, lo, indexing="ij")
        ids, _, info = assign_units(cfg, LA.ravel(), LO.ravel(), units=units)
        frac = info["n_unassigned"] / ids.size
        return CheckResult("REGION_UNIT_COVERAGE", "fail" if frac > 0 else "pass", ["L046"], "major", value=round(frac, 4),
                           threshold="0 (or a default unit)", unit="fraction of a 41 x 41 grid",
                           message=(f"{frac:.1%} of the bounds is in no unit and there is no default unit" if frac
                                    else "units cover the bounds"))
    res.append(_check(coverage, "REGION_UNIT_COVERAGE", ["L046"]))

    def unit_priors():
        from . import priors as P
        bad, used = [], {}
        for u in cfg.get("tectonic_units") or []:
            ov = _merged_overrides(cfg, u)
            if u["type"] == "slab":
                ov.setdefault("slab_top_km", 30.0)
            try:
                df = P.reference_profile(u["type"], age_myr=u.get("age_myr"), water_depth_km=None,
                                         crust_thickness_km=u.get("crust_thickness_km"), overrides=ov)
                used[u["id"]] = df.attrs.get("prior_id")
                want = u.get("prior_id")
                if want and want != df.attrs.get("prior_id"):
                    bad.append(f"{u['id']}: prior_id {want} != registry {df.attrs.get('prior_id')}")
            except Exception as e:
                bad.append(f"{u['id']} ({u['type']}): {e}")
        return CheckResult("REGION_UNIT_PRIORS", "fail" if bad else "pass", ["L046"], "major", value=used,
                           message="; ".join(bad) if bad else "every unit has a prior in the registry")
    res.append(_check(unit_priors, "REGION_UNIT_PRIORS", ["L046"]))

    def tools():
        bad, warn = [], []
        for t in cfg.get("tools") or []:
            p, h = t.get("path"), t.get("sha256")
            if t.get("byo") and not h:
                bad.append(f"{t['name']}: bring-your-own tool without sha256")
            if not str(t.get("licence") or "").strip():
                bad.append(f"{t['name']}: no licence")
            if not t.get("version"):
                warn.append(f"{t['name']}: no version")
            if t.get("status") == "superseded":
                warn.append(f"{t['name']}: build superseded ({t.get('superseded_by') or 'no successor named'}); "
                            "do not use it for new runs")
            if h and h in (t.get("superseded_sha256") or []):
                warn.append(f"{t['name']}: sha256 {h[:12]} is a build a decision retired; point the entry at the "
                            "current build")
            if isinstance(p, str) and "${" in p:
                warn.append(f"{t['name']}: path {p} uses a site variable set nowhere; sha256 not checked")
            if h and p and Path(p).is_file():
                got = sha256(p)
                if got != h:
                    bad.append(f"{t['name']}: sha256 mismatch ({got[:12]} != {h[:12]})")
        st = "fail" if bad else ("warn" if warn else "pass")
        return CheckResult("REGION_TOOLS", st, ["L118"], "major", value=len(cfg.get("tools") or []),
                           message="; ".join(bad + warn) or "tools have licence, version and (byo) sha256; hashes match")
    res.append(_check(tools, "REGION_TOOLS", ["L118"]))

    def gates():
        g = cfg["gates"]
        miss = [a for a in REQUIRED_GATE_ACTIONS if a not in (g.get("actions") or [])]
        msgs = [f"gated actions missing: {', '.join(miss)}"] if miss else []
        hooks_dir = _site.get("SEISMO_APPROVALS_DIR") or os.path.join(os.path.expanduser("~"), ".seismo-agents",
                                                                     "approvals")
        ad = g.get("approval_dir")
        if isinstance(ad, str) and "${" not in ad and os.path.abspath(os.path.expanduser(ad)) != os.path.abspath(
                os.path.expanduser(hooks_dir)):
            msgs.append(f"gates.approval_dir {ad} differs from the directory the hooks guard ({hooks_dir}, "
                        "SEISMO_APPROVALS_DIR); approvals written there are not seen by the hooks")
        return CheckResult("REGION_GATES", "warn" if msgs else "pass", ["L114", "L120"], "major", value=g.get("actions"),
                           message=("; ".join(msgs) if msgs
                                    else f"approval directory {ad}; all outward actions gated"))
    res.append(_check(gates, "REGION_GATES", ["L114", "L120"]))

    def rules():
        bad = []
        for r in cfg.get("local_rules") or []:
            for k in ("reason", "decision_id"):
                if not str(r.get(k) or "").strip() or is_placeholder(r.get(k)):
                    bad.append(f"{r.get('id', '?')}: no {k}")
        n = len(cfg.get("local_rules") or [])
        return CheckResult("REGION_LOCAL_RULES", "fail" if bad else "pass", [], "major", value=n,
                           message="; ".join(bad) if bad else f"{n} local rules, each with a reason and a decision id")
    res.append(_check(rules, "REGION_LOCAL_RULES", []))
    return res


def _walk_unresolved(obj: Any, loc: str = "") -> list[tuple[str, str]]:
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            here = f"{loc}/{k}" if loc else k
            if k in PATH_KEYS | PATH_LIST_KEYS and isinstance(v, str) and "${" in v:
                out.append((here, v))
            else:
                out.extend(_walk_unresolved(v, here))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(_walk_unresolved(v, f"{loc}/{i}"))
    return out


def checks_payload(cfg: dict[str, Any], results: list[CheckResult]) -> dict[str, Any]:
    return {"schema": "seismo-agents/checks/1", "config": (cfg.get("_meta") or {}).get("config_path"),
            "region_id": cfg.get("region_id"), "generated_at": now_iso(),
            "checks": [r.to_dict() for r in results], "summary": summarize(results), "verdict": verdict(results)}


# ------------------------------------------------------------------------------ show
def show(config: str | Path | dict) -> dict[str, Any]:
    cfg = _as_config(config)
    vel = cfg.get("velocity") or {}
    return {
        "region_id": cfg.get("region_id"), "name": cfg.get("name"), "status": cfg.get("status"),
        "config": (cfg.get("_meta") or {}).get("config_path"), "config_sha256": (cfg.get("_meta") or {}).get("sha256"),
        "signed_off": cfg.get("signed_off"), "bounds": cfg.get("bounds"), "projection": cfg.get("projection"),
        "time_window": cfg.get("time_window"), "runs_root": cfg.get("runs_root"),
        "networks": [n.get("code") for n in (cfg.get("networks") or {}).get("codes") or []],
        "waveforms": (cfg.get("waveforms") or {}).get("provider"),
        "catalogs": [{k: c.get(k) for k in ("id", "role", "depth_datum", "licence", "path", "url", "doi")}
                     for c in cfg.get("catalogs") or []],
        "velocity": {"start_model": {k: (vel.get("start_model") or {}).get(k) for k in ("id", "path", "status")},
                     "final_model": {k: (vel.get("final_model") or {}).get(k) for k in ("id", "path", "status")},
                     "resolution": {k: vel.get(k) for k in ("resolution_sense", "resolution_threshold", "unresolved_value")},
                     "published_models": [m.get("id") for m in vel.get("published_models") or []]},
        "tectonic_units": [{"id": u["id"], "type": u["type"], "geometry": (u.get("geometry") or {}).get("kind"),
                            "default": bool(u.get("default")), "age_myr": u.get("age_myr"), "prior_id": u.get("prior_id")}
                           for u in cfg.get("tectonic_units") or []],
        "surfaces": {k: (v or {}).get("path") for k, v in (cfg.get("surfaces") or {}).items() if isinstance(v, dict)},
        "slab_model": (cfg.get("slab_model") or {}).get("path"),
        "plate_boundaries": (cfg.get("plate_boundaries") or {}).get("path"),
        "age_grid": (cfg.get("age_grid") or {}).get("path"),
        "tools": [{k: t.get(k) for k in ("name", "version", "byo", "licence")} for t in cfg.get("tools") or []],
        "gates": cfg.get("gates"),
        "local_rules": [{"id": r.get("id"), "decision_id": r.get("decision_id")} for r in cfg.get("local_rules") or []],
        "unresolved_env": (cfg.get("_meta") or {}).get("unresolved_env"),
    }


# ------------------------------------------------------------------------------ units command
def _pick(cols: list[str], want: str | None, cands: tuple[str, ...]) -> str | None:
    if want:
        return want if want in cols else None
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c in low:
            return low[c]
    return None


def units_command(config: str | Path | dict, catalog_csv: str | Path, out_csv: str | Path,
                  lat_col: str | None = None, lon_col: str | None = None, depth_col: str | None = None) -> dict[str, Any]:
    cfg = _as_config(config)
    df = pd.read_csv(catalog_csv, low_memory=False)
    cols = list(df.columns)
    la = _pick(cols, lat_col, ("lat", "latitude", "latitude (deg)", "ev_lat"))
    lo = _pick(cols, lon_col, ("lon", "longitude", "longitude (deg)", "ev_lon"))
    if la is None or lo is None:
        raise KeyError(f"latitude/longitude columns not found in {catalog_csv} (columns: {cols[:20]})")
    dc = _pick(cols, depth_col, ("depth_km", "depth", "depth (km)"))
    depth = pd.to_numeric(df[dc], errors="coerce").values if dc else None
    ids, types, info = assign_units(cfg, pd.to_numeric(df[la], errors="coerce").values,
                                    pd.to_numeric(df[lo], errors="coerce").values, depth)
    df["unit"] = ids
    df["unit_type"] = types
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    status = "warn" if info["n_unassigned"] else "pass"
    return {"command": "units", "status": status, "config": (cfg.get("_meta") or {}).get("config_path"),
            "catalog": str(catalog_csv), "out": str(out_csv), "columns": {"lat": la, "lon": lo, "depth": dc},
            **info, "generated_at": now_iso(),
            "message": (f"{info['n_unassigned']} events unassigned ({info['n_no_position']} without a position)"
                        if info["n_unassigned"] else f"all {info['n']} events assigned")}


# ------------------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m seismo_agents.region", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("validate", help="schema and semantic checks")
    p.add_argument("config")
    p = sub.add_parser("show", help="readable summary (JSON)")
    p.add_argument("config")
    p = sub.add_parser("units", help="assign tectonic units to a catalog")
    p.add_argument("config")
    p.add_argument("catalog_csv")
    p.add_argument("out_csv")
    p.add_argument("--lat-col")
    p.add_argument("--lon-col")
    p.add_argument("--depth-col")
    a = ap.parse_args(argv)
    try:
        cfg = load_config(a.config)
    except Exception as e:
        emit(CheckResult("REGION_LOAD", "error", [], "critical", message=f"cannot load {a.config}: {type(e).__name__}: {e}"))
        return
    if a.cmd == "validate":
        results = validate_config(cfg)
        emit(checks_payload(cfg, results), exit_code_for(results))
    elif a.cmd == "show":
        emit(show(cfg), 0)
    else:
        try:
            emit(units_command(cfg, a.catalog_csv, a.out_csv, a.lat_col, a.lon_col, a.depth_col), 0)
        except Exception as e:
            emit(CheckResult("REGION_UNITS", "error", ["L046"], "major", message=f"{type(e).__name__}: {e}"))


if __name__ == "__main__":
    main()
