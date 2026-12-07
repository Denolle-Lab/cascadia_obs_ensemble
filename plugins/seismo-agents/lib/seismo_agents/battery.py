"""Check battery: run every applicable check on a run directory and write checks.json.

Command
  run <run_dir> --config <region.yaml>

Inputs are found by role in manifest.json (outputs first, then inputs), else in the region config:
  catalog            roles catalog | canonical_catalog | located_catalog | relocated_catalog
  velocity model     roles model | velocity_model | final_model, else velocity.final_model.path
  start model        role start_model, else the Vp_start variable or velocity.start_model.path
  surface            roles surface | topography | bathymetry | surface_grid, else surfaces.topography
  independent        roles independent_catalog | reference_catalog, else catalogs[role=independent]
  1-D location test  roles picks, stations, model_1d (one per model, optional key `name`)
  others             interpret_ids, unit_grid, pairs (stats self-pairs)
Check thresholds may be set in the region config under `x_checks.<check>` (site extension).

Checks: depth (above-surface, no-clamp, station-trend, model-controlled, bimodal-offset), model audit,
locate1d (swap-test, jackknife), and, when importable, catalog summary, provenance (manifest,
licence-scan), prereg and stats. A module may also offer `battery_checks(run_dir, manifest, config)
-> list[CheckResult]`, which is then used instead of the built-in adapter. Inapplicable checks are
listed as not_applicable with the reason; a check that cannot run is `error`, never `pass`.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from ._common import CheckResult, git_commit, now_iso, summarize, verdict
from .depth import read_table, to_jsonable

LOCATING_STAGES = {"relocation", "location", "locate", "relocate"}
CATALOG_ROLES = ("catalog", "canonical_catalog", "located_catalog", "relocated_catalog")
MODEL_ROLES = ("model", "velocity_model", "final_model")
SURFACE_ROLES = ("surface", "topography", "bathymetry", "surface_grid")
INDEP_ROLES = ("independent_catalog", "reference_catalog")


# ----------------------------------------------------------------------------------------------
# inputs
# ----------------------------------------------------------------------------------------------
def load_config(config) -> tuple[dict, Path | None]:
    """Region config as a dict through region.load_config (site variables expanded); tolerate None.
    Raw YAML only when the region module cannot be imported; any other error (a malformed site
    config included) propagates, so the battery reports an error instead of skipping checks."""
    if config is None:
        return {}, None
    if isinstance(config, dict):
        return config, None
    path = Path(config)
    try:
        reg = importlib.import_module("seismo_agents.region")
    except ImportError:
        reg = None
    fn = getattr(reg, "load_config", None) if reg is not None else None
    if callable(fn):
        out = fn(path)
        if isinstance(out, tuple):          # (config, report) style
            out = out[0]
        if isinstance(out, dict):
            return out, path
    import yaml
    return (yaml.safe_load(path.read_text()) or {}), path


def _resolve(p: str | None, base: Path | None, run_dir: Path) -> Path | None:
    if not p:
        return None
    from .site import PLACEHOLDER_PREFIX, need_path
    if "$" in str(p) or str(p).startswith(PLACEHOLDER_PREFIX):
        # a site variable set nowhere, or the template placeholder: a configuration error, never "input not found"
        p = need_path(p, "battery input")
    q = Path(p)
    if q.is_absolute():
        return q
    for b in (run_dir, base):
        if b is not None and (b / q).exists():
            return b / q
    return (run_dir / q)


def _entries(manifest: dict | None, roles) -> list[dict]:
    if not manifest:
        return []
    out = []
    for kind in ("outputs", "inputs"):
        out += [e for e in manifest.get(kind, []) or [] if e.get("role") in roles and e.get("path")]
    return out


def _first(manifest, roles, run_dir) -> tuple[Path | None, dict]:
    e = _entries(manifest, roles)
    return (_resolve(e[0]["path"], None, run_dir), e[0]) if e else (None, {})


def _grid_spec(spec) -> dict:
    """grid_ref (path, variable, units, positive) from a string, dict or list."""
    if spec is None:
        return {}
    if isinstance(spec, str):
        return {"path": spec}
    if isinstance(spec, list):
        return _grid_spec(spec[0]) if spec else {}
    if isinstance(spec, dict):
        if "path" in spec or "file" in spec:
            return {"path": spec.get("path") or spec.get("file"), "variable": spec.get("variable") or spec.get("var"),
                    "units": spec.get("units", "auto"), "positive": spec.get("positive", "up")}
        if "topography" in spec:
            return _grid_spec(spec["topography"])
        for v in spec.values():
            g = _grid_spec(v) if isinstance(v, (dict, list)) else {}
            if g.get("path"):
                return g
    return {}


def _extent(cat, cfg) -> tuple[float, float, float, float] | None:
    """Window to read from large grids: the region bounds and the catalog extent together."""
    from .depth import catalog_bbox
    boxes = []
    b = cfg.get("bounds") or {}
    if {"lat_min", "lat_max", "lon_min", "lon_max"} <= set(b):
        boxes.append((b["lat_min"], b["lat_max"], b["lon_min"], b["lon_max"]))
    cb = catalog_bbox(cat)
    if cb:
        boxes.append(cb)
    if not boxes:
        return None
    return (min(x[0] for x in boxes), max(x[1] for x in boxes), min(x[2] for x in boxes), max(x[3] for x in boxes))


def _xchecks(config: dict, name: str) -> dict:
    x = config.get("x_checks") or config.get("checks") or {}
    v = x.get(name) or x.get(name.replace("_", "-")) or {}
    return v if isinstance(v, dict) else {}


def _na(cid: str, lessons: list[str], reason: str, severity: str = "major") -> CheckResult:
    return CheckResult(cid, "not_applicable", lessons, severity, message=reason)


def _err(cid: str, lessons: list[str], reason: str, severity: str = "major") -> CheckResult:
    return CheckResult(cid, "error", lessons, severity, message=reason)


def _safe(cid: str, lessons: list[str], severity: str, fn: Callable[[], Any]) -> list[CheckResult]:
    try:
        out = fn()
        return out if isinstance(out, list) else [out]
    except Exception as exc:
        return [_err(cid, lessons, f"could not run: {type(exc).__name__}: {exc}", severity)]


# ----------------------------------------------------------------------------------------------
# battery
# ----------------------------------------------------------------------------------------------
def run_battery(run_dir, config=None, *, reference: Callable | None = None, unit_of: Callable | None = None,
                include_external: bool = True, write: bool = True) -> dict[str, Any]:
    """Run the battery; return (and write) the checks.json payload."""
    from . import depth as D
    from . import locate1d as L
    from . import model as M

    rd = Path(run_dir).resolve()
    if not rd.is_dir():
        raise FileNotFoundError(f"run directory not found: {rd}")
    cfg, cfg_path = load_config(config)
    cfg_base = cfg_path.parent if cfg_path else None
    manifest = None
    mpath = rd / "manifest.json"
    manifest_problem = None
    if mpath.exists():
        try:
            manifest = json.loads(mpath.read_text())
        except json.JSONDecodeError as exc:
            manifest_problem = f"manifest.json is not valid JSON: {exc}"
    else:
        manifest_problem = "manifest.json is missing"
    params = (manifest or {}).get("params") or {}
    stage = str((manifest or {}).get("stage", "")).lower()
    locating = stage in LOCATING_STAGES or str((manifest or {}).get("agent", "")).lower() == "relocation"
    ev_dir = rd / "checks"
    results: list[CheckResult] = []

    # ---------------- inputs
    cat_path, _ = _first(manifest, CATALOG_ROLES, rd)
    if cat_path is None:
        for cand in ("outputs/catalog.csv", "outputs/catalog.parquet"):
            if (rd / cand).exists():
                cat_path = rd / cand
                break
    cat = read_table(cat_path) if cat_path is not None and cat_path.exists() else None
    if cat is not None and "event_id" in cat.columns:
        cat["event_id"] = cat["event_id"].astype(str)
    surf_path, surf_entry = _first(manifest, SURFACE_ROLES, rd)
    sspec = _grid_spec(cfg.get("surfaces"))
    if surf_path is None and sspec.get("path"):
        surf_path = _resolve(sspec["path"], cfg_base, rd)
    surface, surface_err = None, None
    if surf_path is not None:
        try:
            surface = D.load_grid2d(surf_path, surf_entry.get("variable") or sspec.get("variable"),
                                    surf_entry.get("units") or sspec.get("units") or "auto",
                                    surf_entry.get("positive") or sspec.get("positive") or "up",
                                    bbox=_extent(cat, cfg))
        except Exception as exc:
            surface_err = f"surface grid {surf_path} could not be read: {exc}"

    # ---------------- depth checks
    c = _xchecks(cfg, "above_surface")
    if cat is None:
        reason = f"no catalog in this run (roles searched: {', '.join(CATALOG_ROLES)})"
        for cid, les, sev in (("DEPTH_ABOVE_SURFACE", ["L022"], "critical"),
                              ("DEPTH_NO_CLAMP", ["L021", "L127"], "critical"),
                              ("DEPTH_STATION_TREND", ["L038"], "major"),
                              ("DEPTH_MODEL_CONTROLLED", ["L036"], "major"),
                              ("DEPTH_BIMODAL_OFFSET", ["L038", "L100"], "major")):
            results.append((_err if locating else _na)(cid, les, reason, sev))
    else:
        if surface_err:
            results.append(_err("DEPTH_ABOVE_SURFACE", ["L022"], surface_err, "critical"))
        else:
            results += _safe("DEPTH_ABOVE_SURFACE", ["L022"], "critical", lambda: D.above_surface(
                cat, surface, surface_col=c.get("surface_col"), tol_km=float(c.get("tol_km", 0.1)),
                domain_top=c.get("domain_top_km", params.get("domain_top_km")),
                domain_top_col=c.get("domain_top_col", "depth_km"), out=ev_dir / "above_surface.csv"))

        # no-clamp: the documented transform comes from the manifest params or the config
        c = _xchecks(cfg, "no_clamp")
        tr = params.get("depth_transform", c.get("transform", "none"))
        if isinstance(tr, str):
            ttype, tcol = (tr.split(":", 1) + [None])[:2] if ":" in tr else (tr, None)
            tscale = float(c.get("col_scale", 1.0))
        else:
            ttype, tcol, tscale = tr.get("type", "none"), tr.get("column"), float(tr.get("scale", 1.0))
        if "raw_depth_km" not in cat.columns and not D.manifest_clamp_flags(manifest):
            results.append((_err if locating else _na)(
                "DEPTH_NO_CLAMP", ["L021", "L127"],
                "catalog has no raw_depth_km" + (" although this stage ran a locator" if locating
                                                 else " (no locator output in this stage)"), "critical"))
        else:
            results += _safe("DEPTH_NO_CLAMP", ["L021", "L127"], "critical", lambda: D.no_clamp(
                cat, transform=ttype, transform_col=tcol, col_scale=tscale, tol_km=float(c.get("tol_km", 1e-3)),
                manifest=manifest, out=ev_dir / "no_clamp.csv"))

        has_dmin = "dist_min_km" in cat.columns
        indep_path, _ = _first(manifest, INDEP_ROLES, rd)
        if indep_path is None:
            for ce in cfg.get("catalogs", []) or []:
                if ce.get("role") == "independent" and ce.get("path"):
                    indep_path = _resolve(ce["path"], cfg_base, rd)
                    break
        indep = read_table(indep_path) if indep_path is not None and indep_path.exists() else None

        c = _xchecks(cfg, "station_trend")
        if not has_dmin:
            results.append((_err if locating else _na)("DEPTH_STATION_TREND", ["L038"],
                                                       "catalog has no dist_min_km"))
        else:
            ref_col = c.get("reference_col")
            ref = indep if (c.get("use_independent") and indep is not None) else None
            results += _safe("DEPTH_STATION_TREND", ["L038"], "major", lambda: D.station_trend(
                cat, reference_col=ref_col, reference=ref, rho_max=float(c.get("rho_max", 0.3)),
                p_max=float(c.get("p_max", 0.01)), n_min=int(c.get("n_min", 30)),
                out=ev_dir / "station_trend.csv"))

        c = _xchecks(cfg, "model_controlled")
        ids_path, _ = _first(manifest, ("interpret_ids", "interpretation_set"), rd)
        if not has_dmin:
            results.append((_err if locating else _na)("DEPTH_MODEL_CONTROLLED", ["L036"],
                                                       "catalog has no dist_min_km"))
        else:
            results += _safe("DEPTH_MODEL_CONTROLLED", ["L036"], "major", lambda: D.model_controlled(
                cat, surface, surface_col=c.get("surface_col"), k=float(c.get("k", 1.5)),
                share_warn=float(c.get("share_warn", 0.20)),
                interpret_ids=D._read_ids(str(ids_path)) if ids_path else None,
                out=ev_dir / "model_controlled.csv"))

        c = _xchecks(cfg, "bimodal_offset")
        if indep is None:
            results.append(_na("DEPTH_BIMODAL_OFFSET", ["L038", "L100"],
                               "no independent catalog in the manifest or the region config"))
        else:
            def _bimodal():
                pairs = D.paired_offsets(cat, indep, ref_key=c.get("ref_key"),
                                         ref_depth_col=c.get("ref_depth_col", "depth_km"))
                return D.bimodal_offset(pairs, dist_edges=tuple(c.get("dist_edges_km", (15.0, 30.0))),
                                        dbic_min=float(c.get("dbic_min", 10.0)),
                                        median_tol_km=float(c.get("median_tol_km", 3.0)),
                                        out=ev_dir / "bimodal_offset.csv")
            results += _safe("DEPTH_BIMODAL_OFFSET", ["L038", "L100"], "major", _bimodal)

    # ---------------- model audit
    vel = cfg.get("velocity") or {}
    final_ref = vel.get("final_model") or {}
    start_ref = vel.get("start_model") or {}
    model_path, _ = _first(manifest, MODEL_ROLES, rd)
    if model_path is None and isinstance(final_ref, dict) and final_ref.get("path"):
        model_path = _resolve(final_ref["path"], cfg_base, rd)
    start_path, _ = _first(manifest, ("start_model",), rd)
    if model_path is None or not model_path.exists():
        why = "no velocity model in the manifest or the region config" if model_path is None \
            else f"velocity model not found: {model_path}"
        results.append(_na("MODEL_START_SANITY", ["L046", "L066"], why, "critical"))
        results.append(_na("MODEL_HYPOCENTRE_SUPPORT", ["L046", "L066"], why))
    else:
        def _audit():
            import xarray as xr
            vmap = dict(vel.get("variable_map") or {})
            vmap.update((final_ref.get("variable_map") or {}) if isinstance(final_ref, dict) else {})
            with xr.open_dataset(model_path) as ds:
                names = set(ds.variables)
            vp_var = vmap.get("Vp", "Vp")
            vps_var = vmap.get("Vp_start", "Vp_start")
            sp, svar = start_path, None
            if vps_var not in names:
                vps_var = None
                if sp is None and isinstance(start_ref, dict) and start_ref.get("path"):
                    sp = _resolve(start_ref["path"], cfg_base, rd)
                    svar = (start_ref.get("variable_map") or {}).get("Vp", vp_var)
            res_var = vmap.get("resolution_p", "resolution_p" if "resolution_p" in names else None)
            thr = vel.get("resolution_threshold")
            if res_var and thr is None:
                res_var = None
            ugrid = None
            ug_path, ug_entry = _first(manifest, ("unit_grid",), rd)
            if ug_path is not None:
                ugrid = M.load_label_grid(ug_path, ug_entry.get("variable"))
            age = None
            aspec = _grid_spec(cfg.get("age_grid"))
            if aspec.get("path"):
                ap = _resolve(aspec["path"], cfg_base, rd)
                age = D.load_grid2d(ap, aspec.get("variable"), units="km") if ap and ap.exists() else None
            ca = _xchecks(cfg, "model_audit")
            return M.audit(model_path, vp_var=vp_var, vp_start_var=vps_var, start_model=sp, start_var=svar,
                           res_var=res_var, res_threshold=thr,
                           res_sense=vel.get("resolution_sense", "higher_is_better"),
                           unresolved_value=vel.get("unresolved_value"),
                           eq_tol=float(vel.get("equals_start_tol", 0.01)), catalog=cat,
                           unit_of=unit_of, unit_grid=ugrid,
                           unit_types={u.get("id"): u.get("type") for u in cfg.get("tectonic_units", []) or []},
                           config=cfg if unit_of is None and ugrid is None else None,
                           unit_params=M.unit_params_from_config(cfg),
                           reference=reference, surface=surface, age_grid=age,
                           moho_vp=float(ca.get("moho_vp", 7.5)), moho_tol_km=float(ca.get("moho_tol_km", 1.5)),
                           mantle_window_km=float(ca.get("mantle_window_km", 10.0)),
                           max_fail_share=float(ca.get("max_fail_share", 0.0)),
                           hypo_share_warn=float(ca.get("hypo_share_warn", 0.20)), out_dir=ev_dir / "model_audit")
        out = _safe("MODEL_START_SANITY", ["L046", "L066"], "critical", _audit)
        if len(out) == 1 and out[0].status == "error":
            out.append(_err("MODEL_HYPOCENTRE_SUPPORT", ["L046", "L066"], out[0].message))
        results += out

    # ---------------- 1-D location tests
    pk_path, _ = _first(manifest, ("picks",), rd)
    st_path, _ = _first(manifest, ("stations",), rd)
    m1d = _entries(manifest, ("model_1d",))
    missing = [n for n, v in (("picks", pk_path), ("stations", st_path), ("catalog", cat)) if v is None]
    if missing or not m1d:
        why = "no " + ", ".join(missing + ([] if m1d else ["model_1d"])) + " in this run"
        results.append(_na("LOCATE1D_SWAP_TEST", ["L037", "L039"], why))
        results.append(_na("LOCATE1D_JACKKNIFE", ["L037"], why))
    else:
        c = _xchecks(cfg, "swap_test")
        zg = None
        if {"zmin", "zmax"} <= set(c):
            import numpy as np
            zg = np.arange(float(c["zmin"]), float(c["zmax"]) + 1e-9, float(c.get("dz", 0.25)))
        picks = read_table(pk_path)
        ev_col = "event_id" if "event_id" in picks.columns else picks.columns[0]
        keep = sorted(picks[ev_col].astype(str).unique())[: int(c.get("max_events", 50))]
        picks = picks[picks[ev_col].astype(str).isin(keep)]
        stations = read_table(st_path)
        models = {}
        for i, e in enumerate(m1d):
            models[e.get("name") or Path(e["path"]).stem or f"m{i}"] = L.read_model(_resolve(e["path"], None, rd))
        box = float(c.get("box_km", 0.0))
        if len(models) >= 2:
            results += _safe("LOCATE1D_SWAP_TEST", ["L037", "L039"], "major", lambda: L.swap_test(
                picks, stations, cat, models, z_grid=zg, box_km=box, depth_tol=float(c.get("depth_tol_km", 3.0)),
                rms_tol=float(c.get("rms_tol_s", 0.02)), rms_rel_tol=float(c.get("rms_rel_tol", 0.10)),
                out=ev_dir / "swap_test.csv")[0])
        else:
            results.append(_na("LOCATE1D_SWAP_TEST", ["L037", "L039"], "only one 1-D model in this run"))
        first = next(iter(models.values()))
        results += _safe("LOCATE1D_JACKKNIFE", ["L037"], "major", lambda: L.jackknife(
            picks, stations, cat, first, z_grid=zg, box_km=box, depth_tol=float(c.get("depth_tol_km", 3.0)),
            out=ev_dir / "jackknife.csv")[0])

    # ---------------- other builders' modules
    if include_external:
        results += external_checks(rd, manifest, cfg, cfg_path, cat, stage)
    elif manifest_problem:
        results.append(_err("RUN_MANIFEST", ["L012"], manifest_problem, "critical"))
    if manifest_problem and not any(r.check_id in ("PROVENANCE_MANIFEST", "RUN_MANIFEST") for r in results):
        results.append(_err("RUN_MANIFEST", ["L012"], manifest_problem, "critical"))

    # ---------------- checks.json
    for r in results:
        r.evidence = [_rel(e, rd) for e in r.evidence]
    payload = {"schema": "seismo-agents/checks/1", "run_dir": str(rd),
               "region_id": (manifest or {}).get("region_id") or cfg.get("region_id"),
               "generated_at": now_iso(), "code_commit": git_commit(Path(__file__).parent)["commit"],
               "checks": [r.to_dict() for r in results], "summary": summarize(results),
               "verdict": verdict(results)}
    payload = to_jsonable(payload)
    if write:
        (rd / "checks.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def _rel(p: str, rd: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(rd))
    except (ValueError, OSError):
        return str(p)


def external_checks(rd: Path, manifest: dict | None, cfg: dict, cfg_path: Path | None,
                    cat: pd.DataFrame | None, stage: str) -> list[CheckResult]:
    """Checks from the catalog, provenance, prereg and stats modules, when they can be imported."""
    out: list[CheckResult] = []
    for name in ("catalog", "provenance", "prereg", "stats"):
        try:
            mod = importlib.import_module(f"seismo_agents.{name}")
        except ImportError:
            continue
        hook = getattr(mod, "battery_checks", None)
        try:
            if callable(hook):
                out += list(hook(rd, manifest, cfg))
            else:
                out += _adapter(name, mod, rd, manifest, cfg, cfg_path, cat, stage)
        except Exception as exc:
            out.append(_err(f"{name.upper()}_BATTERY", [], f"could not run the {name} checks: "
                                                            f"{type(exc).__name__}: {exc}"))
    return out


def _adapter(name, mod, rd, manifest, cfg, cfg_path, cat, stage) -> list[CheckResult]:
    params = (manifest or {}).get("params") or {}
    if name == "catalog" and cat is not None and hasattr(mod, "summarize_catalog"):
        return list(mod.summarize_catalog(cat)[1])
    if name == "provenance":
        res = []
        if hasattr(mod, "verify_manifest"):
            res += list(mod.verify_manifest(rd)[0])
        if hasattr(mod, "licence_scan"):
            res += list(mod.licence_scan(directory=rd, config=cfg_path)[0])
        return res
    if name == "prereg" and hasattr(mod, "check_prereg"):
        rules, glob = params.get("rules_path"), params.get("results_glob")
        if rules and glob:
            return list(mod.check_prereg(params.get("repo", str(rd)), rules, glob)[0])
        reason = "no rules_path/results_glob in the manifest params"
        if stage == "interpretation":
            return [_err("PREREG_CHECK", ["L087"], reason + " for an interpretation stage", "critical")]
        return [_na("PREREG_CHECK", ["L087"], reason)]
    if name == "stats" and hasattr(mod, "self_pairs_checks"):
        pp, _ = _first(manifest, ("pairs", "dt_cc", "dt_ct"), rd)
        if pp is None:
            return []
        coords = None
        if cat is not None and {"event_id", "lat", "lon", "depth_km"} <= set(cat.columns):
            norm = getattr(mod, "_norm_id", str)
            coords = cat.assign(event_id=cat.event_id.map(norm)).drop_duplicates("event_id") \
                .set_index("event_id")[["lat", "lon", "depth_km"]].astype(float)
        return list(mod.self_pairs_checks(mod.read_pairs(pp), coords)[0])
    return []


# ----------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m seismo_agents.battery", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run every applicable check and write checks.json")
    r.add_argument("run_dir")
    r.add_argument("--config", help="region config YAML")
    r.add_argument("--no-external", action="store_true", help="skip catalog/provenance/prereg/stats checks")
    r.add_argument("--dry-run", action="store_true", help="print, do not write checks.json")
    a = ap.parse_args(argv)
    try:
        payload = run_battery(a.run_dir, a.config, include_external=not a.no_external, write=not a.dry_run)
    except Exception as exc:
        print(json.dumps({"status": "error", "message": f"could not run: {type(exc).__name__}: {exc}"}))
        sys.exit(1)
    out = dict(payload)
    out["checks_json"] = None if a.dry_run else str(Path(payload["run_dir"]) / "checks.json")
    print(json.dumps(out, indent=2))
    sys.exit(2 if any(c["status"] in ("fail", "error") for c in payload["checks"]) else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
