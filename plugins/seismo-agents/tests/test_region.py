"""region: schema, validation checks, tectonic-unit assignment, environment and path handling.

Synthetic configs only: a toy region in open ocean (5 N, 150 W) with two plate polygons, a ridge
line with a buffer, a planar slab and a default unit. No project data are read.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PLUGIN = Path(__file__).resolve().parents[1]
LIB = PLUGIN / "lib"
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

from seismo_agents import region as R  # noqa: E402

TEMPLATE = PLUGIN / "regions" / "template.yaml"
REQUIRED = ["region_id", "name", "bounds", "projection", "time_window", "runs_root", "catalogs",
            "velocity", "tectonic_units", "gates"]

# toy geometry: west plate lon -151..-150, east plate -150..-149, ridge along lon -150, lat 4..6
WEST = [[-151.0, 4.0], [-150.0, 4.0], [-150.0, 6.0], [-151.0, 6.0], [-151.0, 4.0]]
EAST = [[-150.0, 4.0], [-149.0, 4.0], [-149.0, 6.0], [-150.0, 6.0], [-150.0, 4.0]]
RIDGE = [[-150.0, 4.0], [-150.0, 6.0]]


def _fill_template(raw: dict) -> dict:
    """The template with every TO FILL / null replaced by toy values."""
    cfg = copy.deepcopy(raw)
    cfg.update(region_id="toy_ocean", name="Toy ocean", description="synthetic test region")
    cfg["bounds"] = {"lat_min": 3.5, "lat_max": 6.5, "lon_min": -151.5, "lon_max": -148.5}
    cfg["projection"].update(lat0=5.0, lon0=-150.0, sp1=4.0, sp2=6.0)
    cfg["time_window"] = {"start": "2026-01-01T00:00:00Z", "end": "2026-12-31T23:59:59Z"}
    cfg["runs_root"] = "runs"
    cat = cfg["catalogs"][0]
    cat.update(id="toy_catalog", path="toy_catalog.csv", licence="CC BY 4.0", citation="synthetic")
    cat["columns"] = {"event_id": "id", "time": "time", "lat": "lat", "lon": "lon", "depth_km": "depth",
                      "magnitude": "mag"}
    cfg["velocity"]["start_model"].update(id="toy start", path="start.nc", status="adopted")
    cfg["velocity"]["final_model"].update(id="toy final", path="final.nc", status="candidate")
    cfg["velocity"]["resolution_threshold"] = 0.5
    u = cfg["tectonic_units"][0]
    u.update(id="west_plate", name="West plate", age_myr=5.0)
    u["geometry"]["coordinates"] = WEST
    cfg["gates"]["approval_dir"] = "approvals"
    return cfg


def _toy_config(tmp_path: Path, **changes) -> Path:
    """A filled config with a ridge line, two plates, a slab and a default unit, written to tmp_path."""
    cfg = _fill_template(yaml.safe_load(TEMPLATE.read_text()))
    cfg["tectonic_units"] = [
        {"id": "west_plate", "type": "oceanic_plate", "geometry": {"kind": "polygon", "coordinates": WEST},
         "age_myr": 5.0},
        {"id": "east_plate", "type": "oceanic_plate", "geometry": {"kind": "file", "path": "east.geojson"},
         "age_myr": 8.0},
        {"id": "toy_ridge", "type": "ridge_axis", "geometry": {"kind": "line", "coordinates": RIDGE, "buffer_km": 10.0}},
        {"id": "toy_slab", "type": "slab", "geometry": {"kind": "slab_model", "above_km": 3.0, "min_slab_depth_km": 10.0},
         "age_myr": 5.0},
        {"id": "background", "type": "continental_crust", "default": True, "geometry": {"kind": "default"}},
    ]
    cfg["slab_model"] = {"path": "slab.xyz", "format": "xyz", "depth_positive": "up", "lon_convention": "0_360"}
    for k, v in changes.items():
        cfg[k] = v
    (tmp_path / "east.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": "east"}, "geometry": {"type": "Polygon", "coordinates": [EAST]}}]}))
    # planar slab under the east half: top at 5 km at lon -149.75, deepening 40 km per degree eastward
    lon = np.arange(-150.0, -148.49, 0.05)
    lat = np.arange(3.5, 6.51, 0.05)
    LO, LA = np.meshgrid(lon, lat)
    top = 5.0 + 40.0 * (LO + 149.75)
    np.savetxt(tmp_path / "slab.xyz", np.c_[LO.ravel() % 360.0, LA.ravel(), -top.ravel()], fmt="%.4f")
    p = tmp_path / "toy.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def _by_id(results):
    return {r.check_id: r for r in results}


def _run_cli(*args, env_extra=None):
    env = {**os.environ, "PYTHONPATH": str(LIB)}
    env.update(env_extra or {})
    return subprocess.run([sys.executable, "-m", "seismo_agents.region", *map(str, args)],
                          capture_output=True, text=True, env=env, cwd=PLUGIN)


# ------------------------------------------------------------------------------ schema
def test_template_filled_with_toy_values_passes_schema():
    raw = yaml.safe_load(TEMPLATE.read_text())
    assert R.schema_errors(_fill_template(raw)) == []


def test_template_as_shipped_is_not_valid_until_filled():
    errs = R.schema_errors(yaml.safe_load(TEMPLATE.read_text()))
    joined = "\n".join(errs)
    assert "region_id" in joined and "bounds/lat_min" in joined


@pytest.mark.parametrize("key", REQUIRED)
def test_schema_rejects_missing_required_key(key):
    cfg = _fill_template(yaml.safe_load(TEMPLATE.read_text()))
    del cfg[key]
    errs = R.schema_errors(cfg)
    assert any(f"'{key}' is a required property" in e for e in errs), errs


def test_schema_rejects_missing_catalog_datum_and_unknown_key():
    cfg = _fill_template(yaml.safe_load(TEMPLATE.read_text()))
    del cfg["catalogs"][0]["depth_datum"]
    cfg["not_a_key"] = 1
    cfg["x_site_extension"] = {"anything": True}       # x_ keys are allowed
    errs = R.schema_errors(cfg)
    assert any("'depth_datum' is a required property" in e for e in errs)
    assert any("not_a_key" in e for e in errs)
    assert not any("x_site_extension" in e for e in errs)


def test_schema_accepts_catalog_parsing_keys_and_rejects_bad_units():
    cfg = _fill_template(yaml.safe_load(TEMPLATE.read_text()))
    cfg["catalogs"][0].update(depth_unit="m", depth_positive="up", distance_unit="deg", time_format="%Y-%m-%d",
                              time_zone="UTC", mag_type="ML", sep=";")
    assert R.schema_errors(cfg) == []
    cfg["catalogs"][0]["depth_unit"] = "feet"
    assert any("depth_unit" in e for e in R.schema_errors(cfg))


# ------------------------------------------------------------------------------ validate
def test_validate_unsigned_config_blocks(tmp_path):
    res = R.validate_config(_toy_config(tmp_path))
    by = _by_id(res)
    s = by["REGION_SIGNED_OFF"]
    assert s.status == "fail" and s.severity == "critical"
    assert s.message == R.NOT_SIGNED
    assert by["REGION_SCHEMA"].status == "pass"
    from seismo_agents._common import verdict
    assert verdict(res) == "block"


def test_validate_cli_exit_2_on_unsigned(tmp_path):
    p = _toy_config(tmp_path)
    r = _run_cli("validate", p)
    assert r.returncode == 2, r.stderr
    out = json.loads(r.stdout)
    assert out["verdict"] == "block"
    assert {c["check_id"]: c["status"] for c in out["checks"]}["REGION_SIGNED_OFF"] == "fail"


def test_validate_signed_off_passes_that_check(tmp_path):
    p = _toy_config(tmp_path, signed_off={"by": "Toy PI", "date": "2026-12-05", "scope": "tests"})
    by = _by_id(R.validate_config(p))
    assert by["REGION_SIGNED_OFF"].status == "pass"
    assert all(r.status != "error" for r in by.values()), {k: v.message for k, v in by.items() if v.status == "error"}


def test_validate_warns_on_unknown_datum(tmp_path):
    by = _by_id(R.validate_config(_toy_config(tmp_path)))       # template default: depth_datum unknown
    d = by["REGION_CATALOG_DATUM"]
    assert d.status == "warn"
    assert "toy_catalog" in d.message and d.lesson_ids == ["L009", "L011"]
    cfg = yaml.safe_load((tmp_path / "toy.yaml").read_text())
    cfg["catalogs"][0]["depth_datum"] = "sea_level"
    (tmp_path / "toy.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    assert _by_id(R.validate_config(tmp_path / "toy.yaml"))["REGION_CATALOG_DATUM"].status == "pass"


def test_validate_flags_byo_tool_without_hash_and_missing_licence(tmp_path):
    tools = [{"name": "secret_inverter", "path": "bin/secret", "licence": "academic, bring your own", "byo": True}]
    cats = [{"id": "c1", "role": "primary", "path": "c1.csv", "depth_datum": "sea_level", "licence": ""}]
    by = _by_id(R.validate_config(_toy_config(tmp_path, tools=tools, catalogs=cats)))
    assert by["REGION_TOOLS"].status == "fail"
    assert by["REGION_CATALOG_LICENCE"].status == "fail"


def test_validate_warns_on_superseded_tool_build(tmp_path):
    old = "a" * 64
    tools = [{"name": "inv", "path": "bin/inv", "licence": "academic", "byo": True, "sha256": old,
              "superseded_sha256": [old], "version": "1"}]
    t = _by_id(R.validate_config(_toy_config(tmp_path, tools=tools)))["REGION_TOOLS"]
    assert t.status == "warn" and "retired" in t.message
    tools = [{"name": "inv", "path": "bin/inv", "licence": "academic", "byo": True, "sha256": "b" * 64,
              "status": "superseded", "superseded_by": "D-X1", "version": "1"}]
    t = _by_id(R.validate_config(_toy_config(tmp_path, tools=tools)))["REGION_TOOLS"]
    assert t.status == "warn" and "D-X1" in t.message


def test_validate_velocity_to_decide_fails(tmp_path):
    p = _toy_config(tmp_path)
    cfg = yaml.safe_load(p.read_text())
    cfg["velocity"]["start_model"] = {"id": "TO DECIDE", "status": "TO DECIDE"}
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    v = _by_id(R.validate_config(p))["REGION_VELOCITY_MODELS"]
    assert v.status == "fail" and "TO DECIDE" in v.message


def test_load_error_is_reported_as_error(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a list\n")
    r = _run_cli("validate", bad)
    assert r.returncode == 1
    assert json.loads(r.stdout)["check_id"] == "REGION_LOAD"


# ------------------------------------------------------------------------------ units
def test_units_assigns_polygons_line_buffer_slab_and_default(tmp_path):
    cfg = R.load_config(_toy_config(tmp_path))
    pts = [  # (lat, lon, depth, expected)
        (5.0, -150.5, 5.0, "west_plate"),       # inside the west polygon, 55 km from the ridge
        (5.0, -149.5, 5.0, "east_plate"),       # inside the east polygon (GeoJSON file)
        (5.0, -150.05, 5.0, "toy_ridge"),       # 5.5 km from the ridge: buffer wins over the polygon
        (5.0, -149.95, 5.0, "toy_ridge"),
        (5.0, -149.2, 25.0, "toy_slab"),        # slab top 27 km here; 2 km above it -> slab
        (5.0, -149.2, 5.0, "east_plate"),       # far above the slab -> polygon
        (5.0, -149.7, 6.0, "east_plate"),       # slab top 7 km < min_slab_depth_km -> no slab
        (6.4, -148.6, 10.0, "background"),      # outside every polygon -> default unit
        (np.nan, -150.5, 5.0, "unassigned"),    # no position
    ]
    lat, lon, dep, want = map(list, zip(*pts))
    ids, types, info = R.assign_units(cfg, lat, lon, dep)
    assert list(ids) == want
    assert list(types[:3]) == ["oceanic_plate", "oceanic_plate", "ridge_axis"]
    assert info["n_unassigned"] == 1 and info["n_no_position"] == 1
    assert info["default_unit"] == "background"
    assert info["order"][0] == "toy_ridge"          # line buffers first


def test_units_without_depths_skips_slab(tmp_path):
    cfg = R.load_config(_toy_config(tmp_path))
    ids, _, info = R.assign_units(cfg, [5.0], [-149.2])
    assert ids[0] == "east_plate"
    assert any("toy_slab" in s for s in info["skipped_units"])


def test_units_priority_override(tmp_path):
    p = _toy_config(tmp_path)
    cfg = yaml.safe_load(p.read_text())
    cfg["tectonic_units"][0]["priority"] = 1         # west plate before the ridge buffer
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    ids, _, _ = R.assign_units(R.load_config(p), [5.0], [-150.05], [5.0])
    assert ids[0] == "west_plate"


def test_units_cli_writes_columns(tmp_path):
    p = _toy_config(tmp_path)
    cat = pd.DataFrame({"id": ["a", "b", "c", "d"], "latitude": [5.0, 5.0, 6.4, np.nan],
                        "longitude": [-150.5, -149.5, -148.6, -150.0], "depth_km": [5.0, 5.0, 10.0, 5.0]})
    cat.to_csv(tmp_path / "cat.csv", index=False)
    r = _run_cli("units", p, tmp_path / "cat.csv", tmp_path / "out.csv")
    assert r.returncode == 0, r.stderr
    summary = json.loads(r.stdout)
    assert summary["status"] == "warn" and summary["n_unassigned"] == 1
    assert summary["columns"] == {"lat": "latitude", "lon": "longitude", "depth": "depth_km"}
    out = pd.read_csv(tmp_path / "out.csv")
    assert list(out["unit"]) == ["west_plate", "east_plate", "background", "unassigned"]
    assert list(out["unit_type"][:3]) == ["oceanic_plate", "oceanic_plate", "continental_crust"]


def test_polygon_across_the_dateline(tmp_path):
    p = _toy_config(tmp_path)
    cfg = yaml.safe_load(p.read_text())
    cfg["bounds"] = {"lat_min": -1.0, "lat_max": 1.0, "lon_min": 179.0, "lon_max": 181.0}
    cfg["tectonic_units"] = [
        {"id": "dl", "type": "oceanic_plate", "geometry": {"kind": "polygon",
         "coordinates": [[179.5, -0.5], [-179.5, -0.5], [-179.5, 0.5], [179.5, 0.5], [179.5, -0.5]]}},
        {"id": "bg", "type": "oceanic_plate", "default": True, "geometry": {"kind": "default"}}]
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    ids, _, _ = R.assign_units(R.load_config(p), [0.0, 0.0, 0.0], [179.9, -179.9, 179.0])
    assert list(ids) == ["dl", "dl", "bg"]


# ------------------------------------------------------------------------------ environment and paths
def test_env_vars_and_relative_paths(tmp_path, monkeypatch):
    p = _toy_config(tmp_path, runs_root="${SA_TOY_ROOT}/runs")
    cfg = yaml.safe_load(p.read_text())
    cfg["gates"]["approval_dir"] = "${SA_TOY_UNSET:-/opt/toy/approvals}"
    cfg["catalogs"][0]["path"] = "${SA_TOY_MISSING}/cat.csv"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    monkeypatch.setenv("SA_TOY_ROOT", str(tmp_path / "root"))
    monkeypatch.delenv("SA_TOY_UNSET", raising=False)
    monkeypatch.delenv("SA_TOY_MISSING", raising=False)
    c = R.load_config(p)
    assert c["runs_root"] == str(tmp_path / "root" / "runs")
    assert c["gates"]["approval_dir"] == "/opt/toy/approvals"
    assert c["catalogs"][0]["path"] == "${SA_TOY_MISSING}/cat.csv"      # left as written
    assert c["_meta"]["unresolved_env"] == ["SA_TOY_MISSING"]
    assert c["slab_model"]["path"] == str(tmp_path / "slab.xyz")          # relative to the config folder
    assert c["tectonic_units"][1]["geometry"]["path"] == str(tmp_path / "east.geojson")
    assert c["velocity"]["start_model"]["status"] == "adopted"
    by = _by_id(R.validate_config(c))
    assert by["REGION_ENV"].status == "warn" and "SA_TOY_MISSING" in json.dumps(by["REGION_ENV"].value)
    assert by["REGION_FILES"].status == "warn"


def test_placeholders_are_not_paths(tmp_path):
    c = R.load_config(_toy_config(tmp_path))
    assert R.is_placeholder("TO DECIDE") and R.is_placeholder("to check later") and not R.is_placeholder("CC BY")
    raw = yaml.safe_load(TEMPLATE.read_text())
    raw["runs_root"] = "TO FILL"
    (tmp_path / "ph.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    assert R.load_config(tmp_path / "ph.yaml")["runs_root"] == "TO FILL"
    assert c["_meta"]["sha256"] and len(c["_meta"]["sha256"]) == 64
