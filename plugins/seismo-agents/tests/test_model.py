"""model audit: equals-start and unresolved masks, hypocentre support, start-model sanity."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import xarray as xr

from seismo_agents import depth as D
from seismo_agents import model as M


def _by_id(results):
    return {r.check_id: r for r in results}


def test_audit_fails_slow_start_model(toy, tmp_path):
    nc = toy.model_grid(tmp_path / "slow.nc", "slow")
    cat = toy.catalog("clean")
    res = _by_id(M.audit(nc, res_var="resolution_p", res_threshold=0.5, catalog=cat,
                         unit_type="oceanic_plate", reference=toy.reference, out_dir=tmp_path / "audit"))
    s = res["MODEL_START_SANITY"]
    assert s.status == "fail" and s.severity == "critical"
    assert s.lesson_ids == ["L046", "L066"]
    assert s.value == 1.0
    assert s.details["reasons"].get("no_moho") == 12
    assert s.details["fail_share_equals_start"] == 1.0
    h = res["MODEL_HYPOCENTRE_SUPPORT"]
    assert h.status == "warn" and h.value > 0.5
    # outputs: masks NetCDF and failing-columns CSV
    masks = xr.open_dataset(tmp_path / "audit" / "model_audit_masks.nc")
    assert int(masks.column_start_fails.sum()) == 12
    assert bool(masks.equals_start.sel(depth=20.0).all()) and not bool(masks.equals_start.sel(depth=6.0).any())
    assert bool(masks.unresolved.sel(depth=20.0).all())
    fails = pd.read_csv(tmp_path / "audit" / "model_audit_failing_columns.csv")
    assert len(fails) == 12 and set(fails.reason) == {"no_moho;mantle_vp_out_of_band"}


def test_audit_passes_oceanic_model(toy, tmp_path):
    nc = toy.model_grid(tmp_path / "ocean.nc", "oceanic")
    cat = toy.catalog("clean")
    res = _by_id(M.audit(nc, res_var="resolution_p", res_threshold=0.5, catalog=cat,
                         unit_type="oceanic_plate", reference=toy.reference))
    assert res["MODEL_START_SANITY"].status == "pass", res["MODEL_START_SANITY"].message
    assert res["MODEL_HYPOCENTRE_SUPPORT"].status == "pass"
    assert res["MODEL_HYPOCENTRE_SUPPORT"].value == 0.0
    assert res["MODEL_START_SANITY"].details["water_depth_source"].startswith("inferred")


def test_audit_with_surface_and_separate_start(toy, tmp_path):
    nc = toy.model_grid(tmp_path / "ocean.nc", "oceanic")
    ds = xr.open_dataset(nc)
    ds[["Vp_start"]].rename({"Vp_start": "vp"}).to_netcdf(tmp_path / "start.nc")
    ds[["Vp"]].to_netcdf(tmp_path / "final.nc")
    surf = D.load_grid2d(toy.surface_grid(tmp_path / "flat.nc", "flat"))
    res = _by_id(M.audit(tmp_path / "final.nc", start_model=tmp_path / "start.nc", start_var="vp",
                         unit_type="ridge_axis", reference=toy.reference, surface=surf))
    assert res["MODEL_START_SANITY"].status == "pass"
    assert res["MODEL_START_SANITY"].details["water_depth_source"] == "surface grid"
    assert res["MODEL_HYPOCENTRE_SUPPORT"].status == "not_applicable"


def test_audit_moho_out_of_range(toy, tmp_path):
    nc = toy.model_grid(tmp_path / "ocean.nc", "oceanic")
    # reference with a 15 km crust: the model Moho (~8.7 km) is far too shallow
    def thick(unit_type, **kw):
        return toy.reference(unit_type, crust_thickness_km=15.0, water_depth_km=kw.get("water_depth_km"))
    res = _by_id(M.audit(nc, unit_type="oceanic_plate", reference=thick))
    assert res["MODEL_START_SANITY"].status == "fail"
    assert "moho_out_of_range" in res["MODEL_START_SANITY"].details["reasons"]


def test_audit_units_errors_and_non_oceanic(toy, tmp_path):
    nc = toy.model_grid(tmp_path / "slow.nc", "slow")
    # no unit assignment -> cannot run (never pass)
    assert _by_id(M.audit(nc, reference=toy.reference))["MODEL_START_SANITY"].status == "error"
    # a unit type without a toy prior is reported as not tested
    r = _by_id(M.audit(nc, unit_type="continental_crust", reference=toy.reference))
    assert r["MODEL_START_SANITY"].status == "not_applicable"

    # label grid: half the columns oceanic, half continental
    def unit_of(lat, lon):
        lab = np.where(lon < toy.lon0 + 0.25, "sea", "land")
        return lab, np.where(lab == "sea", "oceanic_plate", "continental_crust")
    r = _by_id(M.audit(nc, unit_of=unit_of, reference=toy.reference))["MODEL_START_SANITY"]
    assert r.status == "fail" and r.details["n_oceanic_tested"] == 6


def test_units_from_config_polygon(toy, monkeypatch):
    monkeypatch.setitem(sys.modules, "seismo_agents.region", None)  # force the inline fallback
    cfg = {"tectonic_units": [
        {"id": "ridge", "type": "ridge_axis", "priority": 1,
         "geometry": {"kind": "polygon", "coordinates": [[0, 0], [1, 0], [1, 1], [0, 1]]}},
        {"id": "plate", "type": "oceanic_plate", "geometry": {"kind": "default"}}]}
    lab, typ = M.units_from_config(cfg, np.array([0.5, 2.0]), np.array([0.5, 2.0]))
    assert list(lab) == ["ridge", "plate"] and list(typ) == ["ridge_axis", "oceanic_plate"]


def test_model_helpers():
    z = np.arange(0, 20.0)
    v = np.where(z < 9, 6.5, 8.0)
    assert abs(M.model_moho(z, v) - (8 + 1.0 / 1.5)) < 1e-9          # Vp 7.5 proxy, as litpriors and model-columns
    assert M.model_moho(z, np.full(z.size, 7.2)) is None
    vw = np.where(z < 3, 1.5, 6.0)
    assert M.infer_water_depth(z, vw) == 3.0


def test_audit_cli(toy, tmp_path, cli):
    nc = toy.model_grid(tmp_path / "slow.nc", "slow")
    code, out = cli("model", "audit", "--model", nc, "--unit-type", "oceanic_plate",
                    "--res-var", "resolution_p", "--res-threshold", "0.5", "--out-dir", tmp_path / "o")
    # the CLI uses the priors module; without it the sanity check reports error (exit 1), never pass
    ids = {c["check_id"]: c for c in out["checks"]}
    assert ids["MODEL_START_SANITY"]["status"] in ("fail", "error")
    assert code in (1, 2)
    assert (tmp_path / "o" / "model_audit_masks.nc").exists()


def test_audit_reference_failure_is_error(toy, tmp_path):
    nc = toy.model_grid(tmp_path / "ocean.nc", "oceanic")

    def broken(unit_type, **kw):
        raise RuntimeError("registry offline")
    r = _by_id(M.audit(nc, unit_type="oceanic_plate", reference=broken))["MODEL_START_SANITY"]
    assert r.status == "error" and "registry offline" in r.message


def test_audit_passes_unit_params_to_reference(toy, tmp_path):
    nc = toy.model_grid(tmp_path / "ocean.nc", "oceanic")
    seen = []

    def spy(unit_type, **kw):
        seen.append(kw)
        return toy.reference(unit_type, **kw)
    M.audit(nc, unit_type="oceanic_plate", reference=spy,
            unit_params={"oceanic_plate": {"age_myr": 8.0, "crust_thickness_km": 6.0, "overrides": {"x": 1}}})
    assert seen and seen[0]["age_myr"] == 8.0 and seen[0]["crust_thickness_km"] == 6.0
    assert seen[0]["overrides"] == {"x": 1}
