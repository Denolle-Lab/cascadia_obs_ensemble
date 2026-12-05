"""priors: reference profiles by tectonic unit and model imputation with a ledger.

Synthetic data only: profiles come from the shipped registry; the imputation test builds a toy
NetCDF model on a 3 x 4 grid in open ocean (5 N, 150 W) with a planted resolution mask.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

PLUGIN = Path(__file__).resolve().parents[1]
LIB = PLUGIN / "lib"
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

from seismo_agents import priors as P  # noqa: E402
from seismo_agents import region as R  # noqa: E402

DESIGN_LEDGER = ["quantity", "location", "method", "prior_id", "prior_source", "value", "prior_sigma",
                 "reason", "created_at", "run_dir"]


def _mantle(df: pd.DataFrame, below_moho_km: float = 10.0) -> pd.DataFrame:
    z0 = P.moho_depth(df)
    m = df[(df["layer"] == "mantle") & (df["depth_km"] <= z0 + below_moho_km)]
    assert len(m) > 2
    return m


# ------------------------------------------------------------------------------ profiles
def test_oceanic_plate_3myr_moho_and_mantle():
    df = P.reference_profile("oceanic_plate", age_myr=3, water_depth_km=3)
    assert list(df.columns) == ["depth_km", "vp", "vs", "layer", "sigma_vp"]
    moho = P.moho_depth(df)
    assert 9.0 <= moho <= 10.0, moho
    m = _mantle(df)
    assert m["vp"].between(7.7, 8.2).all(), m["vp"].tolist()
    assert df.attrs["prior_id"] == "oceanic_plate.v1"
    assert df.attrs["dois"] and all(d.startswith("10.") for d in df.attrs["dois"])


def test_profile_structure_water_and_interfaces():
    df = P.reference_profile("oceanic_plate", age_myr=3, water_depth_km=3)
    water = df[df["layer"] == "water"]
    assert water["vp"].eq(1.5).all() and water["vs"].isna().all()
    assert water["depth_km"].min() == 0.0 and water["depth_km"].max() == pytest.approx(3.0)
    # each interface appears twice (bottom of the upper layer, top of the lower)
    assert (df["depth_km"] == 3.0).sum() == 2
    assert df["depth_km"].is_monotonic_increasing
    solid = df[df["layer"] != "water"]
    assert solid["vs"].notna().all() and (solid["vp"] / solid["vs"]).between(1.6, 3.5).all()
    s = P.sample_profile(df, [1.0, 3.0, 9.5])
    assert s["layer"][0] == "water" and s["layer"][1] != "water"       # the lower layer wins at 3 km


def test_default_water_depth_from_plate_cooling():
    df = P.reference_profile("oceanic_plate", age_myr=3)
    sea = df[df["layer"] != "water"]["depth_km"].min()
    assert 2.5 < sea < 3.5
    assert sea == pytest.approx(P.seafloor_depth_km(3.0, P.load_registry()), abs=0.01)


def test_ridge_axis_mantle_slower_than_5myr_plate():
    ridge = P.reference_profile("ridge_axis", water_depth_km=2.5)
    plate = P.reference_profile("oceanic_plate", age_myr=5, water_depth_km=2.5)
    z = np.arange(12.0, 40.0, 1.0)
    vr, vp5 = P.sample_profile(ridge, z)["vp"], P.sample_profile(plate, z)["vp"]
    assert np.all(vr < vp5)
    assert _mantle(ridge, 5)["vp"].mean() < _mantle(plate, 5)["vp"].mean()


def test_older_plate_is_faster_in_the_lid():
    young = P.sample_profile(P.reference_profile("oceanic_plate", age_myr=1, water_depth_km=3), [20.0])["vp"][0]
    old = P.sample_profile(P.reference_profile("oceanic_plate", age_myr=40, water_depth_km=3), [20.0])["vp"][0]
    assert old > young


def test_shallow_vpvs_rule_override():
    rule = {"vpvs": 2.1, "thickness_km": 2.5}
    df = P.reference_profile("oceanic_plate", age_myr=3, water_depth_km=3, overrides={"shallow_vpvs_min": rule})
    s = P.sample_profile(df, np.arange(3.0, 5.5, 0.25))
    assert np.all(s["vp"] / s["vs"] >= 2.1 - 1e-9)
    deep = P.sample_profile(df, [7.0])
    assert deep["vp"][0] / deep["vs"][0] < 2.0


def test_slab_profile_has_no_porous_crust_at_depth():
    df = P.reference_profile("slab", age_myr=5, overrides={"slab_top_km": 40.0, "upper_unit_type": "forearc"})
    assert "mantle_wedge" in set(df["layer"])
    below = df[df["depth_km"] >= 40.0]
    assert below["vp"].min() > 6.0                     # no seafloor layer-2A velocities hung at 40 km
    crust = df[df["layer"] == "slab_crust"]
    assert crust["depth_km"].min() == pytest.approx(40.0)
    assert "+" in df.attrs["prior_id"] and df.attrs["prior_id"].startswith("slab.v1")
    with pytest.raises(ValueError, match="slab_top_km"):
        P.reference_profile("slab", age_myr=5)


def test_plateau_variant_and_continental_defaults():
    hik = P.reference_profile("plateau", overrides={"variant": "hikurangi"})
    gen = P.reference_profile("plateau")
    assert P.moho_depth(hik) < P.moho_depth(gen)
    assert _mantle(hik, 5)["vp"].round(2).eq(8.30).all()
    cont = P.reference_profile("continental_crust")
    assert P.moho_depth(cont) > 30.0
    crust = cont[~cont["layer"].isin(["mantle"])]
    assert crust["vp"].between(5.0, 7.5).all()


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        P.reference_profile("lunar_highlands")
    with pytest.raises(ValueError):
        P.reference_profile("oceanic_plate", overrides={"not_a_key": 1})
    with pytest.raises(ValueError):
        P.reference_profile("other")                      # needs as_type


def test_registry_sources_have_dois_or_are_marked():
    reg = P.load_registry()
    for key, s in reg["sources"].items():
        assert s.get("doi") or s.get("verified") is False, key
    for ut, pr in reg["priors"].items():
        assert pr["sources"] and pr.get("values_check"), ut
        assert all(k in reg["sources"] for k in pr["sources"]), ut


def test_profile_cli(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(LIB)}
    r = subprocess.run([sys.executable, "-m", "seismo_agents.priors", "profile", "oceanic_plate", "--age", "3",
                        "--water", "3", "--csv", str(tmp_path / "p.csv")], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["prior_id"] == "oceanic_plate.v1" and 9.0 <= out["moho_km"] <= 10.0
    assert len(pd.read_csv(tmp_path / "p.csv")) == len(out["profile"])


# ------------------------------------------------------------------------------ imputation
DEPTH = np.array([-2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0])
LAT = np.array([4.5, 5.0, 5.5])
LON = np.array([-150.75, -150.25, -149.75, -149.25])
SURF_KM = -3.0                                   # seafloor 3 km below sea level everywhere


def _toy_model(path: Path) -> xr.Dataset:
    nz, ny, nx = DEPTH.size, LAT.size, LON.size
    rng = np.random.default_rng(0)
    start = np.broadcast_to(np.interp(DEPTH, [0, 3, 10, 30], [1.5, 4.5, 7.2, 7.4])[:, None, None], (nz, ny, nx)).astype(np.float32)
    vp = (start + rng.uniform(0.05, 0.3, (nz, ny, nx))).astype(np.float32)
    res = np.ones((nz, ny, nx), np.float32)
    res[:, :, 0] = 0.0                           # west column: unresolved at all depths
    res[DEPTH >= 15, :, :] = 0.0                 # deep nodes unresolved everywhere
    vp[4, 1, 2] = start[4, 1, 2]                 # resolved but equal to the start -> treated as unresolved
    vp[5, 2, 3] = np.nan                         # missing rock node
    vp[DEPTH < 3, :, :] = np.nan                 # above the seafloor: air/water, not candidates
    vp[1, :, :] = 1.5
    vs = (vp / 1.8).astype(np.float32)
    vs[DEPTH < 3, :, :] = np.nan
    ds = xr.Dataset(
        {"Vp": (("depth", "latitude", "longitude"), vp, {"units": "km/s"}),
         "Vs": (("depth", "latitude", "longitude"), vs, {"units": "km/s"}),
         "Vp_start": (("depth", "latitude", "longitude"), start, {"units": "km/s"}),
         "resolution_p": (("depth", "latitude", "longitude"), res),
         "surface_elevation": (("latitude", "longitude"), np.full((LAT.size, LON.size), SURF_KM, np.float32), {"units": "km"})},
        coords={"depth": DEPTH, "latitude": LAT, "longitude": LON})
    ds.to_netcdf(path)
    return ds


def _toy_region(tmp_path: Path) -> Path:
    cfg = {
        "schema": "seismo-agents/region/1", "region_id": "toy_ocean", "name": "Toy ocean", "signed_off": None,
        "bounds": {"lat_min": 4.0, "lat_max": 6.0, "lon_min": -151.0, "lon_max": -149.0},
        "projection": {"type": "lcc", "lat0": 5.0, "lon0": -150.0, "sp1": 4.5, "sp2": 5.5},
        "time_window": {"start": "2026-01-01T00:00:00Z", "end": "2026-12-31T23:59:59Z"},
        "runs_root": "runs",
        "catalogs": [{"id": "c", "role": "primary", "path": "c.csv", "depth_datum": "sea_level", "licence": "CC BY 4.0"}],
        "velocity": {"start_model": {"id": "toy start", "status": "adopted"},
                     "final_model": {"id": "toy final", "path": "model.nc", "status": "candidate"},
                     "resolution_sense": "higher_is_better", "resolution_threshold": 0.5, "equals_start_tol": 1e-4},
        "tectonic_units": [
            {"id": "west_plate", "type": "oceanic_plate", "age_myr": 3.0,
             "geometry": {"kind": "polygon", "coordinates": [[-151, 4], [-150, 4], [-150, 6], [-151, 6], [-151, 4]]}},
            {"id": "east_plate", "type": "oceanic_plate", "age_myr": 8.0, "default": True, "geometry": {"kind": "default"}}],
        "gates": {"approval_dir": "approvals", "actions": ["merge", "delete", "publish", "doi", "contact", "overwrite"]},
    }
    p = tmp_path / "toy.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


@pytest.fixture
def imputed(tmp_path):
    src = _toy_model(tmp_path / "model.nc")
    cfg = _toy_region(tmp_path)
    out = tmp_path / "out" / "model_imputed.nc"
    summary = P.impute_model(cfg, tmp_path / "model.nc", out, ledger_path=tmp_path / "out" / "ledger.csv")
    with xr.open_dataset(out) as ds:
        res = ds.load()
    return src, res, summary, pd.read_csv(tmp_path / "out" / "ledger.csv"), cfg


def _expected_masks(src: xr.Dataset):
    vp = src["Vp"].values
    below = (DEPTH[:, None, None] >= -SURF_KM) & np.ones(vp.shape, bool)
    unres = (src["resolution_p"].values < 0.5) | (np.abs(vp - src["Vp_start"].values) <= 1e-4)
    vp_cand = (unres | ~np.isfinite(vp)) & below
    # Vs: no Vs_start in the file, and resolution_p stands in for the missing resolution_s
    vs_cand = ((src["resolution_p"].values < 0.5) | ~np.isfinite(src["Vs"].values)) & below
    return vp_cand, vs_cand


def test_impute_fills_only_unresolved_nodes(imputed):
    src, res, summary, ledger, _ = imputed
    vp_cand, vs_cand = _expected_masks(src)
    flag = res["imputed"].values
    assert np.array_equal((flag & 1) > 0, vp_cand)
    assert np.array_equal((flag & 2) > 0, vs_cand)
    assert vp_cand[4, 1, 2] and vp_cand[5, 2, 3]          # equals-start node and missing node filled
    assert not vp_cand[4, 1, 1]                           # an ordinary resolved node is not
    assert np.isfinite(res["Vp"].values[vp_cand]).all()
    # resolved and above-surface nodes are byte-identical to the input
    for var, cand in (("Vp", vp_cand), ("Vs", vs_cand)):
        a, b = src[var].values, res[var].values
        assert a.dtype == b.dtype
        assert a[~cand].tobytes() == b[~cand].tobytes()
    assert summary["counts"]["Vp"]["imputed"] == int(vp_cand.sum())
    assert summary["counts"]["Vp"]["skipped_above_surface"] > 0
    assert summary["warnings"] == [R.NOT_SIGNED]


def test_impute_values_come_from_the_unit_prior(imputed):
    src, res, _, _, _ = imputed
    vp_cand, _ = _expected_masks(src)
    for i, (unit, age) in enumerate([("west_plate", 3.0), ("west_plate", 3.0), ("east_plate", 8.0), ("east_plate", 8.0)]):
        prof = P.reference_profile("oceanic_plate", age_myr=age, water_depth_km=-SURF_KM)
        k = np.flatnonzero(vp_cand[:, 0, i])
        if k.size == 0:
            continue
        want = P.sample_profile(prof, DEPTH[k])["vp"].astype(np.float32)
        np.testing.assert_allclose(res["Vp"].values[k, 0, i], want, rtol=0, atol=1e-6)
    unit_ids = json.loads(res["imputation_unit"].attrs["unit_ids"])
    assert [unit_ids[v] for v in res["imputation_unit"].values[0]] == ["west_plate", "west_plate", "east_plate", "east_plate"]
    sig = res["imputed_sigma_vp"].values
    assert np.isfinite(sig[vp_cand]).all() and np.isnan(sig[~vp_cand]).all()
    assert "oceanic_plate.v1" in res.attrs["imputation_prior_ids"]
    assert res.attrs["imputation_source_model_sha256"]
    assert json.loads(res.attrs["imputation_rule"])["Vp"]


def test_impute_writes_the_ledger(imputed):
    src, res, summary, ledger, _ = imputed
    vp_cand, vs_cand = _expected_masks(src)
    assert list(ledger.columns) == DESIGN_LEDGER
    assert set(ledger["quantity"]) == {"Vp", "Vs"}
    assert set(ledger["reason"]) == {"unresolved", "missing"}
    assert (ledger["prior_id"] == "oceanic_plate.v1").all()
    assert ledger["prior_source"].str.contains("10.").all()
    n_nodes = ledger["location"].str.extract(r"n_nodes=(\d+)")[0].astype(int)
    assert n_nodes[ledger["quantity"] == "Vp"].sum() == int(vp_cand.sum())
    assert n_nodes[ledger["quantity"] == "Vs"].sum() == int(vs_cand.sum())
    miss = ledger[(ledger["quantity"] == "Vp") & (ledger["reason"] == "missing")]
    assert len(miss) == 1 and "lat=5.5000;lon=-149.2500;depth_km=8..8" in miss["location"].iloc[0]
    assert (ledger["prior_sigma"] > 0).all() and ledger["value"].between(1.0, 9.0).all()
    assert summary["ledger_rows"] == len(ledger)


def test_impute_needs_a_threshold_for_higher_is_better(tmp_path):
    _toy_model(tmp_path / "model.nc")
    cfg = R.load_config(_toy_region(tmp_path))
    cfg["velocity"]["resolution_threshold"] = None
    with pytest.raises(ValueError, match="threshold"):
        P.impute_model(cfg, tmp_path / "model.nc", tmp_path / "out.nc")


def test_impute_cli(tmp_path):
    _toy_model(tmp_path / "model.nc")
    cfg = _toy_region(tmp_path)
    env = {**os.environ, "PYTHONPATH": str(LIB)}
    cmd = [sys.executable, "-m", "seismo_agents.priors", "impute-model", str(cfg), str(tmp_path / "model.nc"),
           str(tmp_path / "o.nc"), "--ledger", str(tmp_path / "l.csv")]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["status"] == "pass" and (tmp_path / "l.csv").exists()
    r = subprocess.run(cmd[:5] + [str(tmp_path / "nope.nc"), str(tmp_path / "o2.nc")], capture_output=True, text=True, env=env)
    assert r.returncode == 1 and json.loads(r.stdout)["check_id"] == "PRIORS_IMPUTE_MODEL"
