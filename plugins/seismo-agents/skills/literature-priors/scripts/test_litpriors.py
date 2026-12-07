"""Tests for litpriors.py on synthetic data with planted answers (no project data).

Run: cd <plugin> && PYTHONPATH=lib pytest -q skills/literature-priors/scripts/test_litpriors.py
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
PLUGIN = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PLUGIN / "lib"))

import litpriors as lp  # noqa: E402

KNOW = PLUGIN / "knowledge" / "literature-priors"


def write_checks(path: Path, rows: list[dict]) -> Path:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=lp.CHECK_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in lp.CHECK_COLUMNS})
    return path


def chk(check_id, site, metric, gate="STOP", stage="catalog", bound="range", pl="", ph="", hl="", hh="", **kw):
    d = dict(check_id=check_id, prior_id=kw.pop("prior_id", check_id.split("@")[0]), gate=gate, stage=stage,
             site=site, metric=metric, bound=bound, pass_lo=pl, pass_hi=ph, hard_lo=hl, hard_hi=hh,
             stratum=kw.pop("stratum", "all"), datum=kw.pop("datum", "bsf"), units=kw.pop("units", "km"),
             if_missing=kw.pop("if_missing", "ERROR"))
    d.update(kw)
    return d


# ------------------------------------------------------------------------------------ model
@pytest.fixture()
def toy_model(tmp_path):
    import xarray as xr

    depth = np.arange(-1.0, 30.01, 0.5)
    lat = np.arange(4.5, 5.51, 0.25)
    lon = np.arange(-150.5, -149.49, 0.25)
    vp = np.empty((depth.size, lat.size, lon.size))
    for k, z in enumerate(depth):
        for j, x in enumerate(lon):
            if z < 3.0:
                v = 1.5                      # water to 3 km
            elif x < -150.0 and z >= 9.0:
                v = 8.0                      # west: mantle from 9 km bsl (6 km bsf)
            else:
                v = 6.0                      # crust; east has no mantle at all
            vp[k, :, j] = v
    vs = np.where(vp > 1.6, vp / 1.75, 0.0)
    ds = xr.Dataset({"Vp": (("depth", "latitude", "longitude"), vp),
                     "Vs": (("depth", "latitude", "longitude"), vs)},
                    coords={"depth": depth, "latitude": lat, "longitude": lon})
    p = tmp_path / "model.nc"
    ds.to_netcdf(p)
    topo = xr.Dataset({"elevation": (("latitude", "longitude"), np.full((lat.size, lon.size), -3000.0))},
                      coords={"latitude": lat, "longitude": lon})
    topo["elevation"].attrs["units"] = "m"
    tp = tmp_path / "topo.nc"
    topo.to_netcdf(tp)
    return p, tp


def test_columns_planted_values(toy_model, tmp_path):
    model, topo = toy_model
    rows = [chk("T-tP@east", "east", "tP_vert", stage="model", param="z=10", lat=5.0, lon=-149.75, units="s",
                pl=1.5, ph=1.8, hl=1.4, hh=2.0),
            chk("T-tS@east", "east", "tS_vert", stage="model", param="z=10", lat=5.0, lon=-149.75, units="s",
                pl=2.0, ph=3.5, hl=1.5, hh=4.0),
            chk("T-moho@west", "west", "z_vp", stage="model", param="vp=7.5;zmin=0;zmax=20", lat=5.0, lon=-150.25,
                pl=4, ph=8, hl=2, hh=10, if_missing="FAIL"),
            chk("T-moho@east", "east", "z_vp", stage="model", param="vp=7.5;zmin=0;zmax=20", lat=5.0, lon=-149.75,
                pl=4, ph=8, hl=2, hh=10, if_missing="FAIL"),
            chk("T-mantle@west", "west", "vp_at", stage="model", param="z=10", lat=5.0, lon=-150.25, bound="min",
                pl=7.6, hl=7.3, units="km/s"),
            chk("T-mantle2@west", "west", "vp_at", stage="model", param="below_moho=2", lat=5.0, lon=-150.25,
                bound="min", pl=7.6, hl=7.3, units="km/s"),
            chk("T-mantle2@east", "east", "vp_at", stage="model", param="below_moho=2", lat=5.0, lon=-149.75,
                bound="min", pl=7.6, hl=7.3, units="km/s"),
            chk("T-out", "nowhere", "vp_at", stage="model", param="z=10", lat=20.0, lon=-149.75, bound="min",
                pl=7.6, hl=7.3, units="km/s")]
    c = write_checks(tmp_path / "checks.csv", rows)
    res, code = lp.columns(str(model), str(c), str(tmp_path / "m.csv"), str(topo))
    assert code == 0
    m = pd.read_csv(tmp_path / "m.csv").set_index("check_id")
    assert m.at["T-tP@east", "value"] == pytest.approx(10 / 6.0, abs=1e-3)
    assert m.at["T-tS@east", "value"] == pytest.approx(10 / (6.0 / 1.75), abs=1e-3)
    # crossing of 7.5 between 8.5 (6.0) and 9.0 (8.0) km bsl: 8.875 bsl = 5.875 bsf
    assert m.at["T-moho@west", "value"] == pytest.approx(5.875, abs=0.02)
    assert m.at["T-moho@east", "status"] == "missing"
    # mantle sampled 2 km below the column's own Moho proxy; a column with no Moho gives no mantle value
    assert m.at["T-mantle2@west", "value"] == pytest.approx(8.0)
    assert m.at["T-mantle2@east", "status"] == "missing"
    assert m.at["T-mantle@west", "value"] == pytest.approx(8.0)
    assert m.at["T-out", "status"] == "error"
    assert json.loads(m.at["T-tP@east", "seafloors_km"]) == {"grid": 3.0, "model_water": 3.0}
    assert m.at["T-tP@east", "primary_variant"] == "bilinear/grid/rock"


# ---------------------------------------------------------------------------------- catalog
def toy_catalog(tmp_path) -> Path:
    rng = np.random.default_rng(1)
    n = 60
    near = pd.DataFrame({"event_id": [f"n{i}" for i in range(n)], "lat": 5.0, "lon": -150.0,
                         "depth_km": 3.0 + rng.uniform(1, 5, n), "depth_datum": "sea_level",
                         "surface_km": -3.0, "unit": "plate", "dist_min_km": 5.0, "tier": "A"})
    far = pd.DataFrame({"event_id": [f"f{i}" for i in range(n)], "lat": 5.0, "lon": -150.0,
                        "depth_km": 3.0 + rng.uniform(20, 30, n), "depth_datum": "sea_level",
                        "surface_km": -3.0, "unit": "plate", "dist_min_km": 60.0, "tier": "C"})
    unk = pd.DataFrame({"event_id": ["u0"], "lat": 5.0, "lon": -150.0, "depth_km": 5.0, "depth_datum": "unknown",
                        "surface_km": -3.0, "unit": "plate", "dist_min_km": 5.0, "tier": "A"})
    p = tmp_path / "cat.csv"
    pd.concat([near, far, unk]).to_csv(p, index=False)
    return p


def test_catalog_metrics_strata_and_todo(tmp_path):
    cat = toy_catalog(tmp_path)
    rows = [chk("C-share", "plate", "share_deeper", param="limit=16", selection="unit=plate", bound="max",
                ph=5, hh=10, units="%"),
            chk("C-share@near15", "plate", "share_deeper", param="limit=16", selection="unit=plate", stratum="near15",
                bound="max", ph=5, hh=10, units="%", prior_id="C-share"),
            chk("C-med@far30", "plate", "median_depth", selection="unit=plate", stratum="far30", pl=0, ph=10, hl=0,
                hh=15),
            chk("C-within", "plate", "share_within", param="lo=0;hi=6", selection="unit=plate;tier in A",
                bound="min", pl=85, hl=70, units="%"),
            chk("C-todo", "plate", "median_depth", selection="TODO: define", pl=0, ph=1, hl=0, hh=2),
            chk("C-small", "plate", "median_depth", selection="unit=plate;dist_min_km<1", pl=0, ph=1, hl=0, hh=2)]
    c = write_checks(tmp_path / "checks.csv", rows)
    res, code = lp.catalog(str(cat), str(c), str(tmp_path / "m.csv"), context_out=str(tmp_path / "ctx.csv"))
    m = pd.read_csv(tmp_path / "m.csv").set_index("check_id")
    assert m.at["C-share", "value"] == pytest.approx(50.0)
    assert m.at["C-share", "n"] == 120                      # the unknown-datum event is not converted
    assert "unknown depth datum" in m.at["C-share", "note"]
    assert m.at["C-share@near15", "value"] == pytest.approx(0.0)
    assert 20 <= m.at["C-med@far30", "value"] <= 30
    assert m.at["C-within", "value"] == pytest.approx(100.0)
    assert m.at["C-todo", "status"] == "error"
    assert m.at["C-small", "status"] == "insufficient"
    ctx = pd.read_csv(tmp_path / "ctx.csv").set_index("site")
    assert ctx.at["plate", "share_no_station_15km"] == pytest.approx(60 / 121)


def test_paired_offsets_and_datum_guard(tmp_path):
    cat = toy_catalog(tmp_path)
    pairs = pd.DataFrame({"depth_ours_km": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
                          "depth_ref_km": [4, 5, 6, 7, 8, 9, 10, 11, 12, 13], "segment": ["W"] * 10,
                          "datum": "bsl"})
    pairs.to_csv(tmp_path / "pairs.csv", index=False)
    rows = [chk("P-ok", "s", "paired_median_offset", selection="segment=W", datum="bsl", pl=-2, ph=2, hl=-4, hh=4),
            chk("P-bad", "s", "paired_median_offset", datum="bsf", pl=-2, ph=2, hl=-4, hh=4)]
    c = write_checks(tmp_path / "checks.csv", rows)
    lp.catalog(str(cat), str(c), str(tmp_path / "m.csv"),
               pairs=[f"P-ok={tmp_path / 'pairs.csv'}", f"P-bad={tmp_path / 'pairs.csv'}"])
    m = pd.read_csv(tmp_path / "m.csv").set_index("check_id")
    assert m.at["P-ok", "value"] == pytest.approx(1.0)
    assert m.at["P-bad", "status"] == "error" and "datum" in m.at["P-bad", "note"]


# ------------------------------------------------------------------------------------ score
def run_score(tmp_path, rows, metrics, parent=None, ctx=None, e4=None):
    c = write_checks(tmp_path / "checks.csv", rows)
    pd.DataFrame(metrics).to_csv(tmp_path / "m.csv", index=False)
    par = None
    if parent is not None:
        pd.DataFrame(parent).to_csv(tmp_path / "parent.csv", index=False)
        par = [str(tmp_path / "parent.csv")]
    cx = None
    if ctx is not None:
        pd.DataFrame(ctx).to_csv(tmp_path / "ctx.csv", index=False)
        cx = str(tmp_path / "ctx.csv")
    res, code = lp.score(str(c), [str(tmp_path / "m.csv")], str(tmp_path / "v.csv"), par, cx, e4,
                         str(tmp_path / "checks.json"))
    return res, code, pd.read_csv(tmp_path / "v.csv", keep_default_na=False).set_index("check_id")


def test_bands_and_s2_stop(tmp_path):
    rows = [chk("A", "x", "median_depth", pl=0, ph=3, hl=-1, hh=4), chk("B", "x", "median_depth", pl=0, ph=3, hl=-1, hh=4)]
    res, code, v = run_score(tmp_path, rows, [{"check_id": "A", "value": 2.0, "n": 50},
                                              {"check_id": "B", "value": 9.0, "n": 50}])
    assert v.at["A", "band"] == "PASS" and v.at["B", "band"] == "FAIL"
    assert v.at["B", "outcome"] == "STOP" and "S2" in v.at["B", "rule"]
    assert res["verdict"] == "STOP" and code == 2
    cj = json.loads((tmp_path / "checks.json").read_text())
    assert cj["verdict"] == "block"


def test_s3_two_marginals_same_direction(tmp_path):
    rows = [chk("M1", "x", "tP_vert", stage="model", pl=1, ph=2, hl=0.5, hh=2.5, units="s"),
            chk("M2", "x", "tS_vert", stage="model", pl=2, ph=3, hl=1.5, hh=3.5, units="s"),
            chk("M3", "y", "tP_vert", stage="model", pl=1, ph=2, hl=0.5, hh=2.5, units="s")]
    res, _, v = run_score(tmp_path, rows, [{"check_id": "M1", "value": 2.2}, {"check_id": "M2", "value": 3.2},
                                           {"check_id": "M3", "value": 2.2}])
    assert v.at["M1", "outcome"] == "STOP" and "S3" in v.at["M1", "rule"]
    assert v.at["M3", "outcome"] == "EXPLAIN"          # a single marginal at another site
    assert res["verdict"] == "STOP"


def test_sampling_sensitivity_downgrades_fail(tmp_path):
    rows = [chk("M1", "x", "tS_vert", stage="model", pl=2, ph=3, hl=1.5, hh=3.5, units="s")]
    _, _, v = run_score(tmp_path, rows, [{"check_id": "M1", "value": 3.7, "value_min": 3.4, "value_max": 3.9}])
    assert v.at["M1", "band"] == "MARGINAL"            # one sampling variant lies inside the hard window
    _, _, v = run_score(tmp_path, rows, [{"check_id": "M1", "value": 3.7, "value_min": 3.6, "value_max": 3.9}])
    assert v.at["M1", "band"] == "FAIL"
    rows = [chk("M2", "x", "tP_vert", stage="model", pl=1, ph=2, hl=0.5, hh=2.5, units="s")]
    _, _, v = run_score(tmp_path, rows, [{"check_id": "M2", "value": 2.53}])
    assert v.at["M2", "band"] == "MARGINAL"            # default P sensitivity 0.05 s
    _, _, v = run_score(tmp_path, rows, [{"check_id": "M2", "value": 0.4}])
    assert v.at["M2", "band"] == "FAIL" and v.at["M2", "direction"] == "fast"


def test_s4_explain_model_prior_with_far_events(tmp_path):
    rows = [chk("MX", "x", "z_vp", gate="EXPLAIN", stage="model", pl=4, ph=8, hl=2, hh=10, if_missing="FAIL")]
    m = [{"check_id": "MX", "value": float("nan"), "status": "missing"}]
    _, _, v = run_score(tmp_path, rows, m, ctx=[{"site": "x", "n_events": 100, "share_no_station_15km": 0.9}])
    assert v.at["MX", "band"] == "FAIL" and v.at["MX", "outcome"] == "STOP" and "S4" in v.at["MX", "rule"]
    _, _, v = run_score(tmp_path, rows, m, ctx=[{"site": "x", "n_events": 100, "share_no_station_15km": 0.1}])
    assert v.at["MX", "outcome"] == "EXPLAIN"


def test_s5_regression(tmp_path):
    rows = [chk("A", "x", "median_depth", pl=0, ph=3, hl=-1, hh=4)]
    res, _, v = run_score(tmp_path, rows, [{"check_id": "A", "value": 3.5}], parent=[{"check_id": "A", "value": 1.0}])
    assert "S5" in v.at["A", "rule"] and v.at["A", "outcome"] == "STOP"


def test_e4_needs_passing_model_and_confirmation(tmp_path):
    rows = [chk("C", "p", "share_deeper", bound="max", ph=5, hh=10, units="%", model_sites="col"),
            chk("C@near15", "p", "share_deeper", bound="max", ph=5, hh=10, units="%", stratum="near15",
                prior_id="C", model_sites="col"),
            chk("MC", "col", "tP_vert", stage="model", pl=1, ph=2, hl=0.5, hh=2.5, units="s")]
    met = [{"check_id": "C", "value": 40}, {"check_id": "C@near15", "value": 1}, {"check_id": "MC", "value": 1.5}]
    res, _, v = run_score(tmp_path, rows, met)
    assert v.at["C", "outcome"] == "STOP" and "E4 candidate" in v.at["C", "note"]
    res, code, v = run_score(tmp_path, rows, met, e4="p")
    assert v.at["C", "outcome"] == "EXPLAIN" and "E4" in v.at["C", "rule"]
    assert res["verdict"] == "EXPLAIN" and code == 0
    met[2]["value"] = 3.0                                 # the model column fails: E4 closes
    _, _, v = run_score(tmp_path, rows, met, e4="p")
    assert v.at["C", "outcome"] == "STOP" and "E4 closed" in v.at["C", "note"]


def test_missing_metric_unknown_datum_and_unvalidated(tmp_path):
    rows = [chk("A", "x", "median_depth", pl=0, ph=3, hl=-1, hh=4),
            chk("B", "x", "median_depth", pl=0, ph=3, hl=-1, hh=4, datum="unknown"),
            chk("C", "y", "median_depth", pl=0, ph=3, hl=-1, hh=4),
            chk("D", "x", "vp_at", gate="DIAGNOSTIC", stage="model", pl=2, ph=4, hl=1.5, hh=4.5, units="km/s")]
    res, code, v = run_score(tmp_path, rows, [{"check_id": "B", "value": 1.0},
                                              {"check_id": "C", "value": float("nan"), "status": "insufficient"},
                                              {"check_id": "D", "value": 6.0}])
    assert v.at["A", "band"] == "NOT_RUN" and v.at["A", "outcome"] == "WAIT"
    assert v.at["B", "band"] == "ERROR"
    assert v.at["C", "band"] == "UNVALIDATED" and res["unvalidated_sites"] == ["y"]
    assert v.at["D", "outcome"] == "PASS" and "D" in res["diagnostic_flags"]
    assert res["verdict"] == "WAIT" and code == 2


# ------------------------------------------------------------------------- tables and debt
def test_shipped_cascadia_tables_validate():
    res, code = lp.validate(str(KNOW / "cascadia_priors.csv"), str(KNOW / "cascadia_checks.csv"))
    assert code == 0, res["errors"]
    assert res["summary"]["priors"] == 59


def test_validate_rejects_memory_level_and_weak_stop(tmp_path):
    p = tmp_path / "p.csv"
    base = {c: "x" for c in lp.PRIOR_REQUIRED}
    rows = [dict(base, prior_id="A", gate="STOP", stage="catalog", confidence="high", datum="bsf",
                 source_level="memory", paper_locators="Fig. 2"),
            dict(base, prior_id="B", gate="STOP", stage="catalog", confidence="medium", datum="bsf",
                 source_level="abstract", paper_locators="abstract")]
    pd.DataFrame(rows).to_csv(p, index=False)
    res, code = lp.validate(str(p))
    assert code == 2
    assert any("A:" in e and "L6" in e for e in res["errors"])
    assert any("B:" in e and "E1" in e for e in res["errors"])


def test_debt_lists_cited_papers_without_rows(tmp_path):
    bib = tmp_path / "refs.bib"
    bib.write_text("@article{hutch2023,\n  author = {Hutchinson, J. and Others, A.},\n  year = {2023},\n}\n"
                   "@article{nobody2020,\n  author = {Nobody, N.},\n  year = {2020},\n}\n")
    res, _ = lp.debt(str(KNOW / "cascadia_priors.csv"), [str(bib)])
    keys = {r["key"] for r in res["open"]}
    assert keys == {"nobody2020"}


def test_cli_prints_json_and_exit_code(tmp_path):
    out = subprocess.run([sys.executable, str(HERE / "litpriors.py"), "validate", str(KNOW / "cascadia_priors.csv")],
                         capture_output=True, text=True, env={"PYTHONPATH": str(PLUGIN / "lib"), "PATH": "/usr/bin"})
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["summary"]["priors"] == 59


def _onshore_model(tmp_path, z0, name):
    """Land site at +1.5 km: 2 km of 3.0 km/s over 6.0 km/s, from the ground down (exact tP(10 km) = 2.00 s)."""
    import xarray as xr

    depth = np.round(np.arange(z0, 30.001, 0.1), 3)
    lat = np.arange(4.5, 5.51, 0.25)
    lon = np.arange(-150.5, -149.49, 0.25)
    v1 = np.where(depth < 0.5, 3.0, 6.0)
    vp = np.broadcast_to(v1[:, None, None], (depth.size, lat.size, lon.size)).copy()
    ds = xr.Dataset({"Vp": (("depth", "latitude", "longitude"), vp),
                     "Vs": (("depth", "latitude", "longitude"), vp / 1.75)},
                    coords={"depth": depth, "latitude": lat, "longitude": lon})
    p = tmp_path / f"{name}.nc"
    ds.to_netcdf(p)
    topo = xr.Dataset({"elevation": (("latitude", "longitude"), np.full((lat.size, lon.size), 1500.0))},
                      coords={"latitude": lat, "longitude": lon})
    topo["elevation"].attrs["units"] = "m"
    tp = tmp_path / f"{name}_topo.nc"
    topo.to_netcdf(tp)
    return p, tp


def test_columns_onshore_start_at_the_ground(tmp_path):
    # the column starts at the solid surface (1.5 km above sea level), not at sea level: 2/3 + 8/6 = 2.00 s.
    # Clamping the surface at sea level gave 1.75 s (13 % fast) with status ok.
    model, topo = _onshore_model(tmp_path, -2.0, "land")
    rows = [chk("T-tP@land", "land", "tP_vert", stage="model", param="z=10", lat=5.0, lon=-150.0, pl=1.9, ph=2.1,
                hl=1.8, hh=2.2, units="s")]
    c = write_checks(tmp_path / "checks.csv", rows)
    res, code = lp.columns(str(model), str(c), str(tmp_path / "m.csv"), str(topo))
    assert code == 0
    m = pd.read_csv(tmp_path / "m.csv").set_index("check_id")
    assert m.at["T-tP@land", "value"] == pytest.approx(2.00, abs=0.02)
    assert "above the model top" not in str(m.at["T-tP@land", "note"])
    # a model whose top is at sea level, under ground at +1.5 km: the gap is reported
    model2, topo2 = _onshore_model(tmp_path, 0.0, "land_cut")
    res, code = lp.columns(str(model2), str(c), str(tmp_path / "m2.csv"), str(topo2))
    m2 = pd.read_csv(tmp_path / "m2.csv").set_index("check_id")
    assert "above the model top" in str(m2.at["T-tP@land", "note"])
