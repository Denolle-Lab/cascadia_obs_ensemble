"""depth: above-surface, station-trend, no-clamp, model-controlled, bimodal-offset (synthetic truth)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from seismo_agents import depth as D


# ------------------------------------------------------------------ above-surface
def _slope_catalog(toy):
    """Events between coarse nodes of a steep surface: 'below' sit 0.2 km under the true surface but
    closer to the lower node (nearest-node lookup puts them 0.6 km above); 'above' sit 1 km above."""
    rows = []
    for k in (-2, -1, 0, 1):
        lon = toy.lon0 + 0.1 * k + 0.04
        s = -3.0 + 20.0 * (lon - toy.lon0)                 # true surface elevation (km)
        rows.append(dict(event_id=f"B{k + 2}", lat=toy.lat0 + 0.05, lon=lon, depth_km=-s + 0.2,
                         depth_datum="sea_level", unit="u1"))
        rows.append(dict(event_id=f"A{k + 2}", lat=toy.lat0 + 0.05, lon=lon, depth_km=-s - 1.0,
                         depth_datum="sea_level", unit="u2"))
    return pd.DataFrame(rows)


def test_above_surface_bilinear_not_nearest(toy, tmp_path):
    grid = D.load_grid2d(toy.surface_grid(tmp_path / "slope.nc", "slope", units="m"))
    cat = _slope_catalog(toy)
    res = D.above_surface(cat, grid, tol_km=0.1, out=tmp_path / "above.csv")
    assert res.status == "fail" and res.severity == "critical"
    assert res.value == 4
    assert set(res.details["above_ids"]) == {"A0", "A1", "A2", "A3"}
    assert res.details["per_unit"]["u1"]["n_above"] == 0
    assert abs(res.details["per_unit"]["u2"]["median_height_above_km"] - 1.0) < 1e-6
    # the same events judged by nearest-node lookup would be wrongly flagged
    below = cat[cat.event_id.str.startswith("B")]
    s_nn = D.sample_nearest(grid, below.lat, below.lon)
    assert np.all(-below.depth_km.to_numpy() - s_nn > 0.1)
    assert pd.read_csv(tmp_path / "above.csv").shape[0] == 4


def test_above_surface_pass_units_and_datum(toy, tmp_path):
    grid = D.load_grid2d(toy.surface_grid(tmp_path / "slope_km.nc", "slope", units="km"))
    cat = _slope_catalog(toy)
    cat = cat[cat.event_id.str.startswith("B")]
    res = D.above_surface(cat, grid)
    assert res.status == "pass"
    # depths below the surface: a negative depth is above the surface without any grid
    cat2 = pd.DataFrame(dict(event_id=["s1", "s2"], lat=[0, 0], lon=[0, 0], depth_km=[2.0, -0.5],
                             depth_datum="surface"))
    r2 = D.above_surface(cat2, None)
    assert r2.status == "fail" and r2.value == 1


def test_above_surface_unknown_datum_and_domain_top(toy, tmp_path):
    grid = D.load_grid2d(toy.surface_grid(tmp_path / "flat.nc", "flat"))
    # 1 km below sea level in 3 km of water: above the seafloor if read below sea level, fine if
    # read below the surface -> ambiguous, warn
    cat = pd.DataFrame(dict(event_id=["u1", "u2"], lat=[toy.lat0] * 2, lon=[toy.lon0] * 2,
                            depth_km=[1.0, 6.0], depth_datum="unknown"))
    res = D.above_surface(cat, grid)
    assert res.status == "warn" and res.details["n_ambiguous_datum"] == 1
    cat = pd.DataFrame(dict(event_id=["t1", "t2", "t3"], lat=[toy.lat0] * 3, lon=[toy.lon0] * 3,
                            depth_km=[4.0, 4.0, 8.0], depth_datum="sea_level"))
    res = D.above_surface(cat, grid, domain_top=4.0)
    assert res.status == "warn" and res.details["domain_top"]["n_at_top"] == 2


def test_above_surface_needs_surface():
    cat = pd.DataFrame(dict(event_id=["a"], lat=[0.0], lon=[0.0], depth_km=[1.0], depth_datum="sea_level"))
    assert D.above_surface(cat, None).status == "error"


def test_above_surface_cli(toy, tmp_path, cli):
    grid = toy.surface_grid(tmp_path / "slope.nc", "slope")
    cpath = tmp_path / "cat.csv"
    _slope_catalog(toy).to_csv(cpath, index=False)
    code, out = cli("depth", "above-surface", cpath, "--surface", grid, "--var", "elevation")
    assert code == 2 and out["status"] == "fail" and out["value"] == 4
    assert out["details"]["n_checked"] == 8


# ------------------------------------------------------------------ station-trend
def test_station_trend_planted_and_clean(toy):
    planted = toy.catalog("planted")
    res = D.station_trend(planted)
    assert res.status == "fail" and res.value > 0.3
    assert res.lesson_ids == ["L038"]
    clean = toy.catalog("clean")
    res = D.station_trend(clean)
    assert res.status == "pass", res.message
    assert {g["group"] for g in res.details["groups"]} >= {"all", "tier=A", "tier=B"}


def test_station_trend_reference_and_small_n(toy):
    cat = toy.catalog("planted")
    # residual against a reference that shares the trend: no trend left
    cat["isotherm_km"] = 6.0 + 0.1 * cat.dist_min_km
    assert D.station_trend(cat, reference_col="isotherm_km").status == "pass"
    ref = toy.independent(cat, "clean")
    res = D.station_trend(cat, reference=ref)
    assert res.status == "pass"
    assert D.station_trend(cat.head(10)).status == "error"


def test_station_trend_by_unit(toy):
    cat = toy.catalog("planted")
    cat["unit"] = np.where(np.arange(len(cat)) < 60, "a", "b")
    res = D.station_trend(cat)
    groups = {g["group"] for g in res.details["groups"]}
    assert "all" not in groups and {"unit=a", "unit=b"} <= groups
    assert res.status == "fail"


# ------------------------------------------------------------------ no-clamp
def test_no_clamp_catches_planted_clamp(toy, tmp_path):
    cat = toy.catalog("planted")
    res = D.no_clamp(cat, out=tmp_path / "clamp.csv")
    assert res.status == "fail" and res.severity == "critical" and res.value == 5
    assert res.details["pile"] == {"value_km": 3.0, "n": 5}
    assert "clamp signature" in res.message


def test_no_clamp_transform_and_manifest(toy):
    cat = toy.catalog("clean")
    assert D.no_clamp(cat).status == "pass"
    # a documented frame transform: catalog = raw + station-elevation shift (m)
    cat2 = cat.copy()
    cat2["shift_m"] = 250.0
    cat2["depth_km"] = cat2.raw_depth_km + 0.25
    assert D.no_clamp(cat2).status == "fail"
    assert D.no_clamp(cat2, transform="add", transform_col="shift_m", col_scale=1e-3).status == "pass"
    man = {"params": {"nll": {"clamp_to_surface": "true"}, "other": 1}}
    res = D.no_clamp(cat, manifest=man)
    assert res.status == "fail" and res.details["manifest_flags"] == ["params.nll.clamp_to_surface=true"]
    assert D.no_clamp(cat, manifest={"params": {"clamp": False}}).status == "pass"
    assert D.no_clamp(cat.drop(columns="raw_depth_km")).status == "error"


def test_no_clamp_cli(toy, tmp_path, cli):
    p = tmp_path / "cat.csv"
    toy.catalog("planted").to_csv(p, index=False)
    code, out = cli("depth", "no-clamp", p)
    assert code == 2 and out["value"] == 5
    q = tmp_path / "clean.csv"
    toy.catalog("clean").to_csv(q, index=False)
    m = tmp_path / "manifest.json"
    m.write_text(json.dumps({"params": {"depth_clamped": "no"}}))
    code, out = cli("depth", "no-clamp", q, "--manifest", m)
    assert code == 0 and out["status"] == "pass"


# ------------------------------------------------------------------ model-controlled
def test_model_controlled_flags_and_interpretation(toy, tmp_path):
    grid = D.load_grid2d(toy.surface_grid(tmp_path / "flat.nc", "flat"))
    cat = pd.DataFrame(dict(event_id=["a", "b", "c", "d"], lat=[toy.lat0] * 4, lon=[toy.lon0] * 4,
                            depth_km=[8.0, 8.0, 13.0, 2.0], depth_datum="sea_level",
                            dist_min_km=[5.0, 9.0, 14.0, 1.0], unit="u"))
    # below the seafloor: 5, 5, 10, -1 km; limits 7.5, 7.5, 15 -> b flagged, d (above) flagged
    res = D.model_controlled(cat, grid, out=tmp_path / "mc.csv")
    assert set(res.details["flagged_ids"]) == {"b", "d"}
    assert res.status == "warn" and abs(res.value - 0.5) < 1e-9
    res = D.model_controlled(cat, grid, interpret_ids={"a", "b"})
    assert res.status == "fail" and res.severity == "critical" and res.details["interpret_flagged"] == ["b"]
    assert D.model_controlled(cat, grid, interpret_ids={"a", "c"}).status == "warn"
    # without a surface the focal depth below the seafloor is unknown -> cannot run
    assert D.model_controlled(cat, None).status == "error"
    clean = toy.catalog("clean")
    assert D.model_controlled(clean, grid).status == "pass"


# ------------------------------------------------------------------ bimodal-offset
def test_bimodal_offset_planted_and_clean(toy, tmp_path):
    cat = toy.catalog("planted")
    pairs = D.paired_offsets(cat, toy.independent(cat, "planted"))
    res = D.bimodal_offset(pairs, out=tmp_path / "strata.csv")
    assert res.status == "fail" and res.value > 10
    assert "must not be applied" in res.message
    assert res.details["spread_dist_km"] > 3
    mu = res.details["gmm2"]["mu"]
    assert abs(mu[0] - 0.5) < 0.5 and abs(mu[1] - 8.0) < 0.5
    clean = toy.catalog("clean")
    res = D.bimodal_offset(D.paired_offsets(clean, toy.independent(clean, "clean")))
    assert res.status == "pass" and res.value < 10


def test_bimodal_without_strata_warns_and_small_n(toy):
    rng = np.random.default_rng(5)
    x = np.r_[rng.normal(0, 0.5, 100), rng.normal(6, 0.5, 100)]
    res = D.bimodal_offset(pd.DataFrame({"offset_km": x}))
    assert res.status == "warn"
    assert D.bimodal_offset(pd.DataFrame({"offset_km": x[:5]})).status == "error"


def test_gmm_em_recovers_mixture():
    rng = np.random.default_rng(3)
    x = np.r_[rng.normal(-2, 1.0, 600), rng.normal(5, 0.5, 400)]
    g = D.gmm2(x)
    assert abs(g["mu"][0] + 2) < 0.15 and abs(g["mu"][1] - 5) < 0.1
    assert abs(g["w"][1] - 0.4) < 0.05
    assert g["bic"] < D.gmm1(x)["bic"]


def test_bimodal_cli_with_reference(toy, tmp_path, cli):
    cat = toy.catalog("planted")
    a, b = tmp_path / "ours.csv", tmp_path / "ref.csv"
    cat.to_csv(a, index=False)
    toy.independent(cat, "planted").to_csv(b, index=False)
    code, out = cli("depth", "bimodal-offset", a, "--reference", b)
    assert code == 2 and out["status"] == "fail"
    json.dumps(out)  # valid JSON throughout (no NaN)


def test_load_grid2d_window_and_lon_convention(toy, tmp_path):
    p = toy.surface_grid(tmp_path / "flat.nc", "flat")
    full = D.load_grid2d(p)
    win = D.load_grid2d(p, bbox=(toy.lat0, toy.lat0, toy.lon0, toy.lon0), margin=0.3)
    assert win["values"].size < full["values"].size
    assert win["lat"].min() <= toy.lat0 <= win["lat"].max()
    # a 0-360 grid sampled with -180..180 longitudes
    g = dict(full, lon=full["lon"] + 360.0)
    assert np.allclose(D.sample_bilinear(g, [toy.lat0], [toy.lon0]), -3.0)
