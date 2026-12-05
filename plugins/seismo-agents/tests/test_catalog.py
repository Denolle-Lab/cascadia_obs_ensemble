"""catalog normalize and summary on synthetic catalogs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures_a2 import run_cli, status_of  # noqa: E402

from seismo_agents import catalog  # noqa: E402


def synthetic_source(n: int = 200, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2019-01-01T00:00:00Z")
    return pd.DataFrame({
        "evid": [f"ev{100000 + i}" for i in range(n)],
        "origin_time": [(t0 + pd.Timedelta(seconds=float(s))).strftime("%Y-%m-%d %H:%M:%S.%f")
                        for s in np.sort(rng.uniform(0, 3.0e7, n))],
        "latitude": rng.uniform(40.0, 48.0, n),
        "longitude": rng.uniform(-131.0, -122.0, n),
        "depth_m": rng.uniform(1000.0, 40000.0, n),
        "mag": rng.uniform(0.5, 4.0, n).round(2),
        "nsta": rng.integers(4, 40, n),
    })


def write_source(df: pd.DataFrame, path: Path, lon_fmt: str = "%.5f") -> None:
    out = df.copy()
    out["latitude"] = out["latitude"].map(lambda v: "%.5f" % v)
    out["longitude"] = out["longitude"].map(lambda v: lon_fmt % v)
    out["depth_m"] = out["depth_m"].map(lambda v: "%.1f" % v)
    out.to_csv(path, index=False)


COLUMNS = {"event_id": "evid", "time": "origin_time", "lat": "latitude", "lon": "longitude",
           "depth_km": "depth_m", "magnitude": "mag", "n_sta": "nsta"}


def small_config(path: Path, **extra) -> Path:
    cfg = {"columns": COLUMNS, "depth_unit": "m", "depth_datum": "sea_level", "mag_type": "ML"}
    cfg.update(extra)
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_normalize_keeps_rows_and_converts_units(tmp_path):
    src = synthetic_source()
    write_source(src, tmp_path / "src.csv")
    cfg = small_config(tmp_path / "cat.yaml")
    code, out = run_cli("catalog", "normalize", cfg, tmp_path / "src.csv", tmp_path / "canon.csv")
    assert code == 0, out
    assert out["rows_in"] == out["rows_out"] == len(src)
    assert status_of(out, "CATALOG_ROWS_PRESERVED") == "pass"
    assert status_of(out, "CATALOG_COORD_PRECISION") == "pass"
    assert status_of(out, "CATALOG_DEPTH_DATUM") == "pass"
    canon = pd.read_csv(tmp_path / "canon.csv", dtype={"event_id": str})
    assert list(canon.columns[:len(catalog.CANONICAL)]) == catalog.CANONICAL
    assert len(canon) == len(src)
    expected_km = src["depth_m"].map(lambda v: float("%.1f" % v)) / 1000.0
    np.testing.assert_allclose(canon["depth_km"], expected_km, rtol=0, atol=1e-9)
    assert canon["time"].str.endswith("Z").all()
    assert set(canon["depth_datum"]) == {"sea_level"}
    assert set(canon["mag_type"]) == {"ML"}
    assert canon["event_id"].tolist() == src["evid"].tolist()


def test_normalize_catches_truncated_longitude(tmp_path):
    src = synthetic_source()
    write_source(src, tmp_path / "src.csv", lon_fmt="%.4g")      # -125.1: 0.1 degree, about 9 km
    cfg = small_config(tmp_path / "cat.yaml")
    code, out = run_cli("catalog", "normalize", cfg, tmp_path / "src.csv", tmp_path / "canon.csv")
    assert code == 2
    assert status_of(out, "CATALOG_COORD_PRECISION") == "fail"
    assert out["verdict"] == "block"
    assert out["rows_in"] == out["rows_out"] == len(src)        # still no row dropped


def test_region_config_entry_and_unknown_datum(tmp_path):
    src = synthetic_source(50)
    write_source(src, tmp_path / "events.csv")
    region = {"region_id": "synthetic", "catalogs": [               # schema-valid entries
        {"id": "other", "path": "x.csv", "role": "reference", "depth_datum": "sea_level", "licence": None,
         "columns": {"event_id": "a", "time": "b", "lat": "c", "lon": "d", "depth_km": "e"}},
        {"id": "main", "path": "events.csv", "role": "primary", "depth_datum": "unknown",
         "licence": "CC-BY-4.0", "columns": COLUMNS}]}
    cfg = tmp_path / "region.yaml"
    cfg.write_text(yaml.safe_dump(region))
    code, out = run_cli("catalog", "normalize", cfg, tmp_path / "events.csv", tmp_path / "c.csv",
                        "--catalog-id", "main", "--set", "depth_unit=m")
    assert code == 0, out
    assert status_of(out, "CATALOG_DEPTH_DATUM") == "warn"      # never assumed (L009/L011)
    assert out["depth_datum"] == ["unknown"]
    assert out["conversions"] == ["depth m -> km"]
    # the entry is also found by matching the source file name
    payload, checks = catalog.normalize(cfg, tmp_path / "events.csv", tmp_path / "c2.csv",
                                        overrides={"depth_unit": "m"})
    assert payload["catalog_id"] == "main"
    canon = pd.read_csv(tmp_path / "c2.csv")
    assert canon["depth_km"].max() <= 40.0


def test_elevation_sign_time_parts_and_inverted_mapping(tmp_path):
    df = pd.DataFrame({"id": ["1", "2", "3"], "yr": [2020, 2020, 2021], "mo": [1, 6, 12],
                       "dy": [1, 15, 31], "hr": [0, 12, 23], "mi": [0, 30, 59],
                       "sec": [0.5, 59.99, 60.0], "la": ["45.12345", "46.54321", "47.00001"],
                       "lo": ["-125.12345", "-126.54321", "-127.00001"],
                       "elev_km": ["-10.5", "-2.25", "1.5"]})
    df.to_csv(tmp_path / "s.csv", index=False)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({
        "columns": {"id": "event_id", "yr": "year", "mo": "month", "dy": "day", "hr": "hour",
                    "mi": "minute", "sec": "second", "la": "lat", "lo": "lon", "elev_km": "depth_km"},
        "depth_positive": "up", "depth_datum": "surface"}))
    payload, checks = catalog.normalize(cfg, tmp_path / "s.csv", tmp_path / "o.csv")
    out = pd.read_csv(tmp_path / "o.csv", dtype={"event_id": str})
    assert out["depth_km"].tolist() == [10.5, 2.25, -1.5]
    assert out["time"].tolist() == ["2020-01-01T00:00:00.500000Z", "2020-06-15T12:30:59.990000Z",
                                    "2022-01-01T00:00:00.000000Z"]
    assert set(out["depth_datum"]) == {"surface"}


def test_ids_in_scientific_notation_fail(tmp_path):
    src = synthetic_source(30)
    src["evid"] = [f"{(12345678 + 7 * i):.6e}" for i in range(len(src))]
    write_source(src, tmp_path / "s.csv")
    cfg = small_config(tmp_path / "c.yaml")
    payload, checks = catalog.normalize(cfg, tmp_path / "s.csv", tmp_path / "o.csv")
    assert {c.check_id: c.status for c in checks}["CATALOG_ID_PRECISION"] == "fail"


def test_unparseable_values_are_kept_and_flagged(tmp_path):
    src = synthetic_source(20)
    write_source(src, tmp_path / "s.csv")
    text = (tmp_path / "s.csv").read_text().splitlines()
    parts = text[3].split(",")
    parts[2] = "not_a_number"                                  # latitude of row 3
    text[3] = ",".join(parts)
    (tmp_path / "s.csv").write_text("\n".join(text) + "\n")
    cfg = small_config(tmp_path / "c.yaml")
    payload, checks = catalog.normalize(cfg, tmp_path / "s.csv", tmp_path / "o.csv")
    st = {c.check_id: c.status for c in checks}
    assert st["CATALOG_PARSE"] == "fail" and st["CATALOG_ROWS_PRESERVED"] == "pass"
    out = pd.read_csv(tmp_path / "o.csv", dtype=str, keep_default_na=False)
    assert len(out) == 20
    assert out.loc[2, "src_latitude"] == "not_a_number"


def test_missing_required_mapping_is_an_error(tmp_path):
    synthetic_source(5).to_csv(tmp_path / "s.csv", index=False)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"columns": {"event_id": "evid", "lat": "latitude"}}))
    code, out = run_cli("catalog", "normalize", cfg, tmp_path / "s.csv", tmp_path / "o.csv")
    assert code == 1
    assert out["checks"][0]["status"] == "error"


def test_precision_check_passes_on_six_significant_digits():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"lat": ["%.6g" % v for v in rng.uniform(40, 48, 300)],
                       "lon": ["%.6g" % v for v in rng.uniform(-131, -122, 300)]})
    res, details = catalog.check_coord_precision(df, "lat", "lon")
    assert res.status == "pass", res.message


def test_summary_counts_fixed_depths_and_duplicates(tmp_path):
    rng = np.random.default_rng(5)
    n = 400
    depth = rng.uniform(0.0, 40.0, n).round(3)
    depth[:40] = 10.0                                           # 10 % at a default depth
    cat = pd.DataFrame({
        "event_id": [f"e{i}" for i in range(n)],
        "time": pd.date_range("2018-06-01", periods=n, freq="3D", tz="UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "lat": rng.uniform(40, 48, n), "lon": rng.uniform(-131, -122, n), "depth_km": depth,
        "depth_datum": "sea_level", "tier": rng.choice(["A", "B", "C"], n),
        "magnitude": rng.uniform(0, 4, n), "mag_type": "ML", "flags": ""})
    cat.loc[n - 1, "event_id"] = "e0"                           # duplicate id
    cat.to_csv(tmp_path / "cat.csv", index=False)
    code, out = run_cli("catalog", "summary", tmp_path / "cat.csv")
    assert code == 2
    assert out["n_events"] == n
    assert status_of(out, "CATALOG_DUPLICATE_IDS") == "fail"
    assert out["duplicate_ids"] == ["e0"]
    assert status_of(out, "CATALOG_FIXED_DEPTHS") == "warn"
    assert out["fixed_depths"]["fixed_values"][0]["depth_km"] == 10.0
    assert out["fixed_depths"]["share_fixed"] == pytest.approx(0.1, abs=0.01)
    assert sum(out["by_year"].values()) == n
    assert sum(out["by_tier"].values()) == n
    assert out["by_depth_datum"] == {"sea_level": n}


def test_fixed_depths_ignore_coarse_but_smooth_rounding():
    rng = np.random.default_rng(9)
    d = pd.Series(rng.uniform(5, 25, 5000).round(1))           # 0.1 km resolution, no spike
    info = catalog.fixed_depth_values(d)
    assert info["fixed_values"] == []
