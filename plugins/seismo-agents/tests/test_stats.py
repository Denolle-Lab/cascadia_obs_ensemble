"""stats seed-spread, block-n and self-pairs on synthetic inputs."""
from __future__ import annotations

import shlex
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures_a2 import by_id, run_cli, status_of  # noqa: E402

from seismo_agents import stats  # noqa: E402

TOY = '''
import argparse, json
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int)
ap.add_argument("--mode")
a = ap.parse_args()
if a.mode == "flip":            # the verdict depends on the seed (planted L091 failure, EXP-159)
    out = {"result": {"verdict": "detected" if a.seed % 3 == 0 else "none", "value": 0.1 * (a.seed % 3) - 0.05}}
elif a.mode == "stable":
    out = {"result": {"verdict": "detected", "value": 1.0 + 1e-4 * a.seed}}
elif a.mode == "crash":
    raise SystemExit(1)
print("log line before the JSON")
print(json.dumps(out))
'''


@pytest.fixture
def toy(tmp_path):
    f = tmp_path / "toy.py"
    f.write_text(TOY)
    return lambda mode: f"{shlex.quote(sys.executable)} {shlex.quote(str(f))} --seed {{seed}} --mode {mode}"


def test_seed_spread_fails_when_verdict_flips(toy):
    code, out = run_cli("stats", "seed-spread", "--cmd", toy("flip"), "--seeds", 6,
                        "--key", "result.value", "--category-key", "result.verdict")
    assert code == 2, out
    assert status_of(out, "STATS_SEED_SPREAD") == "fail"
    assert out["stats"]["category_changes"] is True
    assert out["stats"]["flip_share"] == pytest.approx(1 / 3)
    assert out["stats"]["sign_flip"] is True


def test_seed_spread_passes_when_stable(toy):
    code, out = run_cli("stats", "seed-spread", "--cmd", toy("stable"), "--seeds", 5,
                        "--key", "result.value", "--category-key", "result.verdict",
                        "--spread-tol", 0.01)
    assert code == 0, out
    assert status_of(out, "STATS_SEED_SPREAD") == "pass"
    assert out["stats"]["mean"] == pytest.approx(1.0002)
    assert out["stats"]["max_spread"] == pytest.approx(4e-4)
    assert out["stats"]["min"] == pytest.approx(1.0) and out["stats"]["max"] == pytest.approx(1.0004)


def test_seed_spread_fails_on_spread_and_flip_tolerance(toy):
    check, details = stats.seed_spread(toy("stable"), 5, key="result.value", spread_tol=1e-5)
    assert check.status == "fail"
    # a 1/3 flip share is tolerated when the tolerance allows it
    check, details = stats.seed_spread(toy("flip"), 6, category_key="result.verdict", flip_tol=0.5)
    assert check.status == "pass"


def test_seed_spread_reports_error_when_runs_fail(toy):
    code, out = run_cli("stats", "seed-spread", "--cmd", toy("crash"), "--seeds", 3, "--key", "result.value")
    assert code == 1
    assert status_of(out, "STATS_SEED_SPREAD") == "error"


def test_block_n_reproduces_ar1_neff(tmp_path):
    rng = np.random.default_rng(42)
    n, phi = 20000, 0.6
    x = np.empty(n)
    x[0] = rng.normal()
    eps = rng.normal(size=n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + eps[i]
    expected = n * (1 - phi) / (1 + phi)                         # 5000
    info = stats.n_eff_ar1(x)
    assert info["lag1_r"] == pytest.approx(phi, abs=0.02)
    assert info["n_eff"] == pytest.approx(expected, rel=0.10)
    pd.DataFrame({"k": np.arange(n)[::-1], "v": x[::-1]}).to_csv(tmp_path / "s.csv", index=False)
    code, out = run_cli("stats", "block-n", tmp_path / "s.csv", "--adjacent-corr", "--value", "v", "--order", "k")
    assert code == 0
    assert out["n_eff"] == pytest.approx(info["n_eff"], rel=1e-9)
    assert status_of(out, "STATS_BLOCK_N") == "warn"             # correlated units


def test_block_n_white_noise_is_independent():
    rng = np.random.default_rng(0)
    info = stats.n_eff_ar1(rng.normal(size=5000))
    assert info["n_eff"] == pytest.approx(5000, rel=0.05)


def test_block_n_grid_counts_blocks_and_warns(tmp_path):
    xs, ys = np.meshgrid(np.arange(100.0), np.arange(100.0))
    pd.DataFrame({"x": xs.ravel(), "y": ys.ravel()}).to_csv(tmp_path / "g.csv", index=False)
    code, out = run_cli("stats", "block-n", tmp_path / "g.csv", "--x", "x", "--y", "y",
                        "--coords", "km", "--length-km", 10)
    assert code == 0
    assert out["n_units"] == 10000 and out["n_eff"] == 100
    assert status_of(out, "STATS_BLOCK_N") == "warn"             # units 1 km apart, L = 10 km
    # few, widely spaced units: n_eff < 10 warns too
    info = stats.n_eff_blocks(np.array([0.0, 50.0, 100.0]), np.zeros(3), 10.0)
    assert info["n_eff"] == 3
    assert stats.block_n_check(info).status == "warn"
    info = stats.n_eff_blocks(np.arange(20) * 50.0, np.zeros(20), 10.0)
    assert stats.block_n_check(info).status == "pass"


def test_block_n_degrees_projection():
    lon = np.array([-125.0, -125.0 + 1.0 / np.cos(np.radians(45.0))])
    lat = np.array([45.0, 45.0])
    x, y = stats.to_km(lon, lat)
    assert x[1] - x[0] == pytest.approx(stats.KM_PER_DEG, rel=1e-6)
    x, y = stats.to_km(np.array([179.5, -179.5]), np.array([0.0, 0.0]))   # across the antimeridian
    assert abs(x[1] - x[0]) == pytest.approx(stats.KM_PER_DEG, rel=1e-6)


DTCC = """# 101 102 0.0
STA1 0.012 0.85 P
STA2 -0.020 0.91 S
# 103 103 0.0
STA1 0.000 1.00 P
# 104 105 0.0
STA3 0.031 0.77 P
# 102 101 0.0
STA1 -0.012 0.85 P
# 106 107 0.0
STA2 0.005 0.80 P
"""


def test_self_pairs_catches_self_and_reversed_duplicate(tmp_path):
    (tmp_path / "dt.cc").write_text(DTCC)
    code, out = run_cli("stats", "self-pairs", tmp_path / "dt.cc")
    assert code == 2
    assert status_of(out, "STATS_SELF_PAIRS") == "fail"
    assert status_of(out, "STATS_DUPLICATE_PAIRS") == "fail"
    assert out["n_pairs"] == 5 and out["n_self_pairs"] == 1
    assert out["self_pairs"][0]["id1"] == "103"
    assert {(d["id1"], d["id2"]) for d in out["duplicate_pairs"]} == {("101", "102"), ("102", "101")}
    assert out["verdict"] == "block"


def test_self_pairs_csv_clean_and_coincident_hypocentres(tmp_path):
    pd.DataFrame({"evid1": ["1", "2", "3"], "evid2": ["2", "3", "4"]}).to_csv(tmp_path / "p.csv", index=False)
    pd.DataFrame({"event_id": ["1", "2", "3", "4"], "lat": [45.1, 45.2, 45.3, 45.3],
                  "lon": [-125.1, -125.2, -125.3, -125.3], "depth_km": [5.0, 6.0, 7.0, 7.0]}
                 ).to_csv(tmp_path / "cat.csv", index=False)
    code, out = run_cli("stats", "self-pairs", tmp_path / "p.csv")
    assert code == 0
    assert status_of(out, "STATS_SELF_PAIRS") == "pass"
    assert status_of(out, "STATS_COINCIDENT_PAIRS") == "not_applicable"
    code, out = run_cli("stats", "self-pairs", tmp_path / "p.csv", "--catalog", tmp_path / "cat.csv")
    assert code == 0
    assert status_of(out, "STATS_COINCIDENT_PAIRS") == "warn"   # events 3 and 4 coincide
    assert out["coincident_pairs"][0]["id1"] == "3"


def test_self_pairs_normalises_numeric_ids():
    pairs = pd.DataFrame({"id1": ["007", "8"], "id2": ["7", "9"], "line": [1, 2]})
    checks, details = stats.self_pairs_checks(pairs)
    assert by_id(checks, "STATS_SELF_PAIRS").status == "fail"
