"""Tests for forward_check.py: exact references, planted forward errors, coverage and error paths.

Run: pixi run --manifest-path <plugin>/pixi.toml pytest -q skills/method-selection/scripts/test_forward_check.py
(from the plugin root). Synthetic models only; no project data.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import forward_check as F  # noqa: E402

from seismo_agents import locate1d as L1D  # noqa: E402

SCRIPT = HERE / "forward_check.py"


def _by_id(results):
    return {r.check_id: r for r in results}


def _geom(zr=0.0):
    return F.geometry(zr, F._floats("0.5,1,2,5,10,20"), F._floats("0,5,10,20,40,80,120,160,200,250"))


def test_reference_homogeneous_half_space():
    m = {"P": L1D.Layered1D([0.0], [6.0]), "S": L1D.Layered1D([0.0], [3.5])}
    g = _geom()
    ref = F.reference_times(m, g)
    v = np.where(ref["phase"] == "P", 6.0, 3.5)
    exact = np.hypot(ref["distance_km"], ref["source_depth_km"] - ref["receiver_depth_km"]) / v
    assert np.allclose(ref["time_s"], exact, atol=2e-6)


def test_identical_times_pass():
    m = {"P": L1D.Layered1D([0.0, 6.0], [5.0, 8.0]), "S": L1D.Layered1D([0.0, 6.0], [2.9, 4.6])}
    ref = F.reference_times(m, _geom())
    res, stats, info = F.compare(ref, ref, F.DEFAULT_TOL)
    assert all(r.status == "pass" for r in res), [(r.check_id, r.status, r.message) for r in res]
    assert info["n_missing"] == 0 and stats["P"]["n"] == stats["S"]["n"] > 0


def test_constant_bias_fails_bias_not_trend():
    m = {"P": L1D.Layered1D([0.0, 6.0], [5.0, 8.0]), "S": L1D.Layered1D([0.0, 6.0], [2.9, 4.6])}
    ref = F.reference_times(m, _geom())
    cand = ref.copy()
    cand.loc[cand["phase"] == "P", "time_s"] += 0.05
    res = _by_id(F.compare(cand, ref, F.DEFAULT_TOL)[0])
    assert res["FORWARD_BIAS_P"].status == "fail"
    assert res["FORWARD_DISTANCE_TREND_P"].status == "pass"      # a constant could be a station term
    assert res["FORWARD_BIAS_S"].status == "pass"


def test_distance_dependent_error_fails_trend():
    """The ray-tracer lesson: an error that grows with distance cannot be absorbed by station terms."""
    m = {"P": L1D.Layered1D([0.0, 6.0], [5.0, 8.0]), "S": L1D.Layered1D([0.0, 6.0], [2.9, 4.6])}
    ref = F.reference_times(m, _geom())
    cand = ref.copy()
    s = cand["phase"] == "S"
    cand.loc[s, "time_s"] += 0.0006 * cand.loc[s, "distance_km"]       # 0.15 s at 250 km
    res = _by_id(F.compare(cand, ref, F.DEFAULT_TOL)[0])
    assert res["FORWARD_DISTANCE_TREND_S"].status == "fail"
    assert res["FORWARD_DISTANCE_TREND_P"].status == "pass"


def test_point_sampled_thin_slow_layer_is_caught():
    """Planted EXP-094 error: the fine stress model read from point values on 2 km nodes."""
    fine = F.stress_model(water_km=2.8, sediment_km=1.0, dz=0.05, max_depth_km=40.0)
    assert (fine.loc[fine["depth_km"] < 2.8, "vs"] == 0).all()
    top = fine[(fine["depth_km"] >= 2.8) & (fine["depth_km"] < 3.3)]
    assert top["vs"].max() < 1.0 and (top["vp"] / top["vs"]).min() > 2.5       # slow, high Vp/Vs top
    nodes = np.arange(0.0, 40.0, 2.0)
    j = np.clip(np.searchsorted(fine["depth_km"].to_numpy(), nodes + 1e-9, side="right") - 1, 0, None)
    coarse = pd.DataFrame({"depth_km": nodes, "vp": fine["vp"].to_numpy()[j], "vs": fine["vs"].to_numpy()[j]})
    # rock continuation: water nodes take the first rock node below, as the point-node builds did (D-B160)
    wet = coarse["depth_km"] < 2.8
    coarse.loc[wet, ["vp", "vs"]] = coarse.loc[~wet, ["vp", "vs"]].iloc[0].to_numpy()
    mf = {ph: L1D.model_from_frame(fine, ph) for ph in ("P", "S")}
    mc = {ph: L1D.model_from_frame(coarse, ph) for ph in ("P", "S")}
    g = F.geometry(2.8, F._floats("0.5,1,2,4,7,10,15,20"), F._floats("0,2,5,10,20,40,80,120,200"))
    ref, cand = F.reference_times(mf, g), F.reference_times(mc, g)
    res = _by_id(F.compare(cand, ref, F.DEFAULT_TOL)[0])
    assert res["FORWARD_COVERAGE"].status == "pass"
    assert res["FORWARD_BIAS_S"].status == "fail" and res["FORWARD_P95_S"].status == "fail"


def test_missing_rows_fail_unless_allowed(tmp_path):
    m = {"P": L1D.Layered1D([0.0], [6.0]), "S": L1D.Layered1D([0.0], [3.5])}
    ref = F.reference_times(m, _geom())
    cand = ref.iloc[:-7].copy()
    assert _by_id(F.compare(cand, ref, F.DEFAULT_TOL)[0])["FORWARD_COVERAGE"].status == "fail"
    res = _by_id(F.compare(cand, ref, F.DEFAULT_TOL, allow_missing=True, out_dir=str(tmp_path))[0])
    assert res["FORWARD_COVERAGE"].status == "warn"
    assert (tmp_path / "forward_check_bins.csv").exists() and len(pd.read_csv(tmp_path / "forward_check_missing.csv")) == 7


def test_cli_round_trip_and_error_exit(tmp_path):
    model = tmp_path / "m.csv"
    pd.DataFrame({"depth_km": [0.0, 6.0], "vp": [5.0, 8.0], "vs": [2.9, 4.6]}).to_csv(model, index=False)
    geom, ref = tmp_path / "g.csv", tmp_path / "r.csv"
    py = sys.executable
    assert subprocess.run([py, SCRIPT, "geometry", "--receiver-depth", "0", "--out", geom]).returncode == 0
    assert subprocess.run([py, SCRIPT, "reference", "--model", model, "--geometry", geom, "--out", ref],
                          capture_output=True).returncode == 0
    p = subprocess.run([py, SCRIPT, "compare", "--candidate", ref, "--reference", ref, "--out-dir", tmp_path / "fc"],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stdout
    out = json.loads(p.stdout)
    assert out["verdict"] == "clear" and (tmp_path / "fc" / "forward_check.json").exists()
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"x": [1.0], "time_s": [1.0]}).to_csv(bad, index=False)
    p = subprocess.run([py, SCRIPT, "compare", "--candidate", bad, "--reference", ref], capture_output=True, text=True)
    assert p.returncode == 1 and json.loads(p.stdout)["checks"][0]["status"] == "error"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
