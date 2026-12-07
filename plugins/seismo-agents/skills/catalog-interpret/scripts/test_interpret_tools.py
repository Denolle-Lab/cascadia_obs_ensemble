"""Tests for the catalog-interpret tools, on synthetic inputs with known answers.

Run: pixi run --manifest-path <plugin>/pixi.toml pytest -q <plugin>/skills/catalog-interpret/scripts
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import erfinv

sys.path.insert(0, str(Path(__file__).resolve().parent))
import interpret_tools as it  # noqa: E402

SCRIPT = Path(__file__).resolve().parent / "interpret_tools.py"


def _cli(*args: str) -> tuple[int, dict]:
    p = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)
    return p.returncode, json.loads(p.stdout)


# ----------------------------------------------------------------------------- thermal
def test_halfspace_midpoint():
    kappa, tm, age = 1e-6, 1350.0, 5.0
    z = 2 * math.sqrt(kappa * age * it.SEC_PER_MYR) * erfinv(0.5) / 1e3
    assert abs(float(it.temperature(z, age, "hsc")) - tm / 2) < 1e-6


def test_isotherm_inverse_both_models():
    for m in ("hsc", "gdh1"):
        for age in (0.5, 5.0, 30.0, 120.0):
            z = it.isotherm_depth(600.0, age, m)
            assert abs(float(it.temperature(z, age, m)) - 600.0) < 0.5


def test_plate_equals_halfspace_when_young_and_linear_when_old():
    p = {"kind": "plate", "Tm": 1350.0, "kappa": 1e-6, "a_km": 95.0}
    z = np.array([2.0, 5.0, 10.0, 20.0])
    young = it.temperature(z, 2.0, "gdh1", params=p)
    hs = it.temperature(z, 2.0, "hsc")
    assert np.max(np.abs(young - hs)) < 1.0
    mid = it.temperature(z, 20.0, "gdh1", params=p)        # plate series branch at 20 Myr, shallow depths
    assert np.max(np.abs(mid - it.temperature(z, 20.0, "hsc"))) < 1.0
    old = it.temperature(47.5, 2000.0, "gdh1")              # steady state: linear
    assert abs(float(old) - 1450.0 / 2) < 1.0


def test_thermal_d90_flags_impossible_and_near_far(tmp_path):
    rng = np.random.default_rng(1)
    n = 200
    far = pd.DataFrame({"depth_km": 3.0 + rng.uniform(20, 30, n), "seafloor_km": 3.0, "age_myr": 3.0,
                        "dist_min_km": 60.0, "unit": "plate"})
    near = pd.DataFrame({"depth_km": 3.0 + rng.uniform(2, 6, n), "seafloor_km": 3.0, "age_myr": 3.0,
                         "dist_min_km": 5.0, "unit": "plate"})
    cat = pd.concat([far, near], ignore_index=True)
    checks, payload = it.thermal_d90(cat, "age_myr", "seafloor_km", group_col="unit", near_km=15.0,
                                     unit_type="oceanic_plate")
    assert checks[0].status == "fail"
    assert "beyond any brittle limit" in checks[0].message and "EXP-169" in checks[0].message
    tab = pd.DataFrame(payload["table"])
    near_row = tab[tab["subset"] != "all_events"].iloc[0]
    assert near_row["band"] in ("PASS", "MARGINAL")


def test_thermal_d90_needs_seafloor_for_sea_level():
    cat = pd.DataFrame({"depth_km": [5.0], "age_myr": [3.0]})
    with pytest.raises(ValueError):
        it.thermal_d90(cat, "age_myr", None, unit_type="oceanic_plate")


def test_thermal_d90_refuses_without_unit_type():
    cat = pd.DataFrame({"depth_km": [5.0], "seafloor_km": [2.0], "age_myr": [3.0]})
    with pytest.raises(ValueError, match="unit type"):
        it.thermal_d90(cat, "age_myr", "seafloor_km")


def _pop(depth_bsf, n, age, unit, seafloor=3.0, **extra):
    rng = np.random.default_rng(7)
    d = np.asarray(depth_bsf, float)
    z = rng.uniform(d.min(), d.max(), n) if d.size == 2 else np.full(n, float(d))
    return pd.DataFrame({"depth_km": seafloor + z, "seafloor_km": seafloor, "age_myr": age, "unit": unit, **extra})


def test_thermal_d90_published_priors_pass():
    """The plugin's own published priors must not be called impossible (plugin-v1 review, seismologist).

    Blanco (CP-BL-2): Ren et al. 2023 p95 11.1 km below the seafloor at about 3 Myr, a transform.
    Gorda (CP-GO-1): seismogenic limit 13-15 km below the seafloor near the front at about 4.5 Myr; pass <= 15 km.
    Ridge-axis events at about 3 km (age 0) and intraslab events at 30-150 km (52 Myr slab)."""
    blanco = _pop([0.0, 11.1 / 0.95], 400, 3.0, "blanco")
    gorda = _pop([0.0, 14.5 / 0.9], 400, 4.5, "gorda")
    ridge = _pop([0.5, 3.0], 200, 0.0, "jdf_ridge")
    slab = _pop([30.0, 150.0], 200, 52.2, "alaska_slab", seafloor=0.0)
    cat = pd.concat([blanco, gorda, ridge, slab], ignore_index=True)
    types = {"blanco": "transform", "gorda": "oceanic_plate", "jdf_ridge": "ridge_axis", "alaska_slab": "slab"}
    bounds = {"gorda": (15.0, 19.0, "CP-GO-1")}
    checks, payload = it.thermal_d90(cat, "age_myr", "seafloor_km", group_col="unit", unit_types=types, bounds=bounds)
    tab = pd.DataFrame(payload["table"]).set_index("group")
    assert checks[0].status == "pass", checks[0].message
    assert "impossible" not in checks[0].message
    for g in ("blanco", "jdf_ridge", "alaska_slab"):
        assert tab.loc[g, "band"] == "not_applicable"
    assert tab.loc["gorda", "band"] == "PASS"
    # without the published bound, plate cooling alone puts the Gorda near-front limit at the margin, never impossible
    checks2, payload2 = it.thermal_d90(_pop([0.0, 13.0 / 0.9], 400, 4.5, "gorda"), "age_myr", "seafloor_km",
                                       group_col="unit", unit_type="oceanic_plate")
    row = pd.DataFrame(payload2["table"]).iloc[0]
    assert row["band"] in ("PASS", "MARGINAL") and not row["impossible"]


def test_thermal_d90_depth_below_basement_and_young_plate():
    cat = _pop(12.0, 50, 5.0, "plate", sediment_km=3.0)
    _, p_sf = it.thermal_d90(cat, "age_myr", "seafloor_km", unit_type="oceanic_plate")
    _, p_bb = it.thermal_d90(cat, "age_myr", "seafloor_km", unit_type="oceanic_plate", sediment_col="sediment_km")
    assert p_bb["table"][0]["d90_bsf_km"] == pytest.approx(p_sf["table"][0]["d90_bsf_km"] - 3.0)
    assert p_bb["table"][0]["T_d90_hsc_C"] < p_sf["table"][0]["T_d90_hsc_C"]
    checks, payload = it.thermal_d90(_pop(8.0, 50, 0.3, "near_ridge"), "age_myr", "seafloor_km",
                                     unit_type="oceanic_plate")
    assert payload["table"][0]["band"] == "not_applicable" and checks[0].status == "not_applicable"


def test_thermal_d90_cli_region_config(tmp_path):
    cfg = tmp_path / "r.yaml"
    cfg.write_text("tectonic_units:\n  - {id: plate, type: oceanic_plate}\n  - {id: slab, type: slab}\n")
    cat = pd.concat([_pop(6.0, 30, 5.0, "plate"), _pop([60.0, 120.0], 30, 40.0, "slab", seafloor=0.0)])
    f = tmp_path / "cat.csv"
    cat.to_csv(f, index=False)
    code, out = _cli("thermal-d90", str(f), "--age-col", "age_myr", "--seafloor-col", "seafloor_km",
                     "--group-col", "unit", "--region-config", str(cfg))
    assert code == 0, out
    bands = {r["group"]: r["band"] for r in out["table"]}
    assert bands == {"plate": "PASS", "slab": "not_applicable"}


# ----------------------------------------------------------------------------- claims
def _register(rows):
    base = {"claim_id": "", "statement": "", "inputs": "", "catalog_version": "v1", "subset": "", "test": "",
            "verdict": "", "status": "", "source": "", "depth_gate": "not_needed", "magnitude_gate": "not_needed",
            "velocity_gate": "not_needed", "notes": ""}
    return pd.DataFrame([{**base, **r} for r in rows]).astype(str)


def test_claims_known_depth_claim_on_failed_gate_fails():
    df = _register([
        {"claim_id": "C1", "inputs": "epicentre;time", "test": "RULES.md#S1", "verdict": "supports",
         "status": "known", "source": "out/s1.json"},
        {"claim_id": "C2", "inputs": "depth", "test": "RULES.md#S2", "verdict": "supports", "status": "known",
         "source": "out/s2.json", "depth_gate": "failed"},
    ])
    checks, summary = it.claims_check(df)
    st = {c.check_id: c.status for c in checks}
    assert st["CLAIMS_INPUT_GATES"] == "fail"
    assert st["CLAIMS_VOCAB"] == "pass"
    assert summary["depth_based"] == 1 and summary["depth_free"] == 1


def test_claims_descriptive_cannot_support_and_known_needs_source():
    df = _register([{"claim_id": "C1", "inputs": "time", "test": "descriptive", "verdict": "supports",
                     "status": "known", "source": ""}])
    st = {c.check_id: c.status for c in it.claims_check(df)[0]}
    assert st["CLAIMS_LOGIC"] == "fail" and st["CLAIMS_SOURCES"] == "fail"


def test_claims_every_version_warns():
    df = _register([
        {"claim_id": "C1", "inputs": "time", "test": "descriptive", "verdict": "descriptive", "status": "pending",
         "catalog_version": "v1"},
        {"claim_id": "C1", "inputs": "time", "test": "descriptive", "verdict": "descriptive", "status": "pending",
         "catalog_version": "v2"},
        {"claim_id": "C2", "inputs": "time", "test": "descriptive", "verdict": "descriptive", "status": "pending",
         "catalog_version": "v1"},
    ])
    st = {c.check_id: c.status for c in it.claims_check(df)[0]}
    assert st["CLAIMS_EVERY_VERSION"] == "warn"


def test_claims_downgrade_cli(tmp_path):
    df = _register([
        {"claim_id": "C1", "inputs": "epicentre;time", "test": "RULES.md#S1", "verdict": "supports",
         "status": "known", "source": "a"},
        {"claim_id": "C2", "inputs": "depth;epicentre", "test": "RULES.md#S2", "verdict": "supports",
         "status": "known", "source": "b", "depth_gate": "passed"},
    ])
    reg = tmp_path / "claims.csv"
    df.to_csv(reg, index=False)
    out = tmp_path / "claims_v2.csv"
    code, res = _cli("claims-downgrade", str(reg), "--version", "v1", "--input", "depth", "--reason", "withdrawn",
                     "--out", str(out))
    assert code == 0 and res["downgraded"] == ["C2"]
    new = pd.read_csv(out, dtype=str, keep_default_na=False)
    row = new.set_index("claim_id").loc["C2"]
    assert row["status"] == "pending" and row["previous_verdict"] == "supports" and row["depth_gate"] == "failed"
    assert new.set_index("claim_id").loc["C1", "status"] == "known"
    code, _ = _cli("claims-downgrade", str(reg), "--version", "v1", "--reason", "x", "--out", str(reg))
    assert code == 1                                         # never overwrite the register


# ----------------------------------------------------------------------------- lint
def test_lint_quantifiers_and_counts():
    hits = it.lint_text("Swarms are shallower in every region.\nSwarms are shallower in 7 of 9 regions.\n")
    q = [h for h in hits if h["kind"] == "quantifier"]
    assert len(q) == 1 and q[0]["line"] == 1


def test_lint_novelty_and_negative_and_code_blocks():
    text = "This is the first catalog of its kind.\n```\nall every never\n```\nWe find no effect of age.\n"
    kinds = sorted(h["kind"] for h in it.lint_text(text))
    assert kinds == ["negative", "novelty"]


# ----------------------------------------------------------------------------- depth-sensitivity
STAT = """
import json, sys
import pandas as pd
d = pd.read_csv(sys.argv[1])
m = float(d["depth_km"].median())
print(json.dumps({"stat": m, "verdict": "deep" if m > 10 else "shallow"}))
"""


def _cat(tmp_path, depth=9.0):
    d = tmp_path / "data"
    d.mkdir()
    cat = pd.DataFrame({"event_id": [f"e{i}" for i in range(50)], "depth_km": depth,
                        "dist_min_km": np.r_[np.full(25, 5.0), np.full(25, 50.0)], "unit": "A",
                        "sig_z_km": 0.5})
    p = d / "cat.csv"
    cat.to_csv(p, index=False)
    s = tmp_path / "stat.py"
    s.write_text(STAT)
    return p, s


def test_depth_sensitivity_flip_shift(tmp_path):
    cat, stat = _cat(tmp_path)
    checks, pay = it.depth_sensitivity(str(cat), f"{sys.executable} {stat} {{catalog}}", str(tmp_path / "w"),
                                       "verdict", key="stat", shifts=[-2, -1, 1, 2, 4], validated_error_km=3.0)
    st = {c.check_id: c.status for c in checks}
    assert pay["baseline_category"] == "shallow"
    assert pay["flip_shift_up_km"] == 2 and pay["flip_shift_down_km"] is None
    assert st["DEPTH_SENS_FLIP_SHIFT"] == "fail"             # flips at 2 km < 3 km validated error
    assert st["DEPTH_SENS_MEASURED"] == "warn"                 # no offsets given
    assert pd.read_csv(cat)["depth_km"].eq(9.0).all()         # input untouched


def test_depth_sensitivity_measured_offsets_by_distance_class(tmp_path):
    cat, stat = _cat(tmp_path, depth=12.0)                    # baseline 'deep'
    off = tmp_path / "offsets.csv"
    pd.DataFrame({"unit": ["A", "A"], "dist_class": ["<=15", ">30"],
                  "median_km": [0.0, 4.0], "worst_km": [0.5, 8.0]}).to_csv(off, index=False)
    checks, pay = it.depth_sensitivity(str(cat), f"{sys.executable} {stat} {{catalog}}", str(tmp_path / "w"),
                                       "verdict", shifts=[], offsets=str(off), group_cols=["unit", "dist_class"],
                                       dist_edges=[15, 30])
    st = {c.check_id: c.status for c in checks}
    assert st["DEPTH_SENS_MEASURED"] == "fail"
    assert pay["flips"].get("measured_worst") == "shallow"


def test_depth_sensitivity_refuses_catalog_folder(tmp_path):
    cat, stat = _cat(tmp_path)
    with pytest.raises(ValueError):
        it.depth_sensitivity(str(cat), f"{sys.executable} {stat} {{catalog}}", str(cat.parent), "verdict")
