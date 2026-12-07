"""battery: checks.json on a planted run (verdict block) and a clean run (verdict clear)."""
from __future__ import annotations

import json
import sys

import jsonschema
import pytest

from seismo_agents import battery as B
from seismo_agents._common import CheckResult

CHECKS_SCHEMA = {
    "type": "object",
    "required": ["schema", "run_dir", "region_id", "generated_at", "code_commit", "checks", "summary", "verdict"],
    "properties": {
        "schema": {"const": "seismo-agents/checks/1"},
        "verdict": {"enum": ["block", "caution", "clear"]},
        "summary": {"type": "object", "required": ["pass", "warn", "fail", "not_applicable", "error"]},
        "checks": {"type": "array", "minItems": 1, "items": {
            "type": "object",
            "required": ["check_id", "lesson_ids", "status", "value", "threshold", "unit", "message", "evidence"],
            "properties": {"status": {"enum": ["pass", "warn", "fail", "not_applicable", "error"]},
                           "lesson_ids": {"type": "array", "items": {"type": "string"}},
                           "evidence": {"type": "array", "items": {"type": "string"}}}}},
    },
}

DEPTH_AND_MODEL = {"DEPTH_ABOVE_SURFACE", "DEPTH_NO_CLAMP", "DEPTH_STATION_TREND", "DEPTH_MODEL_CONTROLLED",
                   "DEPTH_BIMODAL_OFFSET", "MODEL_START_SANITY", "MODEL_HYPOCENTRE_SUPPORT",
                   "LOCATE1D_SWAP_TEST", "LOCATE1D_JACKKNIFE"}


def _status(payload):
    return {c["check_id"]: c["status"] for c in payload["checks"]}


def _read(run):
    doc = json.loads((run.run_dir / "checks.json").read_text())
    jsonschema.validate(doc, CHECKS_SCHEMA)
    return doc


def test_battery_planted_blocks(toy):
    run = toy.run_dir("planted")
    payload = B.run_battery(run.run_dir, run.config_path, reference=toy.reference, include_external=False)
    doc = _read(run)
    assert doc == payload
    assert doc["verdict"] == "block"
    st = _status(doc)
    assert DEPTH_AND_MODEL <= set(st)
    for cid in ("DEPTH_ABOVE_SURFACE", "DEPTH_NO_CLAMP", "DEPTH_STATION_TREND", "DEPTH_BIMODAL_OFFSET",
                "MODEL_START_SANITY", "LOCATE1D_SWAP_TEST", "LOCATE1D_JACKKNIFE"):
        assert st[cid] == "fail", cid
    assert st["DEPTH_MODEL_CONTROLLED"] == "warn" and st["MODEL_HYPOCENTRE_SUPPORT"] == "warn"
    assert doc["summary"]["fail"] == 7 and doc["region_id"] == "toy"
    ev = {c["check_id"]: c["evidence"] for c in doc["checks"]}
    assert ev["DEPTH_ABOVE_SURFACE"] == ["checks/above_surface.csv"]
    assert (run.run_dir / ev["DEPTH_ABOVE_SURFACE"][0]).exists()
    assert (run.run_dir / "checks" / "model_audit" / "model_audit_masks.nc").exists()


def test_battery_clean_is_clear(toy):
    run = toy.run_dir("clean")
    B.run_battery(run.run_dir, run.config_path, reference=toy.reference, include_external=False)
    doc = _read(run)
    st = _status(doc)
    assert doc["verdict"] == "clear", {k: v for k, v in st.items() if v != "pass"}
    assert all(v in ("pass", "not_applicable") for v in st.values())
    assert DEPTH_AND_MODEL <= set(st)


def test_battery_not_applicable_and_errors(toy):
    run = toy.run_dir("clean")
    man = run.manifest
    # a tomography stage with no catalog, picks or model in the manifest
    man2 = dict(man, stage="tomography", agent="tomography", inputs=[], outputs=[])
    (run.run_dir / "manifest.json").write_text(json.dumps(man2))
    (run.run_dir / "outputs" / "catalog.csv").unlink()
    cfg = dict(run.config, velocity={}, catalogs=[])
    doc = B.run_battery(run.run_dir, cfg, include_external=False)
    st = _status(doc)
    assert st["DEPTH_ABOVE_SURFACE"] == "not_applicable" and st["LOCATE1D_SWAP_TEST"] == "not_applicable"
    assert st["MODEL_START_SANITY"] == "not_applicable"
    assert doc["verdict"] == "clear"
    # a relocation stage without a catalog cannot be checked: error, and the verdict blocks
    (run.run_dir / "manifest.json").write_text(json.dumps(dict(man2, stage="relocation")))
    doc = B.run_battery(run.run_dir, cfg, include_external=False)
    assert _status(doc)["DEPTH_ABOVE_SURFACE"] == "error" and doc["verdict"] == "block"


def test_battery_missing_manifest_and_priors(toy, monkeypatch):
    run = toy.run_dir("clean")
    (run.run_dir / "manifest.json").unlink()
    monkeypatch.setitem(sys.modules, "seismo_agents.priors", None)   # reference profiles unavailable
    doc = B.run_battery(run.run_dir, run.config_path, include_external=False)
    st = _status(doc)
    assert st["RUN_MANIFEST"] == "error"
    assert st["MODEL_START_SANITY"] == "error"          # cannot run, never pass
    assert doc["verdict"] == "block"


def test_battery_external_hook(toy, monkeypatch):
    import types
    fake = types.ModuleType("seismo_agents.stats")
    fake.battery_checks = lambda rd, manifest, cfg: [CheckResult("STATS_FAKE", "warn", ["L092"], "minor",
                                                                 message="planted")]
    monkeypatch.setitem(sys.modules, "seismo_agents.stats", fake)
    for name in ("catalog", "provenance", "prereg"):
        monkeypatch.setitem(sys.modules, f"seismo_agents.{name}", None)
    run = toy.run_dir("clean")
    doc = B.run_battery(run.run_dir, run.config_path, reference=toy.reference, include_external=True)
    assert _status(doc)["STATS_FAKE"] == "warn" and doc["verdict"] == "caution"


def test_battery_cli(toy, cli):
    run = toy.run_dir("planted")
    code, out = cli("battery", "run", run.run_dir, "--config", run.config_path)
    # without an injected reference the sanity check uses the priors module (or errors without it)
    assert code == 2 and out["verdict"] == "block"
    assert out["checks_json"].endswith("checks.json")
    code, out = cli("battery", "run", run.run_dir / "nope")
    assert code == 1 and out["status"] == "error"
