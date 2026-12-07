"""report: self-contained HTML with header, checks, verdict, tables and claims sections."""
from __future__ import annotations

import json
import re

from seismo_agents import battery as B
from seismo_agents import report as R


def test_report_planted_with_claims(toy, tmp_path):
    run = toy.run_dir("planted")
    B.run_battery(run.run_dir, run.config_path, reference=toy.reference, include_external=False)
    claims = {"can_claim": ["Epicentres are stable to 2 km."],
              "cannot_claim": ["Depths beneath the outer stations."],
              "limitations": ["One near station per event."],
              "reproduction": ["python -m seismo_agents.battery run RUN --config toy.yaml"]}
    cp = tmp_path / "claims.json"
    cp.write_text(json.dumps(claims))
    res = R.render_html(run.run_dir, cp)
    page = (run.run_dir / "report.html").read_text()
    assert res["verdict"] == "block" and res["claims_provided"] and res["missing_sections"] == []
    assert "Verdict: block" in page and "DEPTH_ABOVE_SURFACE" in page and "L022" in page
    assert "What we cannot claim" in page and "Depths beneath the outer stations." in page
    assert "outputs/catalog.csv" in page and "abc1234" in page and "toy" in page
    assert page.count("data:image/png;base64,") == 2
    # self-contained: no external scripts, styles or images
    assert not re.search(r"(src|href)=['\"]https?://", page)


def test_report_without_claims_or_checks(toy, cli):
    run = toy.run_dir("clean")
    code, out = cli("report", "html", run.run_dir)
    assert code == 0 and out["verdict"] is None and not out["claims_provided"]
    page = (run.run_dir / "report.html").read_text()
    assert "Run the battery first" in page
    assert page.count("Not provided.") == 4 and "claims.json not provided" in page
    B.run_battery(run.run_dir, run.config_path, reference=toy.reference, include_external=False)
    out = R.render_html(run.run_dir, out=run.run_dir / "r2.html")
    assert out["verdict"] == "clear" and "Verdict: clear" in (run.run_dir / "r2.html").read_text()
