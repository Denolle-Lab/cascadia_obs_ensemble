#!/usr/bin/env python
"""F1: collect the fm3d forward checks (1D runs of f1_1d.py, tile runs of f1_tile.py) into one table
(f1_forward_table.csv) and the top-level checks/forward/forward_check.json (verdict per check and overall).

Usage: python f1_collect.py --checks <study>/F/checks/forward --out <study>/F
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

TOL = {"P": (0.02, 0.05), "S": (0.035, 0.0875)}


def rows_from(stats, base):
    out = []
    for ph in ("P", "S"):
        s = (stats or {}).get(ph)
        if not s:
            continue
        b, p = TOL[ph]
        out.append(dict(base, phase=ph, n=s["n"], median_dt=s["median_dt"], p95_abs_dt=s["p95_abs_dt"],
                        max_abs_dt=s["max_abs_dt"], distance_trend_spread_s=s.get("distance_trend_spread_s"),
                        depth_trend_spread_s=s.get("depth_trend_spread_s"),
                        pass_bias=abs(s["median_dt"]) <= b, pass_p95=s["p95_abs_dt"] <= p,
                        pass_distance_trend=(s.get("distance_trend_spread_s") or 0) <= b,
                        pass_depth_trend=(s.get("depth_trend_spread_s") or 0) <= b))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    chk, out = Path(a.checks), Path(a.out)
    rows = []
    for f in sorted((chk / "1d").glob("*/summary.json")):
        j = json.loads(f.read_text())
        m = j["meta"]
        run = f.parent.name
        for ref, r in j["results"].items():
            base = dict(kind="1d", run=run, model=m["model"], rep=m["rep"], dz_v=str(m["dz_v"]), config=m["config"],
                        refine="x".join(map(str, m["refine"])), recip=run.endswith("_recip"), reference=ref,
                        n_nodes=m["n_nodes"], verdict=r.get("verdict"),
                        failing=";".join(k for k, v in (r.get("checks") or {}).items() if v not in ("pass", "not_applicable")))
            rows += rows_from(r.get("stats"), base)
    for f in sorted((chk / "tile_t10_45").glob("*/summary.json")):
        j = json.loads(f.read_text())
        for ref, r in j["results"].items():
            base = dict(kind="tile", run=f"t10_45__{j['cfg']}", model="v0.5.2", rep="top", dz_v="(0.05, 0.25)",
                        config=j["cfg"], refine="5x5", recip=False, reference=ref, n_nodes=j["n_nodes"],
                        verdict=r.get("verdict"),
                        failing=";".join(k for k, v in (r.get("checks") or {}).items() if v not in ("pass", "not_applicable")))
            rows += rows_from(r.get("stats"), base)
    t = pd.DataFrame(rows)
    t.to_csv(out / "f1_forward_table.csv", index=False)
    checks = []
    for (kind, run, ref), g in t.groupby(["kind", "run", "reference"], sort=False):
        ok = bool(g[["pass_bias", "pass_p95", "pass_distance_trend", "pass_depth_trend"]].all().all())
        checks.append(dict(kind=kind, run=run, reference=ref, status="pass" if ok else "fail",
                           stats={r.phase: {k: r[k] for k in ("n", "median_dt", "p95_abs_dt", "max_abs_dt",
                                                              "distance_trend_spread_s", "depth_trend_spread_s")}
                                  for r in g.itertuples()},
                           failing=sorted(set(";".join(g.failing.fillna("")).split(";")) - {""}),
                           evidence=str(chk / ("1d" if kind == "1d" else "tile_t10_45") /
                                        (run if kind == "1d" else run.split("__")[1]))))
    doc = dict(schema="seismo-agents/forward-check-summary/1", generated_at=time.strftime("%Y-%m-%d %H:%M %Z"),
               code="fm3d v0.7 (FMTOMO v1.1, iEarth 2019), gfortran 8.5.0 -O2, sha256 3fb44ca601a8ccb17d19a7432a987e4148198449f66179af8840d9561d7537ff",
               tolerance={"P": {"median_s": 0.02, "p95_s": 0.05}, "S": {"median_s": 0.035, "p95_s": 0.0875},
                          "trend": "spread of distance-bin and depth-bin medians within the median tolerance"},
               references={"own": "exact layered 1D times of fm3d's own B-spline model (solver error)",
                           "target": "exact layered 1D times of the intended model (solver + representation error)",
                           "fm3d_vs_nll_fine": "production NLL v0.5.2 grids, fine (1 km nodes, Podvin-Lecomte 1 + 0.5 km, Richardson)",
                           "fm3d_vs_nll_wide": "production NLL v0.5.2 grids, wide (2 km nodes)",
                           "fm3d_vs_exact_vertical": "exact vertical time through the continuous v0.5.2 column under the station",
                           "fm3d_vs_own_vertical": "exact vertical time through fm3d's own B-spline column",
                           "nll_fine_vs_exact_vertical": "NLL fine grid against the exact vertical time"},
               n_checks=len(checks), n_pass=sum(c["status"] == "pass" for c in checks), checks=checks,
               table=str(out / "f1_forward_table.csv"))
    (chk / "forward_check.json").write_text(json.dumps(doc, indent=1, default=float))
    print(json.dumps(dict(n_checks=doc["n_checks"], n_pass=doc["n_pass"]), indent=1))


if __name__ == "__main__":
    main()
