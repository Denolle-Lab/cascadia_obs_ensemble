#!/usr/bin/env python
"""F1: collect the forward checks (fm3d 1D runs of f1_1d.py, fm3d tile runs of f1_tile.py, the production NLL recipe
in 1D of nll1d_check.py) into one table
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


def completeness(rd):
    """fm3d run folder: expected and written arrivals, -1 branch times, ray-tracer abort ('more than maxpoints', which
    stops fm3d with exit status 0 and a truncated arrivals.dat), and for reciprocal runs the saved time grid."""
    m = json.loads((rd / "meta.json").read_text())
    log = (rd / "fm3d.log").read_text(errors="replace") if (rd / "fm3d.log").exists() else ""
    rc = (rd / "fm3d.rc").read_text().split()[0] if (rd / "fm3d.rc").exists() else "none"
    aborted = "more than maxpoints" in log
    if m.get("recip"):
        ok = (rd / "arrtimes.dat").exists() and rc == "0"
        return dict(fm3d_rc=rc, n_expected=None, n_written=None, n_branch_invalid=None, ray_abort=aborted,
                    complete=bool(ok and not aborted))
    exp = len(m["receivers"]) * len(m["rays"])
    lines = (rd / "arrivals.dat").read_text().splitlines() if (rd / "arrivals.dat").exists() else []
    n = sum(1 for x in lines if len(x.split()) >= 7)
    inv = sum(1 for x in lines if len(x.split()) >= 7 and float(x.split()[4]) < 0)
    return dict(fm3d_rc=rc, n_expected=exp, n_written=n, n_branch_invalid=inv, ray_abort=aborted,
                complete=bool(rc == "0" and n == exp and not aborted))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work1d", default="/wd4/mdenolle_depthfix/F/f1_1d", help="fm3d 1D run folders (completeness)")
    a = ap.parse_args()
    chk, out = Path(a.checks), Path(a.out)
    rows = []
    for f in sorted((chk / "1d").glob("*/summary.json")):
        if (f.parent / "STALE.txt").exists():
            continue
        j = json.loads(f.read_text())
        m = j["meta"]
        run = f.parent.name
        rd = Path(a.work1d) / run
        comp = completeness(rd) if (rd / "meta.json").exists() else dict(complete=None)
        for ref, r in j["results"].items():
            base = dict(kind="1d", run=run, model=m["model"], rep=m["rep"], dz_v=str(m["dz_v"]), config=m["config"],
                        refine="x".join(map(str, m["refine"])), recip="_recip" in run, reference=ref,
                        n_nodes=m["n_nodes"], verdict=r.get("verdict"),
                        failing=";".join([k for k, v in (r.get("checks") or {}).items() if v not in ("pass", "not_applicable")]
                                         + (["incomplete_fm3d_output"] if comp.get("complete") is False else [])),
                        **comp)
            rows += rows_from(r.get("stats"), base)
    for f in sorted((chk / "tile_t10_45").glob("*/summary.json")):
        j = json.loads(f.read_text())
        for ref, r in j["results"].items():
            base = dict(kind="tile", run=f"t10_45__{j['cfg']}", model="v0.5.2", rep="top", dz_v="(0.05, 0.25)",
                        config=j["cfg"], refine="5x5", recip=False, reference=ref, n_nodes=j["n_nodes"],
                        verdict=r.get("verdict"),
                        failing=";".join(k for k, v in (r.get("checks") or {}).items() if v not in ("pass", "not_applicable")))
            rows += rows_from(r.get("stats"), base)
    for f in sorted((chk / "nll1d").glob("*/summary.json")):      # nll1d_check.py: production NLL recipe vs exact 1D
        j = json.loads(f.read_text())
        for lab in ("T", "T05", "T1"):
            r = j.get(lab) or {}
            base = dict(kind="nll1d", run=f"nll1d__{f.parent.name}__{lab}", model=f"v0.5.2 column at {f.parent.name}",
                        rep="production NLL recipe (laterally homogeneous)", dz_v="", config={"T": "1+0.5 km Richardson",
                        "T05": "0.5 km", "T1": "1 km"}[lab], refine="", recip=True, reference="exact", n_nodes=None,
                        verdict=r.get("verdict"),
                        failing=";".join(k for k, v in (r.get("checks") or {}).items() if v not in ("pass", "not_applicable")))
            rows += rows_from(r.get("stats"), base)
    t = pd.DataFrame(rows)
    t.to_csv(out / "f1_forward_table.csv", index=False)
    checks = []
    for (kind, run, ref), g in t.groupby(["kind", "run", "reference"], sort=False):
        ok = bool(g[["pass_bias", "pass_p95", "pass_distance_trend", "pass_depth_trend"]].all().all())
        if "complete" in g and (g["complete"] == False).any():                       # noqa: E712 (NaN = not fm3d)
            ok = False
        checks.append(dict(kind=kind, run=run, reference=ref, status="pass" if ok else "fail",
                           stats={r.phase: {k: getattr(r, k) for k in ("n", "median_dt", "p95_abs_dt", "max_abs_dt",
                                                              "distance_trend_spread_s", "depth_trend_spread_s")}
                                  for r in g.itertuples()},
                           failing=sorted(set(";".join(g.failing.fillna("")).split(";")) - {""}),
                           evidence=str(chk / {"1d": "1d", "tile": "tile_t10_45", "nll1d": "nll1d"}[kind] /
                                        {"1d": run, "tile": run.split("__")[1], "nll1d": run.split("__")[1]}[kind])))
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
                           "nll_fine_vs_exact_vertical": "NLL fine grid against the exact vertical time",
                           "exact": "nll1d: the production NLL recipe (T, T0.5, T1) in a laterally homogeneous copy of "
                                    "the station's production column against exact 1D times (no fm3d)"},
               n_checks=len(checks), n_pass=sum(c["status"] == "pass" for c in checks), checks=checks,
               table=str(out / "f1_forward_table.csv"))
    (chk / "forward_check.json").write_text(json.dumps(doc, indent=1, default=float))
    print(json.dumps(dict(n_checks=doc["n_checks"], n_pass=doc["n_pass"]), indent=1))


if __name__ == "__main__":
    main()
