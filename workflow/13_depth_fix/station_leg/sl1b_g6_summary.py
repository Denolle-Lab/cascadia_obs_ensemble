#!/usr/bin/env python
"""F2a stage 1b (draft/test run): tables and verdicts of the G6 check at the real geometry (sl1b_g6 rows).

Writes into the run folder:
  forward_table_azimuth.csv   per station x column x phase x world x azimuth sector (45 deg) and in total: rows,
                              near-zone rows, median / p95 |dt| / max |dt| of the D1D candidate and of F2a's recipe
                              (near zone off), with the G6 verdict of the candidate (near-zone rows excluded);
  tables/g6_verdicts.csv      per station x column x phase x world (rule R1: tile, other worlds must pass; KEMF.NV with
                              half the tolerances; 'pert' reported, not part of the pass; 'ref' vacuous, AP-04;
                              margin_half_tol_ok for every station, for information);
  checks/forward/g6/<column>/<world>/<station>/  `seismo forward compare` output (bias, p95, distance and depth
                              trends) on the non-near rows, candidate and exact reference tables;
  checks/forward/forward_check.json  all compare results, with the row counts.
Usage: python sl1b_g6_summary.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl1b_common as B  # noqa: E402

TOL = {"P": (0.02, 0.05), "S": (0.035, 0.0875)}
PASS_WORLDS = ("tile", "otherOZB.CN", "otherJ69C.7D")


def stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return dict(n=0, median=np.nan, p95abs=np.nan, maxabs=np.nan)
    return dict(n=int(x.size), median=round(float(np.median(x)), 5), p95abs=round(float(np.percentile(np.abs(x), 95)), 5),
                maxabs=round(float(np.abs(x).max()), 5))


def main():
    cf = B.cfg()
    run = Path(cf["run"])
    files = sorted((run / "checks" / "g6").glob("rows_*.csv.gz"))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d["sector"] = (np.floor(d.az / 45.0) * 45).astype(int)
    tab = []
    for keys, g in d.groupby(["sta", "column", "phase", "world"]):
        for sec, gg in [("all", g)] + [(f"{s:03d}-{s + 45:03d}", x) for s, x in g.groupby("sector")]:
            far = gg[~gg.near]
            c, p = stats(far.cand_dt), stats(far.plain_dt)
            tol = TOL[keys[2]]
            tab.append(dict(zip(["station", "column", "phase", "world"], keys), sector=sec, rows=int(len(gg)),
                            near_rows=int(gg.near.sum()), cand_median=c["median"], cand_p95abs=c["p95abs"],
                            cand_maxabs=c["maxabs"], plain_median=p["median"], plain_p95abs=p["p95abs"],
                            cand_verdict=("error: 0 rows" if c["n"] == 0 else
                                          "pass" if abs(c["median"]) <= tol[0] and c["p95abs"] <= tol[1] else "fail")))
    T = pd.DataFrame(tab)
    T.to_csv(run / "forward_table_azimuth.csv", index=False)
    # seismo forward compare per station x column x world (non-near rows)
    seismo = cf["seismo"]
    checks = []
    for (sta, col, w), g in d[~d.near].groupby(["sta", "column", "world"]):
        od = run / "checks" / "forward" / "g6" / col / w / sta
        od.mkdir(parents=True, exist_ok=True)
        base = pd.DataFrame(dict(event_id=g.pid + "_az" + g.az.round(0).astype(int).astype(str), station=sta,
                                 phase=g.phase, source_depth_km=g.z_true, receiver_depth_km=g.z_true - g.below_sta,
                                 distance_km=g.r))
        cand = base.assign(time_s=(g.truth + g.cand_dt).values)
        ref = base.assign(time_s=g.truth.values)
        cand.to_csv(od / "candidate_d1d.csv", index=False)
        ref.to_csv(od / "reference_exact.csv", index=False)
        cmd = [str(seismo), "forward", "compare", "--candidate", str(od / "candidate_d1d.csv"), "--reference",
               str(od / "reference_exact.csv"), "--tol", "P:0.02:0.05", "--tol", "S:0.035:0.0875", "--out-dir", str(od),
               "--label", f"D1D {col} vs exact, world {w}, {sta}, tile pick geometry x 72 azimuths (draft/test run)"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        try:
            js = json.loads(r.stdout)
        except Exception:
            js = dict(error=r.stdout[-2000:] + r.stderr[-2000:])
        checks.append(dict(station=sta, column=col, world=w, rows=int(len(g)), exit=r.returncode, result=js))
    # verdicts (rule R1)
    v = []
    for c in checks:
        sta, col, w = c["station"], c["column"], c["world"]
        for ph in ("P", "S"):
            row = T[(T.station == sta) & (T.column == col) & (T.world == w) & (T.phase == ph) & (T.sector == "all")]
            if row.empty:
                continue
            row = row.iloc[0]
            tol = TOL[ph]
            half = sta == "KEMF.NV"
            k = 0.5 if half else 1.0
            ok_tol = abs(row.cand_median) <= k * tol[0] and row.cand_p95abs <= k * tol[1]
            res = c["result"]
            pc = [x for x in res.get("checks", []) if x.get("check_id", "").endswith("_" + ph)
                  or x.get("check_id") == "FORWARD_COVERAGE"] if isinstance(res, dict) else []
            # a check that fails is a failure; a trend that cannot be tested (warn: fewer than two bins with >= 5 rows,
            # e.g. every pick of the station in one distance bin) is reported as such, never as a pass of that check
            compare_ok = bool(pc) and all(x.get("status") in ("pass", "warn") for x in pc)
            trend_ok = all(x.get("status") == "pass" for x in pc if "TREND" in x.get("check_id", ""))
            failed = ";".join(x["check_id"] for x in pc if x.get("status") not in ("pass", "warn"))
            untestable = ";".join(x["check_id"] for x in pc if x.get("status") == "warn")
            v.append(dict(station=sta, column=col, phase=ph, world=w, rows=int(row.rows), near_rows=int(row.near_rows),
                          median=row.cand_median, p95abs=row.cand_p95abs, maxabs=row.cand_maxabs,
                          tol_factor=k, compare_ok=compare_ok, trend_ok=trend_ok, compare_failed=failed,
                          in_pass_rule=w in PASS_WORLDS,
                          margin_half_tol_ok=bool(abs(row.cand_median) <= 0.5 * tol[0]
                                                  and row.cand_p95abs <= 0.5 * tol[1]),
                          note=("vacuous: D1D is exact in its own column by construction (AP-04)" if w == "ref" else
                                "stress world, reported, not part of the pass" if w == "pert" else ""),
                          compare_not_testable=untestable,
                          verdict=("fail" if not (ok_tol and compare_ok) else
                                   "pass (trend not testable)" if untestable else "pass"),
                          plain_median=row.plain_median, plain_p95abs=row.plain_p95abs))
    V = pd.DataFrame(v)
    (run / "tables").mkdir(exist_ok=True)
    V.to_csv(run / "tables" / "g6_verdicts.csv", index=False)
    out = dict(label="F2a stage 1b, D1D recipe, G6 at the tile's real pick geometry x 72 azimuths (draft/test run)",
               tolerances=dict(P=TOL["P"], S=TOL["S"]), rows_total=int(len(d)), rows_near=int(d.near.sum()),
               rows_by=d.groupby(["column", "world", "phase"]).size().rename("n").reset_index().to_dict("records"),
               compare=checks)
    (run / "checks" / "forward").mkdir(parents=True, exist_ok=True)
    (run / "checks" / "forward" / "forward_check.json").write_text(json.dumps(out, indent=1, default=str))
    pd.set_option("display.width", 250)
    print(V.to_string(index=False))


if __name__ == "__main__":
    main()
