#!/usr/bin/env python
"""F2a stage 1b (draft/test run), step 7: measured cost of the D1D recipe per station and per field, and an estimate
for the other stations with tile picks (seafloor stations and land stations at metadata depth). Nothing is built.

Measured (11 tile stations, both columns): F2a's real Grid2Time T_B (shared by the two columns; F2a info.json), the
new lathom Grid2Time on the same box, the two corrections (near zone off), the exact E_sta table, from the stage 1b
build's info.json; per box cell and per output level.
Estimate: every other station with picks in the tile (it2 events.obs) gets F2a's real box (station + tile box + 10 km
margin, 0.25 km, to 82 km) and the measured median rates; the union velocity field is not counted (F2a's field build is
a separate, shared cost). Land stations (no station leg: delta 0, no tau term) need the same two Grid2Time runs.
Stage compute: measured job-hours from the job logs (stage_compute), tables/compute_measured.csv.
Outputs: tables/cost_measured.csv, tables/cost_estimate_other_stations.csv, tables/cost_summary.json,
tables/compute_measured.csv.
Usage: python sl1b_cost.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl1b_common as B  # noqa: E402
import sl1b_pickgeom as PG  # noqa: E402
import sl_grid as G  # noqa: E402

C, N = B.C, B.N


def _kind(name):
    for k in ("g6", "build", "bend3d", "recovery", "refcheck", "splice", "mantle", "tables", "halving", "delta_test",
              "nll"):
        if k in name:
            return k
    return "other"


def stage_compute(cf):
    """Measured job-hours of the stage from its job logs: every process is single-threaded (thread variables 1), and
    a job's log is created when the job starts and last written when it prints its final summary, so (last write -
    creation) is a lower bound of the job's wall time on one core. Queue jobs (q*_<n>.log) are named by their command
    line in <TAG>_jobs or all_jobs.txt; NLLoc recovery logs (nll_<column>_<gridset>.log) are multiplied by the
    number of parallel NLLoc processes recorded in their first line ('nproc N'). The first G6 pass, whose logs were
    later overwritten, is taken from its info files (utc_start, utc_end). Work run in the foreground of the agent's
    session (step 0, recipe checks, bending self-tests, model audits of about 20 s on about 8 threads) has no log
    and is not counted here."""
    import datetime as dt
    work = Path(cf["work"])
    jobs = (work / "all_jobs.txt").read_text().splitlines() if (work / "all_jobs.txt").exists() else []
    rows = []
    for f in sorted((work / "logs").glob("*.log")):
        st = f.stat()
        born = getattr(st, "st_birthtime", None)
        if born is None:
            import subprocess
            born = float(subprocess.run(["stat", "-c", "%W", str(f)], capture_output=True, text=True).stdout.strip())
        sec = max(0.0, st.st_mtime - born)
        name, cmd, mult = f.stem, f.stem, 1
        if name.startswith("q1_"):
            n = int(name.split("_")[1])
            cmd = jobs[n - 1] if n <= len(jobs) else name
        if name.startswith("nll_"):
            first = f.read_text().splitlines()[:1]
            mult = int(first[0].split()[1]) if first and first[0].startswith("nproc") else 1
        rows.append(dict(log=f.name, kind=_kind(cmd), command=cmd.replace("$PY -W ignore ", "")[:120],
                         seconds=round(sec, 1), processes=mult, core_h=round(sec * mult / 3600, 4)))
    run = Path(cf["run"])
    for f in sorted((run / "checks" / "g6_zcut").glob("info_*.json")):
        d = json.loads(f.read_text())
        a = dt.datetime.strptime(d["utc_start"], "%Y-%m-%dT%H:%M:%S%z")
        b = dt.datetime.strptime(d["utc_end"], "%Y-%m-%dT%H:%M:%S%z")
        logged = any(r["log"] == f"g6_{f.stem[5:]}.log" for r in rows)
        if not logged:
            rows.append(dict(log=f.name, kind="g6_zcut", command="first G6 pass (box cut below deepest source)",
                             seconds=(b - a).total_seconds(), processes=1,
                             core_h=round((b - a).total_seconds() / 3600, 4)))
    return pd.DataFrame(rows)


def main():
    cf = B.cfg()
    run = Path(cf["run"])
    (run / "tables").mkdir(exist_ok=True)
    Cm = stage_compute(cf)
    Cm.to_csv(run / "tables" / "compute_measured.csv", index=False)
    comp = dict(total_core_h=round(float(Cm.core_h.sum()), 2),
                queue_q1_core_h=round(float(Cm[Cm.log.str.startswith("q1_")].core_h.sum()), 2),
                pre_queue_core_h=round(float(Cm[~Cm.log.str.startswith("q1_") & ~Cm.log.str.startswith("nll_")]
                                             .core_h.sum()), 2),
                nll_recovery_core_h=round(float(Cm[Cm.log.str.startswith("nll_")].core_h.sum()), 2),
                by_kind=Cm.groupby("kind").core_h.sum().round(2).to_dict(),
                not_counted="foreground work in the agent session without a log (step 0, recipe checks, bending "
                            "self-tests, two model audits of about 20 s on about 8 threads)")
    print(json.dumps(comp, indent=1))
    rows = []
    for col in ("hung", "gap"):
        for sta in B.STATIONS:
            p = Path(cf["work"]) / "build" / col / sta / "info.json"
            if not p.exists():
                continue
            b = json.loads(p.read_text())
            delta = 0.0 if C.station(sta).land else 2.0
            f2a = json.loads((Path(cf["f2a_work"]) / "real" / f"dx0.25_d{delta:g}" / sta / "info.json").read_text())
            box = b["box"]
            cells = box["nx"] * box["ny"] * box["nz"]
            for ph in ("P", "S"):
                q = b["phases"][ph]
                rows.append(dict(station=sta, column=col, phase=ph, box_cells=cells, out_nodes=int(
                    b["spec"]["nx"] * b["spec"]["ny"] * b["spec"]["nz"]),
                    g2t_real_s=f2a["phases"][ph]["grid2time_s"], g2t_lat_s=q["grid2time_lat_s"],
                    correct_real_s=q["correct_real_s"], correct_lat_s=q["correct_lat_s"], exact_s=q["exact_s"],
                    lathom_field_s=b.get("lathom_field_s", np.nan) / 2))
    M = pd.DataFrame(rows)
    M["column_specific_s"] = M.g2t_lat_s + M.correct_real_s + M.correct_lat_s + M.exact_s + M.lathom_field_s
    M["total_first_column_s"] = M.column_specific_s + M.g2t_real_s
    M.to_csv(run / "tables" / "cost_measured.csv", index=False)
    rate = {ph: dict(g2t_real=float(np.median(g.g2t_real_s / g.box_cells)),
                     g2t_lat=float(np.median(g.g2t_lat_s / g.box_cells)),
                     correct=float(np.median((g.correct_real_s + g.correct_lat_s) / g.out_nodes)),
                     exact=float(np.median(g.exact_s)), field=float(np.median(g.lathom_field_s / g.box_cells)))
            for ph, g in M.groupby("phase")}
    # other stations with tile picks
    tdir = Path(cf["v63_run"]) / "v63" / "it2" / cf.get("tile", "t10_45")
    pk = PG.picks(tdir)
    others = sorted(set(pk.station) - set(B.STATIONS))
    est = []
    for sta in others:
        try:
            st0 = C.station(sta)
        except Exception as e:  # station without production grid header or inventory row
            est.append(dict(station=sta, kind="unknown", note=str(e)[:120]))
            continue
        land = bool(st0.land)
        st = C.station(sta, 0.0 if land else 2.0)
        box = G.comp_box(st, 0.25, "real")
        cells = box["nx"] * box["ny"] * box["nz"]
        out_nodes = 261 * 261 * 341
        n = pk[pk.station == sta]
        s = {}
        for ph in ("P", "S"):
            r = rate[ph]
            s[ph] = dict(real=r["g2t_real"] * cells, col=(r["g2t_lat"] + r["field"]) * cells + r["correct"] * out_nodes
                         + r["exact"])
        est.append(dict(station=sta, kind="land" if land else "seafloor", picks_P=int((n.phase == "P").sum()),
                        picks_S=int((n.phase == "S").sum()), box_cells=cells,
                        est_core_h_one_column=round(sum(s[p]["real"] + s[p]["col"] for p in s) / 3600, 3),
                        est_core_h_two_columns=round(sum(s[p]["real"] + 2 * s[p]["col"] for p in s) / 3600, 3),
                        est_disk_gb_per_column=round(2 * out_nodes * 4 / 1e9, 2)))
    Est = pd.DataFrame(est)
    Est.to_csv(run / "tables" / "cost_estimate_other_stations.csv", index=False)
    summ = dict(rates_s_per_cell_or_node=rate,
                measured_core_h=dict(
                    per_station_first_column_median=round(float(M.groupby(["station", "column"]).total_first_column_s
                                                                .sum().median()) / 3600, 3),
                    all_11_both_columns=round(float(M[M.column == "hung"].total_first_column_s.sum()
                                                    + M[M.column == "gap"].column_specific_s.sum()) / 3600, 3)),
                other_stations=Est.groupby("kind").agg(n=("station", "size"),
                                                         core_h_two_columns=("est_core_h_two_columns", "sum"))
                .reset_index().to_dict("records") if "est_core_h_two_columns" in Est else [],
                stage_compute=comp,
                note="draft/test run; union velocity field build (F2a) not counted; single-core times with nice 15 on "
                     "a shared node (load average about 32-75 of 128 cores)")
    (run / "tables" / "cost_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
