#!/usr/bin/env python
"""F2a stage 1b (depth-fix study, plan EL-155; draft/test run): the exact truth of the G6 check against an independent
exact layered solver.

The G6 truth (sl1b_g6) is sl1b_exact.first_arrival in each world column, Earth-flattened with sl_common.flatten_layers
(velocity scaled at the layer mid-depth). Here the same rows (every tile pick of the station: epicentral distance and
true source depth, receiver at the station depth) are recomputed with `seismo forward reference` (seismo_agents.locate1d,
a separate implementation of direct and head waves in flat layers):
  'flat'   both solvers without the Earth-flattening transform (solver against solver, same layers);
  'earth'  the G6 truth as used against `seismo forward reference --flatten` (which scales the velocity at the layer
           top, not the mid-depth: a convention difference of order 1e-4 relative, reported, not corrected).
Writes <run>/checks/forward/refcheck/refcheck_rows_PRIVATE.csv.gz and refcheck_summary.csv.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl1b_common as B  # noqa: E402
import sl1b_exact as E  # noqa: E402
import sl1b_worlds as W  # noqa: E402

C, N = B.C, B.N


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--columns", default="hung,gap")
    a = ap.parse_args()
    cf = B.cfg()
    pk_all = pd.read_csv(cf["run"] / "tables" / "pick_rows_PRIVATE.csv")
    out = cf["run"] / "checks" / "forward" / "refcheck"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for col in a.columns.split(","):
            B.set_column(col)
            for sta in B.STATIONS:
                st = C.station(sta, 0.0 if C.station(sta).land else 2.0)
                worlds = ["tile", "otherJ69C.7D" if sta == "OZB.CN" else "otherOZB.CN", "pert"]
                pk = pk_all[(pk_all.station == sta) & (pk_all.z_true >= st.z_sta + 0.25)]
                pk = pk.drop_duplicates(["phase", "r", "z_true"])
                for w in worlds:
                    zb, vp, vs = W.column_world(st, w)
                    mfile = td / f"m_{col}_{sta}_{w}.csv"
                    pd.DataFrame(dict(depth_km=zb[:-1], vp=vp, vs=vs)).to_csv(mfile, index=False, float_format="%.6f")
                    geo = pd.DataFrame(dict(phase=pk.phase.values, source_depth_km=pk.z_true.values,
                                            receiver_depth_km=st.z_sta, distance_km=pk.r.values))
                    gfile = td / f"g_{col}_{sta}_{w}.csv"
                    geo.to_csv(gfile, index=False, float_format="%.6f")
                    ref = {}
                    for mode, flag in (("flat", []), ("earth", ["--flatten"])):
                        rfile = td / f"r_{mode}_{col}_{sta}_{w}.csv"
                        subprocess.run([str(cf["seismo"]), "forward", "reference", "--model", str(mfile), "--geometry",
                                        str(gfile), "--out", str(rfile)] + flag, check=True, capture_output=True)
                        ref[mode] = pd.read_csv(rfile)
                    for i, (ph, z, r) in enumerate(zip(geo.phase, geo.source_depth_km, geo.distance_km)):
                        v = vp if ph == "P" else vs
                        t_flat = E.first_arrival(zb[:-1], v, float(z), float(st.z_sta), np.array([r]))[0]
                        tops, vf = C.flatten_layers(zb, v)
                        t_earth = E.first_arrival(tops, vf, float(N.flat(z)), float(N.flat(st.z_sta)), np.array([r]))[0]
                        rows.append(dict(column=col, sta=sta, world=w, phase=ph, r=r, z_true=z,
                                         own_flat=t_flat, seismo_flat=ref["flat"].time_s.iloc[i],
                                         own_earth=t_earth, seismo_earth=ref["earth"].time_s.iloc[i],
                                         wave=ref["flat"].wave.iloc[i]))
                print(col, sta, len(pk), flush=True)
    d = pd.DataFrame(rows)
    d["d_flat"] = d.own_flat - d.seismo_flat
    d["d_earth"] = d.own_earth - d.seismo_earth
    d.to_csv(out / "refcheck_rows_PRIVATE.csv.gz", index=False, float_format="%.6f")
    s = d.groupby(["column", "phase", "world"]).agg(
        rows=("d_flat", "size"), nan_rows=("d_flat", lambda x: int(x.isna().sum())),
        flat_maxabs=("d_flat", lambda x: float(np.nanmax(np.abs(x)))),
        flat_median=("d_flat", "median"),
        earth_maxabs=("d_earth", lambda x: float(np.nanmax(np.abs(x)))),
        earth_median=("d_earth", "median"),
        earth_p95abs=("d_earth", lambda x: float(np.nanpercentile(np.abs(x), 95)))).reset_index()
    s.to_csv(out / "refcheck_summary.csv", index=False, float_format="%.6f")
    print(s.to_string())
    (out / "refcheck_info.json").write_text(json.dumps(dict(
        note="draft/test run; exact truth of the G6 check against seismo forward reference (locate1d)",
        rows=int(len(d)), flat_maxabs=float(np.nanmax(np.abs(d.d_flat))),
        earth_maxabs=float(np.nanmax(np.abs(d.d_earth)))), indent=1))


if __name__ == "__main__":
    main()
