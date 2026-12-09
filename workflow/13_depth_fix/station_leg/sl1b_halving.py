#!/usr/bin/env python
"""F2a stage 1b, step 1 (discriminating test of the card): does halving the Grid2Time cells halve the far-field,
off-axis lateness?

World: the station column copied laterally (F2a's lathom world: strip zone r <= 3 km filled with the value just below
z_src above z_src; water above the station), source B at (sx, sy, z_src), z_src = sediment base + 2 km (OBS).
Box: square of half-width L km around the station (all azimuths), lattice origin on integer km as in production, so
B keeps its production sub-cell position at 0.25 km.
Raw-solver error: Grid2Time T_B at NODES (no interpolation) minus the exact first arrival from B in the column
(outside profile), for nodes at least 0.5 km below z_src and 4 km or more from the station: rays from B to those
nodes never enter the strip or the slow top, so the exact layered time is the exact answer there.
End-to-end (optional, --e2e): the full F2a correction (sl_grid.correct, 'replace' near zone) on 0.25 km output nodes,
minus the exact station-to-node time (both column definitions can be run).
Usage: python sl1b_halving.py --sta J68C.7D --dx 0.125 --half 62 --zmax 32 [--solver pl] [--e2e]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl1b_common as B  # noqa: E402
import sl_grid as G  # noqa: E402

C, N = B.C, B.N
RS = [5, 10, 20, 30, 40, 50, 60]
DZ = [0.5, 1, 3, 6, 10, 20]


def box_square(st, dx, half, zmax):
    x0, y0 = np.floor(st.sx - half), np.floor(st.sy - half)
    nx = int(round((np.ceil(st.sx + half) - x0) / dx)) + 1
    ny = int(round((np.ceil(st.sy + half) - y0) / dx)) + 1
    nz = int(round((zmax - G.TILE_BOX["z0"]) / dx)) + 1
    return dict(x0=float(x0), y0=float(y0), z0=G.TILE_BOX["z0"], nx=nx, ny=ny, nz=nz, dx=dx)


def raw_rows(st, h, T, ph, dx):
    zb, v = B.column(st, ph)
    xs = h["x0"] + h["dx"] * np.arange(h["nx"])
    ys = h["y0"] + h["dy"] * np.arange(h["ny"])
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    r = np.hypot(X - st.sx, Y - st.sy)
    az = np.degrees(np.arctan2(Y - st.sy, X - st.sx)) % 360
    zt = N.unflat(h["z0"] + h["dz"] * np.arange(h["nz"]))
    rows = []
    for dz in DZ:
        k = int(np.argmin(np.abs(zt - (st.z_src + dz))))
        if zt[k] < st.z_src + 0.45:
            k += 1
        for R in RS:
            m = np.abs(r - R) <= dx * 0.51
            if not m.any():
                continue
            ii, jj = np.nonzero(m)
            te = B.exact_from(zb, v, st.z_src, np.full(ii.size, zt[k]), r[ii, jj])
            tg = T[ii, jj, k].astype(float)
            rows.append(pd.DataFrame(dict(sta=st.name, phase=ph, dx=dx, R=R, r=r[ii, jj], dz_src=zt[k] - st.z_src,
                                          az=az[ii, jj], off_axis=B.offaxis(az[ii, jj]), t_grid=tg, t_exact=te,
                                          dt=tg - te)))
    return pd.concat(rows, ignore_index=True)


def e2e_rows(st, h, T, ph, dx, column):
    """Full F2a correction (sl_grid.correct) on 1 km output nodes (integer km: on every computational lattice, so
    the node values are the same as on finer output lattices), minus the exact station-to-node time."""
    B.set_column(column)
    half = np.floor(min(h["x0"] + h["dx"] * (h["nx"] - 1) - st.sx, st.sx - h["x0"]) - 1.0)
    d = 1.0
    x0, y0 = np.round(st.sx) - half, np.round(st.sy) - half
    n = int(2 * half) + 1
    spec = dict(x0=float(x0), y0=float(y0), z0=h["z0"], nx=n, ny=n, nz=int(min(30.0, (h["nz"] - 1) * h["dx"]) / d) + 1,
                d=d)
    g, diag = G.correct(st, "lathom", h, T, ph, spec, "replace")
    zb, v = B.column(st, ph)
    xs = spec["x0"] + d * np.arange(spec["nx"])
    ys = spec["y0"] + d * np.arange(spec["ny"])
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    r = np.hypot(X - st.sx, Y - st.sy)
    az = np.degrees(np.arctan2(Y - st.sy, X - st.sx)) % 360
    zt = N.unflat(spec["z0"] + d * np.arange(spec["nz"]))
    rows = []
    for k in np.nonzero((zt >= st.z_sta + 0.4) & (zt <= st.z_sta + 25.5))[0]:
        for R in RS:
            m = np.abs(r - R) <= 0.5
            ii, jj = np.nonzero(m)
            te = B.exact_from(zb, v, st.z_sta, np.full(ii.size, zt[k]), r[ii, jj])
            tg = g[ii, jj, k].astype(float)
            rows.append(pd.DataFrame(dict(sta=st.name, phase=ph, dx=dx, column=column, R=R, r=r[ii, jj],
                                          h_bsf=zt[k] - st.z_sta, az=az[ii, jj], off_axis=B.offaxis(az[ii, jj]),
                                          near=(r[ii, jj] <= G.R_DIR) & (zt[k] < st.z_src + G.Z_NEAR),
                                          t_grid=tg, t_exact=te, dt=tg - te)))
    return pd.concat(rows, ignore_index=True), diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sta", required=True)
    ap.add_argument("--dx", type=float, required=True)
    ap.add_argument("--half", type=float, default=62.0)
    ap.add_argument("--zmax", type=float, default=32.0)
    ap.add_argument("--e2e", action="store_true")
    ap.add_argument("--columns", default="hung,gap")
    ap.add_argument("--phases", default="P,S")
    ap.add_argument("--keep", action="store_true", help="keep the Grid2Time grids")
    a = ap.parse_args()
    cf = B.cfg()
    B.set_column("hung")
    st = C.station(a.sta, 0.0 if C.station(a.sta).land else 2.0)
    box = box_square(st, a.dx, a.half, a.zmax)
    wd = cf["work"] / "halving" / f"dx{a.dx:g}" / a.sta
    wd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fields, finfo = G.station_field(st, box, "lathom")
    info = dict(station=st.asdict(), box=box, field=finfo, field_s=round(time.time() - t0, 1), phases={})
    out = cf["run"] / "checks" / "halving"
    out.mkdir(parents=True, exist_ok=True)
    for ph in a.phases.split(","):
        h, T, g2t_s = G.grid2time(wd, "g", box, fields[ph], ph, st)
        info["phases"][ph] = dict(grid2time_s=round(g2t_s, 1), nodes=int(box["nx"] * box["ny"] * box["nz"]))
        d = raw_rows(st, h, T, ph, a.dx)
        d.to_csv(out / f"raw_{a.sta}_{ph}_dx{a.dx:g}.csv", index=False, float_format="%.5f")
        if a.e2e:
            for col in a.columns.split(","):
                e, diag = e2e_rows(st, h, T, ph, a.dx, col)
                e.to_csv(out / f"e2e_{a.sta}_{ph}_dx{a.dx:g}_{col}.csv", index=False, float_format="%.5f")
                info["phases"][ph][f"e2e_{col}"] = {k: v for k, v in diag.items() if k != "p_col_range"}
        if not a.keep:
            for f in wd.glob(f"t_g.{ph}.*"):
                f.unlink()
        print(a.sta, ph, a.dx, json.dumps(info["phases"][ph]), flush=True)
    (out / f"info_{a.sta}_dx{a.dx:g}.json").write_text(json.dumps(info, indent=1, default=float))


if __name__ == "__main__":
    main()
