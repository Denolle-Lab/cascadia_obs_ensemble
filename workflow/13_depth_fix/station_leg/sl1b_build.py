#!/usr/bin/env python
"""F2a stage 1b (draft/test run): candidate D1D grids for tile t10_45 in the real v0.5.2 field (candidates only, A5;
nothing is relocated with them here).

Per station and column definition:
  T = R_real + E_sta - R_lat   at the tile's 0.25 km output nodes (sl1b_recipe)
R_real: F2a's recipe without near zone on F2a's own real T_B grid (Grid2Time from B in the real union field; it does
not depend on the column definition; read only, md5 recorded); R_lat: the recipe on a new Grid2Time run in F2a's
lathom field of the station (sl_grid.station_field, column in force) on the SAME box; E_sta: exact station-to-node
time in the station column. Writes NonLinLoc TIME grids into the stage 1b work folder, never into F2a's.
Usage: python sl1b_build.py --sta J69C.7D --column hung [--phases P,S] [--keep-lat]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl1b_common as B  # noqa: E402
import sl1b_g6 as G6  # noqa: E402
import sl1b_recipe as RC  # noqa: E402
import sl_grid as G  # noqa: E402

C, N = B.C, B.N


def link_f2a_caches(cf):
    """Read-only links to F2a's local-column caches (keyed by the md5 of the column positions and depths)."""
    dst = Path(cf["work"]) / "fields"
    dst.mkdir(parents=True, exist_ok=True)
    for f in (Path(cf["f2a_work"]) / "fields").glob("localcols_*.npz"):
        if not (dst / f.name).exists():
            (dst / f.name).symlink_to(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sta", required=True)
    ap.add_argument("--column", default="hung")
    ap.add_argument("--phases", default="P,S")
    ap.add_argument("--keep-lat", action="store_true", help="keep the lathom T_B grids (bending check)")
    a = ap.parse_args()
    cf = B.cfg()
    B.set_column(a.column)
    RC.use_work_cache()
    link_f2a_caches(cf)
    land = C.station(a.sta).land
    delta = 0.0 if land else 2.0
    st = C.station(a.sta, delta)
    src = Path(cf["f2a_work"]) / "real" / f"dx0.25_d{delta:g}" / a.sta
    info0 = json.loads((src / "info.json").read_text())
    for k in ("sx", "sy", "z_src", "z_sta"):
        assert abs(info0["station"][k] - getattr(st, k)) < 1e-6, (k, info0["station"][k], getattr(st, k))
    box = info0["box"]
    spec = G.out_specs(st, box, "real")["0.25km"]
    wd = Path(cf["work"]) / "build" / a.column / a.sta
    wd.mkdir(parents=True, exist_ok=True)
    info = dict(station=st.asdict(), column=a.column, box=box, spec=spec, t_b_real_from=str(src), phases={},
                recipe="D1D: R_real + E_sta - R_lat, near zone off (no replacement, no splice)",
                utc_start=time.strftime("%FT%T%z"))
    t0 = time.time()
    fields, finfo = G.station_field(st, box, "lathom")
    info["lathom_field_s"] = round(time.time() - t0, 1)
    info["lathom_field"] = finfo
    for ph in a.phases.split(","):
        pinfo = {}
        base = src / f"t_g.{ph}.{a.sta}.time"
        hr = N.read_hdr(f"{base}.hdr")
        Tr = np.memmap(f"{base}.buf", dtype="<f4", mode="r", shape=(hr["nx"], hr["ny"], hr["nz"]))
        pinfo["t_b_real_md5"] = C.md5(f"{base}.buf")
        t1 = time.time()
        hl, Tl, secs, lbase = G6.grid2time(wd, "lat", box, fields[ph], ph, st, cf["nll_bin"])
        pinfo["grid2time_lat_s"] = round(secs, 1)
        for k in ("nx", "ny", "nz", "x0", "y0", "z0", "dx"):
            assert abs(hl[k] - hr[k]) < 1e-9, (k, hl[k], hr[k])
        rdir = G.R_DIR
        G.R_DIR = -1.0                                   # near zone off: nothing replaced
        try:
            t1 = time.time()
            Rr, dr = G.correct(st, "real", hr, Tr, ph, spec)
            pinfo["correct_real_s"] = round(time.time() - t1, 1)
            t1 = time.time()
            Rl, dl = G.correct(st, "lathom", hl, Tl, ph, spec)
            pinfo["correct_lat_s"] = round(time.time() - t1, 1)
        finally:
            G.R_DIR = rdir
        assert dr["n_near_nodes"] == 0 and dl["n_near_nodes"] == 0
        t1 = time.time()
        xs = spec["x0"] + spec["d"] * np.arange(spec["nx"])
        ys = spec["y0"] + spec["d"] * np.arange(spec["ny"])
        zt = N.unflat(spec["z0"] + spec["d"] * np.arange(spec["nz"]))
        r = np.hypot(xs[:, None] - st.sx, ys[None, :] - st.sy).ravel()
        zb, v = RC.station_col_ext(st, ph)
        rg, tab = RC.exact_table(zb, v, st.z_sta, zt, float(r.max()) + 0.2, r_min=float(r.min()))
        Es = np.empty((r.size, zt.size))
        for k in range(zt.size):
            Es[:, k] = np.interp(r, rg, tab[k])
        Es = Es.reshape(spec["nx"], spec["ny"], spec["nz"])
        pinfo["exact_s"] = round(time.time() - t1, 1)
        corr = Es - Rl.astype(float)
        T = (Rr.astype(float) + corr).astype("<f4")
        root = wd / "out" / "0.25km" / f"cascadia3d.{ph}.{a.sta}.time"
        G.write_grid(root, T, spec, st)
        q = np.percentile(corr, [0, 1, 5, 50, 95, 99, 100])
        pinfo.update(md5=C.md5(f"{root}.buf"), correction_E_minus_Rlat=dict(zip(
            ["min", "p1", "p5", "median", "p95", "p99", "max"], [round(float(v_), 5) for v_ in q])),
            diag_real=dr, diag_lat=dl, n_nan=int(np.isnan(T).sum()))
        np.save(wd / f"corr_{ph}_summary_by_depth.npy", np.c_[zt, np.median(corr.reshape(-1, zt.size), 0)])
        if not a.keep_lat:
            for ext in ("buf", "hdr"):
                Path(f"{lbase}.{ext}").unlink(missing_ok=True)
        info["phases"][ph] = pinfo
        print(a.sta, a.column, ph, json.dumps({k: v_ for k, v_ in pinfo.items() if not k.startswith("diag")}),
              flush=True)
    info["utc_end"] = time.strftime("%FT%T%z")
    (wd / "info.json").write_text(json.dumps(info, indent=1, default=float))


if __name__ == "__main__":
    main()
