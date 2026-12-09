#!/usr/bin/env python
"""F1 (depth-fix study, plan EL-099): the production NonLinLoc recipe of time_v6_v0.5.2 (b4_time_grids.py at md5
b5ecd891) in a laterally homogeneous copy of one station's production column, against exact 1D times.

Why: fm3d and the production NLL grids disagree on tile t10_45 (S by 0.2-0.7 s, varying from station to station, and
by 0.7 s between J63A and J63B, which are 0.16 km apart). This check says which side is wrong, with no fm3d involved.

Fields: the production cell fields (work_time_v6_v0.5.2/field_{1,0.5}.{P,S}.buf, cell-centred, Earth-flattened
SLOW_LEN) of the column that holds the station, copied to every column of a small box around it; the cells whose
centre is above the station's surface_m are water (P 1.5, S 0.4) or air (0.3), as in production, except the station
patch (cell centres within [-1, +2] km of the station's 1 km lattice cell origin, from the station's cell down), which
keeps the production rock values. Grid2Time (the production binary, Podvin-Lecomte, GT_PLFD 1e-3) at 1 km and 0.5 km
on the production lattice alignment (origin -513, -709, -5), the station at its production GTSRCE position; combined
as production: T = T0.5 - k (T1 - T0.5), k P 1.33 / S 1.28, tapered to T0.5 within 2-5 km of the station. Nodes above
the surface are not used (events from 0.5 km below the seafloor; at 1 km every event sits below the first rock node).

Reference: `seismo forward reference --flatten` in the continuous production column at the station (v052_model, the
blend whose cell averages the production fields hold to 6e-8), receiver at the station's true depth.
Candidates: T (the production grid), T0.5 alone and T1 alone, read trilinearly at the events as NLLoc does.
Usage: python nll1d_check.py --work /wd4/.../F/nll1d --out <study>/F/checks/forward/nll1d [--stations ...]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nll_side as N  # noqa: E402

NLL_BIN = Path("/wd1/mdenolle_data/reloc_v5/src/NonLinLoc/src/bin")
WORK_PROD = Path("/wd4/mdenolle_v63_v052/run/work_time_v6_v0.5.2")
LAT = dict(x0=-513.0, y0=-709.0, z0=-5.0, shape={1.0: (971, 1434, 86), 0.5: (1941, 2867, 171)})
RICH = {"P": 1.33, "S": 1.28}
R_T05, R_COMB = 2.0, 5.0
PATCH = (-1.0, 2.0)
FLUID = {"P": {"water": 1.5, "air": 0.3}, "S": {"water": 0.4, "air": 0.3}}
RE = N.RE
DIST = [0, 0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12.5, 15, 17.5, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 110, 120,
        130, 140, 150]
H_BSF = [0.5, 1, 2, 4, 7, 10, 15, 20, 27]
ZMAX_FLAT = 40.0
WEST, NORTH = 6.0, 8.0          # km of box west of the station and on each side in y (east: 155 km)


def station(name):
    h = N.read_hdr(str(N.grid_path("S", name, "fine")) + ".hdr")
    return h["sx"], h["sy"], h["sz"]          # Lambert km, z' (flattened GTSRCE depth)


def build_fields(name, dx):
    """Laterally homogeneous copy of the station's production column (module docstring). Returns (origin, values per
    phase as (nx, ny, nz) SLOW_LEN arrays, info)."""
    import v052_model as V
    sx, sy, szf = station(name)
    sf = float(-V.surface_km(np.array([sx]), np.array([sy]))[0])      # km below sea level, true depth
    shp = LAT["shape"][dx]
    i_s, j_s = int(np.floor((sx - LAT["x0"]) / dx)), int(np.floor((sy - LAT["y0"]) / dx))
    m = int(round(1.0 / dx))                                           # nodes of the 0.5 km grid = 2 n1 - 1 (production)
    nzz = int(round(ZMAX_FLAT - LAT["z0"])) * m + 1
    zc = LAT["z0"] + dx * (np.arange(nzz) + 0.5)                        # flattened cell-centre depths
    zt = N.unflat(zc)
    ia, ib = m * int(np.floor(sx - WEST - LAT["x0"])), m * int(np.ceil(sx + 155.0 - LAT["x0"]))
    ja, jb = m * int(np.floor(sy - NORTH - LAT["y0"])), m * int(np.ceil(sy + NORTH - LAT["y0"]))
    nx, ny = ib - ia + 1, jb - ja + 1
    xc = LAT["x0"] + dx * (np.arange(ia, ib + 1) + 0.5)
    yc = LAT["y0"] + dx * (np.arange(ja, jb + 1) + 0.5)
    ox = LAT["x0"] + np.floor(sx - LAT["x0"])
    oy = LAT["y0"] + np.floor(sy - LAT["y0"])
    px = (xc >= ox + PATCH[0]) & (xc <= ox + PATCH[1])
    py = (yc >= oy + PATCH[0]) & (yc <= oy + PATCH[1])
    k_s = int(np.floor((szf - LAT["z0"]) / dx))                         # station cell
    out, info = {}, dict(station=name, dx=dx, sx=sx, sy=sy, sz_flat=szf, sf_true=sf, i_s=i_s, j_s=j_s, k_s=k_s,
                         patch_cols=[int(px.sum()), int(py.sum())])
    for ph in ("P", "S"):
        a = np.memmap(WORK_PROD / f"field_{dx:g}.{ph}.buf", dtype="<f4", mode="r", shape=shp)
        col = np.array(a[i_s, j_s, :nzz], dtype="f8")                   # production station column (SLOW_LEN)
        fl = np.where(zt < 0, FLUID[ph]["air"], FLUID[ph]["water"])
        fluid_col = dx / (fl * np.exp(zc / RE))
        above = zt < sf                                                # centre above the surface
        normal = np.where(above, fluid_col, col)
        patch = np.where(np.arange(nzz) >= k_s, col, fluid_col)
        f = np.broadcast_to(normal, (nx, ny, nzz)).copy()
        f[np.ix_(px, py, np.arange(nzz))] = patch
        out[ph] = f.astype("<f4")
        v = dx / (col * np.exp(zc / RE))
        info[f"col_{ph}"] = [round(float(x), 4) for x in v[: int(12 / dx)]]
        info[f"above_{ph}"] = int(above.sum())
    return (LAT["x0"] + dx * ia, LAT["y0"] + dx * ja, LAT["z0"]), out, info


def grid2time(wd, tag, origin, dx, field, ph, name, sx, sy, szf):
    wd.mkdir(parents=True, exist_ok=True)
    root = wd / f"mod_{tag}.{ph}.mod"
    field.tofile(f"{root}.buf")
    nx, ny, nz = field.shape
    Path(f"{root}.hdr").write_text(f"{nx} {ny} {nz}  {origin[0]:f} {origin[1]:f} {origin[2]:f}  {dx:f} {dx:f} {dx:f} "
                                   f"SLOW_LEN FLOAT\nTRANSFORM  NONE\n")
    ctl = wd / f"g2t_{tag}_{ph}.in"
    ctl.write_text(f"CONTROL 1 54321\nTRANS NONE\nGTFILES mod_{tag} t_{tag} {ph}\nGTMODE GRID3D ANGLES_NO\n"
                   f"GTSRCE {name} XYZ {sx:.6f} {sy:.6f} {szf:.4f} 0.0\nGT_PLFD 1.0e-3 0\n")
    with open(wd / f"g2t_{tag}_{ph}.log", "w") as f:
        subprocess.run([str(NLL_BIN / "Grid2Time"), ctl.name], cwd=wd, stdout=f, stderr=subprocess.STDOUT, check=True)
    base = wd / f"t_{tag}.{ph}.{name}.time"
    h = N.read_hdr(f"{base}.hdr")
    t = np.fromfile(f"{base}.buf", "<f4").reshape(h["nx"], h["ny"], h["nz"])
    return h, t


def combine(h1, t1, t05, ph):
    """Production combination and taper (b4_time_grids.job)."""
    t05s = t05[::2, ::2, ::2]
    assert t05s.shape == t1.shape, (t05s.shape, t1.shape)
    tt = t05s - RICH[ph] * (t1 - t05s)
    ax = [h1[o] + h1["dx"] * np.arange(n) - s for o, n, s in (("x0", h1["nx"], h1["sx"]), ("y0", h1["ny"], h1["sy"]),
                                                               ("z0", h1["nz"], h1["sz"]))]
    r = np.sqrt(ax[0][:, None, None] ** 2 + ax[1][None, :, None] ** 2 + ax[2][None, None, :] ** 2)
    w = np.clip((r - R_T05) / (R_COMB - R_T05), 0.0, 1.0)
    return t05s + w * (tt - t05s), t05s


def trilinear(h, t, x, y, zf):
    from scipy.ndimage import map_coordinates
    c = np.vstack([(np.asarray(x) - h["x0"]) / h["dx"], (np.asarray(y) - h["y0"]) / h["dy"],
                   (np.asarray(zf) - h["z0"]) / h["dz"]])
    return map_coordinates(t, c, order=1, mode="nearest")


def seismo(*args):
    p = subprocess.run(["seismo", *args], capture_output=True, text=True)
    try:
        return p.returncode, json.loads(p.stdout)
    except json.JSONDecodeError:
        return p.returncode, {"stdout": p.stdout[-2000:], "stderr": p.stderr[-2000:]}


def one(name, work, out):
    import v052_model as V
    wd, od = work / name, out / name
    od.mkdir(parents=True, exist_ok=True)
    res = {}
    grids = {}
    infos = {}
    for dx, tag in ((1.0, "1"), (0.5, "05")):
        origin, fields, info = build_fields(name, dx)
        infos[tag] = info
        for ph in ("P", "S"):
            grids[(tag, ph)] = grid2time(wd, tag, origin, dx, fields[ph], ph, name, info["sx"], info["sy"],
                                         info["sz_flat"])
    sx, sy, szf, sf = infos["1"]["sx"], infos["1"]["sy"], infos["1"]["sz_flat"], infos["1"]["sf_true"]
    # events (true depth sf + h) along +x
    ev = [(h, d) for h in H_BSF for d in DIST]
    hh = np.array([e[0] for e in ev]); dd = np.array([e[1] for e in ev])
    zt = sf + hh
    zf = N.flat(zt)
    rows = []
    for ph in ("P", "S"):
        h1, t1 = grids[("1", ph)]
        h05, t05 = grids[("05", ph)]
        T, T05s = combine(h1, t1, t05, ph)
        for lab, arr in (("T", T), ("T05", T05s), ("T1", t1)):
            tv = trilinear(h1, arr, sx + dd, np.full(dd.shape, sy), zf)
            for i in range(len(ev)):
                rows.append(dict(cand=lab, event_id=f"e{i:03d}", station=name, phase=ph,
                                 source_depth_km=round(float(zt[i]), 6), receiver_depth_km=round(float(N.unflat(szf)), 6),
                                 distance_km=float(dd[i]), time_s=float(tv[i])))
    allc = pd.DataFrame(rows)
    geom = allc[allc.cand == "T"][["phase", "source_depth_km", "receiver_depth_km", "distance_km"]]
    geom.to_csv(od / "geometry.csv", index=False)
    # continuous production column at the station, from the seafloor down
    h = np.r_[np.arange(0.0, 1.5, 0.004), np.arange(1.5, 45.0 + 1e-9, 0.02)]   # 4 m in the sediment, 20 m below
    vp, vs, _, _ = V.velocity(np.full(h.shape, sx), np.full(h.shape, sy), sf + h, sf=sf)
    pd.DataFrame(dict(depth_km=np.round(sf + h, 6), vp=vp, vs=vs)).to_csv(od / "model_exact.csv", index=False)
    rc, j = seismo("forward", "reference", "--model", str(od / "model_exact.csv"), "--geometry", str(od / "geometry.csv"),
                   "--flatten", "--out", str(od / "reference_exact.csv"))
    res["reference_rc"] = rc
    for lab in ("T", "T05", "T1"):
        c = allc[allc.cand == lab].drop(columns="cand")
        c.to_csv(od / f"candidate_{lab}.csv", index=False)
        rc, j = seismo("forward", "compare", "--candidate", str(od / f"candidate_{lab}.csv"), "--reference",
                       str(od / "reference_exact.csv"), "--out-dir", str(od / f"{lab}_vs_exact"), "--label",
                       f"production NLL recipe ({lab}) in the laterally homogeneous {name} column vs exact 1D")
        res[lab] = dict(rc=rc, stats=j.get("stats"), verdict=j.get("verdict"),
                        checks={c.get("check_id"): c["status"] for c in j.get("checks", [])}
                        if isinstance(j.get("checks"), list) else None)
    ref = pd.read_csv(od / "reference_exact.csv")
    k = ["phase", "source_depth_km", "receiver_depth_km", "distance_km"]
    for lab in ("T", "T05", "T1"):
        c = allc[allc.cand == lab]
        m = c.merge(ref, on=k, suffixes=("", "_ref"))
        m["dt"] = m.time_s - m.time_s_ref
        m["dbin"] = pd.cut(m.distance_km, [-0.1, 5, 15, 30, 60, 100, 151])
        res[lab]["by_distance"] = {f"{ph}{b}": round(float(v), 4) for (ph, b), v in
                                   m.groupby(["phase", "dbin"], observed=True).dt.median().items()}
        m["hbin"] = pd.cut(m.source_depth_km - sf, [0, 1.5, 4.5, 12, 30])
        res[lab]["by_depth_bsf"] = {f"{ph}{b}": round(float(v), 4) for (ph, b), v in
                                    m.groupby(["phase", "hbin"], observed=True).dt.median().items()}
    res["info"] = infos
    (od / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stations", default="J69C.7D,J63A.7D,J63B.7D,J63C.7D")
    a = ap.parse_args()
    for s in a.stations.split(","):
        r = one(s, Path(a.work), Path(a.out))
        print(s, " | ".join(f"{lab}: " + " ".join(f"{p} med {r[lab]['stats'][p]['median_dt']:+.3f} p95 "
                                                       f"{r[lab]['stats'][p]['p95_abs_dt']:.3f}" for p in ("P", "S")
                                                       if isinstance(r[lab].get('stats'), dict) and p in r[lab]['stats'])
                                 for lab in ("T", "T05", "T1")), flush=True)


if __name__ == "__main__":
    main()
