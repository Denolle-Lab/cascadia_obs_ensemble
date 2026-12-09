#!/usr/bin/env python
"""F2a stage 1b (draft/test run), step 4: NonLinLoc synthetic recovery of the D1D grids in a world where the exact
answer is known and D1D is not exact by construction (stage1b_notes R4).

World: per station, the 'tile' world of sl1b_worlds (the station's own column above z_src + 1 km, the v0.5.2 column
under the tile centre below z_src + 3 km), copied laterally. Design after VF2a-B line 1 (own code):
  synth  : sources R (it2 hypocentres with their real tile-OBS picks and pick errors; PRIVATE), RF (the same with all
           10 tile OBS, P and S, errors 0.1 / 0.2 s), D (5 x 5 epicentres x 9 depths 0.5-25 km below 2.882 km),
           N (10 epicentres 2-12 km from J69C x 7 depths 0.25-5 km below J69C); noise-free exact times in each
           station's world; picks of sources less than 0.005 km below the station are dropped.
  grids  : per station and phase, on the tile's 0.25 km lattice to z' = 40 km:
           exact025 (control): exact world times at every node;
           d1d025 (candidate): R_world + E_sta - R_lat (Grid2Time in the world on F2a's real box; R_lat from the
           stage 1b build's lathom T_B on the same box);
           plain025: R_world alone (F2a's recipe with the near zone off), for reference.
  nll    : NonLinLoc (production binary; the tile's it2 control with LOCGRID z cut at 46 nodes, LOCTOPO_SURFACE removed
           because each world has a flat seafloor, LOCFILES redirected).
  score  : located minus true depth (+ deeper), candidate minus control per source; summaries by set and depth band.
Usage: python sl1b_recovery.py synth|grids|nll|score [--sta S] [--gridset G] [--column hung] [--nproc 4]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl1b_common as B  # noqa: E402
import sl1b_exact as E  # noqa: E402
import sl1b_g6 as G6  # noqa: E402
import sl1b_pickgeom as PG  # noqa: E402
import sl1b_recipe as RC  # noqa: E402
import sl1b_worlds as W  # noqa: E402
import sl_grid as G  # noqa: E402

C, N = B.C, B.N
STAS = C.TILE_OBS
WORLD = "tile"
NZ40 = 181                                   # 0.25 km nodes from z' = -5 to 40 km
ZMAX_SRC = 38.0
Z_REF_D, Z_REF_N = 2.882, 2.544


def dirs(col):
    cf = B.cfg()
    return (Path(cf["work"]) / "recovery" / col, cf["run"] / "checks" / "recovery" / col)


def world_col(st):
    return W.column_world(st, WORLD)


def synth(col):
    cf = B.cfg()
    B.set_column(col)
    wk, out = dirs(col)
    wk.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    tdir = Path(cf["v63_run"]) / "v63" / "it2" / cf.get("tile", "t10_45")
    ev, pk = PG.events(tdir), PG.picks(tdir)
    st = {s: C.station(s, 2.0) for s in STAS}
    src = []
    for e in ev.itertuples():
        z = float(N.unflat(e.zf))
        src.append(dict(set="R", sid=e.pid, x=e.x, y=e.y, z=z))
        src.append(dict(set="RF", sid="F" + e.pid, x=e.x, y=e.y, z=z))
    for d in (0.5, 1, 2, 4, 7, 10, 15, 20, 25):
        for i, x in enumerate(np.linspace(-278, -223, 5)):
            for j, y in enumerate(np.linspace(401, 456, 5)):
                src.append(dict(set="D", sid=f"D_{i}{j}_{d:g}", x=x, y=y, z=Z_REF_D + d))
    near = [(-219.0, 400.0), (-219.0, 406.0), (-219.0, 412.0), (-222.0, 403.0), (-222.0, 409.0), (-225.0, 406.0),
            (-225.0, 414.0), (-227.0, 400.0), (-220.0, 416.0), (-224.0, 398.0)]
    for k, (x, y) in enumerate(near):
        for d in (0.25, 0.5, 1, 1.5, 2, 3, 5):
            src.append(dict(set="N", sid=f"N_{k}_{d:g}", x=x, y=y, z=st["J69C.7D"].z_sta + d))
    src = pd.DataFrame(src)
    arr = []
    for s_ in src.itertuples():
        if s_.set == "R":
            g = pk[(pk.pid == s_.sid) & pk.station.isin(STAS)]
            lst = [(r.station, r.phase, r.err) for r in g.itertuples()]
        else:
            lst = [(s, ph, 0.1 if ph == "P" else 0.2) for s in STAS for ph in "PS"]
        arr += [dict(set=s_.set, sid=s_.sid, sta=a, phase=b, err=c) for a, b, c in lst]
    arr = pd.DataFrame(arr).merge(src[["sid", "x", "y", "z"]], on="sid")
    arr["X"] = np.hypot(arr.x - arr.sta.map(lambda s: st[s].sx), arr.y - arr.sta.map(lambda s: st[s].sy))
    arr["z_sta"] = arr.sta.map(lambda s: st[s].z_sta)
    arr["dropped_above_sta"] = (arr.z - arr.z_sta) < 0.005
    arr["t_exact"] = np.nan
    for (s, ph), g in arr[~arr.dropped_above_sta].groupby(["sta", "phase"]):
        zb, vp, vs = world_col(st[s])
        tops, vf = C.flatten_layers(zb, vp if ph == "P" else vs)
        arr.loc[g.index, "t_exact"] = [E.first_arrival(tops, vf, float(N.flat(z)), float(N.flat(st[s].z_sta)),
                                                       np.array([X]))[0] for z, X in zip(g.z, g.X)]
    src.to_csv(out / "sources_PRIVATE.csv", index=False)
    arr.to_csv(out / "arrivals_truth_PRIVATE.csv", index=False)
    print("sources", src.groupby("set").size().to_dict(), "arrivals", arr.groupby("set").size().to_dict(),
          "dropped", int(arr.dropped_above_sta.sum()))


def grids(col, sta):
    cf = B.cfg()
    B.set_column(col)
    RC.use_work_cache()
    st = C.station(sta, 2.0)
    wk, out = dirs(col)
    box = json.loads((Path(cf["f2a_work"]) / "real" / "dx0.25_d2" / sta / "info.json").read_text())["box"]
    spec = dict(G.out_specs(st, box, "real")["0.25km"])
    spec["nz"] = NZ40
    wd = wk / "build" / sta
    wd.mkdir(parents=True, exist_ok=True)
    info = dict(station=sta, column=col, world=WORLD, box=box, spec=spec, phases={})
    wcol = world_col(st)
    xs = spec["x0"] + spec["d"] * np.arange(spec["nx"])
    ys = spec["y0"] + spec["d"] * np.arange(spec["ny"])
    zt = N.unflat(spec["z0"] + spec["d"] * np.arange(spec["nz"]))
    r = np.hypot(xs[:, None] - st.sx, ys[None, :] - st.sy).ravel()
    for ph in "PS":
        pinfo = {}
        f = G6.field_phase(st, box, wcol, ph)
        hw, Tw, secs, wbase = G6.grid2time(wd, WORLD, box, f, ph, st, cf["nll_bin"])
        del f
        pinfo["grid2time_world_s"] = round(secs, 1)
        lbase = Path(cf["work"]) / "build" / col / sta / f"t_lat.{ph}.{sta}.time"
        hl = N.read_hdr(f"{lbase}.hdr")
        Tl = np.memmap(f"{lbase}.buf", dtype="<f4", mode="r", shape=(hl["nx"], hl["ny"], hl["nz"]))
        rdir = G.R_DIR
        G.R_DIR = -1.0
        try:
            Rw, _ = G.correct(st, "lathom", hw, Tw, ph, spec)
            Rl, _ = G.correct(st, "lathom", hl, Tl, ph, spec)
        finally:
            G.R_DIR = rdir
        zb, v = RC.station_col_ext(st, ph)
        rg, tab = RC.exact_table(zb, v, st.z_sta, zt, float(r.max()) + 0.2, r_min=float(r.min()))
        Es = np.stack([np.interp(r, rg, tab[k]) for k in range(zt.size)], 1).reshape(Rw.shape)
        zbw, vpw, vsw = wcol
        vw = vpw if ph == "P" else vsw
        zbw_e, vw_e = np.r_[-6.0, zbw], np.r_[vw[0], vw]
        rg, tab = RC.exact_table(zbw_e, vw_e, st.z_sta, zt, float(r.max()) + 0.2, r_min=float(r.min()))
        Ew = np.stack([np.interp(r, rg, tab[k]) for k in range(zt.size)], 1).reshape(Rw.shape)
        sets = {"exact025": Ew, "d1d025": Rw + Es - Rl, "plain025": Rw}
        for name, g in sets.items():
            root = wk / "grids" / name / f"cascadia3d.{ph}.{sta}.time"
            G.write_grid(root, g.astype("<f4"), spec, st)
        below = (zt[None, None, :] >= st.z_sta + 0.25) & np.ones(Rw.shape, bool)
        pinfo["d1d_minus_exact_nodes"] = dict(zip(["median", "p95abs", "maxabs"], [
            round(float(np.median((Rw + Es - Rl - Ew)[below])), 5),
            round(float(np.percentile(np.abs(Rw + Es - Rl - Ew)[below], 95)), 5),
            round(float(np.abs(Rw + Es - Rl - Ew)[below].max()), 5)]))
        pinfo["plain_minus_exact_nodes_median"] = round(float(np.median((Rw - Ew)[below])), 5)
        for ext in ("buf", "hdr"):
            Path(f"{wbase}.{ext}").unlink(missing_ok=True)
        info["phases"][ph] = pinfo
        print(sta, col, ph, json.dumps(pinfo), flush=True)
    (wd / "info.json").write_text(json.dumps(info, indent=1, default=float))


def nll(col, gridset, nproc, sets=("R", "RF", "D", "N")):
    cf = B.cfg()
    wk, out = dirs(col)
    arr = pd.read_csv(out / "arrivals_truth_PRIVATE.csv")
    arr = arr[~arr.dropped_above_sta & arr.set.isin(sets)]
    run = wk / "nll" / gridset
    gd = run / "grids"
    gd.mkdir(parents=True, exist_ok=True)
    for sta in sorted(arr.sta.unique()):
        for ph in "PS":
            for ext in ("hdr", "buf"):
                s = wk / "grids" / gridset / f"cascadia3d.{ph}.{sta}.time.{ext}"
                d = gd / s.name
                assert s.exists(), s
                if not d.exists():
                    d.symlink_to(s)
    ctl0 = (Path(cf["v63_run"]) / "v63" / "it2" / cf.get("tile", "t10_45") / "last.in").read_text()
    ctl0 = re.sub(r"^LOCTOPO_SURFACE.*\n", "", ctl0, flags=re.M)
    ctl0 = re.sub(r"^LOCGRID .*$", "LOCGRID 66 66 46 -283.0 396.0 -5.0 1.0 1.0 1.0 PROB_DENSITY SAVE", ctl0, flags=re.M)
    ctl0 = re.sub(r"^LOCHYPOUT .*$", "LOCHYPOUT SAVE_NLLOC_ALL NLL_FORMAT_VER_2 FILENAME_PUBLIC_ID", ctl0, flags=re.M)
    assert not re.search(r"^LOCTOPO", ctl0, re.M)
    OT = 10.0
    tasks = []
    for set_, g in arr.groupby("set"):
        sids = sorted(g.sid.unique())
        for c, ids in enumerate(np.array_split(np.array(sids), max(1, int(np.ceil(len(sids) / 60))))):
            wd = run / f"{set_}_{c:02d}"
            wd.mkdir(parents=True, exist_ok=True)
            lines = []
            for sid in ids:
                lines.append(f"PUBLIC_ID {sid}")
                for r in g[g.sid == sid].itertuples():
                    t = OT + r.t_exact
                    mm, ss = int(t // 60), t - 60 * int(t // 60)
                    lines.append(f"{r.sta:<10s} ?    ?    ? {r.phase}      ? 20200101 00{mm:02d} {ss:7.4f} GAU {r.err:9.2e} "
                                 "-1.00e+00 -1.00e+00 -1.00e+00 1.0")
                lines.append("")
            (wd / "events.obs").write_text("\n".join(lines) + "\n")
            ctl = re.sub(r"^LOCFILES .*$", f"LOCFILES {wd}/events.obs NLLOC_OBS {gd}/cascadia3d {wd}/loc", ctl0,
                         flags=re.M)
            (wd / "nlloc.in").write_text(ctl)
            tasks.append(wd)

    def go(wd):
        with open(wd / "nlloc.log", "w") as f:
            return subprocess.run(["nice", "-n", "15", str(Path(cf["nll_bin"]) / "NLLoc"), "nlloc.in"], cwd=wd,
                                  stdout=f, stderr=subprocess.STDOUT).returncode

    t0 = time.time()
    with ThreadPoolExecutor(nproc) as ex:
        rc = list(ex.map(go, tasks))
    assert all(r == 0 for r in rc), rc
    rows = []
    for wd in tasks:
        f = wd / "loc.sum.grid0.loc.hyp"
        if not f.exists():
            continue
        for blk in f.read_text().split("END_NLLOC"):
            m = re.search(r'^NLLOC "([^"]+)" "(\w+)"', blk, re.M)
            h = re.search(r"^HYPOCENTER\s+x\s+(\S+)\s+y\s+(\S+)\s+z\s+(\S+)\s+OT", blk, re.M)
            q = re.search(r"^QUALITY\s+Pmax\s+\S+\s+MFmin\s+\S+\s+MFmax\s+\S+\s+RMS\s+(\S+)\s+Nphs\s+(\d+)\s+Gap\s+(\S+)",
                          blk, re.M)
            o = re.search(r"^GEOGRAPHIC\s+OT\s+\d+\s+\d+\s+\d+\s+(\d+)\s+(\d+)\s+(\S+)", blk, re.M)
            if not m:
                continue
            row = dict(file=m.group(1), status=m.group(2))
            if h:
                row.update(xl=float(h.group(1)), yl=float(h.group(2)), zfl=float(h.group(3)))
            if q:
                row.update(rms=float(q.group(1)), nphs=int(q.group(2)), gap=float(q.group(3)))
            if o:
                row.update(ot=60 * int(o.group(2)) + float(o.group(3)))
            rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(run / "locs_raw.csv", index=False)
    info = dict(gridset=gridset, column=col, jobs=len(tasks), wall_s=round(time.time() - t0, 1),
                located=int((res.status == "LOCATED").sum()), utc=time.strftime("%FT%T%z"))
    (run / "run.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


def score(col, runs=("exact025", "d1d025", "plain025")):
    wk, out = dirs(col)
    src = pd.read_csv(out / "sources_PRIVATE.csv")
    excl = src[src.z > ZMAX_SRC].groupby("set").size().to_dict()
    src = src[src.z <= ZMAX_SRC]
    rec = []
    for run in runs:
        loc = pd.read_csv(wk / "nll" / run / "locs_raw.csv")
        loc["sid"] = loc.file.str.extract(r"loc\.\d{8}\.\d{6}_(.+)\.grid0$")[0]
        m = src.merge(loc[["sid", "status", "xl", "yl", "zfl", "rms", "nphs", "gap", "ot"]], on="sid", how="left")
        m["run"] = run
        m["z_loc"] = N.unflat(m.zfl)
        m["dz"] = m.z_loc - m.z
        m["dh"] = np.hypot(m.xl - m.x, m.yl - m.y)
        m["d_ot"] = m.ot - 10.0
        m["bsf_ref"] = np.where(m.set == "N", m.z - Z_REF_N, m.z - Z_REF_D)
        rec.append(m)
    rec = pd.concat(rec, ignore_index=True)
    rec.to_csv(out / "recovery_events_PRIVATE.csv", index=False)
    piv = rec.pivot_table(index="sid", columns="run", values="z_loc")
    stat = rec.pivot_table(index="sid", columns="run", values="status", aggfunc="first")
    base = src.set_index("sid")
    summ = []

    def q95(x):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        return float(np.percentile(np.abs(x), 95)) if x.size else np.nan

    for cand in [r for r in runs if r != "exact025"]:
        ok = (stat[cand] == "LOCATED") & (stat["exact025"] == "LOCATED")
        d = (piv[cand] - piv["exact025"])[ok]
        b = base.loc[d.index]
        bsf = np.where(b.set == "N", b.z - Z_REF_N, b.z - Z_REF_D)
        for set_ in ["all"] + sorted(b.set.unique()):
            for lab, sel in (("bsf>=0.5", bsf >= 0.5), ("bsf<0.5", bsf < 0.5), ("bsf>=2", bsf >= 2.0),
                             ("bsf>=10", bsf >= 10.0)):
                mm = sel & ((b.set == set_) if set_ != "all" else True)
                dd = d[np.asarray(mm)]
                e_c = rec[(rec.run == cand) & rec.sid.isin(dd.index)].dz
                e_x = rec[(rec.run == "exact025") & rec.sid.isin(dd.index)].dz
                summ.append(dict(candidate=cand, set=set_, subset=lab, n=int(dd.size),
                                 cand_minus_ctrl_median=round(float(dd.median()), 3) if dd.size else np.nan,
                                 cand_minus_ctrl_p95abs=round(q95(dd), 3) if dd.size else np.nan,
                                 cand_minus_ctrl_maxabs=round(float(dd.abs().max()), 3) if dd.size else np.nan,
                                 n_gt_0p2=int((dd.abs() > 0.2).sum()),
                                 cand_dz_median=round(float(e_c.median()), 3) if len(e_c) else np.nan,
                                 cand_absdz_p95=round(q95(e_c), 3) if len(e_c) else np.nan,
                                 ctrl_dz_median=round(float(e_x.median()), 3) if len(e_x) else np.nan,
                                 ctrl_absdz_p95=round(q95(e_x), 3) if len(e_x) else np.nan,
                                 verdict=("pass" if dd.size and abs(dd.median()) <= 0.2 and q95(dd) <= 0.2 else
                                          ("fail" if dd.size else "error: 0 rows"))))
    S = pd.DataFrame(summ)
    S["column"] = col
    S["excluded_deeper_than_38km"] = json.dumps(excl)
    S.to_csv(out / "recovery_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["synth", "grids", "nll", "score"])
    ap.add_argument("--column", default="hung")
    ap.add_argument("--sta", default="")
    ap.add_argument("--gridset", default="d1d025")
    ap.add_argument("--nproc", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "synth":
        synth(a.column)
    elif a.cmd == "grids":
        for s in a.sta.split(","):
            grids(a.column, s)
    elif a.cmd == "nll":
        nll(a.column, a.gridset, a.nproc)
    else:
        score(a.column)


if __name__ == "__main__":
    main()
