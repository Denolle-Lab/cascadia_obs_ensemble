"""N1a arm 3: SSST with the production recipe (b4_v6_reloc.py: Loc2ssst, LSPHSTAT, WeightFloor, LSGRID spacing,
path-scaled corrections D-B128, accumulated passes, CharDist 9999 then 16 km) on the fixed event set of one tile group,
with a zero-mean constraint per phase and damping, run to convergence (PRIVATE; outputs in SCR/ssst/<set>).

  python n1a_ssst.py SET [--maxpass 10]

The production code is imported, not copied: b4_v6_reloc.cmd_lss and cmd_nll run on a root (SCR/ssst/<set>) whose plan
holds only the set's events (production tiles, boxes and job layout of n1a_run.py prep; base grids = links to the
production tile cuts). Pass it0 is the arm-0 run (production it0 recipe, reproduced).

Zero-mean and damping (Loc2ssst has neither). Loc2ssst's correction at a node is the Gaussian-weighted mean of
(Res + Tcorr) of the selected arrivals (Loc2ssst.c get_ssst_value; LSPHSTAT selects events by RMS, readings, gap, Len3 and
arrivals by |Res| <= 1 s P, 2 s S). Before each Loc2ssst pass k the Tcorr column of every arrival in it<k>/hyp is
rewritten so that Res + Tcorr' = f_s (Res + C_old) - C_old - m_phase, where
  C_old  = accumulated correction at the event: T_g<k-1>(x) - T_base(x), both read with the production trilinear rule
           (b4_v6_reloc._trilinear) from the grids NLLoc read (0 at k = 0);
  f_s    = n_s / (n_s + LAMBDA): damping of the total correction of station-phase s (n_s = selected arrivals of s);
  m_phase = pick-weighted mean of f_s (Res + C_old) over the selected arrivals of the phase (zero-mean of the totals).
So the corrected grids hold, near the events, T_base + f_s (raw residual) - m_phase instead of T_base + raw residual.
The selection (LSPHSTAT) does not use Tcorr, so it is unchanged. The realised mean of the totals per phase is reported.
Convergence: largest |pick-mean increment| over station-phases with >= 10 selected arrivals < 0.01 s, or MAXPASS passes.

Widened-cap arm (--obs-s-max X, verifier B / coordinator 22:47): the S residual cap is X s for OBS (shelf/slope and deep)
and stays 2 s for land; P stays 1 s. Loc2ssst has one global cap per phase, so LSPHSTAT gets S max X and every land S
arrival with 2 s < |Res| <= X gets Res = 99 in the Loc2ssst input copy (Loc2ssst selects on |Res| only and uses Res + Tcorr
only for selected arrivals, Loc2ssst.c lines 873 and 1101). Root SCR/ssst/<set>_obsS<X>. Everything else as above.
Every pass records the arrivals beyond the cap per station class and phase (and beyond the production cap).
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from n1a_common import (FINE, GRID_MD5, PROD, PROD_ROOT, SCR, json_dump, log, parse_event_hyp, read_blocks,
                        unflatten, floor_height_km, NPROC, MEM_MIN_GB, md5)

LAMBDA = float(os.environ.get("N1A_LAMBDA", "10"))
TOL = 0.01
MAXPASS_DEFAULT = 10
RESMAX = {"P": 1.0, "S": 2.0}                # LSPHSTAT "0.6 6 300.0 1.0 2.0 30.0" (b4_v6_ssst.LSPHSTAT)
OBS_S_MAX = None                             # --obs-s-max: S cap for OBS (land keeps RESMAX["S"])
EVSEL = dict(rms=0.6, nrdg=6, gap=300.0, len3=30.0)


def setup_env(sname, maxpass):
    r6 = SCR / "ssst_r6"
    (r6 / "control").mkdir(parents=True, exist_ok=True)
    for f in ("nproc", "nproc_lss"):                 # read live by the production pools: an existing cap is kept
        if not (r6 / "control" / f).exists():
            (r6 / "control" / f).write_text(f"{NPROC}\n")
    os.environ.update(V6_ROOT=str(r6), VERSION="0.5.2", TIME="time_v6_v0.5.2", V6_FINE=str(FINE),
                      V6_WIDE=str(PROD / "wide_time_v6_v0.5.2"), V6_GRID_MD5=str(GRID_MD5),
                      V6_OBS=str(PROD / "obs_tiles_v6"), V6_SCHEDULE=",".join(["9999"] + ["16"] * (maxpass - 1)),
                      V6_MEM_MIN_GB=str(MEM_MIN_GB + 2), V6_DISK_MIN_GB="500", V6_LSS_SCALE="1", NPROC_NLL=str(NPROC))


def build_root(root, sname):
    """plan files of the set (production tiles and boxes, n1a_run.py prep jobs), base links, it0 = arm-0 run."""
    import b4_v6_reloc as V
    P = root / "plan"
    if (P / "plan.json").exists():
        return
    jobs = json.loads((SCR / "jobs" / "jobs.json").read_text())[sname]
    (P / "obs").mkdir(parents=True, exist_ok=True)
    pt = pd.read_csv(PROD_ROOT / "plan" / "tiles.csv").set_index("tile")
    tiles = sorted({j["tile"] for j in jobs.values()})
    counts, events = [], []
    for name, j in jobs.items():
        shutil.copyfile(SCR / "jobs" / sname / f"{name}.obs", P / "obs" / f"{name}.obs")
    for t in tiles:
        bl = (root / "base" / t)
        bl.parent.mkdir(parents=True, exist_ok=True)
        if not bl.is_symlink():
            bl.symlink_to(PROD_ROOT / "base" / t)
        used = json.loads((bl / "base.json").read_text())
        sp = {}
        for name in [n for n, j in jobs.items() if j["tile"] == t]:
            for b in read_blocks(P / "obs" / f"{name}.obs"):
                eid, arr = V.RN.block_arrivals(b)
                for ph, sta in arr:
                    sp[(ph, sta)] = sp.get((ph, sta), 0) + 1
                nf = sum(used.get(f"{ph}.{sta}") == "fine" for ph, sta in arr)
                events.append((eid, t, name, len(arr), nf, len(arr) - nf))
        counts += [(t, ph, sta, n) for (ph, sta), n in sorted(sp.items())]
    tl = pt.loc[tiles].reset_index()
    tl.to_csv(P / "tiles.csv", index=False)
    (P / "jobs.json").write_text(json.dumps({n: dict(tile=j["tile"], n=j["n"]) for n, j in jobs.items()}, indent=0))
    pd.DataFrame(counts, columns=["tile", "phase", "sta", "n"]).to_parquet(P / "stph_counts.parquet", index=False)
    pd.DataFrame(events, columns=["ID", "tile", "job", "n_obs", "n_fine_base", "n_wide_base"]).to_parquet(
        P / "events.parquet", index=False)
    stph = pd.DataFrame(counts, columns=["tile", "phase", "sta", "n"]).groupby("tile").size()
    nb = int(sum(int(tl.set_index("tile").loc[t, "nx"]) * int(tl.set_index("tile").loc[t, "ny"]) * V.RN.NZ * 4 * 2 * n
                 for t, n in stph.items()))
    # it0 = the arm-0 run (production it0 recipe), its job folders linked; hyp/<tile>.hyp written per pass
    it0 = root / "it0"
    it0.mkdir(exist_ok=True)
    src = SCR / "runs" / f"it0_{sname}"
    for name in jobs:
        ln = it0 / name
        if not ln.is_symlink():
            ln.symlink_to(src / name)
    shutil.copyfile(src / "run.json", it0 / "run.json")
    (P / "plan.json").write_text(json.dumps(dict(set=sname, tiles=len(tiles), jobs=len(jobs), events=len(events),
                                                 corrected_grid_bytes_per_pass=nb, base="links to " + str(PROD_ROOT / "base"),
                                                 it0=str(src), utc=time.strftime("%FT%T%z")), indent=1))


# ------------------------------------------------------------------------------------------------ grid sampling
_G = {}


def grid_at(path_root, key, x, y, z):
    """trilinear value (production rule) of grid <path_root>.<key>.time at points (run frame)."""
    import b4_v6_reloc as V
    f = Path(f"{path_root}.{key}.time.buf")
    g = V._ghdr(f.with_suffix(".hdr"))
    a = np.memmap(os.path.realpath(f), dtype="<f4", mode="r", shape=g["n"])
    return V._trilinear(a, g, np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))


def pass_arrivals(root, k):
    """events and arrivals of it<k> with the tile of each event."""
    rd = root / f"it{k}"
    evs, arrs = [], []
    for f in sorted(rd.glob("*/loc.*_v4_*.grid0.loc.hyp")):
        e, a = parse_event_hyp(f)
        if "ID" not in e:
            continue
        e["job"] = f.parent.name
        e["file"] = str(f)
        evs.append(e)
        for x in a:
            x["ID"] = e["ID"]
        arrs += a
    ev = pd.DataFrame(evs)
    ar = pd.DataFrame(arrs)
    return ev, ar


def rewrite_inputs(root, k, sname):
    """write it<k>/hyp/<tile>.hyp with the zero-mean, damped Tcorr (docstring); returns the per-arrival table."""
    rd = root / f"it{k}"
    jobs = json.loads((root / "plan" / "jobs.json").read_text())
    ev, ar = pass_arrivals(root, k)
    ev["tile"] = ev.job.map(lambda j: jobs[j]["tile"])
    # Loc2ssst selection (LSPHSTAT): LOCATED, rms, readings, gap, len3; arrivals |Res| <= max per phase
    sel_ev = ev[(ev.status == "LOCATED") & (ev.rms <= EVSEL["rms"]) & (ev.nphs >= EVSEL["nrdg"]) &
                (ev.gap <= EVSEL["gap"]) & (ev.len3 <= EVSEL["len3"])]
    a = ar.merge(ev[["ID", "tile", "x", "y", "z"]], on="ID")
    from n1a_common import stations
    a["cls"] = a.sta.map(stations().cls).fillna("unknown")
    a["resmax"] = a.phase.map(RESMAX).fillna(1e9)
    if OBS_S_MAX is not None:
        a.loc[(a.phase == "S") & (a.cls != "land"), "resmax"] = OBS_S_MAX
    a["sel"] = a.ID.isin(sel_ev.ID) & (a.res.abs() <= a.resmax)
    # Loc2ssst's own cap is global per phase: arrivals inside it but outside the class cap are written with Res = 99
    gmax = {"P": RESMAX["P"], "S": max(RESMAX["S"], OBS_S_MAX or 0.0)}
    a["force_out"] = (a.res.abs() > a.resmax) & (a.res.abs() <= a.phase.map(gmax).fillna(1e9))
    # accumulated correction at the event: T_g<k-1> - T_base (0 at k = 0)
    a["c_old"] = 0.0
    if k > 0:
        for (t, ph, sta), g in a[a.ID.isin(ev.ID[ev.status == "LOCATED"])].groupby(["tile", "phase", "sta"]):
            key = f"{ph}.{sta}"
            tb = grid_at(root / "base" / t / "cascadia3d", key, g.x, g.y, g.z)
            tg = grid_at(root / f"g{k - 1}" / t / "cascadia3d", key, g.x, g.y, g.z)
            a.loc[g.index, "c_old"] = tg - tb
    s = a[a.sel]
    n_s = s.groupby(["sta", "phase"]).size()
    a["n_s"] = [n_s.get((st, ph), 0) for st, ph in zip(a.sta, a.phase)]
    a["f_s"] = a.n_s / (a.n_s + LAMBDA)
    a["raw"] = a.res + a.c_old
    a["tot_new"] = a.f_s * a.raw
    m = a[a.sel].groupby("phase").tot_new.mean().to_dict()
    a["m_phase"] = a.phase.map(m).fillna(0.0)
    a["tot_new"] -= a.m_phase
    a["inc"] = a.tot_new - a.c_old             # wanted Res + Tcorr'
    a["tcorr_new"] = a.inc - a.res
    # write the per-tile Loc2ssst inputs from the per-event files, Tcorr replaced arrival by arrival
    hd = rd / "hyp"
    if hd.is_symlink() or hd.exists():
        if hd.is_symlink():
            hd.unlink()
        else:
            shutil.rmtree(hd)
    hd.mkdir()
    look = {(i, st, ph): v for i, st, ph, v in zip(a.ID, a.sta, a.phase, a.tcorr_new)}
    out_set = set(zip(a.ID[a.force_out], a.sta[a.force_out], a.phase[a.force_out]))
    for t, g in ev.groupby("tile"):
        with open(hd / f"{t}.hyp", "w") as fo:
            for f, eid in zip(g.file, g.ID):
                out, on = [], False
                for ln in open(f, errors="replace"):
                    if ln.startswith("PHASE ID"):
                        on = True
                    elif ln.startswith("END_PHASE"):
                        on = False
                    elif on and ">" in ln:
                        head, calc = ln.rstrip("\n").split(">", 1)
                        tt = calc.split()
                        hs = head.split()
                        v = look.get((eid, hs[0], hs[4]))
                        if v is not None:
                            tt[11] = f"{v:.5f}"
                            if (eid, hs[0], hs[4]) in out_set:
                                tt[1] = "99.00000"
                            ln = head + ">  " + "  ".join(tt) + "\n"
                    out.append(ln)
                fo.write("".join(out).rstrip("\n") + "\n\n")
    # copy of the per-pass record (the arrivals of it<k>, the realised totals)
    a.to_parquet(root / f"ssst_inputs_it{k}.parquet", index=False)
    st = a[a.sel].groupby(["sta", "phase"]).agg(n=("inc", "size"), inc_mean=("inc", "mean"), tot_mean=("tot_new", "mean"),
                                                 c_old_mean=("c_old", "mean"), raw_mean=("raw", "mean"),
                                                 dist_med=("dist", "median")).reset_index()
    st.to_csv(root / f"ssst_terms_it{k}.csv", index=False)
    big = st[st.n >= 10]
    rec = dict(k=k, arrivals=len(a), selected=int(a.sel.sum()), events_selected=len(sel_ev),
               m_phase=m, realised_tot_mean={p: float(a[a.sel & (a.phase == p)].tot_new.mean()) for p in ("P", "S")},
               max_abs_inc_mean_n10=float(big.inc_mean.abs().max()) if len(big) else None,
               p95_abs_inc=float(a[a.sel].inc.abs().quantile(0.95)) if a.sel.any() else None,
               excluded_by_resmax={p: int((a.ID.isin(sel_ev.ID) & (a.phase == p) & (a.res.abs() > a.resmax)).sum())
                                   for p in ("P", "S")})
    ine = a[a.ID.isin(sel_ev.ID) & a.phase.isin(["P", "S"])]
    rec["by_class"] = {f"{c}|{ph}": dict(arrivals=int(len(g)), beyond_cap=int((g.res.abs() > g.resmax).sum()),
                                         beyond_cap_late=int((g.res > g.resmax).sum()),
                                         beyond_production_cap=int((g.res.abs() > RESMAX[ph]).sum()),
                                         forced_out=int(g.force_out.sum()))
                       for (c, ph), g in ine.groupby(["cls", "phase"])}
    rec["obs_s_max"] = OBS_S_MAX
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--maxpass", type=int, default=MAXPASS_DEFAULT)
    ap.add_argument("--obs-s-max", type=float, default=None, help="S residual cap for OBS (widened-cap arm)")
    a = ap.parse_args()
    global OBS_S_MAX
    OBS_S_MAX = a.obs_s_max
    setup_env(a.set, a.maxpass)
    import b4_v6_reloc as V
    if OBS_S_MAX is not None:
        V.S.LSPHSTAT = f"0.6 6 300.0 {RESMAX['P']:.1f} {max(RESMAX['S'], OBS_S_MAX):.1f} 30.0"
    orig_account = V.RN.account
    V.RN.account = lambda rd, kind, n: orig_account(rd, kind, 2)      # stay within the core budget (D-B174, 14 cap)
    from concurrent.futures import ProcessPoolExecutor as _PPE
    V.ProcessPoolExecutor = lambda n=None: _PPE(min(n or 2, 2))      # production uses 16 workers for checks: cap at 2
    if V.FLOOR != "/wd1/mdenolle_data/reloc_v5/topo/topo_15s_cons_merged_eft.bin":
        raise SystemExit(f"floor {V.FLOOR} differs from the production floor")
    root = SCR / "ssst" / (a.set if OBS_S_MAX is None else f"{a.set}_obsS{OBS_S_MAX:g}")
    root.mkdir(parents=True, exist_ok=True)
    build_root(root, a.set)
    hist_f = root / "history.json"
    hist = json.loads(hist_f.read_text()) if hist_f.exists() else []
    for k in range(len(hist), a.maxpass):
        t0 = time.time()
        rec = rewrite_inputs(root, k, a.set)
        V.cmd_lss(argparse.Namespace(root=str(root), k=k, nproc=NPROC))
        V.cmd_nll(argparse.Namespace(root=str(root), k=k + 1, nproc=NPROC))
        rec["wall_s"] = round(time.time() - t0, 1)
        rec["char_dist_km"] = V.SCHEDULE[k]
        hist.append(rec)
        hist_f.write_text(json.dumps(hist, indent=1, default=str))
        log(f"ssst {a.set} pass {k} -> it{k + 1}: {rec}")
        if k >= 1 and rec["max_abs_inc_mean_n10"] is not None and rec["max_abs_inc_mean_n10"] < TOL:
            break
    # final record: the arrivals of the last pass (its totals at the final locations) for the term tables
    kf = len(hist)
    rec = rewrite_inputs(root, kf, a.set)
    json_dump(dict(set=a.set, passes=kf, converged=bool(rec["max_abs_inc_mean_n10"] is not None and
                                                         rec["max_abs_inc_mean_n10"] < TOL),
                   final_increment=rec, lambda_picks=LAMBDA, tol_s=TOL, maxpass=a.maxpass, schedule=list(V.SCHEDULE),
                   obs_s_max=OBS_S_MAX, lsphstat=V.S.LSPHSTAT,
                   loc2ssst_md5=md5(V.LOC2SSST), utc=time.strftime("%FT%T%z")), root / "ssst.json")


if __name__ == "__main__":
    main()
