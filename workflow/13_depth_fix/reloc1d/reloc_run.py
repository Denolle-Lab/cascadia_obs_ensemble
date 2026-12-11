"""Relocation driver for the 1-D NonLinLoc recipe (nll1d): pick sets, grids, chunked NLLoc runs, hypocentre tables
(stage R1a; draft/test run, region config not signed off). Code only; every path comes from the caller.

Events are grouped by their production tile (search box = the TM bounding box of the v6.3 tile, z -5 to 80 km) and
run in chunks on a process pool; the CPU time of every NLLoc run is measured (getrusage of the child). Outputs per
event: status, maximum-likelihood hypocentre (never the PDF expectation, P-DF16), quality, arrivals given and used,
the merged-surface depth at the epicentre (bilinear, b4_surface.surface_m) and the above-surface and floor flags.
"""
from __future__ import annotations

import json
import resource
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nll1d as N  # noqa: E402

Z_BOX = (-5.0, 80.0)


def tm_xy(proj, lon, lat):
    x, y = proj(np.asarray(lon, float), np.asarray(lat, float))
    return np.asarray(x) / 1e3, np.asarray(y) / 1e3


def load_picks(obs_path, events: pd.DataFrame, stations: pd.DataFrame, proj, max_dist=None):
    """Picks of the relocation set with the TM epicentral distance from the v6.3 epicentre (the distance rule of
    bayes1d tools/make_real.py). events: ID, v63_lat, v63_lon; stations: sta, lat, lon, z_sensor_km_bsl.
    Returns (picks DataFrame, counts dict)."""
    ev = events.set_index("eid")
    st = stations.set_index("sta")
    rows = []
    for eid, pk in N.read_obs(obs_path):
        for sta, ph, t, err, ln in pk:
            rows.append((eid, sta, ph, t, err))
    p = pd.DataFrame(rows, columns=["eid", "sta", "ph", "t", "err"])
    miss_ev = sorted(set(p.eid) - set(ev.index))
    miss_st = sorted(set(p.sta) - set(st.index))
    if miss_ev or miss_st:
        raise RuntimeError(f"picks without event ({len(miss_ev)}) or station metadata ({len(miss_st)})")
    if p.duplicated(["eid", "sta", "ph"]).any():
        raise RuntimeError("duplicate (event, station, phase) picks")
    ex, ey = tm_xy(proj, ev.loc[p.eid, "v63_lon"].values, ev.loc[p.eid, "v63_lat"].values)
    sx, sy = tm_xy(proj, st.loc[p.sta, "lon"].values, st.loc[p.sta, "lat"].values)
    p["dist_v63_km"] = np.hypot(ex - sx, ey - sy)
    n_in = len(p)
    if max_dist is not None:
        p = p[p.dist_v63_km <= max_dist].copy()
    cnt = dict(picks_in=n_in, picks_out=int(len(p)), picks_removed_by_distance=int(n_in - len(p)),
               events_in=int(events.eid.nunique()), events_with_picks=int(p.eid.nunique()),
               stations=int(p.sta.nunique()), P=int((p.ph == "P").sum()), S=int((p.ph == "S").sum()),
               max_dist_km=None if max_dist is None else float(max_dist),
               max_pick_dist_v63_km=float(p.dist_v63_km.max()))
    return p, cnt


def grid_for(col, g, stations_used, proj, trans, work, nllbin, tag):
    """Shared grids of one column and per-station headers for the stations used. Returns grid root."""
    infos = {ph: N.build_column_grid(col, ph, g, Path(work) / "grids" / tag / ph, nllbin, trans) for ph in ("P", "S")}
    sx, sy = tm_xy(proj, stations_used.lon.values, stations_used.lat.values)
    w = stations_used.z_sensor_km_bsl.values.astype(float)
    if np.any(Z_BOX[0] - w < g.dmin) or np.any(Z_BOX[1] - w > g.dmax):
        raise RuntimeError(f"grid d range {g.dmin}..{g.dmax} does not cover the search box for every station "
                           f"(w_s {w.min():.3f}..{w.max():.3f})")
    root = Path(work) / "sta" / tag / "g"
    for ph in ("P", "S"):
        N.write_station_grids(infos[ph], zip(stations_used.sta.values, sx, sy, w), root, z_box=Z_BOX)
    return str(root), infos


def _run_chunk(args):
    wd, ctl_text, obs_text = args
    wd = Path(wd)
    done = wd / "chunk.json"
    if done.exists():
        return json.loads(done.read_text())
    wd.mkdir(parents=True, exist_ok=True)
    (wd / "events.obs").write_text(obs_text)
    (wd / "loc").mkdir(exist_ok=True)
    (wd / "nlloc.in").write_text(ctl_text)
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.time()
    with open(wd / "nll.log", "w") as f:
        try:
            rc = subprocess.run([_NLL[0], "nlloc.in"], cwd=wd, stdout=f, stderr=subprocess.STDOUT,
                                timeout=_NLL[1]).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    info = dict(rc=rc, wall_s=time.time() - t0, cpu_s=(r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime),
                maxrss_kb=r1.ru_maxrss)
    done.write_text(json.dumps(info))
    return info


_NLL = [None, None]


def _init(nll, timeout):
    _NLL[0], _NLL[1] = nll, timeout


def locate(picks: pd.DataFrame, events: pd.DataFrame, grid_root, proj, lat0, lon0, work, nllbin, topo,
           nproc=12, chunk=60, nodes=200000, extra=(), timeout=3600):
    """Run NLLoc on every event of `picks`, chunked by production tile. events: eid, obs_tile, v63_time.
    Returns the list of chunk folders and timing."""
    trans = N.trans_line(lat0, lon0)
    ev = events.set_index("eid")
    jobs = []
    for tile, eids in ev.loc[sorted(set(picks.eid))].groupby("obs_tile").groups.items():
        eids = sorted(eids)
        x0, x1, y0, y1 = N.tile_box_tm(tile, proj)
        lg = N.locgrid_box(x0, x1, y0, y1, *Z_BOX)
        for k in range(0, len(eids), chunk):
            sub = eids[k:k + chunk]
            obs = []
            for e in sub:
                pk = picks[picks.eid == e]
                obs.append(N.obs_lines(e, zip(pk.sta, pk.ph, pk.t, pk.err), None))
            wd = Path(work) / "runs" / f"{tile}_c{k // chunk:03d}"
            ctl = N.control(trans, "events.obs", grid_root, "loc/loc", lg, N.octree(nodes=nodes), topo=topo,
                            extra=extra)
            jobs.append((str(wd), ctl, "".join(obs)))
    t0 = time.time()
    with ProcessPoolExecutor(nproc, initializer=_init, initargs=(str(Path(nllbin) / "NLLoc"), timeout)) as ex:
        res = list(ex.map(_run_chunk, jobs))
    return [j[0] for j in jobs], res, time.time() - t0


def collect(chunk_dirs, picks: pd.DataFrame, events: pd.DataFrame, surface_fn=None, tag=""):
    """Hypocentre table from the chunk folders. surface_fn(lon, lat) -> merged-surface elevation (m)."""
    rows, ph_rows = [], []
    given = picks.groupby("eid").size()
    for cd in chunk_dirs:
        for h in sorted((Path(cd) / "loc").glob("loc.*.grid0.loc.hyp")):
            if h.name.startswith("loc.sum."):
                continue
            H = N.parse_hyp(h)
            ph = pd.DataFrame(H.pop("phases"))
            eid = H.get("public_id") or h.name.split("_", 1)[1].split(".grid0")[0]
            H["eid"] = eid
            H["chunk"] = Path(cd).name
            H["n_given"] = int(given.get(eid, 0))
            H["n_phase_lines"] = int(len(ph))
            H["n_used"] = int((ph.weight > 0).sum()) if len(ph) else 0
            H["n_used_P"] = int(((ph.weight > 0) & (ph.phase == "P")).sum()) if len(ph) else 0
            H["n_used_S"] = int(((ph.weight > 0) & (ph.phase == "S")).sum()) if len(ph) else 0
            H["nearest_used_km"] = float(ph.loc[ph.weight > 0, "sdist"].min()) if H["n_used"] else np.nan
            # NLLoc-rejected arrivals (no grid, grid too small): TTpred, weight and SDist all written as 0
            rej = (ph.weight == 0) & (ph.tt_pred == 0) & (ph.sdist == 0) if len(ph) else pd.Series(dtype=bool)
            H["n_rejected"] = int(rej.sum())
            H["rejected"] = ";".join(f"{s_}:{p_}" for s_, p_ in zip(ph.sta[rej], ph.phase[rej])) if len(ph) else ""
            rows.append(H)
            if len(ph):
                ph.insert(0, "eid", eid)
                ph_rows.append(ph)
    hyp = pd.DataFrame(rows)
    hyp = hyp.drop(columns=[c for c in ("file",) if c in hyp.columns])
    ev = events.set_index("eid")
    missing = sorted(set(given.index) - set(hyp.eid))
    if surface_fn is not None and len(hyp):
        ok = hyp.status.eq("LOCATED") & hyp.lat.notna()
        el = np.full(len(hyp), np.nan)
        el[ok.values] = np.asarray(surface_fn(hyp.loc[ok, "lon"].values, hyp.loc[ok, "lat"].values), float)
        hyp["surface_km_bsl"] = -el / 1000.0
        hyp["depth_below_surface_km"] = hyp.z - hyp.surface_km_bsl
        hyp["above_surface"] = hyp.depth_below_surface_km < 0
        hyp["floor_within_0p1km"] = hyp.depth_below_surface_km.between(0, 0.1)
    hyp["ID"] = pd.to_numeric(hyp.eid.str.replace("v4_", "", regex=False), errors="coerce")
    for c in ("v63_depth_bsl", "v63_lat", "v63_lon", "obs_tile"):
        if c in ev.columns:
            hyp[c] = ev.loc[hyp.eid, c].values
    phases = pd.concat(ph_rows, ignore_index=True) if ph_rows else pd.DataFrame()
    return hyp, phases, missing
