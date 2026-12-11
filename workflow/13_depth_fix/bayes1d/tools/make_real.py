"""Build a bayes1d data set (dataset.npz, the format tools/make_syn.py writes) from REAL picks in NonLinLoc obs format.

  python tools/make_real.py --obs <picks.obs> --stations <stations.csv> --events <events.csv> --out <dir> \
      [--name dataset] [--box-pad 30] [--dx 1.0] [--w-col z_sensor_km_bsl] [--max-dist-km D [--drop-empty-events]]

Inputs (every path comes from the command line; nothing is read from a fixed location):
  --obs       NonLinLoc obs file, one block per event starting with `PUBLIC_ID <event name>`. Pick lines use the token
              layout make_syn.read_tile reads (t[0] station, t[4] phase, t[6] date YYYYMMDD, t[10] a-priori error) plus
              t[7] hhmm and t[8] seconds for the arrival time.
  --stations  csv with columns sta, lat, lon, cls (obs | land) and the station depth column named by --w-col, km below
              sea level (default z_sensor_km_bsl: the sensor at its metadata elevation minus channel depth). bayes1d
              hangs each station's column from this depth (receiver at column depth 0).
  --events    csv with columns ID, lat, lon (the epicentres that set the map frame, the hypocentre prior box and the
              optional distance cut). Event names are `v4_<ID>`; the event set must equal the obs file's event set.
Outputs in --out:
  <name>.npz        keys exactly as make_syn.py (sta_*, group_names, ev_names, pk_*, lat0, lon0, surf_*, box); pk_t is
                    relative to each event's earliest kept pick.
  <name>_meta.json  creation time (from `date`), argv, Dataset summary, md5 of every input, frame, pick counts by
                    phase and station class, picks per event, distance percentiles, picks removed by the distance cut
                    and the surface source.
  <name>_events.csv event name, ID, epicentre, x, y (km) and the absolute reference time of pk_t (ISO, UTC).
Surface (surf_w, km below sea level): the merged solid surface of workflow/10_tomography/b4_surface.py (surface_m,
D-B068) on a dx-km grid over the box; the run fails if any node is not finite.
Rows: no pick is dropped silently. Duplicate (event, station, phase) picks, stations without metadata and events
without epicentres stop the run. --max-dist-km removes picks beyond that epicentral distance and reports their count
(an event left without picks stops the run unless --drop-empty-events is given; the dropped events are then listed
in the meta file and left out of the data set and of the frame).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
sys.path.insert(0, str(HERE.parents[1] / "10_tomography"))
from bayes1d.data import Dataset, Surface, tm_proj  # noqa: E402
from make_syn import md5  # noqa: E402


def read_obs(path):
    """Pick rows of a NonLinLoc obs file (make_syn.read_tile's layout) with the absolute arrival time."""
    rows, eid = [], None
    for line in open(path):
        if line.startswith("PUBLIC_ID"):
            eid = line.split()[1]
            continue
        t = line.split()
        if len(t) > 10 and eid:
            rows.append((eid, t[0], t[4], t[6], t[7], float(t[8]), float(t[10])))
    p = pd.DataFrame(rows, columns=["eid", "sta", "ph", "date", "hhmm", "sec", "err"])
    hh = p.hhmm.str[:2].astype(int)
    mm = p.hhmm.str[2:].astype(int)
    p["t_abs"] = pd.to_datetime(p.date, format="%Y%m%d", utc=True) + pd.to_timedelta(hh * 3600 + mm * 60 + p.sec, "s")
    return p


def surface_grid(proj, box, dx=1.0):
    import b4_surface
    xs = np.arange(box[0], box[1] + dx / 2, dx)
    ys = np.arange(box[2], box[3] + dx / 2, dx)
    X, Y = np.meshgrid(xs, ys)
    lon, lat = proj(X * 1e3, Y * 1e3, inverse=True)
    elev = np.asarray(b4_surface.surface_m(lon.ravel(), lat.ravel()), float).reshape(X.shape)
    if not np.all(np.isfinite(elev)):
        raise RuntimeError(f"surface grid: {int((~np.isfinite(elev)).sum())} nodes without a merged-surface value")
    return Surface(xs, ys, -elev / 1000.0), str(b4_surface.SOURCE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", required=True)
    ap.add_argument("--stations", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="dataset")
    ap.add_argument("--box-pad", type=float, default=30.0)
    ap.add_argument("--dx", type=float, default=1.0)
    ap.add_argument("--w-col", default="z_sensor_km_bsl")
    ap.add_argument("--max-dist-km", type=float, default=None)
    ap.add_argument("--drop-empty-events", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    p = read_obs(a.obs)
    n_read = len(p)
    if p.ph.isin(["P", "S"]).sum() != n_read:
        raise RuntimeError(f"phases other than P and S: {sorted(set(p.ph) - {'P', 'S'})}")
    dup = p.duplicated(["eid", "sta", "ph"], keep=False)
    if dup.any():
        raise RuntimeError(f"{int(dup.sum())} picks share an (event, station, phase); first: "
                           f"{p[dup].head(5)[['eid', 'sta', 'ph']].values.tolist()}")

    st = pd.read_csv(a.stations).set_index("sta")
    missing = sorted(set(p.sta) - set(st.index))
    if missing:
        raise RuntimeError(f"stations without metadata: {missing}")
    ev = pd.read_csv(a.events)
    ev["eid"] = "v4_" + ev.ID.astype(str)
    if ev.eid.duplicated().any():
        raise RuntimeError("duplicate event IDs in --events")
    eobs, elist = set(p.eid), set(ev.eid)
    if eobs != elist:
        raise RuntimeError(f"event sets differ: {len(eobs - elist)} in obs only, {len(elist - eobs)} in events only")
    names = np.array(sorted(eobs))
    ev = ev.set_index("eid").loc[names]
    if not (np.all(np.isfinite(ev.lat.values)) and np.all(np.isfinite(ev.lon.values))):
        raise RuntimeError("events without an epicentre")

    lat0, lon0 = float(ev.lat.mean()), float(ev.lon.mean())
    proj = tm_proj(lat0, lon0)
    exm, eym = (np.asarray(v) / 1e3 for v in proj(ev.lon.values, ev.lat.values))
    ei = {k: i for i, k in enumerate(names)}
    p["iev"] = p.eid.map(ei).values
    sx_all, sy_all = (np.asarray(v) / 1e3 for v in proj(st.lon.values, st.lat.values))
    sxy = dict(zip(st.index, zip(sx_all, sy_all)))
    psx = np.array([sxy[s][0] for s in p.sta])
    psy = np.array([sxy[s][1] for s in p.sta])
    p["dist_km"] = np.hypot(exm[p.iev.values] - psx, eym[p.iev.values] - psy)

    n_cut, empty = 0, []
    if a.max_dist_km is not None:
        keep = p.dist_km <= a.max_dist_km
        n_cut = int((~keep).sum())
        p = p[keep].copy()
        empty = sorted(set(names) - set(p.eid))
        if empty and not a.drop_empty_events:
            raise RuntimeError(f"{len(empty)} events have no pick within {a.max_dist_km} km: {empty}")
        if empty:                                   # rebuild the frame from the events that keep picks
            names = np.array(sorted(set(p.eid)))
            ev = ev.loc[names]
            lat0, lon0 = float(ev.lat.mean()), float(ev.lon.mean())
            proj = tm_proj(lat0, lon0)
            exm, eym = (np.asarray(v) / 1e3 for v in proj(ev.lon.values, ev.lat.values))
            p["iev"] = p.eid.map({k: i for i, k in enumerate(names)}).values

    stas = np.array(sorted(set(p.sta)))
    s = st.loc[stas]
    sx, sy = (np.asarray(v) / 1e3 for v in proj(s.lon.values, s.lat.values))
    sw = s[a.w_col].values.astype(float)
    if not np.all(np.isfinite(sw)):
        raise RuntimeError(f"stations without {a.w_col}: {stas[~np.isfinite(sw)].tolist()}")
    cls = s.cls.values
    if not set(cls) <= {"obs", "land"}:
        raise RuntimeError(f"station classes other than obs/land: {sorted(set(cls))}")
    groups = ("obs", "land")
    group = np.where(cls == "obs", 0, 1)
    obs_not_below_sl = stas[(group == 0) & (sw <= 0)].tolist()
    land_below_sl = stas[(group == 1) & (sw > 0)].tolist()
    if obs_not_below_sl:
        raise RuntimeError(f"OBS at or above sea level: {obs_not_below_sl}")

    box = (exm.min() - a.box_pad, exm.max() + a.box_pad, eym.min() - a.box_pad, eym.max() + a.box_pad)
    surf, surf_source = surface_grid(proj, box, a.dx)

    si = {k: i for i, k in enumerate(stas)}
    pk_ev = p.iev.values.astype(int)
    pk_sta = p.sta.map(si).values.astype(int)
    pk_ph = (p.ph == "S").astype(int).values
    pk_err = p.err.values.astype(float)
    tref = p.groupby("iev").t_abs.min()
    t_rel = (p.t_abs.values - tref.loc[pk_ev].values) / np.timedelta64(1, "s")

    d = Dataset(stas, sx, sy, sw, group, groups, names.astype(str), pk_ev, pk_sta, pk_ph, t_rel, pk_err, lat0, lon0)
    np.savez_compressed(out / f"{a.name}.npz", sta_names=stas, sta_x=sx, sta_y=sy, sta_w=sw, sta_group=group,
                        group_names=np.array(groups), ev_names=names.astype(str), pk_ev=pk_ev, pk_sta=pk_sta,
                        pk_ph=pk_ph, pk_t=t_rel, pk_err=pk_err, lat0=lat0, lon0=lon0,
                        surf_x=surf.x, surf_y=surf.y, surf_w=surf.w, box=np.array(box))
    pd.DataFrame(dict(ev_name=names, ID=ev.ID.values, lat=ev.lat.values, lon=ev.lon.values, x_km=exm, y_km=eym,
                      t_ref_utc=[tref.loc[i].isoformat() for i in range(len(names))])).to_csv(
        out / f"{a.name}_events.csv", index=False)

    now = subprocess.run(["date", "-Iseconds"], capture_output=True, text=True).stdout.strip()
    gp = group[pk_sta]
    cnt = {f"{ph}_{g}": int(((pk_ph == j) & (gp == k)).sum())
           for j, ph in enumerate(("P", "S")) for k, g in enumerate(groups)}
    meta = dict(
        created=now, argv=sys.argv, summary=d.summary(),
        inputs={str(Path(a.obs)): md5(a.obs), str(Path(a.stations)): md5(a.stations), str(Path(a.events)): md5(a.events)},
        frame=dict(proj="tmerc WGS84 k=1", lat0=lat0, lon0=lon0, box_km=list(box), box_pad_km=a.box_pad),
        station_depth_column=a.w_col, land_stations_below_sea_level=land_below_sl,
        events_dropped_without_picks=empty,
        picks=dict(read=n_read, removed_by_distance_cut=n_cut, kept=int(len(t_rel)), max_dist_km=a.max_dist_km,
                   by_phase_and_class=cnt, events=int(len(names)), stations=int(len(stas)),
                   stations_obs=int((group == 0).sum())),
        picks_per_event=dict(zip(*[v.tolist() for v in np.unique(np.bincount(pk_ev), return_counts=True)])),
        pick_dist_km=dict(zip(("p50", "p90", "max"), np.percentile(p.dist_km, [50, 90, 100]).round(2).tolist())),
        pick_err=dict(P=np.percentile(pk_err[pk_ph == 0], [0, 50, 100]).tolist() if (pk_ph == 0).any() else None,
                      S=np.percentile(pk_err[pk_ph == 1], [0, 50, 100]).tolist() if (pk_ph == 1).any() else None),
        pk_t_s=dict(min=float(t_rel.min()), max=float(t_rel.max())),
        surface=dict(rule="b4_surface.surface_m (D-B068 merged surface), surf_w = -elevation/1000", dx_km=a.dx,
                     source=surf_source),
        private="picks from the input obs file: keep with the input's privacy label")
    (out / f"{a.name}_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps(dict(summary=meta["summary"], picks=meta["picks"]), indent=1, default=str))


if __name__ == "__main__":
    main()
