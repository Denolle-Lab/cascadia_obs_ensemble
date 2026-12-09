"""Build a synthetic data set with real geometry from a production tile pick file (geometry only: which station picked
which phase of which event, the pick's a-priori error, the station coordinates and the event epicentre).

  python tools/make_syn.py --tile t09_24 --n-events 50 --years 2012,2013 --min-picks 12 --min-s 4 \
      --truth oceanic_kuna2020 --wedge 3 --seed 20261208 --out <dir>

Truth (written to truth.json): the column (one of tools/fwdcheck.MODELS, as Voronoi nodes that reproduce its
interfaces exactly), depths z = w(epicentre) + U(z_bsf_lo, z_bsf_hi) km (w = GMRT seafloor at the epicentre), station
terms (P ~ N(0, 0.10^2), S ~ N(0.10, 0.25^2); the `--wedge` most-picked stations ranked 3, 6, 9, ... get wedge-like
delays P 0.5-0.9 s and S 2.0-3.0 s), origin times U(0, 1) s, pick noise N(0, err^2) with err the production a-priori
pick error (lambda_P = lambda_S = 1). Times come from bayes1d's own forward (an inverse crime for the forward: the
synthetic made with NonLinLoc times is part of stage B2).
Private: the geometry derives from the v6.3 pick set (GENIE association, unpublished); outputs stay on /wd1 and /wd4.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
from bayes1d.data import Dataset, Surface, tm_proj  # noqa: E402
from bayes1d.forward import first_arrival  # noqa: E402
from fwdcheck import MODELS  # noqa: E402

TILES = Path("/wd4/mdenolle_v63_v052/run/obs_tiles_v6")
EVENTS = Path("/wd4/mdenolle_v63_v052/run/inputs/events_tilepos_v51.csv")
GTSRCE = Path("/wd1/mdenolle_data/reloc_v5/model_vpvs176/stations_GTSRCE.in")
GMRT = Path("/wd1/mdenolle_data/reloc_v5/topo/gmrt/gmrt_-130.6_-126.6_42.6_45.3_med.nc")


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_tile(tile):
    rows, eid = [], None
    for line in open(TILES / f"{tile}.obs"):
        if line.startswith("PUBLIC_ID"):
            eid = line.split()[1]
            continue
        t = line.split()
        if len(t) > 10 and eid:
            rows.append((eid, t[0], t[4], t[6], float(t[10])))
    return pd.DataFrame(rows, columns=["eid", "sta", "ph", "date", "err"])


def truth_nodes(tops):
    """Voronoi nodes whose midpoints fall on the given interfaces (exact representation of a layered column)."""
    tops = np.asarray(tops, float)
    nodes = [0.5 * tops[1]] if len(tops) > 1 else [1.0]
    for b in tops[1:]:
        nodes.append(2 * b - nodes[-1])
    nodes = np.array(nodes)
    assert np.all(np.diff(nodes) > 0), "layer thicknesses do not admit a Voronoi representation; adjust first node"
    return nodes


def surface_grid(proj, box, dx=1.0):
    import xarray as xr
    g = xr.open_dataset(GMRT)
    xs = np.arange(box[0], box[1] + dx / 2, dx)
    ys = np.arange(box[2], box[3] + dx / 2, dx)
    X, Y = np.meshgrid(xs, ys)
    lon, lat = proj(X * 1e3, Y * 1e3, inverse=True)
    alt = g.altitude.interp(lon=xr.DataArray(lon.ravel()), lat=xr.DataArray(lat.ravel())).values.reshape(X.shape)
    if not np.all(np.isfinite(alt)):
        raise RuntimeError("surface grid outside the GMRT grid")
    return Surface(xs, ys, -alt / 1000.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", default="t09_24")
    ap.add_argument("--n-events", type=int, default=50)
    ap.add_argument("--years", default="2012,2013")
    ap.add_argument("--min-picks", type=int, default=12)
    ap.add_argument("--min-s", type=int, default=4)
    ap.add_argument("--truth", default="oceanic_kuna2020")
    ap.add_argument("--z-bsf", default="1.0,12.0")
    ap.add_argument("--wedge", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--box-pad", type=float, default=30.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    p = read_tile(a.tile)
    p["yr"] = p.date.str[:4]
    e = p.groupby("eid").agg(n=("sta", "size"), nS=("ph", lambda s: int((s == "S").sum())), yr=("yr", "first"))
    cand = e[(e.n >= a.min_picks) & (e.nS >= a.min_s) & e.yr.isin(a.years.split(","))].index.values
    chosen = np.sort(rng.choice(np.sort(cand), a.n_events, replace=False))
    p = p[p.eid.isin(chosen)].drop_duplicates(["eid", "sta", "ph"])

    gts = {}
    for line in GTSRCE.read_text().splitlines():
        t = line.split()
        if t and t[0] == "GTSRCE":
            gts[t[1]] = (float(t[3]), float(t[4]), float(t[5]))
    missing = sorted(set(p.sta) - set(gts))
    if missing:
        raise RuntimeError(f"stations without coordinates: {missing}")
    ev = pd.read_csv(EVENTS)
    ev["eid"] = "v4_" + ev.ID.astype(str)
    ev = ev.set_index("eid").loc[chosen]
    lat0, lon0 = float(ev.latitude.mean()), float(ev.longitude.mean())
    proj = tm_proj(lat0, lon0)
    stas = np.array(sorted(set(p.sta)))
    slat = np.array([gts[s][0] for s in stas])
    slon = np.array([gts[s][1] for s in stas])
    sx, sy = (np.asarray(v) / 1e3 for v in proj(slon, slat))
    sw = np.array([gts[s][2] for s in stas])                       # km bsl of the station surface (GTSRCE depth)
    exm, eym = (np.asarray(v) / 1e3 for v in proj(ev.longitude.values, ev.latitude.values))
    box = (exm.min() - a.box_pad, exm.max() + a.box_pad, eym.min() - a.box_pad, eym.max() + a.box_pad)  # hypocentre prior box
    surf = surface_grid(proj, box)
    group = np.where(sw > 0, 0, 1)
    groups = ("obs", "land")

    # truth
    tops, vp, vs = (np.array(v, float) for v in MODELS[a.truth])
    zn = truth_nodes(tops)
    rn = vp / vs
    zlo, zhi = (float(v) for v in a.z_bsf.split(","))
    w_ev = surf(exm, eym)
    ez = w_ev + rng.uniform(zlo, zhi, len(exm))
    ei = {k: i for i, k in enumerate(chosen)}
    si = {k: i for i, k in enumerate(stas)}
    pk_ev = p.eid.map(ei).values
    pk_sta = p.sta.map(si).values
    pk_ph = (p.ph == "S").astype(int).values
    pk_err = p.err.values
    nT = 2 * len(stas)
    tau = np.zeros(nT)
    tau[0::2] = rng.normal(0.0, 0.10, len(stas))
    tau[1::2] = rng.normal(0.10, 0.25, len(stas))
    counts = pd.Series(pk_sta).value_counts()
    ranked = counts.index.values
    wedge_sta = [int(ranked[i]) for i in range(2, 3 * a.wedge, 3)][: a.wedge]
    wP = np.linspace(0.5, 0.9, a.wedge) if a.wedge > 1 else np.array([0.7])
    wS = np.linspace(2.0, 3.0, a.wedge) if a.wedge > 1 else np.array([2.5])
    for j, s in enumerate(wedge_sta):
        tau[2 * s], tau[2 * s + 1] = wP[j], wS[j]
    t0 = rng.uniform(0.0, 1.0, len(exm))
    D = np.hypot(exm[pk_ev] - sx[pk_sta], eym[pk_ev] - sy[pk_sta])
    zc = ez[pk_ev] - sw[pk_sta]
    T = np.where(pk_ph == 0, first_arrival(tops, vp, D, zc, 0.0), first_arrival(tops, vs, D, zc, 0.0))
    noise = rng.standard_normal(len(T)) * pk_err
    t_abs = t0[pk_ev] + T + tau[2 * pk_sta + pk_ph] + noise
    tref = np.array([t_abs[pk_ev == i].min() for i in range(len(exm))])
    t_rel = t_abs - tref[pk_ev]

    d = Dataset(stas, sx, sy, sw, group, groups, np.array(chosen, dtype=str), pk_ev, pk_sta, pk_ph, t_rel, pk_err, lat0, lon0)
    np.savez_compressed(out / "dataset.npz", sta_names=stas, sta_x=sx, sta_y=sy, sta_w=sw, sta_group=group,
                        group_names=np.array(groups), ev_names=np.array(chosen, dtype=str), pk_ev=pk_ev, pk_sta=pk_sta,
                        pk_ph=pk_ph, pk_t=t_rel, pk_err=pk_err, lat0=lat0, lon0=lon0,
                        surf_x=surf.x, surf_y=surf.y, surf_w=surf.w, box=np.array(box))
    truth = dict(model=a.truth, tops=tops.tolist(), vp=vp.tolist(), vs=vs.tolist(), nodes_z=zn.tolist(),
                 nodes_vp=vp.tolist(), nodes_r=rn.tolist(), ev_x=exm.tolist(), ev_y=eym.tolist(), ev_z=ez.tolist(),
                 ev_w=w_ev.tolist(), ev_t0_minus_ref=(t0 - tref).tolist(), tau=tau.tolist(), lam=[1.0, 1.0],
                 wedge_stations=[str(stas[s]) for s in wedge_sta], wedge_P=wP.tolist(), wedge_S=wS.tolist(),
                 noise="N(0, err^2), err = production a-priori pick error", seed=a.seed)
    (out / "truth.json").write_text(json.dumps(truth, indent=1))
    now = subprocess.run(["date", "-Iseconds"], capture_output=True, text=True).stdout.strip()
    meta = dict(created=now, argv=sys.argv, summary=d.summary(), selection=dict(
        tile=a.tile, years=a.years, min_picks=a.min_picks, min_s=a.min_s, candidates=int(len(cand))),
        inputs={str(TILES / f"{a.tile}.obs"): md5(TILES / f"{a.tile}.obs"), str(EVENTS): md5(EVENTS),
                str(GTSRCE): md5(GTSRCE), str(GMRT): md5(GMRT)},
        frame=dict(proj="tmerc WGS84 k=1", lat0=lat0, lon0=lon0, box_km=list(box)),
        picks_per_event=dict(zip(*np.unique(np.bincount(pk_ev), return_counts=True))).__repr__(),
        pick_err=dict(P=np.percentile(pk_err[pk_ph == 0], [0, 50, 100]).tolist(),
                      S=np.percentile(pk_err[pk_ph == 1], [0, 50, 100]).tolist()),
        private="geometry from the v6.3 pick set (unpublished association): not for git or public pages")
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps(meta["summary"], indent=1))


if __name__ == "__main__":
    main()
