"""R1a G6: forward check of the 1-D NonLinLoc recipe (nll1d) against the bayes1d forward and the plugin exact 1-D
code, at the real B3 stations at their metadata depth (draft/test run, region config not signed off).

  python r1a_g6.py --tile NAME=DATASET.npz [--tile ...] --events NAME=EVENTS.csv [...] --truth truth.json \
      --out OUTDIR --work SCRATCH --nllbin DIR --bayes1d DIR --plugin-lib DIR [--nproc 12] [--h 0.1] [--ymax 360]

Candidate: NLLoc TTpred at a fixed hypocentre (LOCGRID 1 1 1 at the source, LOCSEARCH GRID), read through the
per-station headers of the recipe (station-hung column, z origin shifted by w_s), so the check covers the grid, the
interpolation, the header shift, the station placement and the TM frame.
References: bayes1d 0.3.0 C forward (first_arrival_c, station-hung: source at d = z - w_s, receiver at 0) and the
plugin exact code (seismo_agents.locate1d, top layer continued upward by an extra top; rows with the source exactly on
a layer top left out, P-DF3). Also written: the time of the same path in the column hung from sea level with the
receiver at w_s (exact), the size of a wrong datum convention.
Sources: n epicentres per tile drawn from the dataset's events (seed), depths 0-60 km bsl at or below the local surface
(the dataset's surface grid); every dataset station within --dmax km.
Columns: J1 (PNSN_JdF, Vp/Vs 1.78); one draw from the bayes1d 0.3.0 column prior (published envelope, seed);
the syn50 truth column (truth.json).
Tolerances (declared in the stage's gates.yaml before this ran): P median 0.02 s, p95 0.05 s; S 0.035, 0.0875;
distance-bin median spread as the median tolerance; per-station median as the median tolerance.
"""
import argparse
import json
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

TOL = {"P": (0.02, 0.05), "S": (0.035, 0.0875)}
DEPTHS = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 12.5, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0])


def prior_draw(seed, bayes1d_dir):
    sys.path.insert(0, str(bayes1d_dir))
    from bayes1d.model import ColumnPrior, published_envelope, nodes_to_layers
    cp = ColumnPrior(envelope=published_envelope())
    rng = np.random.default_rng(seed)
    k = int(rng.integers(cp.kmin, cp.kmax + 1))
    z = rng.uniform(0.0, cp.zmax, k)
    lo, hi, rlo, rhi = cp.envelope.bounds(z)
    vp = rng.uniform(lo, hi)
    r = rng.uniform(rlo, rhi)
    assert np.isfinite(cp.log_prior(z, vp, r))
    col = N.column_from_nodes(f"prior_draw_seed{seed}", z, vp, r)
    tops, vpl, vsl = nodes_to_layers(z, vp, r)
    assert np.allclose(tops, col.tops) and np.allclose(vpl, col.vp) and np.allclose(vsl, col.vs)
    return col, dict(seed=seed, k=k, nodes_z=z.tolist(), nodes_vp=vp.tolist(), nodes_r=r.tolist(),
                     envelope="bayes1d.model.published_envelope (Vp/Vs floor 1.60)", zmax=cp.zmax)


def truth_column(path):
    t = json.loads(Path(path).read_text())
    return N.Column(f"syn50_truth_{t['model']}", t["tops"], t["vp"], t["vs"])


def nll_fixed(args):
    """One NLLoc run at a fixed hypocentre; returns the PHASE rows."""
    wd, trans, grid_root, src, stations, nllbin = args
    wd = Path(wd)
    wd.mkdir(parents=True, exist_ok=True)
    out = wd / "phases.csv"
    if out.exists():
        return str(out)
    sid, x, y, z = src
    t_ref = np.datetime64("2012-01-01T00:00:00", "ns")
    picks = [(s, ph, 10.0, 0.05) for s in stations for ph in ("P", "S")]
    (wd / "ev.obs").write_text(N.obs_lines(sid, picks, t_ref))
    lg = f"LOCGRID 1 1 1 {x:.6f} {y:.6f} {z:.6f} 0.001 0.001 0.001 PROB_DENSITY SAVE"
    (wd / "loc").mkdir(exist_ok=True)
    (wd / "c.in").write_text(N.control(trans, wd / "ev.obs", grid_root, wd / "loc" / "loc", lg, "LOCSEARCH GRID 500"))
    rc = N.run([str(Path(nllbin) / "NLLoc"), "c.in"], wd, wd / "nll.log")
    hyps = [h for h in (wd / "loc").glob("loc.*.grid0.loc.hyp") if not h.name.startswith("loc.sum.")]
    if rc != 0 or len(hyps) != 1:
        raise RuntimeError(f"NLLoc failed in {wd} (rc {rc}, {len(hyps)} hyp)")
    H = N.parse_hyp(hyps[0])
    if H.get("status") != "LOCATED" or abs(H["x"] - x) > 1e-3 or abs(H["y"] - y) > 1e-3 or abs(H["z"] - z) > 1e-3:
        raise RuntimeError(f"fixed hypocentre not reproduced in {wd}: {H.get('status')} {H.get('x')} {H.get('y')} "
                           f"{H.get('z')}")
    df = pd.DataFrame(H["phases"])
    df.insert(0, "src_id", sid)
    df["hyp_lat"], df["hyp_lon"] = H["lat"], H["lon"]
    df.to_csv(out, index=False)
    for f in (wd / "loc").glob("*"):
        f.unlink()
    return str(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", action="append", required=True, help="NAME=dataset.npz")
    ap.add_argument("--events", action="append", required=True, help="NAME=events.csv (x_km, y_km columns)")
    ap.add_argument("--truth", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--nllbin", required=True)
    ap.add_argument("--bayes1d", required=True)
    ap.add_argument("--plugin-lib", required=True)
    ap.add_argument("--seismo", default=None, help="seismo launcher for `seismo forward compare` (optional)")
    ap.add_argument("--nproc", type=int, default=12)
    ap.add_argument("--h", type=float, default=0.1)
    ap.add_argument("--ymax", type=float, default=360.0)
    ap.add_argument("--dmin", type=float, default=-9.0)
    ap.add_argument("--dmax-z", type=float, default=82.0)
    ap.add_argument("--dmax", type=float, default=250.0, help="largest epicentral distance checked (km)")
    ap.add_argument("--n-epi", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--prior-seed", type=int, default=20261211)
    ap.add_argument("--stress", action="append", default=[], help="name of a bayes1d tools/fwdcheck.py stress model")
    a = ap.parse_args()
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, a.bayes1d)
    from bayes1d import __version__ as b1v
    from bayes1d.cforward import first_arrival_c, info as cinfo
    from bayes1d.data import Surface
    sys.path.insert(0, a.plugin_lib)
    from seismo_agents.locate1d import Layered1D, first_arrival as plugin_fa

    pcol, pmeta = prior_draw(a.prior_seed, a.bayes1d)
    cols = [N.j1_column(), pcol, truth_column(a.truth)]
    for m in a.stress:                             # extra stress columns from bayes1d tools/fwdcheck.py MODELS
        sys.path.insert(0, str(Path(a.bayes1d) / "tools"))
        import fwdcheck as F1
        t_, p_, s_ = F1.MODELS[m]
        cols.append(N.Column(f"stress_{m}", t_, p_, s_))
    g = N.GridSpec(a.h, a.dmin, a.dmax_z, a.ymax)
    tiles = dict(s.split("=", 1) for s in a.tile)
    evfiles = dict(s.split("=", 1) for s in a.events)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    meta = dict(bayes1d_version=b1v, cforward=cinfo(), grid=g.to_dict(), prior_draw=pmeta,
                columns=[c.to_dict() for c in cols], tolerances=TOL, depths_km_bsl=DEPTHS.tolist(), tiles={})
    jobs, srcs, geo = [], [], []
    for tname, npz in tiles.items():
        z = np.load(npz)
        lat0, lon0 = float(z["lat0"]), float(z["lon0"])
        trans = N.trans_line(lat0, lon0)
        surf = Surface(z["surf_x"], z["surf_y"], z["surf_w"])
        sx, sy, sw, names = z["sta_x"], z["sta_y"], z["sta_w"], z["sta_names"].astype(str)
        ev = pd.read_csv(evfiles[tname])
        pick = rng.choice(len(ev), size=min(a.n_epi, len(ev)), replace=False)
        meta["tiles"][tname] = dict(npz=npz, lat0=lat0, lon0=lon0, n_sta=int(names.size), epicentres=pick.tolist(),
                                    w_min=float(sw.min()), w_max=float(sw.max()))
        for c in cols:
            gd = work / "grids" / tname / c.name
            infos = {ph: N.build_column_grid(c, ph, g, gd / ph, a.nllbin, trans) for ph in ("P", "S")}
            meta["tiles"][tname].setdefault("grid_seconds", {})[c.name] = {ph: infos[ph]["seconds"] for ph in infos}
            root = work / "sta" / tname / c.name / "g"
            for ph in ("P", "S"):
                N.write_station_grids(infos[ph], zip(names, sx, sy, sw), root)
            for ie in pick:
                ex, ey = float(ev.x_km.iloc[ie]), float(ev.y_km.iloc[ie])
                wloc = float(surf(np.array([ex]), np.array([ey]))[0])
                D = np.hypot(sx - ex, sy - ey)
                near = np.where(D <= a.dmax)[0]
                ztop = wloc + 0.05                         # one source just below the local solid surface
                for zs in np.r_[ztop, DEPTHS[DEPTHS > ztop]]:
                    sid = f"{tname}_e{ie}_z{zs:.2f}"
                    jobs.append((str(work / "runs" / tname / c.name / sid), trans, str(root),
                                 (sid, ex, ey, float(zs)), [names[i] for i in near], a.nllbin))
                    if c is cols[0]:
                        srcs.append(dict(tile=tname, src_id=sid, x=ex, y=ey, z=float(zs), w_local=wloc,
                                         ev_row=int(ie)))
        geo.append((tname, names, sx, sy, sw, lat0, lon0))
    print(f"{len(jobs)} NLLoc runs", flush=True)
    with ProcessPoolExecutor(a.nproc) as ex:
        res = list(ex.map(nll_fixed, jobs, chunksize=4))
    t_nll = time.time() - t0

    srcdf = pd.DataFrame(srcs).set_index("src_id")
    rows = []
    for (wd, trans, root, src, stations, _), p in zip(jobs, res):
        cname = Path(wd).parent.name
        tname = Path(wd).parent.parent.name
        d = pd.read_csv(p)
        d["column"], d["tile"] = cname, tname
        rows.append(d)
    tab = pd.concat(rows, ignore_index=True)
    stinfo = {}
    for tname, names, sx, sy, sw, lat0, lon0 in geo:
        for i, s in enumerate(names):
            stinfo[(tname, s)] = (sx[i], sy[i], sw[i])
    tab["sx"] = [stinfo[(t, s)][0] for t, s in zip(tab.tile, tab.sta)]
    tab["sy"] = [stinfo[(t, s)][1] for t, s in zip(tab.tile, tab.sta)]
    tab["w_s"] = [stinfo[(t, s)][2] for t, s in zip(tab.tile, tab.sta)]
    tab["ex"] = srcdf.loc[tab.src_id, "x"].values
    tab["ey"] = srcdf.loc[tab.src_id, "y"].values
    tab["z_src"] = srcdf.loc[tab.src_id, "z"].values
    tab["dist_km"] = np.hypot(tab.sx - tab.ex, tab.sy - tab.ey)
    tab["d_src"] = tab.z_src - tab.w_s
    # geometry checks: NLLoc's station position and distance against the dataset's
    geo_chk = dict(max_abs_sta_x=float((tab.sta_x - tab.sx).abs().max()),
                   max_abs_sta_y=float((tab.sta_y - tab.sy).abs().max()),
                   max_abs_sta_z=float((tab.sta_z - tab.w_s).abs().max()),
                   max_abs_sdist=float((tab.sdist - tab.dist_km).abs().max()))
    # NLLoc's TM inverse against pyproj (hypocentre lat/lon)
    ll = []
    for tname, names, sx, sy, sw, lat0, lon0 in geo:
        pr = N.tm_proj(lat0, lon0)
        s = srcdf[srcdf.tile == tname]
        lon, lat = pr(s.x.values * 1e3, s.y.values * 1e3, inverse=True)
        h = tab[tab.tile == tname].drop_duplicates("src_id").set_index("src_id")
        ll.append(pd.DataFrame(dict(dlat_m=(h.loc[s.index, "hyp_lat"].values - lat) * 111195.0,
                                    dlon_m=(h.loc[s.index, "hyp_lon"].values - lon) * 111195.0
                                    * np.cos(np.radians(lat)))))
    ll = pd.concat(ll)
    geo_chk.update(max_abs_hyp_lat_m=float(ll.dlat_m.abs().max()), max_abs_hyp_lon_m=float(ll.dlon_m.abs().max()))
    meta["geometry_check"] = geo_chk

    cmap = {c.name: c for c in cols}
    tab["t_b1d"] = np.nan
    tab["t_exact_plugin"] = np.nan
    tab["t_sealevel_hung"] = np.nan
    tab["on_interface"] = False
    for (cname, ph), idx in tab.groupby(["column", "phase"]).groups.items():
        c = cmap[cname]
        v = c.v(ph)
        sub = tab.loc[idx]
        tab.loc[idx, "t_b1d"] = first_arrival_c(c.tops, v, sub.dist_km.values, sub.d_src.values,
                                                np.zeros(len(sub)))
        tab.loc[idx, "t_sealevel_hung"] = first_arrival_c(c.tops, v, sub.dist_km.values, sub.z_src.values,
                                                          sub.w_s.values)
        oni = np.min(np.abs(sub.d_src.values[:, None] - c.tops[None, 1:]), axis=1) < 1e-6 if c.tops.size > 1 \
            else np.zeros(len(sub), bool)
        tab.loc[idx, "on_interface"] = oni
        mod = Layered1D(c.tops, v)                 # its first layer extends upward without limit
        tp = np.full(len(sub), np.nan)
        for dz, ii in pd.Series(np.arange(len(sub))).groupby(np.round(sub.d_src.values, 9)).groups.items():
            ii = np.asarray(ii)
            tp[ii] = plugin_fa(mod, float(dz), 0.0, sub.dist_km.values[ii])[0]
        tp[oni] = np.nan
        tab.loc[idx, "t_exact_plugin"] = tp
    tab["dt_nll_b1d"] = tab.tt_pred - tab.t_b1d
    tab["dt_nll_plugin"] = tab.tt_pred - tab.t_exact_plugin
    tab["dt_b1d_plugin"] = tab.t_b1d - tab.t_exact_plugin
    tab["dt_sealevel_minus_hung"] = tab.t_sealevel_hung - tab.t_b1d
    tab.to_csv(out / "g6_table_PRIVATE.csv.gz", index=False, float_format="%.6f")

    # summaries
    tab["dbin"] = pd.cut(tab.dist_km, [-0.1, 10, 25, 50, 100, 150, 200, 250.01])
    summ, verdicts = [], []
    for (cname, ph), gg in tab.groupby(["column", "phase"]):
        med_tol, p95_tol = TOL[ph]
        for ref in ("dt_nll_b1d", "dt_nll_plugin"):
            x = gg[ref].dropna()
            bins = gg.groupby("dbin", observed=True)[ref].median()
            st = gg.groupby(["tile", "sta"])[ref].median()
            r = dict(column=cname, phase=ph, reference=ref, n=int(x.size), n_nan=int(gg[ref].isna().sum()),
                     median=float(x.median()), p95_abs=float(x.abs().quantile(0.95)), max_abs=float(x.abs().max()),
                     dist_bin_median_spread=float(bins.max() - bins.min()),
                     station_median_max_abs=float(st.abs().max()), worst_station=str(st.abs().idxmax()),
                     n_paths_beyond_150km=int((gg.dist_km > 150).sum()))
            r["pass"] = bool(abs(r["median"]) <= med_tol and r["p95_abs"] <= p95_tol
                             and r["dist_bin_median_spread"] <= med_tol and r["station_median_max_abs"] <= med_tol
                             and (ref != "dt_nll_b1d" or r["n_nan"] == 0))
            summ.append(r)
        x = gg.dt_b1d_plugin.dropna()
        summ.append(dict(column=cname, phase=ph, reference="dt_b1d_plugin", n=int(x.size),
                         n_nan=int(gg.dt_b1d_plugin.isna().sum()), median=float(x.median()),
                         p95_abs=float(x.abs().quantile(0.95)), max_abs=float(x.abs().max()),
                         **{"pass": bool(x.abs().max() <= 1e-4)}))
        x = gg.dt_sealevel_minus_hung
        st = gg.groupby(["tile", "sta"]).dt_sealevel_minus_hung.median()
        summ.append(dict(column=cname, phase=ph, reference="dt_sealevel_minus_hung (alternative datum, exact)",
                         n=int(x.size), median=float(x.median()), p95_abs=float(x.abs().quantile(0.95)),
                         max_abs=float(x.abs().max()), station_median_max_abs=float(st.abs().max()),
                         worst_station=str(st.abs().idxmax())))
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "g6_summary.csv", index=False, float_format="%.5f")
    bins = (tab.groupby(["column", "phase", "dbin"], observed=True)
            .agg(n=("dt_nll_b1d", "size"), median=("dt_nll_b1d", "median"),
                 p95_abs=("dt_nll_b1d", lambda s: s.abs().quantile(0.95)),
                 max_abs=("dt_nll_b1d", lambda s: s.abs().max()))
            .reset_index())
    bins.to_csv(out / "g6_bins_by_distance.csv", index=False, float_format="%.5f")
    sta = (tab.groupby(["tile", "column", "phase", "sta"])
           .agg(w_s=("w_s", "first"), n=("dt_nll_b1d", "size"), median_nll_b1d=("dt_nll_b1d", "median"),
                max_abs_nll_b1d=("dt_nll_b1d", lambda s: s.abs().max()),
                median_sealevel_minus_hung=("dt_sealevel_minus_hung", "median"))
           .reset_index())
    sta.to_csv(out / "g6_per_station_PRIVATE.csv", index=False, float_format="%.5f")

    # seismo forward compare (candidate NLLoc vs each reference), one pair per column
    cmp = {}
    if a.seismo:
        for cname, gg in tab.groupby("column"):
            for ref, col in (("bayes1d", "t_b1d"), ("exact_plugin", "t_exact_plugin")):
                cd = out / "compare" / f"{cname}__{ref}"
                cd.mkdir(parents=True, exist_ok=True)
                base = pd.DataFrame(dict(event_id=gg.src_id, station=gg.tile + ":" + gg.sta, phase=gg.phase,
                                         source_depth_km=gg.d_src.round(6), receiver_depth_km=0.0,
                                         distance_km=gg.dist_km.round(6)))
                base.assign(time_s=gg.tt_pred.values).to_csv(cd / "candidate.csv", index=False)
                base.assign(time_s=gg[col].values).to_csv(cd / "reference.csv", index=False)
                tol = [f"P:{TOL['P'][0]}:{TOL['P'][1]}", f"S:{TOL['S'][0]}:{TOL['S'][1]}"]
                cmdl = [a.seismo, "forward", "compare", "--candidate", str(cd / "candidate.csv"), "--reference",
                        str(cd / "reference.csv"), "--out-dir", str(cd), "--label",
                        f"R1a 1-D NLLoc recipe (h {a.h} km) vs {ref}, column {cname}"]
                for t in tol:
                    cmdl += ["--tol", t]
                r = subprocess.run(cmdl, capture_output=True, text=True)
                (cd / "compare_stdout.json").write_text(r.stdout)
                cmp[f"{cname}__{ref}"] = dict(exit=r.returncode, out_dir=str(cd))
    meta["compare"] = cmp
    meta["seconds_total"] = time.time() - t0
    meta["seconds_nll_stage"] = t_nll
    meta["n_nll_runs"] = len(jobs)
    meta["n_rows"] = int(len(tab))
    g6_pass = bool(summ[summ.reference.isin(["dt_nll_b1d", "dt_nll_plugin", "dt_b1d_plugin"])]["pass"].all())
    meta["verdict"] = "pass" if g6_pass else "fail"
    (out / "g6_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps(dict(verdict=meta["verdict"], rows=len(tab), seconds=meta["seconds_total"],
                          geometry=geo_chk), indent=1))


if __name__ == "__main__":
    main()
