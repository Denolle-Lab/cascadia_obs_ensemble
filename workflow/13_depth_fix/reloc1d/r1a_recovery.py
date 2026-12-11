"""R1a locator recovery (EL-174 lesson): synthetic events with exact 1-D times at the real B3 geometry, located with
the 1-D NonLinLoc recipe (draft/test run, region config not signed off).

  python r1a_recovery.py --tile NAME=DATASET.npz --events NAME=EVENTS.csv --relocset NAME=RELOCATION_SET.csv \
      [--tile ...] --g6-meta G6_META.json --g6-work G6_WORK --out OUTDIR --work SCRATCH --nllbin DIR --bayes1d DIR \
      --topo TOPO.bin [--n 20] [--nproc 12] [--seed 20261211] [--grid-work DIR --dmin -11 --dmax-z 82]

Per tile, n events of the bayes1d le250km dataset with at least 6 picks (seed): true epicentre = the v6.3 epicentre,
true station-phase set = the event's picks within 250 km with their a-priori errors, origin time = the event's
reference time. Per column (J1 and the prior draw of the G6 run), true depths: the first 8 events within 0.1 km above
or below a layer top of the column hung from the nearest picked station (alternating sides, cycling through the tops
that fall above 40 km bsl), the other events uniform between 0.5 km below the local surface and 40 km bsl. Times:
bayes1d C forward (station-hung, exact), no noise. Located with the recipe grids of the G6 run (same h, extent and
headers), the production tile box, the merged-surface floor and the oct-tree at 200,000 nodes; scored on the
maximum-likelihood hypocentre. Gate (declared in gates.yaml before this ran): |z_ML - z_true| <= 0.5 km for every
event; every event LOCATED.

--grid-work rebuilds the two columns' grids (G6 spacing and distance extent, d range --dmin..--dmax-z) and checks
that every station's grid spans the search box; without it the G6 grids are used as they are. NLLoc rejects an
arrival whose 2-D grid does not span the search box (IsGrid2DBigEnough) and writes its phase line with TTpred,
weight and SDist 0: those rows are counted as rejected and kept out of the reader check.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nll1d as N  # noqa: E402
import reloc_run as RR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", action="append", required=True)
    ap.add_argument("--events", action="append", required=True)
    ap.add_argument("--relocset", action="append", required=True)
    ap.add_argument("--g6-meta", required=True)
    ap.add_argument("--g6-work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--nllbin", required=True)
    ap.add_argument("--bayes1d", required=True)
    ap.add_argument("--topo", required=True)
    ap.add_argument("--columns", default="J1_PNSN_JdF,prior_draw_seed20261211")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--n-boundary", type=int, default=8)
    ap.add_argument("--min-picks", type=int, default=6)
    ap.add_argument("--nproc", type=int, default=12)
    ap.add_argument("--nodes", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--tol-z", type=float, default=0.5)
    ap.add_argument("--grid-work", default=None, help="rebuild the column grids here (see docstring)")
    ap.add_argument("--dmin", type=float, default=-11.0)
    ap.add_argument("--dmax-z", type=float, default=82.0)
    ap.add_argument("--only", default=None,
                    help="comma list tile:column:eid; locate only these (same synthetic events, same seed)")
    a = ap.parse_args()
    sys.path.insert(0, a.bayes1d)
    from bayes1d.cforward import first_arrival_c
    from bayes1d.data import Surface

    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    g6 = json.loads(Path(a.g6_meta).read_text())
    cols = {c["name"]: N.Column(c["name"], c["tops_km_below_station_surface"], c["vp"], c["vs"])
            for c in g6["columns"]}
    tiles = dict(s.split("=", 1) for s in a.tile)
    evf = dict(s.split("=", 1) for s in a.events)
    rsf = dict(s.split("=", 1) for s in a.relocset)
    rng = np.random.default_rng(a.seed)
    allrows, timing, reader = [], [], []
    for tname, npz in tiles.items():
        z = np.load(npz)
        lat0, lon0 = float(z["lat0"]), float(z["lon0"])
        proj = N.tm_proj(lat0, lon0)
        surf = Surface(z["surf_x"], z["surf_y"], z["surf_w"])
        names = z["sta_names"].astype(str)
        sx, sy, sw = z["sta_x"], z["sta_y"], z["sta_w"]
        ev = pd.read_csv(evf[tname])
        rs = pd.read_csv(rsf[tname])
        rs["eid"] = "v4_" + rs.ID.astype(str)
        ev = ev.merge(rs[["eid", "obs_tile"]], left_on="ev_name", right_on="eid", how="left")
        if ev.obs_tile.isna().any():
            raise RuntimeError(f"{int(ev.obs_tile.isna().sum())} dataset events without a production tile")
        pk_ev, pk_sta, pk_ph, pk_err = z["pk_ev"], z["pk_sta"], z["pk_ph"], z["pk_err"]
        npk = np.bincount(pk_ev, minlength=len(ev))
        elig = np.where(npk >= a.min_picks)[0]
        pick = np.sort(rng.choice(elig, size=min(a.n, elig.size), replace=False))
        for cname in a.columns.split(","):
            c = cols[cname]
            tops_in = c.tops[1:]
            rows, pk_rows = [], []
            for j, ie in enumerate(pick):
                m = pk_ev == ie
                si, ph, err = pk_sta[m], pk_ph[m], pk_err[m]
                ex, ey = float(ev.x_km.iloc[ie]), float(ev.y_km.iloc[ie])
                D = np.hypot(sx[si] - ex, sy[si] - ey)
                wl = float(surf(np.array([ex]), np.array([ey]))[0])
                inear = si[np.argmin(D)]
                wn = float(sw[inear])
                kind = "random"
                zt = None
                if j < a.n_boundary and tops_in.size:
                    cand = [t for t in tops_in if wn + t + 0.1 < 40.0 and wn + t - 0.1 > wl + 0.5]
                    if cand:
                        t = cand[(j // 2) % len(cand)]
                        side = 0.1 if j % 2 == 0 else -0.1
                        zt, kind = wn + t + side, f"boundary {t:.2f} km below {names[inear]} {side:+.1f}"
                if zt is None:
                    zt = float(rng.uniform(wl + 0.5, 40.0))
                d = zt - sw[si]
                T = np.where(ph == 0, first_arrival_c(c.tops, c.vp, D, d, np.zeros(D.size)),
                             first_arrival_c(c.tops, c.vs, D, d, np.zeros(D.size)))
                t0 = np.datetime64(pd.Timestamp(ev.t_ref_utc.iloc[ie]).tz_convert(None).to_datetime64(), "ns")
                eid = f"syn_{ev.ev_name.iloc[ie]}"
                for k in range(si.size):
                    pk_rows.append((eid, names[si[k]], "S" if ph[k] else "P",
                                    t0 + np.timedelta64(int(round(T[k] * 1e9)), "ns"), float(err[k])))
                rows.append(dict(tile=tname, column=cname, eid=eid, ev_name=ev.ev_name.iloc[ie],
                                 obs_tile=ev.obs_tile.iloc[ie], x_true=ex, y_true=ey, z_true=zt, w_local=wl,
                                 kind=kind, nearest_sta=names[inear], nearest_km=float(D.min()), n_picks=int(si.size),
                                 t0_true=str(t0)))
            picks = pd.DataFrame(pk_rows, columns=["eid", "sta", "ph", "t", "err"])
            truth = pd.DataFrame(rows)
            if a.only:
                keep = {x.split(":")[2] for x in a.only.split(",") if x.split(":")[:2] == [tname, cname]}
                truth, picks = truth[truth.eid.isin(keep)], picks[picks.eid.isin(keep)]
                if truth.empty:
                    continue
            evs = truth[["eid", "obs_tile"]].copy()
            if a.grid_work:
                gm = g6["grid"]
                g = N.GridSpec(gm["h_km"], a.dmin, a.dmax_z, gm["y_max_km"])
                trans = N.trans_line(lat0, lon0)
                gw = Path(a.grid_work)
                infos = {ph: N.build_column_grid(c, ph, g, gw / "grids" / tname / cname / ph, a.nllbin, trans)
                         for ph in ("P", "S")}
                root = str(gw / "sta" / tname / cname / "g")
                for ph in ("P", "S"):
                    N.write_station_grids(infos[ph], zip(names, sx, sy, sw), root, z_box=RR.Z_BOX)
            else:
                root = str(Path(a.g6_work) / "sta" / tname / cname / "g")
            wd = work / tname / cname
            dirs, res, wall = RR.locate(picks, evs, root, proj, lat0, lon0, wd, a.nllbin, a.topo, nproc=a.nproc,
                                        chunk=max(1, len(evs)), nodes=a.nodes)
            hyp, phases, missing = RR.collect(dirs, picks, evs)
            if missing:
                raise RuntimeError(f"{tname} {cname}: no hyp for {missing}")
            # reader check: NLLoc's own TTpred at its reported hypocentre against the replica reader of the G6 run
            rd = N.GridReader(root)
            hx = hyp.set_index("eid")
            ph_ = phases.copy()
            ph_["rejected"] = (ph_.weight == 0) & (ph_.tt_pred == 0) & (ph_.sdist == 0)
            ph_["t_replica"] = [float(rd.tt(p_, s_, hx.at[e, "x"], hx.at[e, "y"], hx.at[e, "z"])[0])
                                for e, s_, p_ in zip(ph_.eid, ph_.sta, ph_.phase)]
            ph_["dt_reader"] = ph_.tt_pred - ph_.t_replica
            ph_["tile"], ph_["column"] = tname, cname
            ph_.loc[ph_.rejected, "dt_reader"] = np.nan
            reader.append(ph_[["tile", "column", "eid", "sta", "phase", "rejected", "tt_pred", "t_replica",
                               "dt_reader"]])
            r = truth.merge(hyp[["eid", "status", "x", "y", "z", "ot", "rms", "nphs", "gap", "expect_z", "cov_zz",
                                 "ell_len3", "n_given", "n_used", "n_rejected", "rejected"]], on="eid", how="left")
            r["dz"] = r.z - r.z_true
            r["dh"] = np.hypot(r.x - r.x_true, r.y - r.y_true)
            r["dt0_s"] = (pd.to_datetime(r.ot) - pd.to_datetime(r.t0_true)).dt.total_seconds()
            r["dz_expect"] = r.expect_z - r.z_true
            r["sigma_z"] = np.sqrt(r.cov_zz)
            r["dz_over_sigma"] = r.dz.abs() / r.sigma_z
            allrows.append(r)
            cpu = float(sum(x["cpu_s"] for x in res))
            timing.append(dict(tile=tname, column=cname, n_events=len(r), cpu_s=cpu, wall_s=wall,
                               cpu_s_per_event=cpu / max(len(r), 1), chunks=len(res),
                               maxrss_kb=max(x["maxrss_kb"] for x in res)))
    tab = pd.concat(allrows, ignore_index=True)
    rdt = pd.concat(reader, ignore_index=True)
    rdt.to_csv(out / "reader_check_PRIVATE.csv", index=False, float_format="%.5f")
    rdt_used = rdt[~rdt.rejected]
    reader_summary = dict(n=int(len(rdt_used)), n_rejected_by_nlloc=int(rdt.rejected.sum()),
                          rejected_stations=sorted(set(rdt.sta[rdt.rejected])),
                          n_nan=int(rdt_used.dt_reader.isna().sum()),
                          max_abs_dt_s=float(rdt_used.dt_reader.abs().max()),
                          p95_abs_dt_s=float(rdt_used.dt_reader.abs().quantile(0.95)),
                          tolerance_s=5e-4, note="NLLoc prints TTpred to 1e-4 s and the hypocentre to about 6 digits")
    reader_summary["pass"] = bool(reader_summary["n_nan"] == 0 and reader_summary["max_abs_dt_s"] <= 5e-4)
    tab.to_csv(out / "recovery_PRIVATE.csv", index=False, float_format="%.5f")
    summ = (tab.groupby(["tile", "column"])
            .agg(n=("dz", "size"), located=("status", lambda s: int((s == "LOCATED").sum())),
                 max_abs_dz=("dz", lambda s: s.abs().max()), median_abs_dz=("dz", lambda s: s.abs().median()),
                 n_over_tol=("dz", lambda s: int((s.abs() > a.tol_z).sum())),
                 max_dh=("dh", "max"), max_abs_dt0=("dt0_s", lambda s: s.abs().max()),
                 max_abs_dz_boundary=("dz", lambda s: s[tab.loc[s.index, "kind"] != "random"].abs().max()),
                 max_abs_dz_expect=("dz_expect", lambda s: s.abs().max()),
                 median_sigma_z=("sigma_z", "median"), max_dz_over_sigma=("dz_over_sigma", "max"),
                 n_picks=("n_picks", "sum"), n_used=("n_used", "sum"), n_rejected=("n_rejected", "sum"))
            .reset_index())
    summ.to_csv(out / "recovery_summary.csv", index=False, float_format="%.4f")
    pd.DataFrame(timing).to_csv(out / "recovery_timing.csv", index=False, float_format="%.4f")
    ok = bool((summ.n_over_tol == 0).all() and (summ.located == summ.n).all())
    meta = dict(verdict="pass" if ok else "fail", reader_check=reader_summary, tol_z_km=a.tol_z, seed=a.seed,
                n_per_tile=a.n, n_rejected_arrivals=int(tab.n_rejected.sum()),
                grids=("rebuilt: d %.1f..%.1f km" % (a.dmin, a.dmax_z)) if a.grid_work else "G6 grids",
                only=a.only,
                columns=a.columns.split(","), nodes=a.nodes, g6_meta=a.g6_meta, topo=a.topo)
    (out / "recovery_meta.json").write_text(json.dumps(meta, indent=1))
    print(summ.to_string())
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
