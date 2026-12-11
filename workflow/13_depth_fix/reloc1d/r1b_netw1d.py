"""R1b: network 1D arm C-250 at one tile (J1 in the R1a 1-D NonLinLoc recipe) on the B3 chain events with the picks of
the Bayesian arm's dataset (draft/test run, region config not signed off). Code only: every path comes from the caller.

  python r1b_netw1d.py --tile NAME --npz DATASET_le250km.npz --events DATASET_le250km_events.csv \
      --relocset RELOCATION_SET.csv --obs B3_500.obs --stations STATIONS_METADATA_DEPTH.csv --out OUTDIR --work SCRATCH \
      --nllbin DIR --topo TOPO.bin --surface-dir DIR_WITH_b4_surface [--ref-grid DIR_WITH_P_and_S ...] \
      [--nproc 8] [--chunk 20] [--min-n-term 5] [--jackknife]

Stages (RULES_S1 DEV-004):
  it0    J1, no station terms.
  terms  one static P and one static S term per station: the mean NLLoc residual of it0 over the LOCATED events, arrivals
         with weight > 0, at least --min-n-term residuals (else 0); applied as LOCDELAY <sta> <phase> 1 <term>. NLLoc
         subtracts the delay from the observed time (NLLocLib.c ApplyTimeDelays; Q9 step 1 sign test: a grid late by +c
         gives residuals -c and is corrected by a delay of -c), so the delay is the mean residual itself. This is C-250.
  jack   (--jackknife) the terms stage without the arrivals of each event's nearest used station (depth-reliability).

Pick set: the obs file's lines whose (event, station, phase) is in the dataset npz (the Bayesian arm's input), times
checked against the npz to 1e-4 s and errors equal; the 250 km rule of reloc_run.load_picks is recomputed beside it and
its differences counted. Grids: as r1a_netw1d (one Grid2Time GRID2D per phase, station-hung headers, grid top from the
deepest station); with --ref-grid the buffers are compared node by node with the grids R1a's G6 checked.
Checks per stage: arrivals given / phase lines / used / grid-rejected per event; NLLoc TTpred against the replica of
NLLoc's 2-D lookup at the ML hypocentre (reader check); Tcorr against the terms; merged-surface depth at the epicentre
(above-surface, floor-pinned), tile-box edges.
Writes <out>/<stage>_PRIVATE.csv (one row per event), <stage>_phases_PRIVATE.csv.gz, station_terms_PRIVATE.csv (the
stage named terms writes terms_PRIVATE.csv) and <out>/summary.json (counts, checks, timing). Every number of the
stage notes comes from these files.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nll1d as N  # noqa: E402
import reloc_run as RR  # noqa: E402

LABEL = "DRAFT/TEST RUN (region config not signed off); PRIVATE (v6.3 picks, unpublished)"


def now():
    return subprocess.run(["date", "-Iseconds"], capture_output=True, text=True).stdout.strip()


def pick_set(a, rs, st, proj):
    """Picks of the dataset events from the obs file, restricted to the npz (event, station, phase) set."""
    z = np.load(a.npz)
    ev_names = z["ev_names"].astype(str)
    sta_names = z["sta_names"].astype(str)
    ph = np.where(z["pk_ph"] == 1, "S", "P")
    npz = pd.DataFrame(dict(eid=ev_names[z["pk_ev"]], sta=sta_names[z["pk_sta"]], ph=ph, t_rel=z["pk_t"],
                            err_npz=z["pk_err"]))
    evc = pd.read_csv(a.events)
    tref = pd.to_datetime(evc.set_index("ev_name").t_ref_utc, utc=True, format="ISO8601").dt.tz_localize(None)
    # the whole b3 set of the obs file (events the cut empties included), then the cut
    allp, cnt_all = RR.load_picks(a.obs, rs, st, proj, None)
    cut, cnt_cut = RR.load_picks(a.obs, rs, st, proj, a.max_dist)
    key = ["eid", "sta", "ph"]
    m = allp.merge(npz, on=key, how="right", indicator=True)
    if (m._merge != "both").any():
        raise RuntimeError(f"{int((m._merge != 'both').sum())} npz picks not in the obs file")
    t_npz = tref.loc[m.eid].values + (m.t_rel.values * 1e9).round().astype("timedelta64[ns]")
    dt = np.abs((m.t.values - t_npz) / np.timedelta64(1, "s"))
    derr = np.abs(m.err.values - m.err_npz.values)
    picks = m[allp.columns].copy()
    s_cut = set(map(tuple, cut[key].values))
    s_npz = set(map(tuple, npz[key].values))
    ident = dict(npz_picks=int(len(npz)), npz_events=int(npz.eid.nunique()), npz_stations=int(npz.sta.nunique()),
                 npz_P=int((npz.ph == "P").sum()), npz_S=int((npz.ph == "S").sum()),
                 obs_picks_b3=int(len(allp)), obs_events_b3=int(allp.eid.nunique()),
                 picks_matched=int(len(picks)), max_abs_dt_s=float(dt.max()), max_abs_derr_s=float(derr.max()),
                 recut_250_picks=int(len(cut)), recut_minus_npz=len(s_cut - s_npz), npz_minus_recut=len(s_npz - s_cut),
                 events_emptied_by_cut=sorted(set(allp.eid) - set(npz.eid)),
                 pass_=bool(dt.max() <= 1e-4 and derr.max() <= 1e-9 and len(picks) == len(npz)))
    ident["pass"] = ident.pop("pass_")
    return picks, ident, dict(all=cnt_all, recut=cnt_cut), ev_names


def grid_carry_over(infos, ref_dirs):
    """Node-by-node comparison with grids R1a checked (G6, recovery run 2), on the nodes they share."""
    out = []
    for rd in ref_dirs:
        for ph in ("P", "S"):
            mf = Path(rd) / ph / f"grid_{ph}.json"
            if not mf.exists():
                continue
            r, c = json.loads(mf.read_text()), infos[ph]
            gr, gc = r["grid"], c["grid"]
            if abs(gr["h_km"] - gc["h_km"]) > 1e-12:
                out.append(dict(ref=str(rd), phase=ph, common_nodes=0, max_abs_dt_s=None, note="different h"))
                continue
            h = gc["h_km"]
            a = np.fromfile(r["buf"], "<f4", count=gr["ny"] * gr["nz"]).reshape(gr["ny"], gr["nz"])
            b = np.fromfile(c["buf"], "<f4", count=gc["ny"] * gc["nz"]).reshape(gc["ny"], gc["nz"])
            ny = min(gr["ny"], gc["ny"])
            d0 = max(gr["d_min_km"], gc["d_min_km"])
            d1 = min(gr["d_max_km"], gc["d_max_km"])
            ia = int(round((d0 - gr["d_min_km"]) / h))
            ib = int(round((d0 - gc["d_min_km"]) / h))
            nz = int(round((d1 - d0) / h)) + 1
            da = a[:ny, ia:ia + nz].astype(np.float64)
            db = b[:ny, ib:ib + nz].astype(np.float64)
            out.append(dict(ref=str(rd), phase=ph, common_nodes=int(da.size),
                            max_abs_dt_s=float(np.abs(da - db).max()), identical=bool(np.array_equal(da, db))))
    return out


def reader_check(phases, hyp, root):
    """NLLoc TTpred of used arrivals against the replica of NLLoc's 2-D lookup at the ML hypocentre."""
    gr = N.GridReader(root)
    loc = hyp.loc[hyp.status.eq("LOCATED"), ["eid", "x", "y", "z"]]
    p = phases[phases.weight > 0].merge(loc, on="eid")
    p["tt_replica"] = np.nan
    for (ph, sta), g in p.groupby(["phase", "sta"]):
        p.loc[g.index, "tt_replica"] = gr.tt(ph, sta, g.x.values, g.y.values, g.z.values)
    d = (p.tt_pred - p.tt_replica).abs()
    return dict(n=int(len(p)), n_nan=int(d.isna().sum()), max_abs_dt_s=float(d.max()) if len(p) else None,
                p95_abs_dt_s=float(d.quantile(0.95)) if len(p) else None, tolerance_s=5e-4,
                passed=bool(len(p) and d.isna().sum() == 0 and d.max() <= 5e-4))


def static_terms(phases, hyp, st, min_n):
    loc = set(hyp.eid[hyp.status.eq("LOCATED")])
    p = phases[phases.eid.isin(loc) & (phases.weight > 0)]
    g = p.groupby(["sta", "phase"])
    t = g.res.agg(n="size", mean_res="mean", median_res="median", std_res="std").reset_index()
    t["median_sdist_km"] = g.sdist.median().values
    t["term"] = np.where(t.n >= min_n, t.mean_res, 0.0)
    t["term_set"] = t.n >= min_n
    s = st.set_index("sta")
    t["network"] = t.sta.str.split(".").str[-1]
    t["cls"] = s.loc[t.sta, "cls"].values
    t["w_km_bsl"] = s.loc[t.sta, "z_sensor_km_bsl"].values
    return t


def event_table(hyp, rs, ev_names, proj, stage):
    """One row per dataset event, canonical columns first (DESIGN 3.4), then the recipe's diagnostics."""
    e = pd.DataFrame(dict(eid=ev_names)).merge(rs[["eid", "ID", "obs_tile"]], on="eid", how="left")
    h = hyp.drop(columns=[c for c in ("ID", "obs_tile") if c in hyp.columns])
    e = e.merge(h, on="eid", how="left")
    e["status"] = e.status.fillna("NOT_RUN")
    loc = e.status.eq("LOCATED")
    e["sigma_z_km"] = np.sqrt(e.cov_zz)
    # tile-box edges (search box of the production tile, z -5..80 km)
    edge = np.zeros(len(e), bool)
    for tile, g in e[loc].groupby("obs_tile"):
        x0, x1, y0, y1 = N.tile_box_tm(tile, proj)
        edge[g.index] = ((g.x - x0 < 0.5) | (x1 - g.x < 0.5) | (g.y - y0 < 0.5) | (y1 - g.y < 0.5)).values
    e["box_xy_edge_0p5km"] = np.where(loc, edge, False)
    e["box_bottom_79p9km"] = loc & (e.z > 79.9)
    c = pd.DataFrame(dict(event_id=e.eid, ID=e.ID, stage=stage, status=e.status, message=e.message,
                          time=e.ot, lat=e.lat, lon=e.lon, depth_km=e.z, depth_datum="sea_level",
                          raw_depth_km=e.z, sig_z_km=e.sigma_z_km, rms_s=e.rms, n_phase=e.nphs, gap_deg=e.gap,
                          dist_min_km=e.nearest_used_km))
    rest = ["x", "y", "expect_z", "cov_zz", "ell_len3", "n_given", "n_phase_lines", "n_used", "n_used_P", "n_used_S",
            "n_rejected", "rejected", "surface_km_bsl", "depth_below_surface_km", "above_surface",
            "floor_within_0p1km", "box_xy_edge_0p5km", "box_bottom_79p9km", "obs_tile", "v63_depth_bsl", "v63_lat",
            "v63_lon", "chunk"]
    for k in rest:
        c[k] = e[k] if k in e.columns else np.nan
    return c


def counts(tab, phases):
    loc = tab.status.eq("LOCATED")
    lp = phases[phases.eid.isin(tab.event_id[loc])]
    given = int(tab.loc[loc, "n_given"].sum())
    return dict(events=int(len(tab)), located=int(loc.sum()), rejected=int(tab.status.eq("REJECTED").sum()),
                other_status=int((~tab.status.isin(["LOCATED", "REJECTED"])).sum()),
                status_counts=tab.status.value_counts().to_dict(),
                messages_not_located=tab.loc[~loc, "message"].fillna("").value_counts().to_dict(),
                arrivals_given_all=int(tab.n_given.fillna(0).sum()),
                arrivals_given_located=given, phase_lines_located=int(tab.loc[loc, "n_phase_lines"].sum()),
                arrivals_used_located=int(tab.loc[loc, "n_used"].sum()),
                arrivals_weight0_located=int((lp.weight == 0).sum()),
                grid_rejected_all=int(tab.n_rejected.fillna(0).sum()),
                events_with_grid_rejections=int((tab.n_rejected.fillna(0) > 0).sum()),
                unexplained_loss_share=float((given - int(tab.loc[loc, "n_phase_lines"].sum())) / max(given, 1)),
                above_surface=int(tab.loc[loc, "above_surface"].astype(bool).sum()),
                floor_within_0p1km=int(tab.loc[loc, "floor_within_0p1km"].astype(bool).sum()),
                min_depth_below_surface_km=float(tab.loc[loc, "depth_below_surface_km"].min()),
                box_xy_edge_0p5km=int(tab.box_xy_edge_0p5km.sum()), box_bottom_79p9km=int(tab.box_bottom_79p9km.sum()),
                max_used_sdist_km=float(lp.loc[lp.weight > 0, "sdist"].max()),
                used_arrivals_beyond_250km=int(((lp.weight > 0) & (lp.sdist > 250)).sum()))


def main():
    ap = argparse.ArgumentParser()
    for k in ("tile", "npz", "events", "relocset", "obs", "stations", "out", "work", "nllbin", "topo", "surface_dir"):
        ap.add_argument("--" + k.replace("_", "-"), required=True)
    ap.add_argument("--ref-grid", action="append", default=[], help="R1a grid dir with P/ and S/ (grid_*.json)")
    ap.add_argument("--max-dist", type=float, default=250.0)
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--nodes", type=int, default=200000)
    ap.add_argument("--h", type=float, default=0.1)
    ap.add_argument("--dmin", type=float, default=None)
    ap.add_argument("--dmax-z", type=float, default=82.0)
    ap.add_argument("--ymax", type=float, default=360.0)
    ap.add_argument("--min-n-term", type=int, default=5)
    ap.add_argument("--jackknife", action="store_true")
    a = ap.parse_args()
    t_start = time.time()
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    summ = dict(label=LABEL, started=now(), argv=sys.argv, tile=a.tile)
    z = np.load(a.npz)
    lat0, lon0 = float(z["lat0"]), float(z["lon0"])
    proj = N.tm_proj(lat0, lon0)
    rs = pd.read_csv(a.relocset)
    rs["eid"] = "v4_" + rs.ID.astype(str)
    rs = rs[rs.in_b3_500.astype(bool)].copy()
    st = pd.read_csv(a.stations)

    picks, ident, cnt, ev_names = pick_set(a, rs, st, proj)
    summ["pick_set"] = ident
    summ["pick_counts_rule"] = cnt
    if not ident["pass"]:
        (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
        raise SystemExit("pick set differs from the dataset npz: stop")
    missing = sorted(set(ev_names) - set(rs.eid))
    if missing:
        raise SystemExit(f"{len(missing)} dataset events not in the relocation set")
    used = st[st.sta.isin(picks.sta)].copy()
    dmin = a.dmin if a.dmin is not None else float(np.floor(RR.Z_BOX[0] - used.z_sensor_km_bsl.max() - 1.0))
    g = N.GridSpec(a.h, dmin, a.dmax_z, a.ymax)
    col = N.j1_column()
    tag = f"{col.name}_h{a.h:g}_y{a.ymax:g}"
    root, infos = RR.grid_for(col, g, used, proj, N.trans_line(lat0, lon0), work, a.nllbin, tag)
    summ["grid"] = dict(spec=g.to_dict(), column=col.to_dict(), tag=tag,
                        buffers={ph: infos[ph]["buf"] for ph in infos},
                        build_s={ph: infos[ph]["seconds"] for ph in infos})
    summ["grid_carry_over"] = grid_carry_over(infos, a.ref_grid)
    sys.path.insert(0, a.surface_dir)
    import b4_surface
    evs = rs[["eid", "obs_tile", "v63_depth_bsl", "v63_lat", "v63_lon", "ID"]]

    def stage(name, pk, extra=()):
        t0 = time.time()
        dirs, res, wall = RR.locate(pk, evs, root, proj, lat0, lon0, work / name, a.nllbin, a.topo,
                                    nproc=a.nproc, chunk=a.chunk, nodes=a.nodes, extra=extra)
        hyp, phases, miss = RR.collect(dirs, pk, evs, surface_fn=b4_surface.surface_m)
        tab = event_table(hyp, rs, ev_names, proj, name)
        tab.to_csv(out / f"{name}_PRIVATE.csv", index=False, float_format="%.6f")
        phases.to_csv(out / f"{name}_phases_PRIVATE.csv.gz", index=False, float_format="%.5f")
        info = dict(counts=counts(tab, phases), reader_check=reader_check(phases, hyp, root),
                    events_without_output=miss, chunks=len(res),
                    chunks_failed=[d for d, r in zip(dirs, res) if r["rc"] != 0],
                    nll_cpu_s=float(sum(r["cpu_s"] for r in res)), nll_wall_s=wall, stage_wall_s=time.time() - t0,
                    max_rss_kb=max(r["maxrss_kb"] for r in res), finished=now())
        return tab, phases, hyp, info

    tab0, ph0, hyp0, summ["it0"] = stage("it0", picks)
    terms = static_terms(ph0, hyp0, st, a.min_n_term)
    terms.to_csv(out / "station_terms_PRIVATE.csv", index=False, float_format="%.5f")
    nz = terms[terms.term_set]
    delay = [f"LOCDELAY {r.sta} {r.phase} {int(r.n)} {r.term:.5f}" for r in nz.itertuples()]
    summ["terms"] = dict(rule=f"mean residual of it0 LOCATED events, weight > 0, n >= {a.min_n_term}, else 0",
                         station_phases=int(len(terms)), set=int(len(nz)), zero_below_min_n=int((~terms.term_set).sum()))
    tab1, ph1, hyp1, summ["terms_stage"] = stage("terms", picks, extra=delay)
    tmap = {(r.sta, r.phase): (r.term if r.term_set else 0.0) for r in terms.itertuples()}
    exp = np.array([tmap.get((s_, p_), 0.0) for s_, p_ in zip(ph1.sta, ph1.phase)])
    dtc = np.abs(ph1.tcorr.values - exp)
    summ["terms_applied"] = dict(n_phase_lines=int(len(ph1)), max_abs_tcorr_minus_term_s=float(np.nanmax(dtc)),
                                 n_nan=int(np.isnan(ph1.tcorr.values).sum()),
                                 passed=bool(np.nanmax(dtc) <= 1e-4 and not np.isnan(ph1.tcorr.values).any()))
    if a.jackknife:
        loc1 = hyp1[hyp1.status.eq("LOCATED")]
        near = (ph1[ph1.eid.isin(loc1.eid) & (ph1.weight > 0)].sort_values("sdist").groupby("eid").first()
                .reset_index()[["eid", "sta", "sdist"]].rename(columns=dict(sta="dropped_sta", sdist="dropped_km")))
        pj = picks.merge(near, on="eid")
        pj = pj[pj.sta != pj.dropped_sta][picks.columns]
        tabj, phj, hypj, summ["jack"] = stage("jack", pj, extra=delay)
        near.to_csv(out / "jack_dropped_PRIVATE.csv", index=False, float_format="%.4f")
    summ["finished"] = now()
    summ["total_wall_s"] = time.time() - t_start
    summ["nll_cpu_s_total"] = sum(summ[k]["nll_cpu_s"] for k in ("it0", "terms_stage", "jack") if k in summ)
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps({k: summ[k] for k in ("pick_set", "grid_carry_over", "terms", "terms_applied")}, indent=1,
                     default=str))
    for k in ("it0", "terms_stage", "jack"):
        if k in summ:
            print(k, json.dumps(dict(counts={c: summ[k]["counts"][c] for c in ("events", "located", "rejected",
                                                                                  "above_surface", "grid_rejected_all")},
                                     reader=summ[k]["reader_check"]["max_abs_dt_s"], cpu=summ[k]["nll_cpu_s"]),
                                default=str))


if __name__ == "__main__":
    main()
